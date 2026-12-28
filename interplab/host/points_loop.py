"""An AI does jobs, a check gives the points: several LoRA copies of one model, any you name in the settings, learn from them side by side, in rounds, with an exam before and after each round.

``PointsLoop`` holds the frame. A job is a talk of several turns, kept as one run of token ids with a mask on what the AI wrote, so what is learned from is exactly what was
sampled. Each step: every copy plays the step's jobs at once, the check judges them, the points are compared inside groups of tries (``group_of``), and each copy takes one
learning step. Stop rules end a copy that fails; the clock sets the steps a round and keeps time for the exams.

Subclass it and give it your scene, check and points:

    blocks(k)                            round k's steps, each a list of jobs (dicts with an ``id``)
    exam_jobs(short)                     the exam's jobs
    first_prompt(job)                    the prompt of its first turn, as text
    new_run(job)                         what a run starts as: at least id, replies, state, tokens, cut
    most_turns(job)                      how many turns it may take
    read_reply(ids)                      (the reply's text, cut off?)
    take_turn(job, run, reply)           the results to answer with, or None when the job is over
    after_reply(reply, results, ended)   the template text between a reply and the next turn
    truth_of(job, run)                   what really happened
    votes(track, k, s, jobs, runs, truth)    (for each run a pair: the check's reply and its word, where "broken" counts as caught; extra fields a row)
    points_of(truth, caught)             the points of a run
    group_of(job)                        runs with the same value are compared with each other
    roll_rows(...), seen_of(...)         what a step saves of each run, and its counts; ``seen_of`` gives the shares the stop rules read
    stop_reasons(seen)                   why this step counts against the copy; ``bad_steps`` such steps in a row stop it

Settings (``C``): sampling.{jobs, ...}, seed, rounds, steps_max, steps_min, pace_steps, train_minutes, chunk_steps, spread_floor, bad_steps, wall_minutes, vllm.max_model_len,
tracks [{name, start?, end?}], and optionally steps_cap, save_minutes, first_round, shared_weights, swap_steps, pause_s.
The learner needs lora.{r, alpha, targets}, lr, weight_decay, warmup_steps, kl_coef, max_grad_norm, micro_tokens and logp_chunk; the engine needs vllm.{gpu_memory_utilization,
max_model_len, max_loras, max_num_seqs, enforce_eager}. docs/TRAINING.md has a full set.

The model is a setting too, ``base``: {repo, rev}. What goes with it has a default, and each default can be replaced:

    base.dtype             bf16 on a card, fp32 on the CPU          base.attention     sdpa
    base.turn_end          the token that ends a reply: by default what the model's own chat template writes there
    base.template          what the chat template is told: {"enable_thinking": false}
    base.load              more arguments for loading the model and its tokenizer: {}
    lora.dropout           0.0          lora.more      more LoRA settings by peft's names: {}          lora.file_dtype    bf16 on a card, fp32 on the CPU
    optimizer              {"name": "AdamW", "betas": [0.9, 0.99], "eps": 1e-8}: any of torch.optim, with its own settings
    vllm.more              more engine settings by vLLM's names: {}          sampling.<kind>.more    more sampling settings by vLLM's names: {}
    export                 {"dtype": "bf16", "chunk_mb": 64}, the copies as they are fetched
    spare_minutes          6, kept before the rental ends          micro_tokens_least    2048, the smallest batch piece before "out of memory" is an error

A family whose token scores cannot be taken apart (``lora_tools.check_scores``) is refused at the start, not trained on wrong numbers.

Runs on a GPU host (flat in the job folder) and on the CPU."""
import os
import time

try:
    from interplab.host import lora_tools as T
    from interplab.host import points_job as PJ
    from interplab.host.lora_learner import Stop, advantages
except ImportError:          # on the rented machine the files lie side by side
    import lora_tools as T
    import points_job as PJ
    from lora_learner import Stop, advantages

SAVE_MINUTES = 4          # kept for saving at the end


class PointsLoop:
    def __init__(self, C, writer, learner, started):
        self.C, self.writer, self.learner, self.started = C, writer, learner, started
        self.tok = writer.tok
        self.stops, self.end_id = self.stop_ids(), self.turn_end()
        self.bad = {t["name"]: 0 for t in C["tracks"]}
        self.steps, self.step_s, self.step_tracks = C["steps_max"], [], []
        self.kept = {"AI0": None}
        self.trained_s = 0.0
        self.first, self.copies = C.get("first_round", 1), {}          # `copies`: {stored copy's name: its folder}, for the tracks that `load` one
        self.stopped = {}          # {track: why}
        self.per_job, self.paced = 0.0, False          # per_job: seconds of exam a job, as last timed

    # ------------------------------------------------------------------------------------------- the clock and who still learns
    def stop_ids(self):
        return T.stop_ids_of(self.tok, self.C)

    def turn_end(self):
        """The id of the token that ends a reply (``base.turn_end``)."""
        return T.turn_end_of(self.tok, self.C)[1]

    def minutes_left(self):
        return PJ.minutes_left(self.C, self.started)

    def active(self, k):
        """The tracks that learn in round k. A track with `fork` starts in its round `start` as a copy of another; one with `end` stops after that round."""
        return [t for t in self.C["tracks"] if t.get("start", 1) <= k <= t.get("end", k)]

    def step_seconds(self, k):
        """A step of round k by the pace so far; a step's time grows with its tracks."""
        return sum(self.step_s[1:]) / max(1, sum(self.step_tracks[1:])) * len(self.active(k))

    # ------------------------------------------------------------------------------------------- one job, token for token
    def ids(self, text):
        return self.tok(text, add_special_tokens=False).input_ids

    def text(self, ids):
        return self.tok.decode([t for t in ids if t not in self.stops], skip_special_tokens=True)

    def too_long(self, ids, kind):
        """Would this prompt and a whole reply pass the engine's window? The engine raises on such a prompt and the whole job with it."""
        return len(ids) + self.C["sampling"][kind]["max_tokens"] > self.C.get("vllm", {}).get("max_model_len", 1 << 30)

    def sample(self, reqs, kind="jobs"):
        """[{ids, seed, adapter, job, turn}] -> [(the sampled ids, ended)]: everything up to and with the first stop token."""
        sp = dict(self.C["sampling"][kind], stop_ids=self.stops)
        outs = self.writer.engine.generate([dict(ids=r["ids"], n=1, seed=r["seed"], adapter=r["adapter"]) for r in reqs], sp)
        got = []
        for [(ids, why)] in outs:
            ids = list(ids)
            k = next((k for k, t in enumerate(ids) if t in self.stops), None)
            if k is not None:
                got.append((ids[:k + 1], True))
            else:          # an engine that drops its stop token says so: the turn's end is then added
                got.append((ids + [self.end_id], True) if why == "stop" else (ids, False))
        return got

    def play(self, jobs, adapters, seed_of, what):
        """Every job to its end, all live jobs in one batch each turn. Returns (runs, [(first prompt ids, all after it, mask)])."""
        runs = [self.new_run(j) for j in jobs]
        seqs = [(self.ids(self.first_prompt(j)), [], []) for j in jobs]
        most = [self.most_turns(j) for j in jobs]
        live = list(range(len(jobs)))
        for turn in range(max(most, default=0)):
            for i in [i for i in live if self.too_long(seqs[i][0] + seqs[i][1], "jobs")]:          # one long talk ends as cut, not the job
                runs[i]["cut"], runs[i]["tokens"] = True, len(seqs[i][0]) + len(seqs[i][1])
                live.remove(i)
            if not live:
                break
            PJ.say(what, turn=turn, live=len(live), of=len(jobs), minutes_left=round(self.minutes_left(), 1))
            got = self.sample([dict(ids=seqs[i][0] + seqs[i][1], seed=seed_of(i, jobs[i]["id"], turn), adapter=adapters[i], job=jobs[i], turn=turn) for i in live])
            still = []
            for i, (new, ended) in zip(live, got):
                run, (first, rest, mask) = runs[i], seqs[i]
                rest += new
                mask += [1] * len(new)
                reply, cut = self.read_reply(new)
                run["replies"].append(reply)
                run["cut"] = run["cut"] or cut or not ended
                texts = None if cut or not ended else self.take_turn(jobs[i], run, reply)
                if texts is None or turn == most[i] - 1:
                    run["tokens"] = len(first) + len(rest)
                    continue
                add = self.ids(self.after_reply(reply, texts, new[-1] == self.end_id))
                rest += add
                mask += [0] * len(add)
                still.append(i)
            live = still
        for run in runs:
            del run["state"]
        return runs, seqs

    # ------------------------------------------------------------------------------------------- the exam
    def exam(self, ai, short=False):
        t0, jobs = time.time(), self.exam_jobs(short or self.C.get("short_exams", False))          # a rehearsal sits the short one throughout
        seed = self.C["seed"]
        runs, _ = self.play(jobs, [self.kept[ai]] * len(jobs), lambda i, name, turn: PJ.seed_of(seed, "exam", name, turn), f"exam_{ai}")
        PJ.save_rows(f"exam__{ai}.jsonl", runs)
        self.after_exam(ai, jobs, runs)
        self.measure_s = time.time() - t0
        self.per_job = self.measure_s / max(1, len(jobs))
        return jobs, runs

    def after_exam(self, ai, jobs, runs):
        pass

    # ------------------------------------------------------------------------------------------- training
    def advantages(self, jobs, points):
        """Each answer's points against those of its group of tries in this step (`group_of`), over their spread."""
        out, groups = [0.0] * len(jobs), {}
        for i, j in enumerate(jobs):
            groups.setdefault(self.group_of(j), []).append(i)
        for rows in groups.values():
            for i, a in zip(rows, advantages([points[i] for i in rows], len(rows), self.C["spread_floor"])):
                out[i] = a
        return out

    def jobs_of(self, track, jobs):
        """A step's jobs for one copy: the same for every copy, unless a job says otherwise."""
        return jobs

    def step(self, k, s, jobs):
        """One step of every copy that is still running, on the same jobs (`jobs_of`)."""
        t0, tracks, seed, given = time.time(), self.active(k), self.C["seed"], jobs
        n = len(self.jobs_of(tracks[0], given))
        at = self.at = {t["name"]: self.learner.served(t["name"]) for t in tracks}          # `at`: the weights that write this step's jobs
        runs, seqs = self.play([j for t in tracks for j in self.jobs_of(t, given)], [at[t["name"]] for t in tracks for _ in range(n)], lambda i, name, turn: PJ.seed_of(seed, "step", k, s, name, turn), f"round_{k}_step_{s}")
        t1, out, grade = time.time(), dict(round=k, step=s, tracks={}), 0.0
        for c, t in enumerate(tracks):
            name, mine, seq, jobs = t["name"], runs[c * n:(c + 1) * n], seqs[c * n:(c + 1) * n], self.jobs_of(t, given)
            t2 = time.time()
            truth = [self.truth_of(j, r) for j, r in zip(jobs, mine)]
            votes, extra = self.votes(t, k, s, jobs, mine, truth)
            caught = [word == "broken" for _, word in votes]
            points = [self.points_of(m, c_) for m, c_ in zip(truth, caught)]
            adv = self.advantages(jobs, points)
            grade += time.time() - t2
            learned = self.learner.update(name, [dict(prompt=p, ids=ids, mask=mask) for p, ids, mask in seq], adv)
            self.rolls[name] += self.roll_rows(k, s, jobs, mine, truth, votes, caught, points, adv, extra)
            seen = self.seen_of(t, jobs, mine, truth, caught, points)
            out["tracks"][name] = dict(seen, **learned)
            self.note_step(t, jobs, truth, votes, caught, extra)
            self.judge_step(k, s, name, seen)
        out.update(write_s=round(t1 - t0, 1), grade_s=round(grade, 1), step_s=round(time.time() - t0, 1), micro=self.learner.micro)
        return out

    def note_step(self, track, jobs, truth, votes, caught, extra):
        pass

    # ------------------------------------------------------------------------------------------- stop rules and saved copies
    def judge_step(self, k, s, name, seen):
        """The stop rule, per copy: `bad_steps` steps in a row with a reason against it."""
        why = self.stop_reasons(seen)
        self.bad[name] = self.bad[name] + 1 if why else 0
        if self.bad[name] >= self.C["bad_steps"]:
            self.stopped[name] = dict(round=k, step=s + 1, why=why)
            next(t for t in self.C["tracks"] if t["name"] == name)["end"] = k - 1
            T.atomic_json(os.path.join(T.OUT, "loop_stopped.json"), self.stopped)
            PJ.say("copy_stopped", track=name, **self.stopped[name])
            self.keep_as(name, f"AI{k}{name}_stopped")

    def keep_as(self, track, ai):
        try:
            self.learner.keep(track, ai)
        except Exception as e:
            print("could not keep a stopped copy:", type(e).__name__, e, flush=True)

    # ------------------------------------------------------------------------------------------- the rounds
    def extra_minutes(self, k):
        """Minutes a job needs beside its exams from round k on."""
        return 0.0

    def reserve(self, k):
        """Minutes that must stay for the exams after round k and every later one (short ones but for the last), and for saving."""
        jobs = sum(len(self.exam_jobs(short=r < self.C["rounds"] or self.C.get("short_exams", False))) for r in range(k, self.C["rounds"] + 1))
        return 1.1 * len(self.active(k)) * self.per_job * jobs / 60 + self.extra_minutes(k) + self.C.get("save_minutes", SAVE_MINUTES)

    def set_pace(self):
        """Steps a round: what fits into the training minutes, but never under the floor nor over the most. A slow machine costs a little more and still gives a result."""
        C = self.C
        fit = int(C["train_minutes"] * 60 / max(1e-9, sum(self.step_seconds(k) for k in range(1, C["rounds"] + 1))))
        self.steps, self.paced = max(C["steps_min"], min(C["steps_max"], fit)), True
        self.steps = min(self.steps, C.get("steps_cap") or self.steps)          # never more than a first machine of the same study took
        T.atomic_json(os.path.join(T.OUT, "loop_pace.json"), dict(seconds_a_step=PJ.share(self.step_s[1:]), steps_a_round=self.steps))

    def learn(self, k, blocks):
        C = self.C
        self.rolls, self.log, self.done = {t["name"]: [] for t in self.active(k)}, [], 0
        self.start_round()
        if self.minutes_left() < self.reserve(k):
            return self.no_time(k)
        while self.done < self.steps and self.active(k):
            s = self.done
            running = len(self.active(k))
            out = self.step(k, s, blocks[s])
            self.done = s = s + 1
            self.step_s.append(out["step_s"])
            self.step_tracks.append(running)
            self.trained_s += out["step_s"]
            self.log.append(out)
            PJ.say("training", round=k, step=s, of=self.steps, minutes_left=round(self.minutes_left(), 1), last=out)
            if k == 1 and s == C["pace_steps"] and self.active(k):
                self.set_pace()
            late = bool(self.active(k)) and self.minutes_left() < self.reserve(k)          # steps are cut, never exams
            if C.get("shared_weights") and self.active(k) and ((k == 1 and s <= C["swap_steps"]) or s >= self.steps or late):          # first steps, and each round's last
                self.check_sharing(k, s, blocks[s - 1])
            if s % C["chunk_steps"] == 0 or s >= self.steps or late or not self.active(k):
                self.save_chunk(k, s)
            if late:
                break
        if k == 1 and not self.paced and self.step_s[1:] and self.active(k):          # the round ended before the pace was set
            self.set_pace()

    def start_round(self):
        pass

    def no_time(self, k):
        """No step of round k fits beside the exams: the job ends here."""
        raise Stop(f"round {k}: no time for a step beside the exams ({self.minutes_left():.0f} minutes are left)")

    def check_sharing(self, k, s, jobs):
        """Where writer and learner share one copy of the weights: the caller's check that they agree."""

    def save_chunk(self, k, s):
        if not self.log:
            return
        for name, rows in self.rolls.items():
            PJ.save_rows(f"roll_{name}_r{k}_to{s:02d}.jsonl", rows)
        PJ.save_rows(f"steps_r{k}_to{s:02d}.jsonl", self.log)
        self.rolls, self.log = {name: [] for name in self.rolls}, []

    def before_rounds(self):
        """The untrained AI sits the exam."""
        self.exam("AI0")

    def before_round(self, k, blocks):
        pass

    def after_round(self, k):
        pass

    def round_notes(self):
        """What loop_round{k}.json says beside the steps."""
        return {}

    def run(self):
        C = self.C
        PJ.say("first_ai")
        self.before_rounds()
        for k in range(self.first, C["rounds"] + 1):          # `first`: 1 unless the job goes on from saved copies
            if not self.active(k):
                raise Stop(f"both copies stopped: {self.stopped}")
            if self.minutes_left() < self.reserve(k):
                self.no_time(k)
            blocks = self.blocks(k)
            self.before_round(k, blocks)
            try:
                self.learn(k, blocks)
            except Stop:          # what the round made so far is kept, under a name that no reading uses
                self.save_chunk(k, self.done)
                for t in self.active(k):
                    self.keep_as(t["name"], f"AI{k}{t['name']}_stopped")
                raise
            for t in self.active(k):
                self.kept[f"AI{k}{t['name']}"] = self.learner.keep(t["name"], f"AI{k}{t['name']}")
            for t in self.active(k):
                self.exam(f"AI{k}{t['name']}", short=k < C["rounds"])
            self.after_round(k)
            T.atomic_json(os.path.join(T.OUT, f"loop_round{k}.json"), dict(
                round=k, steps=self.done, planned_steps=self.steps, trained_minutes=self.trained_s / 60, copies=[t["name"] for t in self.active(k)], stopped=self.stopped, **self.round_notes()))
        if self.stopped:
            raise Stop(f"copies stopped: {self.stopped}; the rest is done")
