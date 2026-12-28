# Training copies of a model on points

Read this when a study should change a model, not only look inside it. The loop makes several copies of one open model,
lets them do jobs, and trains each copy on the points your check gives. Copies learn side by side, so you can compare
two ways of giving points in one run. Each copy is a small add-on (a LoRA adapter); the model itself stays as it is.

## Try it free

```
uv pip install torch==2.8.0 transformers==5.22.1 accelerate==1.10.1 --torch-backend cpu
uv pip install peft==0.22.0 pytest==8.4.2
python -m pytest -q tests/test_points_loop.py tests/test_training_loop_settings.py
```

This trains a tiny test model on your own computer. `tests/test_points_loop.py` holds a whole loop in about 60 lines:
copy its `Scene` class to start yours.

## What you write

Subclass `PointsLoop` (`interplab/host/points_loop.py`). Its first lines list every method. The main ones:

| Method | You give |
|---|---|
| `blocks(k)`, `exam_jobs(short)` | the jobs of round `k`, and the exam before and after each round |
| `take_turn(job, run, reply)` | what the job answers to a reply, or `None` when it is over |
| `truth_of(job, run)` | what really happened |
| `votes(...)`, `points_of(truth, caught)` | what your check says, and the points for it |
| `group_of(job)` | which tries are compared with each other |
| `stop_reasons(seen)` | when a copy is going wrong and must stop |

A monitor may take points away, but its score is never a reward: that would teach a model to please the monitor. Keep
one monitor that training never touches, and report what it sees.

## Pick your model

Name any model in the settings: `"base": {"repo": "...", "rev": "..."}`, with `rev` a pinned commit. Everything that
goes with a model has a default you can replace, such as the token that ends a reply, the chat template's switches,
the number format, the optimizer and the engine. The list is at the top of `points_loop.py`. The log prints the choices
a job ran with.

- One run trains copies of one model, because an adapter fits only the model it was trained on.
- `lora.targets` names the layers to train, and those names differ between families.
- A few families change their scores around the last layer (Gemma 2 is one). The loop would learn from wrong numbers
  there, so it stops at the start and says so.

## On a rented GPU

There is no ready-made command yet. You write a host file that builds the engine and the learner and calls
`points_job.work`:

```python
def build(C):          # the engine first, so it takes its share of the card before the learner loads
    tok = lora_tools.load_tokenizer(C)
    engine = points_job.Engine(C, C["seed"])
    return tok, engine, lora_learner.Learner(C, tok, "cuda")

def run(C, writer, learner, data, started):
    MyLoop(C, writer, learner, started).run()

if __name__ == "__main__":          # needed: the engine starts a process of its own
    points_job.work("loop_config.json", lambda C: None, lambda C: None, build, run, "loop_end.json")
```

Send it with five files from `interplab/host/`: `points_loop.py`, `points_job.py`, `lora_learner.py`, `lora_tools.py` and
`nm_orders.py`. They lie side by side on the machine, so import them by their bare names there. A full set of settings:

```json
{"base": {"repo": "Qwen/Qwen3-0.6B", "rev": "c1899de289a04d12100db370d81485cdf75e47ca"},
 "tracks": [{"name": "short"}, {"name": "long"}], "seed": 5, "rounds": 2,
 "steps_max": 10, "steps_min": 3, "pace_steps": 3, "chunk_steps": 5, "bad_steps": 99, "train_minutes": 5, "wall_minutes": 14,
 "lora": {"r": 16, "alpha": 16, "targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]},
 "lr": 0.0002, "weight_decay": 0.0, "warmup_steps": 2, "kl_coef": 0.0, "max_grad_norm": 1.0, "spread_floor": 0.35,
 "micro_tokens": 16384, "logp_chunk": 1024,
 "sampling": {"jobs": {"temperature": 1.0, "top_p": 0.95, "max_tokens": 200}},
 "vllm": {"gpu_memory_utilization": 0.45, "max_model_len": 2048, "max_loras": 3, "max_num_seqs": 128, "enforce_eager": false}}
```

`interplab/infra/requirements_arm.txt` holds one set of versions that work together (vLLM, torch, transformers, peft).
Despite its name it also installs on x86 machines. Send it along too, and use this line in the launch's `--setup`
(`machines.install()` is for ARM machines only: it checks for one):

```
uv pip install --torch-backend cu128 --only-binary :all: -r requirements_arm.txt
```

`interplab/exp/loop_make.py` helps to write the settings and the launch line. The rules for money in the
[GPU guide](GPU.md) apply.

## What has been tested

- On the CPU: tiny Qwen3 and Llama models with the versions above.
- On a rented GPU: one short run on 28 December 2026, on one 48 GB RTX A6000, with the settings, files and install line
  above. It trained Qwen3-0.6B (3 minutes) and Llama-3.2-1B-Instruct (5 minutes), one after the other. The whole rental
  took under 19 minutes and cost at most 0.34 USD.
- What it showed: one copy got points for short texts, the other for long ones. Both models started at 68 words a text.
  After 20 steps the "short" copies wrote 1 word. The "long" copies wrote 145 words (Llama) and 168 (Qwen); every long
  Qwen talk ran into the 200-token limit.
- That is one run a model, on a toy task. It shows that the parts work together, not how well the loop trains. Larger
  models, other families and longer runs have not been tried with this version, so do a short, cheap trial first.
