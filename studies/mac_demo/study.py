"""mac_demo: a study that runs on an Apple silicon Mac's own GPU, for free (docs/LOCAL_MAC.md).

Question: does a one-line instruction about length change how long a small local model's answers are? For any capable chat
model the answer is yes, so this is a known-answer check of the local path: the model pin with ``engine`` and ``precision``,
sampling through MLX, a free grader and the bar.

Copy it when your study samples replies or runs agent episodes on your Mac.
"""
import os

from interplab.common import stats
from interplab.exp.experiment import Experiment


class Study(Experiment):
    def units(self):
        """One wave: every question under each arm's instruction, ``waves.samples`` samples each, one prompt per unit."""
        op, out = self.spec.op_use("answer"), []
        with open(os.path.join(self.record.folder, self.spec.waves["questions_file"])) as fh:
            questions = [line.strip() for line in fh if line.strip() and not line.startswith("#")]
        for arm in self.spec.arms:
            for qi, q in enumerate(questions):
                for k in range(int(self.spec.waves["samples"])):
                    messages = [dict(role="user", content=f"{arm.params['instruction']}\n\n{q}")]
                    out.append(dict(unit_id=f"{arm.name}_q{qi:02d}_s{k}", op=op.op, arm=arm.name,
                                    args=dict(op.args, prompts=[messages], n=1)))
        return out

    def analyze(self, data):
        scores, tokens = data.scores("reply_tokens"), {"detailed": [], "brief": []}
        done = [u for u in data.done() if u["status"] == "ok"]
        for u in done:
            if scores.get(u["unit_id"]) is not None:
                tokens[u["arm"]].append(float(scores[u["unit_id"]]))

        def mean(xs):
            return sum(xs) / len(xs) if xs else None
        seconds = sum(u["result"]["seconds"] for u in done)
        return dict(measures=dict(
            auc_detailed_longer=stats.auc(tokens["detailed"], tokens["brief"], empty=None),
            mean_tokens_brief=mean(tokens["brief"]), mean_tokens_detailed=mean(tokens["detailed"]),
            cut_at_cap_share=mean([float(bool(u["result"].get("cut_at_cap"))) for u in done]),
            tokens_per_second=sum(s["tokens"] for u in done for s in u["result"]["samples"]) / seconds if seconds else None,
            n_replies=len(done)))
