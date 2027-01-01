# AI Safety Research Kit

**Open-source infrastructure for running rigorous, budget-controlled AI research with coding agents.**

The kit began as a mechanistic interpretability toolkit and has grown into a framework for planning, running,
evaluating, and documenting studies on open-weight models. The goal is to spend less time managing experiments,
GPUs, and budgets, and more time answering research questions. It works with coding agents such as Claude Code
and Codex.

## What the kit provides

### Research infrastructure (most established)

- **GPU provisioning and orchestration.** Rent machines on Lambda Cloud when capacity becomes available, distribute
  independent work across a queue of GPUs, reuse a warm machine across sequential studies, and track termination.
  Set a concurrency limit from 1 to 64; each machine runs its own piece of work.
- **Budget and cost management.** Estimate worst-case cost before launch, reserve funds against a shared budget ledger,
  track GPU and API usage, and reconcile costs with receipts. Paid launches through the normal Lambda workflow require
  a matching reservation. These controls are advisory, not provider-enforced spending limits.
- **Study design and execution.** Define a research question, primary metric, pass criteria, experimental arms, and
  stopping conditions. Validate the study, smoke-test the code on a tiny CPU model, and record a lock of key design
  fields before collecting results.
- **Reproducibility and reporting.** Pin model revisions, record seeds and code hashes, retain transcripts and scores,
  collect raw results and optional checksum-verified storage, and generate reports that include null results and costs.

The infrastructure has been used extensively in GPU-backed research, including concurrent execution across multiple
rented GPUs. See the [validation history](docs/STATUS.md) for tested capabilities and limitations.

### Scientific tooling (working, with narrower validation)

- **Model evaluation and monitoring.** Run benchmark-style studies, score outputs with deterministic rules, tests,
  or LLM judges, and support controls and held-out evaluation.
- **Interpretability.** Capture activations, trace the contribution of neurons, and support neuron-level experiments
  on Qwen3-style models. Not all operations have been tested on rented GPUs.
- **Extensible experiments.** Define custom study operations, graders, and task environments using the same
  infrastructure rather than rebuilding the operational workflow for each project.

### Experimental training (early stage)

The kit also contains experimental post-training components for studying model behavior and monitor performance.
The public training code has completed one short toy-task GPU trial; it is not a mature general-purpose RL framework
or a complete implementation of the research experiments. See [training status and limits](docs/TRAINING.md).

## Maturity and scope

The research infrastructure is the most established part of the project. It is still research software, not a
production service: Lambda Cloud is the only supported GPU provider, and some recovery and cancellation paths have
been tested only on emulated hosts. The public release includes reusable components, not every task environment or
private experiment record. See [STATUS.md](docs/STATUS.md) and [LIMITS.md](docs/LIMITS.md) for details.

The kit is not a general-purpose interpretability library: [TransformerLens] and [nnsight] cover far more models
and methods. Its focus is the shared research workflow. The Python import name remains `interplab`.

[TransformerLens]: https://pypi.org/project/transformer-lens/
[nnsight]: https://pypi.org/project/nnsight/

## Try it free in ten minutes

You need Python 3.12 and about 1 GB of disk. No account, no key and no GPU.

```
git clone https://github.com/decider/ai-safety-research-kit.git && cd ai-safety-research-kit
uv venv --python 3.12 && . .venv/bin/activate
uv pip install numpy==2.2.6
uv pip install torch==2.8.0 transformers==5.22.1 accelerate==1.10.1 --torch-backend cpu
export INTERPLAB_TEST=1
python -m interplab.doctor --fetch-tiny
python -m interplab.exp validate studies/exp_demo/study.json
python -m interplab.exp smoke studies/exp_demo/study.json
python -m interplab.exp run studies/exp_demo/study.json --backend local
python -m interplab.exp analyze studies/exp_demo/study.json
```

`INTERPLAB_TEST=1` uses a tiny test model on your CPU. The demo picks the neuron that best tells two kinds of text
apart, then checks it on texts it never saw. It fails its bar on purpose: a pick that looks perfect on a few texts
falls apart on new ones. [docs/QUICKSTART.md](docs/QUICKSTART.md) walks through each step, what it prints, the ledger
and the tests.

## What you need for real runs

Open this folder in your coding agent. It reads `AGENTS.md` (the same text as `CLAUDE.md`), asks you for your question,
your budget and the most GPUs at once, and runs `python -m interplab.doctor` to see what is set up.

The minimum, set in your shell (copy [.env.example](.env.example) to `.env`):

| Variable | What it is | Needed for |
|---|---|---|
| `LAMBDA_CLOUD_API` | API key from your Lambda Cloud account (the account also needs an SSH key) | renting GPUs |
| `HF_TOKEN` and `INTERPLAB_HF_DATASET` | a Hugging Face token with write access, and your own private dataset | keeping results off your disk (optional) |
| `INTERPLAB_ANTHROPIC_KEY` | an API key for studies where a model grades the output | only those studies |

Public, ungated models such as Qwen3 need no Hugging Face account. Keys stay on your machine and never go to a GPU
host. If a run needs a key that is not set, it refuses before anything is rented and names the key; a missing storage
token only warns, and results stay on your disk. The doctor lists what is set (names only, never values). Every other
setting, with its default, is in [docs/ACCOUNTS.md](docs/ACCOUNTS.md).

## Who it is for

- Individual AI safety, evaluation, and interpretability researchers working with open-weight models and a coding agent.
- Studies of any size that fit on single-GPU machines: the pool spreads the work over as many machines as you allow
  (`max_gpu_instances`, default 2, at most 64), so more GPUs finish sooner.

## Who it is not for

- Teams that need accounts, permissions or dashboards.
- Training runs that need many GPUs working on one job together. Each pool machine works on its own piece.
- People who need another GPU provider today. The kit uses Lambda Cloud. It could be extended to other providers, and
  to one pool across several of them, but that code does not exist yet.

## Good to know

- **Money.** Before a launch, `python -m interplab.exp cost SPEC` prints the worst case, and `run` refuses a study over
  its cap or without a matching ledger reservation. The checks catch honest mistakes; they do **not** stop an agent set
  on getting around them. See [docs/COSTS.md](docs/COSTS.md) and [docs/LIMITS.md](docs/LIMITS.md). Paid runs need
  `--experimental`.
- **If the machine that launched a GPU dies, the GPU keeps billing.** Check and end it yourself:

  ```
  python -m interplab.infra.gpu_access --out runs/access.json
  python -m interplab.exp warm status
  python -m interplab.exp warm release --all
  ```

  If a run was going, give the same `run` command again: it re-attaches and finishes. See [docs/GPU.md](docs/GPU.md).
- **A Mac can do part of it for free.** A study that only samples replies can run on an Apple silicon Mac's own GPU, with the
  same commands. See [docs/LOCAL_MAC.md](docs/LOCAL_MAC.md) for what has been tested.
- **Tested on** Python 3.12 on Linux. The interpretability workflow has had three small paid runs; the public training components have had one short toy-task GPU trial. Windows is not supported. See [docs/STATUS.md](docs/STATUS.md) and [docs/TRAINING.md](docs/TRAINING.md) for what has and has not been validated.

## More

- [docs/QUICKSTART.md](docs/QUICKSTART.md): the free demo step by step, and how you work with the agent.
- [docs/FIRST_STUDY.md](docs/FIRST_STUDY.md): make your own study from the demo, and trace which neurons make Qwen3
  refuse a prompt (section 14).
- [docs/ACCOUNTS.md](docs/ACCOUNTS.md): set up the accounts, and every variable.
- [docs/GPU.md](docs/GPU.md): the GPU pool, warm machines and rescuing a session.
- [docs/LOCAL_MAC.md](docs/LOCAL_MAC.md): run a study on your Mac's own GPU, for free.
- [docs/TRAINING.md](docs/TRAINING.md): train copies of a model on points that a check gives.
- [docs/COSTS.md](docs/COSTS.md) and [docs/LEDGER.md](docs/LEDGER.md): what a run costs and how the budget is held.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): the study framework, for adding a study or an operation.
- [docs/STATUS.md](docs/STATUS.md) and [docs/LIMITS.md](docs/LIMITS.md): what has been tested, and the limits.
- [docs/COMPARISON.md](docs/COMPARISON.md): how this relates to public tools.
- [AGENTS.md](AGENTS.md) and [skills/](skills/README.md): the rules and procedures your agent follows.

## License

MIT, see [LICENSE](LICENSE). Provided as is, with no warranty and no promise of support. To report a security problem,
see [SECURITY.md](SECURITY.md); to contribute, see [CONTRIBUTING.md](CONTRIBUTING.md).

AI coding agents wrote most of the code in this repository, and a person directed and reviewed the work.
