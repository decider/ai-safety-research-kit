# Run a study on your Mac's GPU

**Short answer:** a study that samples replies, or runs agent episodes on a small set of files, can run on an Apple
silicon Mac for free. You say so in the study's model pin. The commands stay the same: `run SPEC --backend local`. A
Mac study can never rent a GPU, and nothing moves it to the cloud by itself.

**What has been tested:** on an M3 Pro with 36 GB, `studies/mac_demo` with Qwen3-0.6B: 24 of 24 replies on the Mac's
GPU, about 171 tokens a second, the bar met. A run stopped after 3 replies went on with the other 21, and a second run
started at the same time was refused before it locked anything. The tests also run the real MLX library on a Linux
processor.
**Not tested yet:** larger models, agent episodes with a real model, runs of many hours, and sleep and battery
behavior. Treat your first run of those as a test.

## Set up once

You need Apple silicon, macOS 15 or newer and an arm64 Python 3.12. After the install lines of the [README](../README.md):

```
uv pip install "mlx==0.33.0" "mlx-lm==0.32.2"
python -m interplab.doctor --fetch-tiny
```

## Try it

`studies/mac_demo` asks Qwen3-0.6B (4-bit, 0.33 GB) 12 questions, each with an instruction to answer at length and one
to answer in a sentence. It passes if the long instruction gives longer answers.

```
unset INTERPLAB_TEST
python -m interplab.exp validate studies/mac_demo/study.json --backend local
python -m interplab.exp smoke studies/mac_demo/study.json
python -m interplab.exp run studies/mac_demo/study.json --backend local --real-model
python -m interplab.exp analyze studies/mac_demo/study.json
python -m interplab.exp report studies/mac_demo/study.json
```

`run` downloads the model if it is not in the local Hugging Face cache. If it is there, the first check only asks the Hub
about two small files the local copy may lack; after that nothing touches the network (`HF_HUB_OFFLINE=1` skips that too).

To rehearse a study of your own on the tiny model first, put `INTERPLAB_TEST=1` in front of `run` and leave out
`--real-model`. Then move the rehearsal aside with `python -m interplab.exp clear-test SPEC`: a real run is refused on
top of it. The demo stops itself in a rehearsal, because the tiny model never ends a reply and every answer is cut.

## Write your own

Copy `studies/mac_demo/`. Four things in `study.json` make it a Mac study:

| Field | Value |
|---|---|
| `kind` | `cpu` with `cap_usd` 0, or `api` when a paid judge reads the replies ([needs care](#a-paid-judge)). Never `gpu` |
| `models.run` | `repo`, the 40-character `revision`, `"engine": "mlx"`, and `"precision"`: `4bit`, `6bit`, `8bit` or `bf16` |
| `generation` | `max_new_tokens`, `max_model_len` and `prompt_tokens` (and `max_turns` for episodes) |
| `hardware` | leave it out |

| Op | What it reads on a Mac |
|---|---|
| `generate` | `prompts`, `max_new_tokens`, `temperature`, `n`, `enable_thinking`, `return_ids` |
| `agent_episode` | `env` `file_workspace`, `task`, `limits`, `temperature`, `enable_thinking` |

Everything else needs a cloud GPU, and `validate` says so: `record`, `ablate`, `steer`, `score_text`, `trace`, `draw`,
adapters, batched sampling and the `code_sandbox` environment (its jail needs Linux). Training does too.

Several studies in a row: `python -m interplab.exp chain SPEC SPEC --backend local --real-model`.

## Two checks before anything starts

`validate SPEC --backend local` answers two questions, and `run` asks the same two again before it writes the lock:

- **Can it ever run here?** Wrong machine, a model that `mlx-lm` cannot load, a precision that does not match the files,
  sampling settings the engine does not apply, a chat template without the thinking switch the study sets, or weights and
  context over what macOS lets the GPU use. Waiting does not help. It says "not checked" when it found nothing wrong but
  could not see everything, for example without a network.
- **Is it ready right now?** Packages, disk, free memory, the judge's key, or another local run in progress. Fix it and
  try again.

**Memory.** The check asks for the weights, plus the longest context, plus 1.5 GiB to work in. The last part is an
allowance, not a measurement: after your first run of a big model, compare the check's number with the report's "most
memory in use at once". A 32B model needs most of a 36 GB Mac, so the check will often ask you to close a browser or an
editor. To start anyway, give `run` or `chain` the option `--allow-low-memory`; everything on the Mac may then get slow.

Only one model runs at a time on the machine, across all your checkouts (`~/.cache/interplab/local_gpu.lock`; the lock
ends with the process).

### A paid judge

A `kind: api` study pays for its judge, also on a Mac. It stops at the caps in its spec, but on `--backend local` nobody
checks the budget ledger ([LIMITS](LIMITS.md), item 21). Reserve the amount yourself first:
`python -m interplab.ledger reserve --step ID --usd X`.

## When it stops halfway

Give the same `run` command again. Units that have a result are never sent twice, and nothing is lost except the unit
that was being written. Nothing starts the run again by itself, also not after a crash or a restart of the Mac.

- **Sleep.** The kit keeps the Mac awake while a run is going. That does not hold on battery, when the battery runs low,
  or maybe when you close the lid. For a long run, plug it in and leave the lid open.
- **The GPU gives up** (out of memory, or macOS stops long GPU work to keep the screen smooth). The unit is tried once
  more with the same seed. If that fails too, the run stops and saves nothing for it.
- **Heat.** The kit does not watch it. A hot chip slows itself down: the run takes longer and the replies stay the same.
- **Very long prompts.** An open MLX bug report tells of whole Macs crashing ([report][panic]). It began with a 36 GB Mac
  at about 173,000 tokens that had no trouble under about 10,000. The kit leaves out the setting that one user's tests
  point to, and it sends one reply at a time. Still, save your work before you try a context above 16,000 tokens.

## What fits

For a Mac with 36 GB whose GPU may use 27.0 GiB of it ([one report][limit]; `validate` prints your own number):

| Model | Weights | One token of context | Largest context that fits | Needs at 16,384 tokens |
|---|---|---|---|---|
| `Qwen/Qwen3-32B-MLX-4bit` | 16.2 GiB | 256 KiB | about 38,000 tokens | about 21.7 GiB |
| `Qwen/Qwen3-4B-MLX-4bit` | 2.0 GiB | 144 KiB | its own limit, 65,536 tokens | about 5.8 GiB |

Weights are from the Hub's file lists and the context from each model's `config.json`. In practice stay far lower: a
long prompt is slow to read.

**How long it takes:** replies x tokens in a reply / tokens a second. An M3 Pro with 36 GB wrote 7.2 tokens a second with
another 4-bit copy of the 32B ([one run][speed32]), so 100 replies of 2,000 tokens take about 8 hours. Your own speed is
in the demo's `tokens_per_second`: try a few units first.

## Mac results and cloud results

- **A 4-bit model is another model.** Do not put some units of a comparison on the Mac and others in the cloud. The kit
  locks the model, revision and precision of a Mac study, and every result carries `ran_on`: the hash of the files and of
  the chat template, chip, macOS, package versions and sampling settings. `report` warns if they changed on the way.
- **The same seed gives other text** than on a cloud GPU. On the same Mac with the same versions it should repeat.
- **To compare the two,** make two studies with the same units, one for each. Set `return_ids` and compare the prompt ids
  first: the chat template in `Qwen/Qwen3-32B-MLX-4bit` is not the one in `Qwen/Qwen3-32B`.

[limit]: https://github.com/GabrieleLozupone/kokon/issues/32
[speed32]: https://llm-speed.com/r/r_pnrrpcdqfo4
[panic]: https://github.com/ml-explore/mlx/issues/3186
