"""What belongs to one kind of rented machine, in one record, and a launch command moved onto it: instance type, price cap, pins, setup line and the files the setup needs.

    from interplab.infra import machines
    gh200 = machines.Machine("gpu_1x_gh200", 2.60, machines.PINS_ARM, machines.install(), ("interplab/infra/requirements_arm.txt",))
    cmd = machines.on(gh200, cmd)          # `cmd`: the launcher's arguments as a list, written for any other machine

The GH200 has an ARM host, and the usual x86 pins have no build there. PINS_ARM is a set that was run there (vLLM 0.12.0, torch 2.9.0 on CUDA 12.8), and requirements_arm.txt beside this file
holds every package it pulls in at one version. Code that needs an x86-only package stays on an x86 machine. Prices are the caller's: they change."""
import os
from dataclasses import dataclass

HERE = os.path.dirname(os.path.abspath(__file__))
# vLLM 0.12.0 asks for torch 2.9.0 and transformers 4.56 to 5; the CUDA build of that torch for ARM is on PyTorch's cu128 index, not on PyPI
TORCH_BACKEND = "cu128"
PINS_ARM = ["vllm==0.12.0", "torch==2.9.0", "torchvision==0.24.0", "torchaudio==2.9.0", "transformers==4.57.3", "peft==0.17.1", "accelerate==1.10.1", "numpy==2.2.6",
            "huggingface_hub==0.36.2", "safetensors==0.6.2", "sortedcontainers==2.4.0"]
# resolved for aarch64:  uv pip compile <PINS_ARM> --python-platform aarch64-manylinux_2_35 --python-version 3.12 --only-binary :all: --torch-backend cu128
LOCK = os.path.join(HERE, "requirements_arm.txt")
CUDA_CHECK = "python -c 'import platform, torch, vllm; from vllm import LLM; assert platform.machine() == \"aarch64\" and torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, vllm.__version__, torch.cuda.get_device_name(0))'"


def install(lock=os.path.basename(LOCK), backend=TORCH_BACKEND):
    """The setup shell for an ARM machine: the lock file's packages (three tries, wheels only), then a check that torch sees the GPU. A failure sets SETUP_FAILED, which the launcher's boot reads."""
    return ("export UV_HTTP_TIMEOUT=180 UV_CONCURRENT_DOWNLOADS=8; "
            f"for i in 1 2 3; do timeout 900 uv pip install --torch-backend {backend} --only-binary :all: -r {lock} && break; echo \"setup retry $i\"; "
            "[ \"$i\" -lt 3 ] || SETUP_FAILED=packages; done; "
            f"{CUDA_CHECK} || SETUP_FAILED=no-cuda-torch")


@dataclass(frozen=True)
class Machine:
    type: str
    hourly: float          # the price cap a launch carries, USD an hour
    pins: list
    setup: str
    files: tuple = ()          # files the setup needs beside the job's own, as the launch command names them


def on(m, cmd, then=""):
    """The launch command `cmd` (a list) for the machine `m`: its type, price cap, setup line and files. `then`: more shell for the setup, run after the machine's own (a model download, say)."""
    out = list(cmd)
    for flag, value in (("--types", m.type), ("--max-hourly-usd", str(m.hourly)), ("--setup", m.setup + ("; " + then if then else ""))):
        out[out.index(flag) + 1] = value
    if m.files:
        at = out.index("--file")
        out[at:at] = [x for f in m.files for x in ("--file", f)]
    return out
