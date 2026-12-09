"""Which device training runs on, proven rather than assumed."""

import torch


def describe_device(require_gpu: bool = False) -> dict[str, str]:
    """Say which device training will use, after proving it works.

    A container started without the GPU still runs: PyTorch falls back to
    the CPU and the job is slow instead of failing. `require_gpu` turns
    that into an error. And `torch.cuda.is_available()` can be true for a
    card the installed wheel has no kernels for, so an LSTM step is run on
    the card before it is trusted.
    """
    info = {"device": "cpu", "torch": str(torch.__version__)}
    if torch.cuda.is_available():
        lstm = torch.nn.LSTM(input_size=6, hidden_size=32, batch_first=True).to("cuda")
        output, _ = lstm(torch.randn(8, 60, 6, device="cuda"))
        output.sum().backward()
        info |= {
            "device": "cuda",
            "gpu": torch.cuda.get_device_name(0),
            "cuda": str(torch.version.cuda),
        }
    elif require_gpu:
        raise RuntimeError("a GPU is required, but this process cannot see one")
    elif torch.backends.mps.is_available():
        info["device"] = "mps"
    return info
