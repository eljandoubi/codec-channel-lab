import torch

from codec_channel.finetune import Settings, finetune


def quiet(message):
    pass


def tiny(name, **overrides):
    """Settings for a run of a few steps on 0.5 s crops, batches of two."""
    values = {
        "name": name,
        "n_q": 4,
        "steps": 6,
        "batch_size": 2,
        "crop_seconds": 0.5,
        "lr": 1e-4,
        "warmup": 2,
        "val_every": 3,
        "val_crops": 4,
        "ckpt_every": 3,
    }
    return Settings(**{**values, **overrides})


def run(folder, settings, model, root, **kwargs):
    kwargs.setdefault("log", quiet)
    return finetune(
        settings, model, root, folder / "models", folder / "results", **kwargs
    )


def checkpoint(folder, name, which="step"):
    return torch.load(folder / "models" / name / f"{which}.pt", weights_only=True)
