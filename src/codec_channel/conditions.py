"""The 21 test conditions and how each one acts on the input and on the stream."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

from codec_channel.channel import (
    flip_bits,
    flip_bytes,
    gilbert_elliott_mask,
    iid_loss_mask,
    stable_seed,
    substream,
)
from codec_channel.degrade import add_noise, reverb, telephone

REQUIRED_PARAMS = {
    "clean": (),
    "iid_loss": ("p",),
    "burst_loss": ("mean_loss", "mean_burst"),
    "bit_errors": ("ber",),
    "noise": ("noise", "snr_db"),
    "reverb": ("rt60",),
    "telephone": (),
    "noise_loss": ("noise", "snr_db", "p"),
    "loss_ber": ("p", "ber"),
}
IID_LOSS_KINDS = ("iid_loss", "noise_loss", "loss_ber")
BIT_ERROR_KINDS = ("bit_errors", "loss_ber")


@dataclass(frozen=True)
class Condition:
    id: str
    kind: str
    params: Mapping[str, float | str] = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        if self.kind not in REQUIRED_PARAMS:
            raise ValueError(f"unknown condition kind {self.kind!r}")
        if set(self.params) != set(REQUIRED_PARAMS[self.kind]):
            raise ValueError(
                f"{self.kind} takes the parameters {list(REQUIRED_PARAMS[self.kind])}, "
                f"got {sorted(self.params)}"
            )
        object.__setattr__(self, "params", dict(self.params))

    @property
    def ber(self) -> float:
        """Bit error rate of the stream, 0 when the condition has no bit errors."""
        return float(self.params["ber"]) if self.kind in BIT_ERROR_KINDS else 0.0

    def degrade_input(
        self, x: np.ndarray, seed: int, pool: Sequence[np.ndarray] | None = None
    ) -> np.ndarray:
        """A new array: the utterance after its input degradation, if any."""
        rng = substream(seed, "input")
        if self.kind in ("noise", "noise_loss"):
            return add_noise(x, self.params["snr_db"], self.params["noise"], rng, pool)
        if self.kind == "reverb":
            return reverb(x, self.params["rt60"], rng)
        if self.kind == "telephone":
            return telephone(x)
        return np.array(x, copy=True)

    def loss_mask(self, n_packets: int, seed: int) -> np.ndarray:
        """Boolean mask over the packets, True where lost; all False without loss."""
        rng = substream(seed, "loss")
        if self.kind in IID_LOSS_KINDS:
            return iid_loss_mask(n_packets, self.params["p"], rng)
        if self.kind == "burst_loss":
            return gilbert_elliott_mask(
                n_packets, self.params["mean_loss"], self.params["mean_burst"], rng
            )
        return np.zeros(n_packets, dtype=bool)

    def flip_tokens(
        self, tokens: np.ndarray, bits_per_token: int, seed: int
    ) -> np.ndarray:
        """Tokens with the condition's bit errors, unchanged when it has none."""
        return flip_bits(tokens, bits_per_token, self.ber, substream(seed, "bits"))

    def flip_packets(self, packets: Sequence[bytes], seed: int) -> list[bytes]:
        """Packet bytes with the condition's bit errors, drawn in packet order."""
        rng = substream(seed, "bits")
        return [flip_bytes(p, self.ber, rng) for p in packets]


def pair_seed(base_seed: int, utterance_id: str, condition: Condition) -> int:
    """Seed shared by every system for one utterance under one condition."""
    return stable_seed(base_seed, utterance_id, condition.id)


def _noise(cid: str, noise: str, snr_db: float) -> Condition:
    return Condition(cid, "noise", {"noise": noise, "snr_db": snr_db})


CONDITIONS: Mapping[str, Condition] = MappingProxyType(
    {
        c.id: c
        for c in (
            Condition("clean", "clean"),
            Condition("loss05", "iid_loss", {"p": 0.05}),
            Condition("loss10", "iid_loss", {"p": 0.10}),
            Condition("loss20", "iid_loss", {"p": 0.20}),
            Condition("loss30", "iid_loss", {"p": 0.30}),
            Condition("loss50", "iid_loss", {"p": 0.50}),
            Condition("burst10", "burst_loss", {"mean_loss": 0.10, "mean_burst": 4}),
            Condition("burst20", "burst_loss", {"mean_loss": 0.20, "mean_burst": 4}),
            Condition(
                "burst20_long", "burst_loss", {"mean_loss": 0.20, "mean_burst": 10}
            ),
            Condition("ber1e-3", "bit_errors", {"ber": 1e-3}),
            Condition("ber1e-2", "bit_errors", {"ber": 1e-2}),
            Condition("ber5e-2", "bit_errors", {"ber": 5e-2}),
            _noise("white20", "white", 20),
            _noise("white10", "white", 10),
            _noise("white0", "white", 0),
            _noise("babble10", "babble", 10),
            _noise("babble0", "babble", 0),
            Condition("reverb03", "reverb", {"rt60": 0.3}),
            Condition("reverb06", "reverb", {"rt60": 0.6}),
            Condition("phone", "telephone"),
            Condition(
                "noise10_loss10",
                "noise_loss",
                {"noise": "white", "snr_db": 10, "p": 0.10},
            ),
        )
    }
)

OUTSIDE_TRAINING_RANGE = frozenset({"loss50", "burst20_long", "ber5e-2"})

INPUT_CONDITIONS = (
    "clean",
    "white20",
    "white10",
    "white0",
    "babble10",
    "babble0",
    "reverb03",
    "reverb06",
    "phone",
)
LOSS_CONDITIONS = (
    "loss05",
    "loss10",
    "loss20",
    "loss30",
    "loss50",
    "burst10",
    "burst20",
    "burst20_long",
    "noise10_loss10",
)
BIT_ERROR_CONDITIONS = ("ber1e-3", "ber1e-2", "ber5e-2")
CONTROL_CONDITIONS = ("clean", *LOSS_CONDITIONS, *BIT_ERROR_CONDITIONS)
ALL_CONDITIONS = tuple(CONDITIONS)

# Which system is run on which conditions. The frozen decoder gives the same
# output in the zero, repeat and interp modes when no packet is lost, so zero and
# interp are run on the nine conditions with packet loss only.
PLAN: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "input": INPUT_CONDITIONS,
        "opus6": ALL_CONDITIONS,
        "opus12": ALL_CONDITIONS,
        "enc1.5-zero": LOSS_CONDITIONS,
        "enc1.5-repeat": ALL_CONDITIONS,
        "enc1.5-interp": LOSS_CONDITIONS,
        "enc1.5-ft": ALL_CONDITIONS,
        "enc1.5-ftclean": CONTROL_CONDITIONS,
        "enc3-zero": LOSS_CONDITIONS,
        "enc3-repeat": ALL_CONDITIONS,
        "enc3-interp": LOSS_CONDITIONS,
        "enc3-ft": ALL_CONDITIONS,
        "enc3-ftclean": CONTROL_CONDITIONS,
        "enc6-repeat": ALL_CONDITIONS,
    }
)
SAME_AS_REPEAT = "same as repeat"
NOT_RUN = "not run"


def cell_status(system: str, condition: str) -> str:
    """planned, same as repeat (frozen modes without loss), or not run."""
    if condition in PLAN[system]:
        return "planned"
    if system.endswith(("-zero", "-interp")):
        return SAME_AS_REPEAT
    return NOT_RUN
