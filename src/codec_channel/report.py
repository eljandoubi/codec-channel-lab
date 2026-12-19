"""Markdown tables from the result files, and the three figures of the study."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal

from codec_channel.codecs import (
    SAMPLE_RATE,
    WEIGHT_SOURCES,
    OpusUnavailable,
    choose_device,
    get_encodec,
    state_dict_sha256,
)
from codec_channel.conditions import (
    CONDITIONS,
    CONTROL_CONDITIONS,
    INPUT_CONDITIONS,
    NOT_RUN,
    PLAN,
    SAME_AS_REPEAT,
    cell_status,
    pair_seed,
)
from codec_channel.evaluate import (
    BASE_SEED,
    EVAL_UTTERANCES,
    build_system,
    load_eval_set,
)
from codec_channel.metrics import group_bootstrap_mean, paired_bootstrap
from codec_channel.records import float_array, read_json

N_BOOT = 1000
BOOTSTRAP_SEED = 0
UNDEFINED = "undefined"
NOT_APPLICABLE = "n/a"
FIGURE_DPIS = (100, 80, 60, 50, 40)
MAX_PNG_BYTES = 300_000
IID_RATES = (0, 5, 10, 20, 30, 50)
CLEAN_SYSTEMS = (
    "input",
    "opus6",
    "opus12",
    "enc1.5-repeat",
    "enc1.5-ft",
    "enc1.5-ftclean",
    "enc3-repeat",
    "enc3-ft",
    "enc3-ftclean",
    "enc6-repeat",
)
LOSS_SYSTEMS = (
    "opus6",
    "opus12",
    "enc1.5-zero",
    "enc1.5-repeat",
    "enc1.5-interp",
    "enc1.5-ft",
    "enc1.5-ftclean",
    "enc3-zero",
    "enc3-repeat",
    "enc3-interp",
    "enc3-ft",
    "enc3-ftclean",
    "enc6-repeat",
)
INPUT_SYSTEMS = (
    "input",
    "opus6",
    "opus12",
    "enc1.5-repeat",
    "enc1.5-ft",
    "enc3-repeat",
    "enc3-ft",
    "enc6-repeat",
)
IID_CONDITIONS = ("clean", "loss05", "loss10", "loss20", "loss30", "loss50")
STREAM_CONDITIONS = (
    "burst10",
    "burst20",
    "burst20_long",
    "ber1e-3",
    "ber1e-2",
    "ber5e-2",
    "noise10_loss10",
)
DEGRADED_CONDITIONS = tuple(c for c in INPUT_CONDITIONS if c != "clean")
RATES = ("1.5", "3")
SHARED_SETTINGS = (
    "n_utterances",
    "n_speakers",
    "eval_ids_sha256",
    "base_seed",
    "packet_ms",
    "weights",
    "weights_sha256",
)
FT_PAIRS = {"1.5": ("ft_nq2", "ftclean_nq2"), "3": ("ft_nq4", "ftclean_nq4")}
RATE_COLORS = {"1.5": "tab:green", "3": "tab:blue", "6": "tab:red"}
MODE_STYLES: dict[str, dict[str, Any]] = {
    "zero": {"linestyle": ":", "marker": "s"},
    "repeat": {"linestyle": "--", "marker": "o"},
    "interp": {"linestyle": "-.", "marker": "^"},
    "ft": {"linestyle": "-", "marker": "o", "linewidth": 2.0},
    "ftclean": {"linestyle": "-", "marker": "x"},
}
OPUS_COLORS = {"opus6": "dimgray", "opus12": "black"}


class Results:
    """The result files of one folder."""

    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)
        self.eval = {
            p.stem.removeprefix("eval_"): read_json(p)
            for p in sorted(self.folder.glob("eval_*.json"))
        }
        self.finetune = {
            p.stem.removeprefix("finetune_"): read_json(p)
            for p in sorted(self.folder.glob("finetune_*.json"))
        }
        cost = self.folder / "cost.json"
        self.cost = read_json(cost) if cost.exists() else None

    def entry(self, system: str, cid: str) -> dict[str, Any] | None:
        """The stored entry of a system on a condition, or None when it was not run."""
        payload = self.eval.get(system)
        return None if payload is None else payload["conditions"].get(cid)

    def series(self, system: str, cid: str, key: str) -> dict[str, tuple[float, str]]:
        """Utterance id to (value, speaker); empty when the entry is missing."""
        entry = self.entry(system, cid)
        if entry is None or entry.get(key) is None:
            return {}
        values = float_array(entry[key])
        return {
            u: (float(v), s)
            for u, v, s in zip(
                entry["utterances"], values, entry["speakers"], strict=True
            )
        }


def fmt(x: float, digits: int, sign: bool = False) -> str:
    if np.isnan(x):
        return UNDEFINED
    if np.isinf(x):
        return "inf" if x > 0 else "-inf"
    return f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}"


def missing_word(system: str, cid: str) -> str:
    """What a cell without a stored entry says: same as repeat, or not run."""
    return SAME_AS_REPEAT if cell_status(system, cid) == SAME_AS_REPEAT else NOT_RUN


def mean_cell(results: Results, system: str, cid: str, key: str, digits: int) -> str:
    values = results.series(system, cid, key)
    if not values:
        entry = results.entry(system, cid)
        return missing_word(system, cid) if entry is None or key == "utmos" else NOT_RUN
    scores = np.array([v for v, _ in values.values()])
    if np.isnan(scores).all():
        return UNDEFINED
    return fmt(float(np.nanmean(scores)), digits)


def interval_cell(results: Results, system: str, cid: str, key: str, digits: int):
    """Mean with a group bootstrap interval, and the number of speakers drawn from."""
    values = results.series(system, cid, key)
    if not values:
        return missing_word(system, cid) if results.entry(
            system, cid
        ) is None else NOT_RUN, None
    scores = np.array([v for v, _ in values.values()])
    groups = np.array([s for _, s in values.values()])
    if np.isnan(scores).all():
        return UNDEFINED, 0
    if np.isinf(scores[~np.isnan(scores)]).any():
        return fmt(float(np.nanmean(scores)), digits), len(set(groups))
    boot = group_bootstrap_mean(scores, groups, N_BOOT, BOOTSTRAP_SEED)
    text = (
        f"{fmt(boot.mean, digits)} [{fmt(boot.low, digits)}, {fmt(boot.high, digits)}]"
    )
    return text, boot.n_groups


def paired_cell(
    results: Results, a: str, b: str, cid: str, key: str, digits: int
) -> tuple[str, int | None]:
    """Mean of a minus b over the shared utterances with an interval over speakers."""
    first, second = results.series(a, cid, key), results.series(b, cid, key)
    if not first or not second:
        return NOT_RUN, None
    common = [u for u in first if u in second]
    diff = np.array([first[u][0] - second[u][0] for u in common])
    groups = np.array([first[u][1] for u in common])
    if len(common) == 0 or np.isnan(diff).all():
        return UNDEFINED, 0
    boot = paired_bootstrap(
        np.array([first[u][0] for u in common]),
        np.array([second[u][0] for u in common]),
        groups,
        N_BOOT,
        BOOTSTRAP_SEED,
    )
    text = (
        f"{fmt(boot.mean, digits, True)} "
        f"[{fmt(boot.low, digits, True)}, {fmt(boot.high, digits, True)}]"
    )
    return text, boot.n_groups


def table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join(" --- " for _ in header) + "|",
    ]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def bitrate_cell(results: Results, system: str) -> str:
    payload = results.eval.get(system)
    entry = results.entry(system, "clean")
    if payload is None or entry is None:
        return NOT_RUN
    nominal = payload["settings"]["kbps_nominal"]
    if nominal is None:
        return NOT_APPLICABLE
    if system.startswith("opus"):
        measured = [k for k in entry["kbps"] if k is not None]
        return f"{np.mean(measured):.2f} (nominal {nominal:g})"
    return f"{nominal:g}"


def clean_table(results: Results) -> str:
    rows = []
    for system in CLEAN_SYSTEMS:
        pesq, n_pesq = interval_cell(results, system, "clean", "pesq", 2)
        stoi, n_stoi = interval_cell(results, system, "clean", "stoi", 3)
        sisdr, _ = interval_cell(results, system, "clean", "si_sdr", 1)
        mos, _ = interval_cell(results, system, "clean", "utmos", 2)
        speakers = NOT_RUN if n_pesq is None else f"{n_pesq}/{n_stoi}"
        rows.append(
            [
                system,
                bitrate_cell(results, system),
                pesq,
                stoi,
                sisdr,
                mos,
                speakers,
            ]
        )
    header = ["system", "kbps", "PESQ", "STOI", "SI-SDR (dB)", "UTMOS", "speakers"]
    return table(header, rows)


def grid_table(
    results: Results,
    systems: Sequence[str],
    conditions: Sequence[str],
    key: str,
    digits: int,
    labels: Sequence[str] | None = None,
) -> str:
    rows = [
        [system, *(mean_cell(results, system, cid, key, digits) for cid in conditions)]
        for system in systems
    ]
    return table(["system", *(labels or conditions)], rows)


def paired_tables(results: Results) -> list[str]:
    """Fine-tuned minus repeat, interp and the control, for each bitrate and metric."""
    blocks = []
    for rate in RATES:
        ft, other = f"enc{rate}-ft", f"enc{rate}-ftclean"
        for key, digits, name in (("pesq", 2, "PESQ"), ("stoi", 3, "STOI")):
            rows = []
            for cid in CONTROL_CONDITIONS:
                repeat, n_repeat = paired_cell(
                    results, ft, f"enc{rate}-repeat", cid, key, digits
                )
                if cell_status(f"enc{rate}-interp", cid) == SAME_AS_REPEAT:
                    interp, n_interp = SAME_AS_REPEAT, n_repeat
                else:
                    interp, n_interp = paired_cell(
                        results, ft, f"enc{rate}-interp", cid, key, digits
                    )
                control, n_control = paired_cell(results, ft, other, cid, key, digits)
                drawn = {n for n in (n_repeat, n_interp, n_control) if n is not None}
                rows.append(
                    [
                        cid,
                        repeat,
                        interp,
                        control,
                        "/".join(map(str, sorted(drawn))) or NOT_RUN,
                    ]
                )
            header = [
                "condition",
                "ft - repeat",
                "ft - interp",
                "ft - ftclean",
                "speakers",
            ]
            blocks.append(
                f"enc{rate}-ft, {name} (positive: fine-tuned is better)\n\n"
                + table(header, rows)
            )
    return blocks


def cost_table(results: Results) -> str:
    cost = results.cost
    if cost is None:
        return NOT_RUN
    cuda = any("cuda" in row["rtf"] for row in cost["encodec"].values())
    header = ["model", "kbps", "encoder params", "decoder params", "codebook floats"]
    header += [
        "encoder GMAC/s",
        "decoder GMAC/s",
        "RTF encode (CPU, 1 thread)",
        "RTF decode (CPU, 1 thread)",
        "RTF round trip 16 kHz (CPU, 1 thread)",
    ]
    header += ["size MB (fp32)", "clean PESQ"]
    if cuda:
        header += [
            "RTF encode (cuda)",
            "RTF decode (cuda)",
            "RTF round trip 16 kHz (cuda)",
        ]
    rows = []
    for rate, row in cost["encodec"].items():
        cpu = row["rtf"]["cpu_1_thread"]
        quality = mean_cell(results, f"enc{rate}-repeat", "clean", "pesq", 2)
        cells = [
            f"enc{rate}",
            rate,
            f"{row['encoder_parameters']:,}",
            f"{row['decoder_parameters']:,}",
        ]
        cells += [
            f"{row['codebook_floats']:,}",
            f"{row['encoder_gmac_per_second']:.2f}",
        ]
        cells += [
            f"{row['decoder_gmac_per_second']:.2f}",
            f"{cpu['encode']:.3f}",
            f"{cpu['decode']:.3f}",
            f"{cpu['roundtrip_16k']:.3f}",
        ]
        cells += [f"{row['size_mb_fp32']:.1f}", quality]
        if cuda:
            gpu = row["rtf"].get("cuda")
            cells += (
                [
                    f"{gpu['encode']:.4f}",
                    f"{gpu['decode']:.4f}",
                    f"{gpu['roundtrip_16k']:.4f}",
                ]
                if gpu
                else [NOT_RUN] * 3
            )
        rows.append(cells)
    opus = cost["opus"]
    for rate in ("6", "12"):
        cells = [f"opus{rate}", rate] + [NOT_APPLICABLE] * 5
        if "available" in opus:
            cells += [NOT_RUN] * 3
        else:
            cells += [
                f"{opus[rate]['encode']:.3f}",
                f"{opus[rate]['decode']:.3f}",
                f"{opus[rate]['roundtrip_16k']:.3f}",
            ]
        cells += [NOT_APPLICABLE, mean_cell(results, f"opus{rate}", "clean", "pesq", 2)]
        if cuda:
            cells += [NOT_APPLICABLE] * 3
        rows.append(cells)
    text = table(header, rows)
    if "available" in opus:
        text += f"\n\nOpus was not timed: {opus['reason']}"
    return text


def distinct(values: dict[str, Any]) -> dict[str, list[str]]:
    """Group the systems by the value they hold, as json text."""
    groups: dict[str, list[str]] = {}
    for system, value in values.items():
        groups.setdefault(json.dumps(value, sort_keys=True), []).append(system)
    return groups


def notes(results: Results) -> list[str]:
    """Warnings the reader needs before the numbers: weights, settings, commits."""
    found = []
    weights = {f"eval_{s}": p["settings"]["weights"] for s, p in results.eval.items()}
    weights |= {
        f"finetune_{n}": p["settings"]["weights"] for n, p in results.finetune.items()
    }
    if any(w != "pretrained" for w in weights.values()):
        names = sorted(n for n, w in weights.items() if w != "pretrained")
        found.append(
            "These files hold results of a random-weight model, made to test the "
            f"code and meaningless as quality numbers: {', '.join(names)}."
        )
    for key in SHARED_SETTINGS:
        groups = distinct({s: p["settings"].get(key) for s, p in results.eval.items()})
        if len(groups) > 1:
            parts = "; ".join(
                f"{json.loads(v)}: {', '.join(names)}" for v, names in groups.items()
            )
            found.append(
                f"Evaluation settings differ between files for {key} ({parts})."
            )
    commits = {}
    for label, payload in {
        **{f"eval_{s}": p for s, p in results.eval.items()},
        **{f"finetune_{n}": p for n, p in results.finetune.items()},
    }.items():
        for session in payload["sessions"]:
            run = session["run"]
            commits.setdefault((run["commit"], run["dirty"]), set()).add(label)
    if len({c for c, _ in commits}) > 1:
        found.append(
            "The files come from different commits: "
            + ", ".join(sorted({c[:10] for c, _ in commits}))
            + "."
        )
    if any(dirty for _, dirty in commits):
        found.append(
            "Some files were made from a tree with uncommitted changes in src, "
            "scripts or pyproject.toml."
        )
    for ft, control in FT_PAIRS.values():
        a, b = results.finetune.get(ft), results.finetune.get(control)
        if a is not None and b is not None:
            changed = [
                line
                for line in diff_keys(a["settings"], b["settings"])
                if line not in ("name", "damage", "mixture")
            ]
            if changed:
                found.append(
                    f"{ft} and {control} were trained with different settings: "
                    f"{', '.join(changed)}."
                )
            if a["crops_sha256"] != b["crops_sha256"]:
                found.append(f"{ft} and {control} did not train on the same crops.")
    for name, payload in results.finetune.items():
        curve = payload["validation"]["curve"]
        best = payload["validation"]["best_loss"]
        if curve and best is not None and curve[0]["loss"] <= best:
            found.append(
                f"{name}: the best validation loss {fmt(best, 4)} is not below "
                f"the untrained decoder's {fmt(curve[0]['loss'], 4)}."
            )
    for system, run in (
        ("enc1.5-ft", "ft_nq2"),
        ("enc3-ft", "ft_nq4"),
        ("enc1.5-ftclean", "ftclean_nq2"),
        ("enc3-ftclean", "ftclean_nq4"),
    ):
        payload, trained = results.eval.get(system), results.finetune.get(run)
        if (
            payload
            and trained
            and payload["settings"].get("decoder_sha256") != trained["decoder_sha256"]
        ):
            found.append(
                f"eval_{system} used another decoder than finetune_{run} reports."
            )
    return found


def diff_keys(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    return sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))


def render(results: Results) -> str:
    """All tables as one markdown text."""
    out = ["# Tables", ""]
    for note in notes(results):
        out += [f"Note: {note}", ""]
    out += [
        "Cells say `not run` when a piece was not computed, `same as repeat` when "
        "the frozen decoder gives the same output because no packet is lost, and "
        "`undefined` when a metric could not score the signal.",
        "",
        f"Intervals are 95 percent percentile intervals of {N_BOOT} bootstrap "
        "resamples that draw whole speakers. The last column gives how many "
        "speakers each interval was drawn from (PESQ/STOI).",
        "",
        "## 1. Clean channel",
        "",
        clean_table(results),
        "",
        "On the clean channel the zero, repeat and interp modes are one frozen "
        "decoder, shown as repeat.",
        "UTMOS is a predictor of listening scores, not a listening test; its "
        "interval is drawn over speakers like the others.",
        "",
        "## 2. Independent packet loss",
        "",
        "Mean PESQ by loss rate",
        "",
        grid_table(
            results,
            LOSS_SYSTEMS,
            IID_CONDITIONS,
            "pesq",
            2,
            ["0%", "5%", "10%", "20%", "30%", "50%"],
        ),
        "",
        "Mean STOI by loss rate",
        "",
        grid_table(
            results,
            LOSS_SYSTEMS,
            IID_CONDITIONS,
            "stoi",
            3,
            ["0%", "5%", "10%", "20%", "30%", "50%"],
        ),
        "",
        "## 3. Burst loss, bit errors and noise with loss",
        "",
        "Mean PESQ",
        "",
        grid_table(results, LOSS_SYSTEMS, STREAM_CONDITIONS, "pesq", 2),
        "",
        "Mean STOI",
        "",
        grid_table(results, LOSS_SYSTEMS, STREAM_CONDITIONS, "stoi", 3),
        "",
        "## 4. Degraded input",
        "",
        "The input row is the reference: the effect of a codec is its difference "
        "from that row.",
        "",
        "Mean PESQ",
        "",
        grid_table(results, INPUT_SYSTEMS, DEGRADED_CONDITIONS, "pesq", 2),
        "",
        "Mean STOI",
        "",
        grid_table(results, INPUT_SYSTEMS, DEGRADED_CONDITIONS, "stoi", 3),
        "",
        "## 5. Fine-tuned decoder against the other receivers",
        "",
    ]
    for block in paired_tables(results):
        out += [block, ""]
    out += ["## 6. Cost", "", cost_table(results), ""]
    return "\n".join(out)


def report_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="chan-report", description="Write results/tables.md."
    )
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument(
        "--out", type=Path, help="default: tables.md in the results folder"
    )
    args = parser.parse_args(argv)
    text = render(Results(args.results))
    out = args.out if args.out is not None else args.results / "tables.md"
    out.write_text(text)
    print(text)
    return 0


def pyplot() -> Any:
    """matplotlib.pyplot on the non-interactive backend, imported when first needed."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def save_png(fig: Any, path: Path) -> Path:
    """Save the figure at the first resolution that keeps the file small enough."""
    for dpi in FIGURE_DPIS:
        fig.savefig(path, dpi=dpi)
        if path.stat().st_size < MAX_PNG_BYTES:
            pyplot().close(fig)
            return path
    raise ValueError(f"{path} is over {MAX_PNG_BYTES} bytes at {FIGURE_DPIS[-1]} dpi")


def mean_value(results: Results, system: str, cid: str, key: str) -> float | None:
    """Mean finite score of a system on a condition, repeat for zero and interp."""
    if system not in PLAN:
        return None
    source = system
    if results.entry(system, cid) is None:
        if cell_status(system, cid) == SAME_AS_REPEAT:
            source = system.rsplit("-", 1)[0] + "-repeat"
    scores = np.array([v for v, _ in results.series(source, cid, key).values()])
    scores = scores[np.isfinite(scores)]
    return float(scores.mean()) if scores.size else None


def line_style(system: str) -> dict[str, Any]:
    """Colour by bitrate and line style by receiver mode, so no two lines look alike."""
    if system in OPUS_COLORS:
        return {"color": OPUS_COLORS[system], "linestyle": "-", "marker": "D"}
    rate, mode = system.removeprefix("enc").split("-", 1)
    return {"color": RATE_COLORS[rate], **MODE_STYLES[mode]}


def loss_curves(results: Results, path: Path) -> Path:
    """PESQ and STOI against the independent loss rate, one line per system."""
    fig, axes = pyplot().subplots(1, 2, figsize=(9, 3.8))
    for axis, key, label in zip(
        axes, ("pesq", "stoi"), ("PESQ (wideband)", "STOI"), strict=True
    ):
        for system in LOSS_SYSTEMS:
            points = [
                (rate, mean_value(results, system, cid, key))
                for rate, cid in zip(IID_RATES, IID_CONDITIONS, strict=True)
            ]
            points = [(rate, value) for rate, value in points if value is not None]
            if points:
                x, y = zip(*points, strict=True)
                style = {"markersize": 3, "linewidth": 1, **line_style(system)}
                axis.plot(x, y, label=system, **style)
        axis.set(xlabel="packets lost (%)", ylabel=label)
        axis.grid(alpha=0.3)
        if axis.lines:
            axis.legend(fontsize=6)
        else:
            axis.text(0.5, 0.5, NOT_RUN, ha="center", transform=axis.transAxes)
    fig.tight_layout()
    return save_png(fig, path)


def pareto_points(results: Results) -> list[tuple[str, float, float]]:
    """(label, round-trip real-time factor, clean PESQ) of each timed codec."""
    # EnCodec points use the frozen decoder: on a clean channel the fine-tuned
    # decoders score the same and cost the same.
    cost = results.cost
    if cost is None:
        return []
    timed = [
        (f"enc{rate}", f"enc{rate}-repeat", row["rtf"]["cpu_1_thread"]["roundtrip_16k"])
        for rate, row in cost["encodec"].items()
    ]
    if "available" not in cost["opus"]:
        timed += [
            (f"opus{rate}", f"opus{rate}", cost["opus"][rate]["roundtrip_16k"])
            for rate in ("6", "12")
        ]
    points = []
    for label, system, rtf in timed:
        value = mean_value(results, system, "clean", "pesq")
        if value is not None:
            points.append((label, rtf, value))
    return points


def pareto(results: Results, path: Path) -> Path:
    """Clean PESQ against the round-trip real-time factor, one point per bitrate."""
    fig, axis = pyplot().subplots(figsize=(6, 4))
    for label, rtf, value in pareto_points(results):
        colour = "black" if label.startswith("opus") else "tab:blue"
        marker = "s" if label.startswith("opus") else "o"
        axis.scatter([rtf], [value], s=28, color=colour, marker=marker)
        axis.annotate(
            label,
            (rtf, value),
            fontsize=7,
            xytext=(5, 4),
            textcoords="offset points",
        )
    axis.set_xscale("log")
    from matplotlib import ticker

    axis.xaxis.set_major_locator(ticker.LogLocator(subs=(1.0, 2.0, 3.0, 5.0)))
    axis.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axis.xaxis.set_minor_formatter(ticker.NullFormatter())
    axis.set(
        xlabel="real-time factor of a round trip (CPU, one thread; lower is faster)",
        ylabel="clean PESQ",
    )
    if results.cost is not None and "available" in results.cost["opus"]:
        note = f"Opus was not timed: {results.cost['opus']['reason']}"
        axis.text(0.02, 0.02, note, fontsize=6, transform=axis.transAxes)
    if not axis.collections:
        axis.text(0.5, 0.5, NOT_RUN, ha="center", transform=axis.transAxes)
    axis.grid(alpha=0.3)
    fig.tight_layout()
    return save_png(fig, path)


def spectrogram_db(wav: np.ndarray) -> np.ndarray:
    """Magnitude in dB of a 16 kHz signal, 32 ms windows with a 8 ms hop."""
    _, _, spectrum = signal.stft(wav, fs=SAMPLE_RATE, nperseg=512, noverlap=384)
    return 20 * np.log10(np.abs(spectrum) + 1e-6)


def spectrograms(examples: dict[str, np.ndarray | str], path: Path) -> Path:
    """One panel per signal; a text value is the reason that signal was not run."""
    fig, axes = pyplot().subplots(2, 2, figsize=(8, 5.5), sharex=True, sharey=True)
    images = {
        k: spectrogram_db(v) for k, v in examples.items() if not isinstance(v, str)
    }
    top = max(image.max() for image in images.values())
    for axis, (name, value) in zip(axes.flat, examples.items(), strict=False):
        axis.set_title(name, fontsize=8)
        if isinstance(value, str):
            text = f"not run: {value}"
            axis.text(0.5, 0.5, text, ha="center", va="center", fontsize=6, wrap=True)
            continue
        seconds = len(value) / SAMPLE_RATE
        axis.imshow(
            images[name],
            origin="lower",
            aspect="auto",
            extent=(0, seconds, 0, SAMPLE_RATE / 2000),
            vmin=top - 80,
            vmax=top,
            cmap="magma",
        )
    for axis in axes[1]:
        axis.set_xlabel("seconds")
    for axis in axes[:, 0]:
        axis.set_ylabel("kHz")
    fig.tight_layout()
    return save_png(fig, path)


def decode_examples(
    models_dir: Path,
    data_root: Path,
    weights: str,
    device: str,
    utterance: str | None,
    n_utterances: int = EVAL_UTTERANCES,
) -> dict[str, np.ndarray | str]:
    """The clean utterance and three receivers at 20 percent loss, same packets."""
    model = get_encodec(weights, device)
    digest = state_dict_sha256(model.state_dict())
    utterances, wavs = load_eval_set(data_root, n_utterances)
    ids = [u.id for u in utterances]
    if utterance is not None and utterance not in ids:
        raise ValueError(f"{utterance} is not in the evaluation set")
    index = 0 if utterance is None else ids.index(utterance)
    speaker = utterances[index].speaker
    others = [w for u, w in zip(utterances, wavs, strict=True) if u.speaker != speaker]
    condition = CONDITIONS["loss20"]
    seed = pair_seed(BASE_SEED, ids[index], condition)
    examples: dict[str, np.ndarray | str] = {f"clean {ids[index]}": wavs[index]}
    for system in ("enc3-repeat", "enc3-ft", "opus6"):
        label = f"{system}, 20% packet loss"
        try:
            codec, _ = build_system(system, model, models_dir, digest)
            examples[label] = codec.process(wavs[index], condition, seed, others)
        except (FileNotFoundError, OpusUnavailable) as error:
            examples[label] = str(error)
    return examples


def figures_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="chan-figures", description="Write the three figures of the study."
    )
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--weights", choices=WEIGHT_SOURCES, default="pretrained")
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda")
    parser.add_argument(
        "--utterance", help="evaluation utterance id, default the first"
    )
    parser.add_argument(
        "--limit-utts",
        type=int,
        default=EVAL_UTTERANCES,
        help="size of the evaluation set the example comes from (as in chan-eval)",
    )
    args = parser.parse_args(argv)
    examples = decode_examples(
        args.models,
        args.data,
        args.weights,
        choose_device(args.device),
        args.utterance,
        args.limit_utts,
    )
    results = Results(args.results)
    paths = [
        loss_curves(results, args.results / "loss_curves.png"),
        pareto(results, args.results / "pareto.png"),
        spectrograms(examples, args.results / "spectrograms.png"),
    ]
    for path in paths:
        print(path)
    return 0
