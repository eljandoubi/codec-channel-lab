"""Print the speakers and ids of the subsets and fail if the split leaks."""

import argparse
import sys
from pathlib import Path

from codec_channel.data import (
    EVAL_SUBSET,
    SUBSETS,
    audit_split,
    format_audit,
    load_manifest,
    select_eval_set,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root",
        type=Path,
        help="folder with LibriSpeech/; manifest_<subset>.json is used when present",
    )
    parser.add_argument("--n", type=int, default=80, help="size of the evaluation set")
    parser.add_argument(
        "--all-ids",
        action="store_true",
        help="print every utterance id of every subset",
    )
    args = parser.parse_args(argv)
    manifests = {subset: load_manifest(args.root, subset) for subset in SUBSETS}
    eval_set = select_eval_set(manifests[EVAL_SUBSET], n=args.n)
    report = audit_split(manifests, eval_set)
    print(format_audit(report, all_ids=args.all_ids))
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
