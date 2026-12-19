#!/usr/bin/env bash
# The study from data to figures.
#   scripts/run_all.sh                       print the commands of the study in order
#   scripts/run_all.sh --quick [WORKDIR]     run the same steps on a synthetic tree with
#                                            tiny settings and random weights
#   scripts/run_all.sh --quick --dry-run     print the quick commands without running them
set -euo pipefail

PYTHON="${PYTHON:-python}"

if [ "${1:-}" != "--quick" ]; then
    cat <<'EOF'
# Opus needs libopus: install the libopus0 package, then pip install opuslib
# --max-bytes cuts the train-clean-100 download after its first speakers, --lr 3e-4
# was chosen on the validation loss (results/lr_trials) and --limit-utts 60 keeps the
# first 30 speakers of the seeded draw, so that the study fits one small machine
python scripts/prepare_data.py --root data --subsets test-clean dev-clean
python scripts/prepare_data.py --root data --subsets train-clean-100 --max-bytes 1007681536
python scripts/audit_split.py data
chan-eval --data data --limit-utts 60 --systems input opus6 opus12 enc1.5-zero enc1.5-repeat enc1.5-interp enc3-zero enc3-repeat enc3-interp enc6-repeat
chan-finetune --name ft_nq4 --n-q 4 --lr 3e-4 --data data
chan-finetune --name ftclean_nq4 --n-q 4 --damage none --lr 3e-4 --data data
chan-finetune --name ft_nq2 --n-q 2 --lr 3e-4 --data data
chan-finetune --name ftclean_nq2 --n-q 2 --damage none --lr 3e-4 --data data
chan-eval --data data --limit-utts 60 --systems enc1.5-ft enc1.5-ftclean enc3-ft enc3-ftclean
chan-cost --repeats 11 --warmup 3
python scripts/check_alignment.py --data data --systems input opus6 opus12 --n 20 --tolerance 2 --out results/alignment_opus.json
python scripts/check_alignment.py --data data --systems input enc1.5-repeat enc3-repeat enc6-repeat enc1.5-ft enc3-ft --n 20 --out results/alignment.json
chan-report
chan-figures --data data --limit-utts 60
EOF
    exit 0
fi

shift
DRY_RUN=""
WORK=""
for arg in "$@"; do
    case "$arg" in
        --dry-run) DRY_RUN=1 ;;
        *) WORK="$arg" ;;
    esac
done
WORK="${WORK:-$(mktemp -d)}"
DATA="$WORK/data"
MODELS="$WORK/models"
RESULTS="$WORK/results"
TINY="--steps 2 --batch-size 2 --crop-seconds 0.5 --warmup 1 --val-every 2 --val-crops 2 --ckpt-every 2"

run() {
    echo "+ $*"
    if [ -z "$DRY_RUN" ]; then
        "$@"
    fi
}

run $PYTHON scripts/smoke_data.py "$DATA"
run $PYTHON scripts/audit_split.py "$DATA" --n 4
run chan-finetune --name ft_nq4 --n-q 4 --data "$DATA" --models "$MODELS" --results "$RESULTS" --weights random --device cpu $TINY
run chan-finetune --name ftclean_nq4 --n-q 4 --damage none --data "$DATA" --models "$MODELS" --results "$RESULTS" --weights random --device cpu $TINY
run chan-eval --data "$DATA" --models "$MODELS" --results "$RESULTS" --weights random --device cpu --limit-utts 4 --utmos none --systems input enc3-repeat enc3-ft enc3-ftclean --conditions clean loss20 white10
run chan-cost --out "$RESULTS/cost.json" --weights random --device cpu --seconds 1 --repeats 1 --warmup 0
run $PYTHON scripts/check_alignment.py --data "$DATA" --models "$MODELS" --out "$RESULTS/alignment.json" --weights random --device cpu --n 2 --report-only --systems input enc3-repeat enc3-ft
run chan-report --results "$RESULTS"
run chan-figures --results "$RESULTS" --models "$MODELS" --data "$DATA" --weights random --device cpu
if [ -z "$DRY_RUN" ]; then
    echo "quick run done: $RESULTS"
fi
