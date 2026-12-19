# codec-channel-lab

How well do neural speech codecs survive a damaged bitstream (lost packets, bit errors) and degraded recordings (noise, reverberation, a telephone band), and how much of the loss can a change at the receiver alone win back, with the transmitted bitstream left unchanged?

The study has three parts.

1. A benchmark of EnCodec 24 kHz at 1.5, 3 and 6 kbps and of the classical Opus codec at 6 and 12 kbps on LibriSpeech test-clean, under 21 simulated conditions.
2. A receiver-side fix: only the EnCodec decoder is fine-tuned, on damaged token streams, while the encoder, the codebooks and the bitstream stay as they are. Its controls are the same fine-tuning on undamaged tokens, and training-free concealment by repeating or interpolating frames.
3. The cost of each codec in parameters, multiply-accumulates per second of audio and real-time factor.

## What is in the repo

| Path | Content |
| --- | --- |
| `src/codec_channel/data.py` | LibriSpeech manifests, the evaluation set, the crop sampler and the split guards |
| `src/codec_channel/channel.py`, `degrade.py` | seeds, packet loss masks and bit flips; noise, reverberation and the telephone band |
| `src/codec_channel/conditions.py` | the 21 conditions and `PLAN`, the table of which system runs on which conditions |
| `src/codec_channel/codecs.py` | EnCodec with four receiver modes, Opus, and the input reference |
| `src/codec_channel/metrics.py` | SI-SDR, PESQ, STOI and UTMOS wrappers, group bootstrap |
| `src/codec_channel/losses.py`, `finetune.py` | the training loss and the fine-tuning loop (`chan-finetune`) |
| `src/codec_channel/evaluate.py` | one result file per system (`chan-eval`) |
| `src/codec_channel/cost.py` | parameters, GMAC per second, real-time factor (`chan-cost`) |
| `src/codec_channel/report.py` | the tables and the figures (`chan-report`, `chan-figures`) |
| `src/codec_channel/records.py` | what result files record about their run, atomic JSON writes |
| `src/codec_channel/synthetic.py` | harmonic voice-like signals for the tests and the synthetic tree |
| `scripts/` | `prepare_data.py`, `audit_split.py`, `check_alignment.py`, `smoke_data.py`, `run_all.sh` |
| `tests/` | pytest, on CPU, with synthetic audio and a random-weight EnCodec; no network and no download |
| `results/` | the files of the reported run: one JSON file for each system and each fine-tune, the cost and alignment files, `tables.md` and three PNG figures |

`data/` and `models/` hold the corpus and the checkpoints; both are git-ignored.

## Reproduce

Check the code on a CPU, without data or pretrained weights:

```
pip install -e ".[dev]"
pytest -q
scripts/run_all.sh --quick
```

`--quick` writes into a temporary folder and uses random weights, two training steps and four utterances, so its numbers say nothing about codecs, and the tables it writes say so at the top. Opus needs libopus: install the `libopus0` package, then `pip install -e ".[opus]"`; the tests that need it are skipped without it. opuslib cannot read or set the libopus encoder controls on Apple Silicon (they fail with `invalid argument` or crash), so the Opus systems and their tests need a Linux machine.

The study itself: `scripts/run_all.sh` prints these commands in order and runs nothing.

```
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
```

`chan-finetune` and `chan-eval` take `--device cuda`, `mps` or `cpu`, and use CUDA when one is present. Both can be stopped and run again: a fine-tune continues from `models/<name>/step.pt` when its settings match (`--stop-at` stops after a step, `--restart` discards the checkpoint), and an evaluation skips the conditions already in `results/eval_<system>.json` and refuses to extend a file made with other settings unless `--overwrite` is given. `chan-eval --limit-utts K` evaluates K utterances instead of 80.

## Method notes

**Data.** The three LibriSpeech subsets (CC BY 4.0) have disjoint speakers. Fine-tuning crops of 1.0 s come from train-clean-100 and 64 fixed validation crops from dev-clean. The evaluation set comes from test-clean only: 80 utterances of 3 to 8 s by default, at most two per speaker, drawn with a generator seeded with 0, so it is a function of the manifest and not of the machine. `--limit-utts 60` keeps the first 60 of that draw, which is 30 speakers with two utterances each, and the reported run uses it. The speaker is the bootstrap group. `data.py` refuses to read a file for a purpose its subset does not serve, and `scripts/audit_split.py` fails when a speaker or an id is in two subsets or the evaluation set holds a file outside test-clean. The reported run cuts the train-clean-100 download after 1,007,681,536 bytes (`--max-bytes`), so its fine-tuning crops come from the speakers stored first in that archive, and the file being written at the cut is removed. Without `--max-bytes` a run trains on all the speakers of train-clean-100 and its numbers will differ. `results/downloads.json` records the archives with their SHA-256 and `results/audit_split.txt` the split audit of the reported run.

**Channel.** A packet is 40 ms, which is three EnCodec frames or one Opus frame. For an utterance and a condition the loss mask is drawn at packet resolution from a generator seeded with a SHA-256 hash of the base seed, the utterance id and the condition id, so every system sees the same loss pattern. `loss05` to `loss50` lose packets independently at 5 to 50 percent. `burst10`, `burst20` and `burst20_long` use a Gilbert-Elliott chain that loses packets only in its bad state, with 10, 20 and 20 percent mean loss and mean bursts of 4, 4 and 10 packets. `ber1e-3`, `ber1e-2` and `ber5e-2` flip every bit of every EnCodec token (10 bits each), or of every Opus packet byte with its header, independently. `white20`, `white10`, `white0`, `babble10` and `babble0` add white noise or the sum of four evaluation utterances of other speakers at the stated SNR, exact over the whole utterance. `reverb03` and `reverb06` convolve with a synthetic response of 0.3 or 0.6 s reverberation time at a direct-to-reverberant ratio of 5 dB and restore the RMS. `phone` is a zero-phase band-pass of 300 to 3400 Hz. `noise10_loss10` adds 10 dB of white noise before the codec and then loses 10 percent of the packets. `loss50`, `burst20_long` and `ber5e-2` lie outside the training range of the fine-tune.

**Receiver modes.** A lost packet removes its three frames. `zero` feeds zeros to the decoder in their place, `repeat` the last received embedding (zeros before the first), `interp` a linear interpolation between the nearest received embeddings (a ramp up from zeros at the start, `repeat` after the last frame), and `ft` feeds zeros to a fine-tuned decoder. The frozen decoder gives the same output in all three modes when no packet is lost, so `zero` and `interp` are run on the nine conditions with packet loss only and the tables print `same as repeat` elsewhere. The pretrained 24 kHz model is built without normalisation, so it has no scale to transmit and the stream is the codes alone.

**Opus.** libopus through opuslib at 16 kHz, VOIP application, constant bitrate, complexity 10, no FEC, no DTX, 40 ms frames. opuslib 3.0.1 cannot write the FEC and DTX switches and libopus starts with both off, so the code reads them back and stops when either is on. A lost packet is decoded as an empty packet so libopus runs its own concealment. Bit errors flip bits of the packet bytes with no protection. Encoder lookahead is compensated so output and input line up (`scripts/check_alignment.py` measures the lag). libopus picks the audio bandwidth, so at 6 kbps it may code less than the full 8 kHz band, which lowers wideband PESQ. Tables give the bitrate measured from the packet sizes.

**Fine-tuning.** Encoder and quantizer are frozen, and a digest of their tensors is checked before and after training. A frozen copy of the original decoder is the teacher and runs on the undamaged tokens. The student starts as a copy of the same decoder and receives the damaged tokens with the lost frames set to zero. Its target is the teacher's output and not the clean waveform: the student learns to produce what the unchanged receiver would have produced from an intact stream, so it is never trained to improve on the codec itself, only to undo the damage. The loss is a multi-resolution STFT loss (spectral convergence and log-magnitude L1 at FFT sizes 512, 1024 and 2048, hop a quarter of the size) plus a waveform L1 term, both with weight 1. Training uses AdamW with weight decay 0.01 and, by default, learning rate 1e-4. The study sets `--lr 3e-4`, which gave the lower validation loss of the two rates after 1,000 steps at n_q 4 (`results/lr_trials`). The rate warms up over 200 steps, then decays by a cosine to 10 percent, and gradients are clipped at 1.0. A run has 4,000 steps of 16 crops, uses fp16 autocast with a gradient scaler on CUDA only (the reported run used fp32 on an Apple GPU through MPS), and stops on a non-finite loss. The seed is 0 and each run is trained once.

**Training mixture.** Each sample draws its own condition:

- clean, 20 percent;
- independent loss with p uniform in [0.05, 0.40], 25 percent;
- Gilbert-Elliott loss with mean loss uniform in [0.05, 0.35] and mean burst uniform in [2, 6], 25 percent;
- bit errors with BER log-uniform in [1e-3, 3e-2], 20 percent;
- independent loss with p uniform in [0.05, 0.30] plus bit errors with BER log-uniform in [1e-3, 1e-2], 10 percent.

The draws are `Condition` objects and the damage goes through `damage_stream`, the function `EncodecCodec` uses at test time, so training and evaluation share one damage path.

**Control.** `--damage none` keeps the crops, the batch order, the steps, the schedule, the loss and the seed, and changes only the damage applied to the tokens. The result files carry a digest of every crop to show it, and the report flags a pair whose settings differ. On undamaged tokens the student equals the teacher, so the loss starts at zero up to rounding (below 1e-5) and the control decoder moves away from the original only through the optimizer. It shows what the procedure does by itself.

**Validation and checkpoints.** Every 500 steps the loss is measured on the 64 fixed dev-clean crops with fixed damage seeds from the same mixture; the value at step 0 is kept as a baseline. The saved decoder is the one with the lowest validation loss among the trained steps, and the control is chosen by the same rule on the same damaged crops. Nothing is chosen on test-clean. At step 0 a parity check stops the run unless the student equals the teacher on undamaged tokens in fp32 (loss below 1e-6). A resumed run equals an uninterrupted one, which a test checks on CPU.

**Metrics.** PESQ is wideband, STOI and SI-SDR are computed against the clean 16 kHz utterance, in a pool of spawned worker processes (two by default). UTMOS is a predictor of listening scores loaded through `torch.hub` (SpeechMOS v1.2.0) and is computed on the clean condition by default (`--utmos all` for every condition). A score that cannot be computed is stored as null and printed as `undefined`; a piece that was not run is printed as `not run`. Intervals are 95 percent percentile intervals of 1000 bootstrap resamples that draw whole speakers with replacement, paired by utterance for differences, and the tables print how many speakers each interval was drawn from.

**Evaluation plan.** `PLAN` in `conditions.py` lists the 14 systems and their conditions, 218 system and condition pairs in all. `input` runs on the nine input degradations; `opus6`, `opus12`, `enc1.5-repeat`, `enc3-repeat`, `enc6-repeat`, `enc1.5-ft` and `enc3-ft` on all 21; `enc1.5-zero`, `enc1.5-interp`, `enc3-zero` and `enc3-interp` on the nine conditions with packet loss; `enc1.5-ftclean` and `enc3-ftclean` on the clean, loss and bit-error conditions.

**Cost.** GMAC per second of audio come from the FLOP counter on 5 s of audio (convolutions and matrix products; a MAC is half a FLOP). The encoder figure counts the whole encode call at the bitrate's number of codebooks, including the search for the nearest codebook entry of every frame; `encoder_network_gmac_per_second` in the file is the network alone. For the decoder, the network is all there is to count, since a codebook lookup has no multiplication. Real-time factors are medians of timed runs after warm-up runs (5 and 2 by default, 11 and 3 for the reported run), on one CPU thread and on CUDA when present. Encode and decode times are taken per call at the model's own rate, 24 kHz for EnCodec and 16 kHz for Opus. Round-trip times cover `process()` on the clean channel, the path the evaluation uses, which includes the resampling EnCodec needs. Codebook entries are reported apart from the parameters, sizes are at fp32, and the file records the load average of the machine next to the timings.

**Provenance.** Every result file records the commit, a dirty flag for `src`, `scripts` and `pyproject.toml`, library versions, the device and the GPU name, the SHA-256 of the pretrained state dict and, for fine-tuned systems, of the decoder. When the sources are copied without their `.git` folder, set `CODEC_CHANNEL_COMMIT` to the commit. Four commits wrote the reported files (the tables list them). Between the oldest and the newest, `src`, `scripts` and `pyproject.toml` differ by one line of the report's note on commits, so no score depends on which commit wrote it.

## Results

These numbers come from one run of the commands above on 60 test-clean utterances from 30 speakers, two each. An interval is a 95 percent percentile interval of 1000 resamples that draw whole speakers. `results/tables.md` has every table of the run, `results/eval_*.json` the score of each utterance, `results/finetune_*.json` the training curves and `results/cost.json` the costs. PESQ is wideband. STOI and SI-SDR compare with the clean utterance. UTMOS predicts listening scores and is not a listening test.

In short:

- On a clean channel EnCodec at 3 kbps is level with Opus at 6 kbps (PESQ 2.11 against 2.16).
- Opus falls furthest under bit errors: at a bit error rate of 1e-3 it scores PESQ 1.15, and EnCodec at 3 kbps keeps 1.71.
- A decoder fine-tuned on damaged tokens adds +0.20 [+0.16, +0.24] PESQ over the frozen decoder at 3 kbps and a bit error rate of 1e-3, and +0.09 [+0.07, +0.11] at 1.5 kbps.
- For independent packet loss the fine-tuned decoder stays within 0.03 PESQ of repeating the last frame and below interpolation (-0.14 [-0.18, -0.12] at 3 kbps and 20 percent loss). On bursts it is ahead of repeat by 0.02 to 0.05.
- EnCodec runs a round trip at 0.29 of real time on one CPU thread, 7 to 11 times slower than Opus.

### Clean channel

Scores on the clean channel, without damage. The input row is left out: it is the reference.

| system | kbps | PESQ | STOI | SI-SDR (dB) | UTMOS | speakers |
| --- | --- | --- | --- | --- | --- | --- |
| opus6 | 6.00 (nominal 6) | 2.16 [2.06, 2.27] | 0.901 [0.896, 0.906] | 1.3 [0.7, 1.9] | 2.23 [2.06, 2.41] | 30/30 |
| opus12 | 12.00 (nominal 12) | 3.80 [3.73, 3.88] | 0.970 [0.968, 0.972] | 6.6 [5.8, 7.4] | 3.62 [3.51, 3.74] | 30/30 |
| enc1.5-repeat | 1.5 | 1.55 [1.50, 1.62] | 0.843 [0.837, 0.850] | -1.6 [-2.9, -0.4] | 1.58 [1.48, 1.71] | 30/30 |
| enc1.5-ft | 1.5 | 1.56 [1.50, 1.63] | 0.843 [0.837, 0.849] | -1.6 [-2.9, -0.4] | 1.58 [1.48, 1.71] | 30/30 |
| enc1.5-ftclean | 1.5 | 1.56 [1.50, 1.62] | 0.843 [0.837, 0.850] | -1.6 [-2.9, -0.4] | 1.58 [1.48, 1.70] | 30/30 |
| enc3-repeat | 3 | 2.11 [2.02, 2.21] | 0.899 [0.894, 0.904] | 1.8 [0.7, 2.9] | 2.34 [2.18, 2.52] | 30/30 |
| enc3-ft | 3 | 2.11 [2.02, 2.21] | 0.899 [0.894, 0.903] | 1.7 [0.6, 2.9] | 2.34 [2.18, 2.52] | 30/30 |
| enc3-ftclean | 3 | 2.11 [2.02, 2.21] | 0.899 [0.894, 0.904] | 1.8 [0.7, 2.9] | 2.34 [2.18, 2.52] | 30/30 |
| enc6-repeat | 6 | 2.77 [2.66, 2.89] | 0.940 [0.936, 0.943] | 4.9 [3.7, 6.0] | 3.10 [2.96, 3.24] | 30/30 |

EnCodec at 3 kbps is level with Opus at 6 kbps on clean speech (PESQ 2.11 against 2.16, STOI 0.899 against 0.901, UTMOS 2.34 against 2.23). EnCodec at 6 kbps (PESQ 2.77) lies between Opus at 6 kbps and Opus at 12 kbps (3.80). The input itself scores PESQ 4.64, STOI 1.000 and UTMOS 4.09. On the clean channel the fine-tuned decoder is within 0.008 PESQ and 0.001 STOI of the original decoder at both bitrates, and its control within 0.002 and 0.001.

### Lost packets

Mean PESQ by independent loss rate.

| system | 0% | 5% | 10% | 20% | 30% | 50% |
| --- | --- | --- | --- | --- | --- | --- |
| opus6 | 2.16 | 1.86 | 1.63 | 1.40 | 1.23 | 1.12 |
| opus12 | 3.80 | 2.67 | 2.12 | 1.58 | 1.29 | 1.12 |
| enc1.5-repeat | 1.55 | 1.44 | 1.35 | 1.24 | 1.16 | 1.10 |
| enc1.5-ft | 1.56 | 1.45 | 1.36 | 1.25 | 1.17 | 1.10 |
| enc3-zero | same as repeat | 1.55 | 1.32 | 1.16 | 1.09 | 1.05 |
| enc3-repeat | 2.11 | 1.78 | 1.57 | 1.36 | 1.22 | 1.12 |
| enc3-interp | same as repeat | 1.87 | 1.68 | 1.48 | 1.30 | 1.17 |
| enc3-ftclean | 2.11 | 1.55 | 1.32 | 1.16 | 1.09 | 1.05 |
| enc3-ft | 2.11 | 1.76 | 1.55 | 1.33 | 1.20 | 1.11 |
| enc6-repeat | 2.77 | 2.15 | 1.79 | 1.47 | 1.26 | 1.14 |

Mean STOI by independent loss rate.

| system | 0% | 5% | 10% | 20% | 30% | 50% |
| --- | --- | --- | --- | --- | --- | --- |
| opus6 | 0.901 | 0.870 | 0.844 | 0.785 | 0.715 | 0.558 |
| opus12 | 0.970 | 0.937 | 0.905 | 0.838 | 0.760 | 0.586 |
| enc1.5-repeat | 0.843 | 0.823 | 0.801 | 0.756 | 0.696 | 0.573 |
| enc1.5-ft | 0.843 | 0.824 | 0.801 | 0.759 | 0.707 | 0.600 |
| enc3-zero | same as repeat | 0.845 | 0.798 | 0.708 | 0.608 | 0.450 |
| enc3-repeat | 0.899 | 0.877 | 0.853 | 0.805 | 0.740 | 0.607 |
| enc3-interp | same as repeat | 0.884 | 0.867 | 0.834 | 0.789 | 0.684 |
| enc3-ftclean | 0.899 | 0.845 | 0.798 | 0.708 | 0.608 | 0.451 |
| enc3-ft | 0.899 | 0.876 | 0.852 | 0.805 | 0.747 | 0.627 |
| enc6-repeat | 0.940 | 0.916 | 0.892 | 0.842 | 0.774 | 0.636 |

What a receiver puts in place of a lost frame matters. At 3 kbps and 20 percent loss PESQ is 1.16 with zeros, 1.36 with the last frame repeated and 1.48 with an interpolation between the neighbouring frames. That spread of about 0.3 compares with about 0.1 for doubling the bitrate to 6 kbps with repeat (1.47). Opus at 6 kbps, which conceals by itself, scores 1.40. The fine-tuned decoder is given zeros for the lost frames. It scores 1.33, which is 0.17 above its control (+0.17 [+0.14, +0.20]), 0.03 below repeat (-0.03 [-0.05, -0.01]) and 0.14 below interpolation (-0.14 [-0.18, -0.12]). The control, trained on clean tokens with the same settings, scores like the original decoder given zeros (1.16, and within 0.002 PESQ and 0.001 STOI of the `enc3-zero` row at every loss rate; the same holds at 1.5 kbps). So the gain of the fine-tune comes from the damaged tokens and not from the extra optimizer steps. A decoder fed with zeros recovers close to what repeating the last frame recovers, and less than interpolating does.

### Bursts, bit errors and noise before the codec

Mean PESQ.

| system | burst10 | burst20 | burst20_long | ber1e-3 | ber1e-2 | ber5e-2 | noise10_loss10 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| opus6 | 1.64 | 1.40 | 1.52 | 1.15 | 1.03 | 1.04 | 1.18 |
| opus12 | 2.28 | 1.67 | 2.03 | 1.12 | 1.03 | 1.04 | 1.11 |
| enc1.5-repeat | 1.34 | 1.23 | 1.27 | 1.40 | 1.11 | 1.04 | 1.07 |
| enc1.5-ft | 1.37 | 1.26 | 1.30 | 1.48 | 1.23 | 1.06 | 1.08 |
| enc3-zero | 1.48 | 1.25 | 1.39 | same as repeat | same as repeat | same as repeat | 1.08 |
| enc3-repeat | 1.57 | 1.35 | 1.45 | 1.71 | 1.14 | 1.04 | 1.09 |
| enc3-interp | 1.63 | 1.40 | 1.48 | same as repeat | same as repeat | same as repeat | 1.10 |
| enc3-ftclean | 1.48 | 1.25 | 1.39 | 1.71 | 1.14 | 1.04 | 1.08 |
| enc3-ft | 1.62 | 1.38 | 1.49 | 1.91 | 1.34 | 1.06 | 1.10 |
| enc6-repeat | 1.84 | 1.47 | 1.65 | 2.03 | 1.15 | 1.04 | 1.11 |

Mean STOI.

| system | burst10 | burst20 | burst20_long | ber1e-3 | ber1e-2 | ber5e-2 | noise10_loss10 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| opus6 | 0.808 | 0.726 | 0.749 | 0.646 | 0.316 | 0.190 | 0.749 |
| opus12 | 0.867 | 0.775 | 0.803 | 0.558 | 0.259 | 0.158 | 0.802 |
| enc1.5-repeat | 0.771 | 0.708 | 0.732 | 0.828 | 0.714 | 0.485 | 0.723 |
| enc1.5-ft | 0.778 | 0.720 | 0.733 | 0.834 | 0.765 | 0.549 | 0.716 |
| enc3-zero | 0.792 | 0.703 | 0.750 | same as repeat | same as repeat | same as repeat | 0.686 |
| enc3-repeat | 0.821 | 0.752 | 0.777 | 0.881 | 0.751 | 0.497 | 0.774 |
| enc3-interp | 0.835 | 0.778 | 0.783 | same as repeat | same as repeat | same as repeat | 0.785 |
| enc3-ftclean | 0.792 | 0.703 | 0.751 | 0.881 | 0.751 | 0.497 | 0.685 |
| enc3-ft | 0.827 | 0.763 | 0.775 | 0.889 | 0.811 | 0.556 | 0.766 |
| enc6-repeat | 0.858 | 0.786 | 0.813 | 0.917 | 0.767 | 0.497 | 0.807 |

Bit errors separate the codecs. Opus has no error protection in this simulation and falls from PESQ 2.16 to 1.15 at a bit error rate of 1e-3 (STOI 0.901 to 0.646). EnCodec at 3 kbps keeps PESQ 1.71 at that rate, and the fine-tuned decoder 1.91, which is +0.20 [+0.16, +0.24] over the frozen decoder. At 1e-2 the gain is +0.19 [+0.17, +0.22] PESQ and +0.060 [+0.052, +0.070] STOI (0.811 against 0.751, with 0.316 for Opus at 6 kbps). At 5e-2, outside the training range, the PESQ gain is +0.02. Concealment does not apply to bit errors, so the fine-tune is the only receiver-side change in these rows. On bursts it is ahead of repeat (+0.03 to +0.05 PESQ at 3 kbps, +0.02 to +0.03 at 1.5 kbps) and within 0.02 of interpolation at both. With noise added before the codec and 10 percent loss it does not help (STOI -0.008 [-0.011, -0.005]).

### What the fine-tune changes

PESQ of the 3 kbps fine-tuned decoder (ft) minus that of repeat, of interpolation and of its control (ftclean), with an interval over speakers. A positive number favours the fine-tuned decoder.

| condition | ft - repeat | ft - interp | ft - ftclean | speakers |
| --- | --- | --- | --- | --- |
| clean | -0.00 [-0.01, +0.01] | same as repeat | -0.00 [-0.01, +0.01] | 30 |
| loss05 | -0.03 [-0.06, +0.01] | -0.11 [-0.15, -0.08] | +0.21 [+0.18, +0.26] | 30 |
| loss10 | -0.02 [-0.05, +0.02] | -0.13 [-0.16, -0.10] | +0.23 [+0.19, +0.28] | 30 |
| loss20 | -0.03 [-0.05, -0.01] | -0.14 [-0.18, -0.12] | +0.17 [+0.14, +0.20] | 30 |
| loss30 | -0.02 [-0.04, +0.00] | -0.10 [-0.12, -0.08] | +0.11 [+0.10, +0.13] | 30 |
| loss50 | -0.01 [-0.02, +0.00] | -0.06 [-0.07, -0.05] | +0.06 [+0.06, +0.07] | 30 |
| burst10 | +0.05 [+0.02, +0.08] | -0.01 [-0.03, +0.01] | +0.14 [+0.11, +0.17] | 30 |
| burst20 | +0.03 [+0.02, +0.05] | -0.02 [-0.03, -0.01] | +0.13 [+0.11, +0.15] | 30 |
| burst20_long | +0.04 [+0.01, +0.07] | +0.01 [+0.00, +0.03] | +0.10 [+0.08, +0.13] | 30 |
| noise10_loss10 | +0.00 [-0.00, +0.00] | -0.00 [-0.00, +0.00] | +0.02 [+0.01, +0.02] | 30 |
| ber1e-3 | +0.20 [+0.16, +0.24] | same as repeat | +0.20 [+0.16, +0.24] | 30 |
| ber1e-2 | +0.19 [+0.17, +0.22] | same as repeat | +0.19 [+0.17, +0.22] | 30 |
| ber5e-2 | +0.02 [+0.02, +0.02] | same as repeat | +0.02 [+0.02, +0.02] | 30 |

The same for STOI.

| condition | ft - repeat | ft - interp | ft - ftclean | speakers |
| --- | --- | --- | --- | --- |
| clean | -0.000 [-0.001, +0.000] | same as repeat | -0.000 [-0.001, +0.000] | 30 |
| loss05 | -0.000 [-0.002, +0.001] | -0.008 [-0.010, -0.006] | +0.031 [+0.027, +0.036] | 30 |
| loss10 | -0.001 [-0.005, +0.001] | -0.016 [-0.019, -0.013] | +0.054 [+0.048, +0.060] | 30 |
| loss20 | -0.000 [-0.004, +0.004] | -0.029 [-0.033, -0.025] | +0.097 [+0.090, +0.105] | 30 |
| loss30 | +0.007 [+0.003, +0.011] | -0.042 [-0.046, -0.038] | +0.139 [+0.132, +0.147] | 30 |
| loss50 | +0.020 [+0.011, +0.030] | -0.057 [-0.064, -0.050] | +0.176 [+0.169, +0.186] | 30 |
| burst10 | +0.006 [+0.002, +0.010] | -0.009 [-0.012, -0.006] | +0.035 [+0.028, +0.042] | 30 |
| burst20 | +0.012 [+0.006, +0.018] | -0.014 [-0.019, -0.009] | +0.061 [+0.052, +0.071] | 30 |
| burst20_long | -0.003 [-0.009, +0.003] | -0.009 [-0.014, -0.003] | +0.024 [+0.017, +0.031] | 30 |
| noise10_loss10 | -0.008 [-0.011, -0.005] | -0.019 [-0.022, -0.016] | +0.081 [+0.074, +0.088] | 30 |
| ber1e-3 | +0.008 [+0.006, +0.011] | same as repeat | +0.008 [+0.006, +0.011] | 30 |
| ber1e-2 | +0.060 [+0.052, +0.070] | same as repeat | +0.060 [+0.052, +0.070] | 30 |
| ber5e-2 | +0.059 [+0.048, +0.069] | same as repeat | +0.059 [+0.048, +0.069] | 30 |

At 1.5 kbps the pattern is the same and the gains are smaller. Over the frozen decoder the fine-tune adds +0.09 [+0.07, +0.11] PESQ at a bit error rate of 1e-3 and +0.12 [+0.10, +0.14] at 1e-2, with +0.051 [+0.043, +0.060] STOI at 1e-2 (`results/tables.md`, section 5). Under independent loss it is level with repeat (at most 0.011 PESQ apart from 5 to 50 percent loss), 0.03 to 0.06 PESQ below interpolation, and 0.13 above its control at 20 percent loss (+0.13 [+0.11, +0.15]).

### Training

Validation loss is the distance to the output of the unchanged decoder on undamaged tokens, measured on the 64 fixed dev-clean crops with damage drawn from the training mixture. Given zeros for lost frames, the untrained decoder scores 0.969 at 3 kbps and 0.985 at 1.5 kbps. At 3 kbps the fine-tune reaches 0.713 at its best step (3,500 of 4,000) and its control 1.009. That control moves away from the original decoder through the optimizer alone, which raises its validation loss and leaves its mean PESQ and STOI where they were. At 1.5 kbps the fine-tune reaches 0.742 at its last step, still falling (0.754 at step 3,500), and its control 1.025. Learning-rate trials of 1,000 steps at 3 kbps ended at 0.799 for 1e-4 and 0.771 for 3e-4, which is why the study uses 3e-4.

### Degraded input

Mean PESQ when the recording is degraded before the codec.

| system | white20 | white10 | white0 | babble10 | babble0 | reverb03 | reverb06 | phone |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| input | 1.71 | 1.15 | 1.04 | 1.34 | 1.08 | 2.14 | 1.66 | 3.27 |
| opus6 | 1.69 | 1.25 | 1.07 | 1.29 | 1.09 | 1.59 | 1.40 | 1.97 |
| opus12 | 1.73 | 1.15 | 1.04 | 1.34 | 1.08 | 2.01 | 1.60 | 2.68 |
| enc1.5-repeat | 1.28 | 1.08 | 1.04 | 1.20 | 1.07 | 1.39 | 1.30 | 1.52 |
| enc1.5-ft | 1.29 | 1.09 | 1.04 | 1.21 | 1.07 | 1.39 | 1.31 | 1.52 |
| enc3-repeat | 1.44 | 1.11 | 1.04 | 1.28 | 1.08 | 1.63 | 1.43 | 1.88 |
| enc3-ft | 1.44 | 1.11 | 1.04 | 1.28 | 1.08 | 1.62 | 1.43 | 1.88 |
| enc6-repeat | 1.58 | 1.14 | 1.04 | 1.33 | 1.08 | 1.83 | 1.53 | 2.21 |

A fine-tuned decoder scores within 0.01 PESQ of the frozen one on every degraded input, as it was not trained on them. Opus at 6 kbps, which is level with EnCodec at 3 kbps on the clean channel, holds up better on degraded input: at 20 dB of white noise it scores 1.69 against 1.44, and with a telephone band 1.97 against 1.88. Opus at 12 kbps scores 2.68 on the telephone band against 2.21 for EnCodec at 6 kbps.

### Cost

| model | kbps | encoder params | decoder params | codebook floats | encoder GMAC/s | decoder GMAC/s | RTF encode (CPU, 1 thread) | RTF decode (CPU, 1 thread) | RTF round trip 16 kHz (CPU, 1 thread) | size MB (fp32) | clean PESQ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| enc1.5 | 1.5 | 7,425,792 | 7,426,018 | 262,144 | 1.51 | 1.49 | 0.152 | 0.152 | 0.294 | 60.5 | 1.55 |
| enc3 | 3 | 7,425,792 | 7,426,018 | 524,288 | 1.53 | 1.49 | 0.158 | 0.148 | 0.289 | 61.5 | 2.11 |
| enc6 | 6 | 7,425,792 | 7,426,018 | 1,048,576 | 1.57 | 1.49 | 0.163 | 0.147 | 0.288 | 63.6 | 2.77 |
| opus6 | 6 | n/a | n/a | n/a | n/a | n/a | 0.022 | 0.002 | 0.026 | n/a | 2.16 |
| opus12 | 12 | n/a | n/a | n/a | n/a | n/a | 0.051 | 0.003 | 0.043 | n/a | 3.80 |

EnCodec needs about 1.5 GMAC per second of audio for each of its two directions at every bitrate: 1.51, 1.53 and 1.57 for the encode call, which grows with the codebook search, and 1.49 for the decoder. It runs at about 0.15 of real time per call and 0.29 for a round trip on one CPU thread. Opus at 6 and 12 kbps runs a round trip at 0.026 and 0.043, about 7 to 11 times faster. The timings are the median of 11 runs on one machine and carry its noise.

### Figures

![Mean PESQ and STOI against the packet loss rate, without intervals](results/loss_curves.png)

![Clean PESQ against the round-trip real-time factor on one CPU thread, for EnCodec at 1.5, 3 and 6 kbps and Opus at 6 and 12 kbps](results/pareto.png)

![Spectrograms of one utterance, clean and at 20 percent packet loss with EnCodec 3 kbps repeat, the fine-tuned EnCodec 3 kbps and Opus 6 kbps](results/spectrograms.png)

## Limits

- The channels are simulated (independent and Gilbert-Elliott loss, independent bit flips), not network traces, and the bit errors are not protected: a deployed link usually adds a checksum, so a corrupted packet would be dropped and not decoded.
- PESQ and STOI are objective scores and UTMOS is a predictor; none of them is a listening test. Opus output comes 0 to 2 samples ahead of the input once its lookahead is removed (`results/alignment_opus.json`) and EnCodec output within one sample (`results/alignment.json`), a residual that PESQ aligns away and SI-SDR does not.
- There is one neural codec family and one training seed for each fine-tune, so there is no spread over seeds, and 6 kbps was not fine-tuned. The learning rate was picked from two values, the 1.5 kbps fine-tune was still improving when its 4,000 steps ended, and the fine-tune receives zeros for lost frames: a fine-tune that starts from repeated or interpolated frames was not tried.
- The evaluation set is 60 utterances of clean read English from 30 speakers at 16 kHz, so the intervals over speakers are wide, and the fine-tuning speakers are the 40 of a partial train-clean-100 download.
- Costs are fp32 numbers from one machine, on one CPU thread; there is no embedded or int8 build.
- The Opus runs use one libopus configuration (VOIP, constant bitrate, 40 ms packets, no FEC) and the bandwidth libopus picks.

## License

The code is Apache-2.0 (see `LICENSE`). The EnCodec code is MIT-licensed, the pretrained weights are fetched by the library from its official host and are not redistributed here, and their model card states no license. LibriSpeech is CC BY 4.0.
