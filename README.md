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
| `results/` | the files the commands write: JSON, `tables.md` and three PNG figures |

`data/` and `models/` hold the corpus and the checkpoints; both are git-ignored.

## Reproduce

Check the code on a CPU, without data or pretrained weights:

```
pip install -e ".[dev]"
pytest -q
scripts/run_all.sh --quick
```

`--quick` writes into a temporary folder and uses random weights, two training steps and four utterances, so its numbers say nothing about codecs, and the tables it writes say so at the top. Opus needs libopus: install the `libopus0` package, then `pip install -e ".[opus]"`; the tests that need it are skipped without it.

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
chan-cost
python scripts/check_alignment.py --data data
chan-report
chan-figures --data data --limit-utts 60
```

`chan-finetune` and `chan-eval` take a CUDA device when one is present (`--device`). Both can be stopped and run again: a fine-tune continues from `models/<name>/step.pt` when its settings match (`--stop-at` stops after a step, `--restart` discards the checkpoint), and an evaluation skips the conditions already in `results/eval_<system>.json` and refuses to extend a file made with other settings unless `--overwrite` is given. `chan-eval --limit-utts K` evaluates K utterances instead of 80.

## Method notes

**Data.** The three LibriSpeech subsets (CC BY 4.0) have disjoint speakers. Fine-tuning crops of 1.0 s come from train-clean-100 and 64 fixed validation crops from dev-clean. The evaluation set comes from test-clean only: 80 utterances of 3 to 8 s by default, at most two per speaker, drawn with a generator seeded with 0, so it is a function of the manifest and not of the machine. `--limit-utts 60` keeps the first 60 of that draw, which is 30 speakers with two utterances each, and the reported run uses it. The speaker is the bootstrap group. `data.py` refuses to read a file for a purpose its subset does not serve, and `scripts/audit_split.py` fails when a speaker or an id is in two subsets or the evaluation set holds a file outside test-clean. The reported run cuts the train-clean-100 download after 1,007,681,536 bytes (`--max-bytes`), so its fine-tuning crops come from the speakers stored first in that archive, and the file being written at the cut is removed. Without `--max-bytes` a run trains on all the speakers of train-clean-100 and its numbers will differ.

**Channel.** A packet is 40 ms, which is three EnCodec frames or one Opus frame. For an utterance and a condition the loss mask is drawn at packet resolution from a generator seeded with a SHA-256 hash of the base seed, the utterance id and the condition id, so every system sees the same loss pattern. `loss05` to `loss50` lose packets independently at 5 to 50 percent. `burst10`, `burst20` and `burst20_long` use a Gilbert-Elliott chain that loses packets only in its bad state, with 10, 20 and 20 percent mean loss and mean bursts of 4, 4 and 10 packets. `ber1e-3`, `ber1e-2` and `ber5e-2` flip every bit of every EnCodec token (10 bits each), or of every Opus packet byte with its header, independently. `white20`, `white10`, `white0`, `babble10` and `babble0` add white noise or the sum of four evaluation utterances of other speakers at the stated SNR, exact over the whole utterance. `reverb03` and `reverb06` convolve with a synthetic response of 0.3 or 0.6 s reverberation time at a direct-to-reverberant ratio of 5 dB and restore the RMS. `phone` is a zero-phase band-pass of 300 to 3400 Hz. `noise10_loss10` adds 10 dB of white noise before the codec and then loses 10 percent of the packets. `loss50`, `burst20_long` and `ber5e-2` lie outside the training range of the fine-tune.

**Receiver modes.** A lost packet removes its three frames. `zero` feeds zeros to the decoder in their place, `repeat` the last received embedding (zeros before the first), `interp` a linear interpolation between the nearest received embeddings (a ramp up from zeros at the start, `repeat` after the last frame), and `ft` feeds zeros to a fine-tuned decoder. The frozen decoder gives the same output in all three modes when no packet is lost, so `zero` and `interp` are run on the nine conditions with packet loss only and the tables print `same as repeat` elsewhere. The pretrained 24 kHz model is built without normalisation, so it has no scale to transmit and the stream is the codes alone.

**Opus.** libopus through opuslib at 16 kHz, VOIP application, constant bitrate, complexity 10, no FEC, no DTX, 40 ms frames. opuslib 3.0.1 cannot write the FEC and DTX switches and libopus starts with both off, so the code reads them back and stops when either is on. A lost packet is decoded as an empty packet so libopus runs its own concealment. Bit errors flip bits of the packet bytes with no protection. Encoder lookahead is compensated so output and input line up (`scripts/check_alignment.py` measures the lag). libopus picks the audio bandwidth, so at 6 kbps it may code less than the full 8 kHz band, which lowers wideband PESQ. Tables give the bitrate measured from the packet sizes.

**Fine-tuning.** Encoder and quantizer are frozen, and a digest of their tensors is checked before and after training. A frozen copy of the original decoder is the teacher and runs on the undamaged tokens. The student starts as a copy of the same decoder and receives the damaged tokens with the lost frames set to zero. Its target is the teacher's output and not the clean waveform: the student learns to produce what the unchanged receiver would have produced from an intact stream, so it is never trained to improve on the codec itself, only to undo the damage. The loss is a multi-resolution STFT loss (spectral convergence and log-magnitude L1 at FFT sizes 512, 1024 and 2048, hop a quarter of the size) plus a waveform L1 term, both with weight 1. Training uses AdamW with weight decay 0.01 and, by default, learning rate 1e-4. The study sets `--lr 3e-4`, which gave the lower validation loss of the two rates after 1,000 steps at n_q 4 (`results/lr_trials`). The rate warms up over 200 steps, then decays by a cosine to 10 percent, and gradients are clipped at 1.0. A run has 4,000 steps of 16 crops, uses fp16 autocast with a gradient scaler on CUDA only, and stops on a non-finite loss. The seed is 0 and each run is trained once.

**Training mixture.** Each sample draws its own condition:

- clean, 20 percent;
- independent loss with p uniform in [0.05, 0.40], 25 percent;
- Gilbert-Elliott loss with mean loss uniform in [0.05, 0.35] and mean burst uniform in [2, 6], 25 percent;
- bit errors with BER log-uniform in [1e-3, 3e-2], 20 percent;
- independent loss with p uniform in [0.05, 0.30] plus bit errors with BER log-uniform in [1e-3, 1e-2], 10 percent.

The draws are `Condition` objects and the damage goes through `damage_stream`, the function `EncodecCodec` uses at test time, so training and evaluation share one damage path.

**Control.** `--damage none` keeps the crops, the batch order, the steps, the schedule, the loss and the seed, and changes only the damage applied to the tokens. The result files carry a digest of every crop to show it, and the report flags a pair whose settings differ. On undamaged tokens the student equals the teacher, so the loss starts at zero up to rounding (below 1e-5) and the control decoder moves away from the original only through the optimizer. It shows what the procedure does by itself.

**Validation and checkpoints.** Every 500 steps the loss is measured on the 64 fixed dev-clean crops with fixed damage seeds from the same mixture; the value at step 0 is kept as a baseline. The saved decoder is the one with the lowest validation loss among the trained steps, and the control is chosen by the same rule on the same damaged crops. Nothing is chosen on test-clean. At step 0 a parity check stops the run unless the student equals the teacher on undamaged tokens in fp32 (loss below 1e-6). A resumed run equals an uninterrupted one, which a test checks on CPU.

**Metrics.** PESQ is wideband, STOI and SI-SDR are computed against the clean 16 kHz utterance, in a pool of two spawned worker processes. UTMOS is a predictor of listening scores loaded through `torch.hub` (SpeechMOS v1.2.0) and is computed on the clean condition by default (`--utmos all` for every condition). A score that cannot be computed is stored as null and printed as `undefined`; a piece that was not run is printed as `not run`. Intervals are 95 percent percentile intervals of 1000 bootstrap resamples that draw whole speakers with replacement, paired by utterance for differences, and the tables print how many speakers each interval was drawn from.

**Evaluation plan.** `PLAN` in `conditions.py` lists the 14 systems and their conditions, 218 system and condition pairs in all. `input` runs on the nine input degradations; `opus6`, `opus12`, `enc1.5-repeat`, `enc3-repeat`, `enc6-repeat`, `enc1.5-ft` and `enc3-ft` on all 21; `enc1.5-zero`, `enc1.5-interp`, `enc3-zero` and `enc3-interp` on the nine conditions with packet loss; `enc1.5-ftclean` and `enc3-ftclean` on the clean, loss and bit-error conditions.

**Cost.** GMAC per second of audio come from the FLOP counter on 5 s of audio (convolutions and matrix products; a MAC is half a FLOP). The encoder figure is the whole encode call at the bitrate's number of codebooks, so it includes the search for the nearest codebook entry of every frame (`encoder_network_gmac_per_second` in the file is the network alone); the decoder figure is the decoder network, since a codebook lookup has no multiplication. The real-time factor is the median of 5 timed runs after 2 warm-up runs, on one CPU thread and on CUDA when present. The encode and decode columns time each call at the model's own rate, 24 kHz for EnCodec and 16 kHz for Opus; the round-trip column times `process()` on the clean channel, which is the path the evaluation uses and includes the resampling EnCodec needs. The codebook entries are reported apart from the parameters, the size is at fp32, and the file records the load average of the machine next to the timings.

**Provenance.** Every result file records the commit, a dirty flag for `src`, `scripts` and `pyproject.toml`, library versions, the device and the GPU name, the SHA-256 of the pretrained state dict and, for fine-tuned systems, of the decoder. When the sources are copied without their `.git` folder, set `CODEC_CHANNEL_COMMIT` to the commit.

## Limits

- The channels are simulated (independent and Gilbert-Elliott loss, independent bit flips), not network traces.
- PESQ and STOI are objective scores and UTMOS is a predictor; none of them is a listening test.
- There is one neural codec family and one training seed for each fine-tune, so there is no spread over seeds, and the learning rate was picked from two values.
- The evaluation set is 60 read utterances from 30 speakers at 16 kHz, so the intervals over speakers are wide, and the fine-tuning speakers are the 40 of a partial train-clean-100 download.
- Costs are fp32 numbers on a general-purpose CPU; there is no embedded or int8 build.
- The Opus runs use one libopus configuration (VOIP, constant bitrate, 40 ms packets) and the bandwidth libopus picks.

## License

The code is Apache-2.0 (see `LICENSE`). The EnCodec code is MIT-licensed, the pretrained weights are fetched by the library from its official host and are not redistributed here, and their model card states no license. LibriSpeech is CC BY 4.0.
