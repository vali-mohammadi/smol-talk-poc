# smol-talk-poc

Minimal proof-of-concept demo of children's speech recognition, built on the
inference path shared by the winning solutions of the DrivenData
["On Top of Pasketti"](https://github.com/drivendataorg/on-top-of-pasketti)
challenge. Both top word-track winners run Alibaba's `qwen_asr` toolkit around
a fine-tuned Qwen3-ASR-1.7B; this demo runs the exact same code path with the
public base weights.

## Run it

```bash
uv sync                                   # Python 3.12 venv, pinned deps
uv run hf download Qwen/Qwen3-ASR-1.7B    # one-time ~4.7 GB
# put a few .wav/.mp3 clips in ./samples/  (gitignored — audio never leaves your machine)
uv run python demo.py samples/
```

Output is one line per clip: `filename → transcript (seconds)`. Example, on the
official runtime's demo clips (Apple M3, MPS):

```
U_1c8757065e355c35.flac  →  Yeah.  (2.76s)
U_501da13b69bdef24.flac  →  Ah.  (0.34s)
U_a61a29f276533ee2.flac  →  Pretend it was you.  (0.73s)
```

Model load is ~10–15 s; the first clip includes MPS warmup. Runs on CPU too
(slower — the script warns when no MPS is available).

## Expected quality

This is the **base model, not the winning system** — the winners' fine-tuned
weights are unreleased until the official models ship in **Fall 2026**. Expect
reasonable but baseline transcription of children's speech, well short of the
competition-winning WER. When the official fine-tuned weights land, point
`MODEL_ID` in [demo.py](demo.py) at the released checkpoint (the loading code
is identical — that's the point of this POC).
