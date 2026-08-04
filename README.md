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

Output is one line per clip: `filename → transcript (seconds)`. Real run on an
Apple M3 (MPS), using child clips (ages 6–11) from the open
[speechocean762](https://huggingface.co/datasets/mispeech/speechocean762)
corpus (Apache-2.0), reference text in brackets:

```
age6f_billy_blue.wav     →  Billy likes blue.                   [BILLY LIKES BLUE]
age6m_mark_elephant.wav  →  Mark is going to see elephant.      [MARK IS GOING TO SEE ELEPHANT]
age7f_pity_balloon.wav   →  Pity likes the blue balloon.        [PITY LIKES A BLUE BALLON]
age7m_lilly_monkey.wav   →  Lily is going to see monkey.        [LILLY IS GOING TO SEE MONKEY]
age8m_jayme_pig.wav      →  Jimmy can paint the pig.            [JAYME CAN PAINT THE PIG]
age9m_beginning.wav      →  That was but the beginning.         [THAT WAS BUT THE BEGINNING]
age11m_carry_far.wav     →  We don't want to carry it to far.   [WE DON'T WANT TO CARRY IT TOO FAR]
```

Only proper-name and homophone slips — solid baseline for short read speech.
Timing: model load ~10–50 s (cold vs warm), clips settle to ~4–6 s each after
MPS warmup. Runs on CPU too (slower — the script warns when no MPS is
available).

## Expected quality

This is the **base model, not the winning system** — the winners' fine-tuned
weights are unreleased until the official models ship in **Fall 2026**. Expect
reasonable but baseline transcription of children's speech, well short of the
competition-winning WER. When the official fine-tuned weights land, point
`MODEL_ID` in [demo.py](demo.py) at the released checkpoint (the loading code
is identical — that's the point of this POC).
