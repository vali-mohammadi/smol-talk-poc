# smol-talk: children's speech recognition on a laptop

> The inference pipeline behind the winning solutions of [DrivenData's children's
> speech recognition challenge](https://github.com/drivendataorg/on-top-of-pasketti),
> running fully locally on open base weights, checked end to end on real
> children's audio.

![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![Code: MIT](https://img.shields.io/badge/code-MIT-green)
![Model: Apache 2.0](https://img.shields.io/badge/model-Apache--2.0-green)
![Runs on Apple Silicon](https://img.shields.io/badge/runs%20on-Apple%20Silicon%20(MPS)-black)

Children's speech is one of the hardest ASR domains: small vocal tracts,
unstable pronunciation, scarce training data. The 2026 DrivenData challenge
produced the strongest public work in this space, but the winners' fine-tuned
weights won't be released until **Fall 2026**. This project answers a practical
question ahead of that release: *can the winning pipeline be stood up today,
locally and privately, so the winning weights become a drop-in upgrade the day
they ship?*

**Yes.** Both top word-track winners run the same open inference engine
(Alibaba's [`qwen-asr`](https://pypi.org/project/qwen-asr/) toolkit around
Qwen3-ASR-1.7B). This repo runs that exact code path with the public base
checkpoint. One script, pinned environment, no cloud.

## Verified results

Real output of `demo.py` on seven child speakers (ages 6 to 11) from the open
[speechocean762](https://huggingface.co/datasets/mispeech/speechocean762)
corpus, on an Apple M3 (MPS):

| clip | system transcript | reference |
|---|---|---|
| age 6, f | Billy likes blue. | BILLY LIKES BLUE |
| age 6, m | Mark is going to see elephant. | MARK IS GOING TO SEE ELEPHANT |
| age 7, f | Pity likes **the** blue balloon. | PITY LIKES **A** BLUE BALLON |
| age 7, m | **Lily** is going to see monkey. | **LILLY** IS GOING TO SEE MONKEY |
| age 8, m | **Jimmy** can paint the pig. | **JAYME** CAN PAINT THE PIG |
| age 9, m | That was but the beginning. | THAT WAS BUT THE BEGINNING |
| age 11, m | We don't want to carry it **to** far. | WE DON'T WANT TO CARRY IT **TOO** FAR |

Only proper-name and homophone slips, which is a strong baseline for the *unfinetuned*
model on accented child speech. Steady-state inference is about 4 to 6 s per clip on
MPS (0.3 to 0.7 s for sub-second utterances). Model load is about 10 to 15 s warm.

*Scope: the table checks that the pipeline runs on short, read speech.*

## Word error rate

After the table I wanted a number, so I added `eval_wer.py`. It takes the first four
utterances of each of the 48 child speakers (ages 6 to 11) in the speechocean762 test
split, 192 clips and 910 reference words, and scores the base model with `jiwer` after
the Whisper English text normalizer.

| | |
|---|---|
| WER, all 192 clips | 15.3% |
| Clips transcribed exactly | 59% |
| WER, ages 6 and 7 (96 clips) | 21% and 30% |
| WER, ages 8 and 9 (56 clips) | 12% and 14% |
| WER, ages 10 and 11 (40 clips) | 3% and 4% |

The error is mostly in the youngest speakers. Three things make the number look worse
than the model is. The reference is the sentence the child was asked to read, not what
the child said. Names count as errors when the spelling differs (Lilly and Lily, Lynda
and Linda). And the speakers are Mandarin-speaking children reading English. A few clips
fail badly: one six year old's sentence came back partly in Chinese characters.

This is 192 clips from one corpus of read speech, with small groups per age, so treat it
as a rough baseline. The per-clip output is in `results/wer_utterances.tsv` and the
summary in `results/wer.json`. To run it again (about 20 minutes on an M3):

```bash
uv run --with jiwer --with whisper-normalizer --with pandas --with pyarrow python eval_wer.py
```

## Quickstart

```bash
uv sync                                   # Python 3.12 venv, pinned deps
uv run hf download Qwen/Qwen3-ASR-1.7B    # one-time ~4.7 GB
python3 scripts/fetch_samples.py          # 7 open-corpus child clips → samples/
uv run python demo.py samples/            # filename → transcript → seconds
```

Or drop your own `.wav`/`.mp3`/`.flac` files into `samples/`. Audio is
processed entirely on-device and `samples/` is gitignored, so **no children's
audio ever enters this repository**.

## How it works

- [`demo.py`](demo.py) (~45 lines, no configs) drives `Qwen3ASRModel` from the
  `qwen-asr` package, the same engine both winning teams vendor and
  the official competition runtime pins.
- The toolkit handles resampling to 16 kHz mono, chunking, and decoding
  (greedy, `language="English"` forcing text-only output). This is the
  configuration the winners' reports converge on.
- Dependency pins (`torch 2.9.1`, `transformers 4.57.6`, `librosa 0.11.0`)
  come from the 1st-place solution's lockfile; everything resolves on macOS
  arm64, with bf16 inference on Metal (MPS) and CPU fallback.
- When the official fine-tuned checkpoints land (Fall 2026), the upgrade is a
  one-line change: point `MODEL_ID` at the released weights. Same loader, same
  pipeline. That swap is the point of this POC.

## Process, documented

The build was run as a mapped decision process. Every research finding,
trade-off, and approval is captured as a closed ticket with its reasoning:
see the [project map](https://github.com/vali-mohammadi/smol-talk-poc/issues/1)
and the `research/*` branches for the full winner-by-winner analysis. A
client-facing overview lives in [client-summary.pdf](client-summary.pdf).

## Credits

- [DrivenData](https://github.com/drivendataorg/on-top-of-pasketti) and the
  word-track winning teams, whose open solutions this builds on
- [Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) (Apache-2.0) and the
  `qwen-asr` toolkit
- [speechocean762](https://huggingface.co/datasets/mispeech/speechocean762)
  (Apache-2.0) for openly licensed child-speech test data

Code in this repository is MIT-licensed.
