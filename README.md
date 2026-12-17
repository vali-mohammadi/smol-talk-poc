<h1 align="center">smol-talk</h1>

<p align="center">
  <b>Children's speech recognition on a laptop: the pipeline behind the winning solutions of a DrivenData challenge,<br>
  running locally on open base weights.</b><br>
  <sub>15.3% word error rate on 192 clips from 48 child speakers, with the base model, not fine-tuned.</sub>
</p>

<p align="center">
  <a href="https://github.com/vali-mohammadi/smol-talk-poc/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/vali-mohammadi/smol-talk-poc/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white">
  <img alt="Qwen3-ASR-1.7B" src="https://img.shields.io/badge/model-Qwen3--ASR--1.7B-615CED">
  <img alt="Apple Silicon (MPS)" src="https://img.shields.io/badge/runs%20on-Apple%20Silicon%20(MPS)-black?logo=apple&logoColor=white">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue"></a>
</p>

https://github.com/user-attachments/assets/6c1332b6-ffd8-4770-83f5-aae58ec543e4

Children's speech is one of the hardest ASR domains: small vocal tracts, unstable pronunciation, scarce training data. The 2026 [DrivenData children's speech recognition challenge](https://github.com/drivendataorg/on-top-of-pasketti) produced the strongest public work in this space, but the winners' fine-tuned weights won't be released until **Fall 2026**. This project asks whether the winning pipeline can be stood up today, locally and privately, so the winning weights become a drop-in upgrade the day they ship. It can. Both top word-track winners run the same open inference engine, Alibaba's [`qwen-asr`](https://pypi.org/project/qwen-asr/) toolkit around Qwen3-ASR-1.7B. This repo runs that code path with the public base checkpoint.

## Try it with your coding agent

Clone the repo, open it in Claude Code or any coding agent, and paste:

```text
Walk me through this repo in 10 minutes. Show real output, not summaries.
1. Read README.md and demo.py. In 5 sentences: which model runs, on what device, and what changes
   when the winners' weights are released.
2. Tell me first, then run `uv sync`, `uv run hf download Qwen/Qwen3-ASR-1.7B` (4.7 GB) and
   `python3 scripts/fetch_samples.py`. Then run `uv run python demo.py samples/`.
3. Compare every transcript with samples/references.txt and list each difference.
4. Read results/wer.json and tell me which ages have the highest error and why that number is rough.
Don't run eval_wer.py (about 20 minutes). Don't commit, push, or add audio to the repo.
```

<details>
<summary>A prompt for product managers</summary>

```text
Explain this repository to me like a product manager, no code, under 300 words: what it does with
children's speech, what the numbers show and what they do not, why the winners' weights matter,
and what you would still worry about before using this in a product for children.
End with three questions to ask a team that wants to deploy speech recognition for kids.
```
</details>

## Results

`demo.py` on seven child speakers (ages 6 to 11) from the open [speechocean762](https://huggingface.co/datasets/mispeech/speechocean762) corpus, on an Apple M3 (MPS):

| Clip | System transcript | Reference |
|---|---|---|
| age 6, f | Billy likes blue. | BILLY LIKES BLUE |
| age 6, m | Mark is going to see elephant. | MARK IS GOING TO SEE ELEPHANT |
| age 7, f | Pity likes **the** blue balloon. | PITY LIKES **A** BLUE BALLON |
| age 7, m | **Lily** is going to see monkey. | **LILLY** IS GOING TO SEE MONKEY |
| age 8, m | **Jimmy** can paint the pig. | **JAYME** CAN PAINT THE PIG |
| age 9, m | That was but the beginning. | THAT WAS BUT THE BEGINNING |
| age 11, m | We don't want to carry it **to** far. | WE DON'T WANT TO CARRY IT **TOO** FAR |

Only proper-name and homophone slips. Steady-state inference is about 4 to 6 s per clip on MPS (0.3 to 0.7 s for sub-second utterances). Model load is about 10 to 15 s warm. This table checks that the pipeline runs on short, read speech.

For a number, `eval_wer.py` takes the first four utterances of each of the 48 child speakers (ages 6 to 11) in the speechocean762 test split: 192 clips, 910 reference words. It scores the base model with `jiwer` after the Whisper English text normalizer. Results committed 12 December 2026.

| Age | 6 | 7 | 8 | 9 | 10 | 11 | All |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Clips | 48 | 48 | 24 | 32 | 16 | 24 | 192 |
| WER | 21% | 30% | 12% | 14% | 3% | 4% | **15.3%** |

- **15.3% WER overall, and 59% of clips transcribed exactly.**
- **The error is mostly in the youngest speakers.** Ages 6 and 7 are at 21% and 30%, ages 10 and 11 at 3% and 4%.
- **The number looks worse than the model is.** The reference is the sentence the child was asked to read, not what the child said. Names count as errors when the spelling differs (Lilly and Lily, Lynda and Linda). And the speakers are Mandarin-speaking children reading English.

<sub>192 clips from one corpus of read speech, with small groups per age: treat it as a rough baseline. Per-clip output: [results/wer_utterances.tsv](results/wer_utterances.tsv). Summary: [results/wer.json](results/wer.json).</sub>

## What happened

| Step | |
|---|---|
| **1. The pipeline** | Pinned environment from the 1st-place lockfile (`torch 2.9.1`, `transformers 4.57.6`, `librosa 0.11.0`). It resolves on macOS arm64. |
| **2. The demo** | `demo.py` transcribes seven open-corpus child clips with the base model, on-device. The table above is its output. |
| **3. The number** | `eval_wer.py` scores 192 clips from 48 speakers: 15.3% WER, mostly from ages 6 and 7. |
| **4. The swap** | When the official fine-tuned checkpoints land (Fall 2026), the upgrade is one line: point `MODEL_ID` at the released weights. Same loader, same pipeline. |

## How it works

```mermaid
flowchart LR
    A[Audio folder<br>wav, mp3, flac] --> Q[qwen-asr<br>16 kHz mono, chunking,<br>greedy decode]
    M[(Qwen3-ASR-1.7B<br>MODEL_ID in demo.py)] --> Q
    Q -- bf16 on MPS,<br>CPU fallback --> T[Transcripts]
```

- [`demo.py`](demo.py) (about 45 lines, no configs) drives `Qwen3ASRModel` from the `qwen-asr` package. Both winning teams vendor the same engine, and the official competition runtime pins it.
- The toolkit handles resampling to 16 kHz mono, chunking, and decoding (greedy, `language="English"` forces text-only output). The winners' reports converge on this configuration.
- Dependency pins come from the 1st-place solution's lockfile. Inference is bf16 on Metal (MPS), with CPU fallback.
- Audio is processed entirely on-device. `samples/` and `data/` are gitignored, so **no children's audio ever enters this repository**.

## Run it

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/). No API key:

```bash
git clone https://github.com/vali-mohammadi/smol-talk-poc && cd smol-talk-poc
uv sync                                   # Python 3.12 venv, pinned deps
uv run hf download Qwen/Qwen3-ASR-1.7B    # one-time ~4.7 GB
python3 scripts/fetch_samples.py          # 7 open-corpus child clips into samples/
uv run python demo.py samples/            # filename, transcript, seconds
```

Or drop your own `.wav`, `.mp3` or `.flac` files into `samples/`. To measure word error rate again (about 20 minutes on an M3; the test split is a one-time download of about 310 MB):

```bash
uv run --with jiwer --with whisper-normalizer --with pandas --with pyarrow python eval_wer.py
```

## Known gaps

- **Base weights, not the winners' fine-tuned weights.** Expect baseline quality, not the winning WER.
- **A rough baseline.** 192 clips from one corpus of read speech, with small groups per age (16 to 48 clips).
- **Mandarin-speaking children reading English.** The speakers are not a general sample of children, and the reference is the prompt sentence, not what was said.
- **A few clips fail badly.** One six year old's sentence came back partly in Chinese characters.
- **Apple M3 only.** Inference was run on MPS on an M3 with 16 GB. `demo.py` warns that the CPU fallback is slow. vLLM and flash-attn are not installed, because they have no macOS wheels.
- **Cold runs are slow.** Right after the weight download, one run took 52 s to load and 89 s for the first clip.

Running it on your own clips or another machine? [Open an issue](https://github.com/vali-mohammadi/smol-talk-poc/issues/new/choose).

<details>
<summary>Repo layout and process</summary>

| Path | Contents |
|---|---|
| [`demo.py`](demo.py) | Transcribe a folder of clips |
| [`eval_wer.py`](eval_wer.py) | Word error rate on the speechocean762 child speakers |
| [`scripts/fetch_samples.py`](scripts/fetch_samples.py) | Fetch 7 child clips into `samples/` (standard library only) |
| [`results/`](results/) | `wer.json` and `wer_utterances.tsv` |
| [`CLAUDE.md`](CLAUDE.md) | Project constraints, setup and gotchas |

The build was run as a mapped decision process. Every research finding, trade-off and approval is a closed ticket with its reasoning: see the [project map](https://github.com/vali-mohammadi/smol-talk-poc/issues/1) and the `research/*` branches for the winner-by-winner analysis.
</details>

## Follow Agent Deployed

Agent Deployed simulates one piece of a real company, then solves its problem with AI agents.

<p>
  <a href="https://www.youtube.com/@AgentDeployed"><img alt="YouTube" src="https://img.shields.io/badge/YouTube-Agent%20Deployed-FF0000?logo=youtube&logoColor=white"></a>
  <a href="https://www.instagram.com/agentdeployed/"><img alt="Instagram" src="https://img.shields.io/badge/Instagram-Agent%20Deployed-E4405F?logo=instagram&logoColor=white"></a>
  <a href="https://www.linkedin.com/in/vali-mohammadi/"><img alt="LinkedIn" src="https://img.shields.io/badge/LinkedIn-Vali%20Mohammadi-0A66C2?logo=data:image/svg%2bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCI%2BPHBhdGggZmlsbD0id2hpdGUiIGQ9Ik0yMC40NDcgMjAuNDUyaC0zLjU1NHYtNS41NjljMC0xLjMyOC0uMDI3LTMuMDM3LTEuODUyLTMuMDM3LTEuODUzIDAtMi4xMzYgMS40NDUtMi4xMzYgMi45Mzl2NS42NjdIOS4zNTFWOWgzLjQxNHYxLjU2MWguMDQ2Yy40NzctLjkgMS42MzctMS44NSAzLjM3LTEuODUgMy42MDEgMCA0LjI2NyAyLjM3IDQuMjY3IDUuNDU1djYuMjg2ek01LjMzNyA3LjQzM2MtMS4xNDQgMC0yLjA2My0uOTI2LTIuMDYzLTIuMDY1IDAtMS4xMzguOTItMi4wNjMgMi4wNjMtMi4wNjMgMS4xNCAwIDIuMDY0LjkyNSAyLjA2NCAyLjA2MyAwIDEuMTM5LS45MjUgMi4wNjUtMi4wNjQgMi4wNjV6bTEuNzgyIDEzLjAxOUgzLjU1NVY5aDMuNTY0djExLjQ1MnpNMjIuMjI1IDBIMS43NzFDLjc5MiAwIDAgLjc3NCAwIDEuNzI5djIwLjU0MkMwIDIzLjIyNy43OTIgMjQgMS43NzEgMjRoMjAuNDUxQzIzLjIgMjQgMjQgMjMuMjI3IDI0IDIyLjI3MVYxLjcyOUMyNCAuNzc0IDIzLjIgMCAyMi4yMjIgMGguMDAzeiIvPjwvc3ZnPg%3D%3D"></a>
</p>

## Licence

Code: MIT. See [LICENSE](LICENSE). To cite this work, use [CITATION.cff](CITATION.cff).

Built on [DrivenData](https://github.com/drivendataorg/on-top-of-pasketti) and the word-track winning teams, whose open solutions this builds on; [Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) (Apache-2.0) and the `qwen-asr` toolkit; and [speechocean762](https://huggingface.co/datasets/mispeech/speechocean762) (Apache-2.0) for openly licensed child-speech test data.
