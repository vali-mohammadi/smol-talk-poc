# Official runtime fallback & Qwen3-ASR-1.7B local feasibility

Resolves ticket #4. Researched 2026-08-04 against the local clone at
`upstream/childrens-speech-recognition-runtime/` and the Hugging Face API
(no weights downloaded).

## TL;DR

- **Fallback path (official runtime repo): GO as a reference, NO-GO as an environment.**
  Its Docker/uv environment is hard-locked to Linux x86_64 + CUDA 12.6 and cannot
  run on an M3 Mac. But its inference-loop pattern, JSONL data format, and
  standalone scoring script (`metric/score.py`) are directly reusable.
- **Local inference of the base model: GO.**
  Use the **`Qwen/Qwen3-ASR-1.7B-hf`** checkpoint (4.09 GB, ungated, Apache-2.0)
  with `transformers>=5.13.0` on PyTorch MPS (bf16), CPU as fallback. Peak RAM
  ~5–6 GB — fits in 16 GB. Expected roughly ~1–3 s per short clip on MPS
  (estimate, unmeasured). No download exceeds the ~5 GB ask-first threshold,
  but flag the ~4 GB pull to the user before it starts.

---

## 1. What the official runtime repo provides

Repo: `drivendataorg/childrens-speech-recognition-runtime`
(local read-only clone: `upstream/childrens-speech-recognition-runtime/`).

### Layout

| Path | What it is | Reusable for our POC? |
|---|---|---|
| `runtime/` | Docker environment spec: `pyproject.toml`, `uv.lock`, `Dockerfile`, `entrypoint.sh`, `apt.txt` | No (see below) — but the dependency pins are informative |
| `examples/word/minimal/` | Fake-model submission skeleton (`main.py` loop) | Yes — the canonical transcribe-loop shape |
| `examples/word/parakeet/` | Real ASR example: NVIDIA Parakeet TDT 0.6B V2 via NeMo | Pattern yes, model stack no (NeMo) |
| `examples/phonetic/{minimal,parakeet-cmudict}/` | Same for the phonetic track (+ CMUdict→IPA) | Not needed (we do the word track) |
| `metric/score.py` | Standalone WER / IPA-CER scorer with competition normalization, runnable via `uv run` | **Yes, as-is** |
| `data-demo/{word,phonetic}/` | 3 demo FLAC clips + manifests in the exact competition format | Yes — format reference + smoke-test audio |
| `justfile`, `entrypoint.sh`, `.github/` | Competition harness (pack zip, run container, smoke tests) | No — pure harness |

### Dependency pins (`runtime/pyproject.toml` + `uv.lock`)

- Python `~=3.11.13`, `torch 2.9.1+cu126` (from the CUDA 12.6 PyTorch index),
  `transformers` **overridden to `>=4.57.6,<4.58`** (locked at **4.57.6**),
  **`qwen-asr[vllm]` 0.0.6**, `vllm 0.14.0`, `nemo_toolkit[asr]>=2.5.0`,
  `librosa 0.11.0`, `soundfile`, `peft`, `tensorflow 2.15.0`.
- The CHANGELOG shows `qwen-asr` was added 2026-02-09 specifically "for
  Qwen3-ASR model support", forcing the transformers upgrade to 4.57.6 —
  i.e. the competition itself standardized on the same model family we plan to use.
- **Hard platform lock:** `tool.uv.environments = ["sys_platform == 'linux' and
  platform_machine == 'x86_64'"]` (vLLM has no aarch64 wheels), and the
  Dockerfile is `FROM nvidia/cuda:12.6.0-runtime-ubuntu22.04`. This environment
  is not installable or buildable on macOS/arm64, full stop.

### The minimal transcribe path it demonstrates

`entrypoint.sh` unzips a submission and runs `uv run src/main.py`. Every example
`main.py` follows the same ~50-line shape:

1. Load a model from a local path (no internet in the runtime).
2. Read `data/utterance_metadata.jsonl` — one JSON object per clip:
   `{"utterance_id", "child_id", "session_id", "audio_path" ("audio/U_xxx.flac"),
   "audio_duration_sec", "age_bucket", "md5_hash", "filesize_bytes"}`.
3. Transcribe each clip (the Parakeet example batches 4 at a time, sorted by
   duration; core call is just `model.transcribe([paths])`).
4. Copy `data/submission_format.jsonl` (`{"utterance_id", "orthographic_text": ""}`),
   fill in `orthographic_text`, write `submission/submission.jsonl`.

Input audio: **FLAC**, very short clips (demo clips are 0.52–1.27 s).
Everything else in the repo (Docker, justfile, smoke tests, network blocking)
is competition harness with no value for an inference-only local POC.

### Verdict on the fallback path

- **As an execution environment: NO-GO** on our hardware (CUDA-only image,
  x86_64-only lockfile, vLLM/NeMo stack).
- **As a reference: GO.** Concretely worth stealing:
  - the manifest → transcribe → `submission.jsonl` loop shape for `demo.py`
    (minus the submission plumbing we don't need),
  - `metric/score.py` for WER with competition-identical normalization if we
    ever want to score the POC,
  - `data-demo/word/` clips as known-good short children's-speech-shaped test
    input formats (FLAC, sub-second).

---

## 2. Qwen3-ASR-1.7B on Hugging Face — verified facts

There are **two published checkpoints** of the same model, and the choice
matters:

### a) `Qwen/Qwen3-ASR-1.7B` (original)

- **Gated: no.** License: Apache-2.0. ~2.0 M downloads.
- Exact file sizes (HF API, `/tree/main`):
  - `model-00001-of-00002.safetensors` — **4,220,320,824 bytes (4.22 GB)**
  - `model-00002-of-00002.safetensors` — **478,200,688 bytes (0.48 GB)**
  - everything else (tokenizer/config) — ~4.5 MB
  - **Total: 4,703,114,308 bytes = 4.70 GB (4.38 GiB)**
- Requires either the **`qwen-asr` package** (v0.0.6, which hard-pins
  `transformers==4.57.6`) or vLLM. Model card quickstart:

  ```python
  import torch
  from qwen_asr import Qwen3ASRModel

  model = Qwen3ASRModel.from_pretrained(
      "Qwen/Qwen3-ASR-1.7B",
      dtype=torch.bfloat16,
      device_map="cuda:0",        # would become "mps" / "cpu" for us
      max_inference_batch_size=32,
      max_new_tokens=256,
  )
  results = model.transcribe(audio="clip.wav", language=None)
  print(results[0].text)
  ```

### b) `Qwen/Qwen3-ASR-1.7B-hf` (transformers-native, recommended)

- **Gated: no.** Published for native `transformers` support
  (added in **transformers v5.13.0**, 2026-06/07).
- Exact file sizes:
  - `model.safetensors` — **4,076,193,080 bytes (4.08 GB)** (single bf16 shard)
  - tokenizer/config — ~11.5 MB
  - **Total: 4,087,646,324 bytes = 4.09 GB**
- Minimal working snippet (from the transformers docs / model card):

  ```python
  from transformers import AutoProcessor, AutoModelForMultimodalLM

  model_id = "Qwen/Qwen3-ASR-1.7B-hf"
  processor = AutoProcessor.from_pretrained(model_id)
  model = AutoModelForMultimodalLM.from_pretrained(model_id, device_map="auto")

  inputs = processor.apply_transcription_request(
      audio="clip.wav",          # path, URL, or (np.ndarray, sr); language="English" optional
  ).to(model.device, model.dtype)

  output_ids = model.generate(**inputs, max_new_tokens=256)
  generated_ids = output_ids[:, inputs["input_ids"].shape[1]:]
  text = processor.decode(generated_ids, return_format="transcription_only")[0]
  ```

  (`Qwen3ASRForConditionalGeneration` is the concrete class; batch inference
  works by passing a list of audios.)

### Model facts relevant to us (from config/preprocessor on the Hub)

- Architecture: `Qwen3ASRForConditionalGeneration` — Whisper-style audio
  encoder (24 layers, 128 mel bins) + Qwen3 1.7B-class decoder
  (28 layers, hidden 2048, vocab 151936).
- **Expected sampling rate: 16,000 Hz** (`sampling_rate: 16000`,
  Whisper-style features: n_fft 400, hop 160, 30 s chunk, `min_length` 8000
  samples = 0.5 s — so sub-second children's clips are fine, and short clips
  are *not* padded to a full 30 s window in the -hf extractor).
- Native dtype: **bfloat16**. Generation is greedy
  (`do_sample: false`, temperature ~0) — deterministic transcription.
- English is a supported language (30 languages + dialects).
- The 5 GB rule: **no single file exceeds 5 GB** (largest is 4.22 GB original /
  4.08 GB -hf), and each repo's total is also under 5 GB. Strictly no mandatory
  ask — but it is close enough that demo.py should print the size and get a nod
  before the first download.

**Recommendation:** use `Qwen/Qwen3-ASR-1.7B-hf` + `transformers>=5.13.0`.
It is 0.6 GB smaller, one file, needs zero extra packages (no `qwen-asr`, no
pinned old transformers, no vLLM), and its processor exposes exactly the
one-call transcription API a minimal `demo.py` wants. Caveat vs the POC brief:
the brief names `Qwen/Qwen3-ASR-1.7B`; the -hf repo is the same weights
repackaged by the same publisher (Qwen), so this is a packaging choice, not a
model substitution — worth one line in the README.

---

## 3. Apple Silicon (M3, 16 GB) feasibility

### Does it run on MPS / CPU?

- The runtime repo's own stack (vLLM backend) is **impossible** on arm64/macOS.
- The **transformers path is plain PyTorch** — no CUDA-only kernels. The
  architecture decomposes into a Whisper-style encoder and a standard Qwen3
  decoder, both of which are long-supported on MPS. `device_map="auto"`
  selects MPS on Apple Silicon automatically.
- **Dtypes:** checkpoint is bf16. MPS supports bfloat16 on macOS 14+ with
  recent torch (2.3+); float16 and float32 also work. If bf16 misbehaves,
  load with `dtype=torch.float16` (or float32 on CPU) — and
  `PYTORCH_ENABLE_MPS_FALLBACK=1` covers any stray unsupported op.
- **Known issues found:** no MPS-specific issues in `QwenLM/Qwen3-ASR` or
  `huggingface/transformers` trackers. One closed transformers bug (#47672,
  encoder-feature dtype cast before `masked_scatter`) was fixed in July 2026 —
  another reason to take a current transformers (>=5.13, ideally latest 5.x).
- The `qwen-asr` package would *probably* also run with `device_map="mps"`,
  but it drags in `gradio`/`flask`/`sox`/`vllm-extra` baggage and pins
  transformers to 4.57.6; there is no reason to prefer it locally.

### Memory

bf16 weights ≈ 4.1 GB + activations/KV cache for sub-30 s audio ≈ 1–2 GB →
**~5–6 GB peak**, comfortable on a 16 GB machine (batch size 1–4).

### Expected speed (estimates, not measured)

- M3 (base) memory bandwidth ≈ 100 GB/s; a 1.7B bf16 decoder streams ~3.4 GB
  per token → theoretical ceiling ~29 tok/s, practical **~10–25 tok/s on MPS**.
- Children's-speech clips are short (the demo data is 0.5–1.3 s) and their
  transcripts are ~5–20 tokens, so per clip: encoder prefill well under a
  second (short clips aren't padded to 30 s) + decode ≈ **roughly 1–3 s per
  clip on MPS**; **CPU ~3–10× slower** (~5–20 s per clip) but functional.
- Corroborating signal: community MLX ports report 3–7× faster-than-real-time
  on M4 Metal for this exact model family; PyTorch-MPS on M3 will be slower
  than MLX but the same order of magnitude for short clips.
- **Escape hatch if MPS underwhelms:** `mlx-community/Qwen3-ASR-1.7B-8bit`
  (2.47 GB) or `-4bit` (1.61 GB) via the MLX ecosystem. Not the primary plan
  (adds a second inference stack), but it exists and is small.

---

## 4. Go/no-go

**(a) Official runtime fallback — GO, narrowly scoped.** Do not attempt to run
or reproduce the runtime environment (CUDA/x86_64-only; NO-GO as an
environment). Do reuse: the `main.py` loop shape, the JSONL manifest/output
format as inspiration for demo output, `metric/score.py` for optional scoring,
and `data-demo/word/*.flac` as format references. This also confirms the
competition itself ran winners on `qwen-asr`/transformers 4.57.6 — our
base-model choice is aligned with the official stack.

**(b) Local feasibility on M3/16 GB — GO.**
Plan of record for `demo.py`:

- `pip install "transformers>=5.13" torch librosa soundfile` (librosa/soundfile
  for loading + resampling to 16 kHz).
- Checkpoint `Qwen/Qwen3-ASR-1.7B-hf` — **4.09 GB download** (under the 5 GB
  bar; still tell the user before pulling).
- `AutoProcessor` + `AutoModelForMultimodalLM`, `device_map="auto"` (MPS),
  bf16 with fp16/fp32 fallback, greedy `generate(max_new_tokens=256)`,
  `processor.decode(..., return_format="transcription_only")`.
- Expect ~1–3 s per short clip on MPS; acceptable for a folder-of-samples POC.
  First real risk checkpoint is an actual smoke run on one clip — if MPS
  throws on an op, drop to CPU (works, just slow), then consider MLX.

## Sources

- `upstream/childrens-speech-recognition-runtime/` — README, `runtime/pyproject.toml`,
  `runtime/uv.lock`, `runtime/Dockerfile`, `runtime/entrypoint.sh`, `CHANGELOG.md`,
  `examples/**/main.py`, `data-demo/word/*`
- HF API: `api/models/Qwen/Qwen3-ASR-1.7B{,-hf}` and `/tree/main?recursive=true`
  (file sizes, gating), raw `config.json` / `preprocessor_config.json` /
  `processor_config.json` / `generation_config.json` / `README.md`
- transformers docs: `model_doc/qwen3_asr` (native support since v5.13.0)
- PyPI: `qwen-asr` 0.0.6 metadata (`transformers==4.57.6` pin), transformers
  release history
- GitHub: `huggingface/transformers` #47672 (closed dtype-cast fix);
  no MPS-specific issues found in `QwenLM/Qwen3-ASR`
- MLX sizes: HF API for `mlx-community/Qwen3-ASR-1.7B-{8bit,4bit}`
