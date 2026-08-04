# Word-track 2nd Place — inference-path analysis

Resolves issue #3. Source analyzed: `upstream/on-top-of-pasketti/word-track/2nd Place/` (README.md, `qwen_asr/`, `csrw/`, `reports/DrivenData-Competition-Winner-Documentation.pdf`).

## Verdict: EASY

Adapting this solution into a single `demo.py` running base `Qwen/Qwen3-ASR-1.7B` on an Apple M3 (16 GB, no CUDA) is **easy**. The repo vendors Alibaba's official standalone `qwen_asr` inference package, which already documents `Qwen/Qwen3-ASR-1.7B` as its example checkpoint, loads models via plain `AutoModel.from_pretrained`, and handles all audio normalization internally. The competition harness (`csrw/`) can be bypassed entirely.

## What the solution is

- Author "sunday" (report §1–3): **full fine-tune** (no LoRA) of `Qwen/Qwen3-ASR-1.7B` on competition data only, with spec-aug and background-noise augmentation; ensemble via **model soup** (plain averaging of full `safetensors` weights across checkpoints; best submission = soup of 18 models).
- Training env: Ubuntu 22.04, RTX 4090 24 GB, Python 3.12. Competition inference: ~118 min on the DrivenData A100 runtime.
- Report §12 ("Simplifications for Faster Inference"): *use only 1 model without ensemble, use beam size 1 not 2* — the author himself says single-model greedy decoding is nearly as good. Ideal for the POC.

## Code layout

| Dir | What it is | Competition entanglement |
|---|---|---|
| `qwen_asr/` | Vendored copy of Alibaba's official Qwen3-ASR inference package (Apache-2.0, "Copyright 2026 The Alibaba Qwen team"). Transformers backend + optional vLLM backend + Gradio demo CLIs. Forced-aligner support commented out. | **None** — fully standalone |
| `csrw/` | Competitor's own train/predict harness: `sft.py` (2,366 lines), `util.py` (global argparse, ~210 args), `main.py` (DrivenData submission entry), `train.ipynb`, `gen_submit.sh`, `setup.sh` | Moderate (paths, submission format) |

## 1. Inference entry points

**Competition path** (what ran on DrivenData):
1. `gen_submit.sh <model_name>` packs `main.py`, the `csrw/*.py` files, `qwen_asr/`, and the checkpoint dir into `submission.zip`.
2. `csrw/main.py` — the runtime entry. Symlinks `submission_format.jsonl` / `utterance_metadata.jsonl` / `audio/` into `csrw/data/csrw/`, then shells out:
   `python sft.py -m predict -data_type test -ds csrw -model_name CSRW_... -restore -do_test -temp 1 -n_beam 2 -max_gen_len 144 -test_ds_cls QWASRIterDataset -vbs 124 ...`
3. In `sft.py`: `predict()` → `load_model_for_predict()` (line ~1415) → `eval_csr()` (line ~1890): DataLoader over `QWASRIterDataset` → `model.generate(...)` → `processor.batch_decode(...)` → merge per-utterance chunk texts → `submission.jsonl`.

**Clean path** (what the POC should use):
- `qwen_asr.Qwen3ASRModel.from_pretrained(<ckpt-or-hub-id>)` then `.transcribe(audio, language="English")` — public API in `qwen_asr/inference/qwen3_asr.py`.
- `qwen_asr/cli/demo.py` is a ready Gradio demo whose own usage example is `qwen-asr-demo --asr-checkpoint Qwen/Qwen3-ASR-1.7B`. Also `demo_streaming.py` and `serve.py`.

## 2. Model loading — can base weights be swapped in? Yes, cleanly.

- `load_model_for_predict` for `qw3asr` models does `Qwen3ASRModel.from_pretrained(model_id, torch_dtype=..., device_map='cuda'|None)` where `model_id` is `../data/{model_name}_KF{kfid}/checkpoint-N`.
- The fine-tune was **full-weight** (train notebook: `BACKBONE="Qwen/Qwen3-ASR-1.7B"`, no `-use_lora`), and the model soup averages full `adapter-free safetensors` — so a checkpoint dir is just a full HF-format model directory **in the same format as the hub repo**. Passing `Qwen/Qwen3-ASR-1.7B` instead of a local checkpoint dir is a drop-in swap; no surgery needed.
- Inside `Qwen3ASRModel.from_pretrained`: `AutoModel.from_pretrained(...)` + `AutoProcessor.from_pretrained(..., fix_mistral_regex=True)`, after registering the vendored `Qwen3ASRConfig` / `Qwen3ASRForConditionalGeneration` / `Qwen3ASRProcessor` with the Auto classes for model type `qwen3_asr`.
- Two minor wrinkles (both avoidable by using the `qwen_asr` API directly):
  - `sft.py -restore` expects `args.json` inside the checkpoint dir (`util.restore_args` fills `sr` / `max_sec` / `ppt` from it). Without a trained checkpoint, run without `-restore` (then `ckpt_dir = args.backbone`) and pass `-sr 16000 -max_sec 45` explicitly — or skip `sft.py` altogether.
  - `sft.py` also calls `util.patch_outer_forward(model)` (training-time mixup routing through `model.thinker.forward`); irrelevant for the clean path.

## 3. Inference-only dependencies

`csrw/requirements.txt` pins (inference-relevant subset): `librosa==0.11.0`, `pandas==2.3.3` — plus training-only pins (`peft==0.18.1`, `albumentations`, `audiomentations`, `jiwer`, `tensorboard`, `onnxruntime`, `pandarallel`). **Neither torch nor transformers is pinned anywhere**; on the winner's box they came transitively from `setup.sh`: `pip install vllm==0.14.1` plus a local wheel `flash_attn-2.8.3+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl` → implies torch ~2.9 / CUDA 12 / Python 3.12 / Linux x86_64.

Minimal inference set for the POC (all resolve on macOS/arm64):

| Package | Note |
|---|---|
| `torch` (≥2.6 arm64 wheel) | MPS backend; no CUDA needed |
| `transformers` | **No pin upstream.** The vendored modeling file uses recent internals (`transformers.masking_utils.create_causal_mask`, `modeling_layers.GradientCheckpointingLayer`, `utils.generic.check_model_inputs`, `integrations.use_kernel_forward_from_hub`) → needs a late-2025-era release (~4.56+) |
| `librosa==0.11.0` | pure-python + soxr; fine on arm64 |
| `soundfile` | used by `qwen_asr` audio loading (flac/wav) |
| `numpy` | — |
| `gradio` (optional) | only for `cli/demo.py` |

**Not needed / won't install on macOS**: `vllm==0.14.1` and `flash-attn` (Linux/CUDA only). Both are already optional in the code — the vLLM backend import in `qwen_asr/inference/qwen3_asr.py` is wrapped in `try/except`, and flash-attention is only requested via the `-use_flash2` flag (off in the winning submission: `use_flash2 = ''` in `main.py`).

Compatibility watch-item: `AutoConfig.register("qwen3_asr", ...)` at import time will raise if the installed transformers ever ships native `qwen3_asr` support. Mitigation: pin transformers to a known-good version or wrap the three `register` calls in `try/except ValueError`.

Memory: 1.7B params ≈ 3.4 GB bf16 / 6.8 GB fp32 — fits a 16 GB M3 either way (fp16/bf16 recommended on MPS).

## 4. Input format and decoding parameters

**Audio in:**
- 16 kHz, mono, float32 in [-1, 1] (`SAMPLE_RATE = 16000` in `qwen_asr/inference/utils.py`; competition harness: `librosa.load(path, sr=16000, mono=True)`).
- Competition files are `.flac`; `qwen_asr.normalize_audio_input` accepts a file path (any libsndfile/librosa-readable format), URL, base64, or `(np.ndarray, sr)` tuple, and does mono-downmix + resample-to-16k + peak-normalize itself — so the demo can accept arbitrary wav/flac/mp3.
- Long audio: competition harness splits at 45 s (`max_sec=45`, fixed-stride, per-chunk transcripts joined with `""`); `qwen_asr.transcribe` splits at low-energy boundaries with a 1200 s default cap. Children's-speech utterances are short, so mostly moot.

**Prompt** (identical shape in both paths): chat template over `[{system: ""}, {user: [audio]}]` with generation prompt, then the string `language English<asr_text>` appended — this forces text-only English output (no language-detection preamble). System prompt / context is the empty string (`ppt_csrw = """"""`).

**Decoding (winning submission, `main.py` → `eval_csr`):**
- `do_sample=False`, `num_beams=2`, `temperature=1` (inert under greedy/beam), `max_new_tokens=144`, `early_stopping=True`, `use_cache=True`, `pad_token_id=eos`, left padding, batch size 124 (A100).
- `qwen_asr` package default: plain greedy, `max_new_tokens=512`.
- Report §12 endorses `num_beams=1`, single model → recommended POC settings: greedy, `max_new_tokens≈144`, batch size 1–4.

**Output post-processing:** `parse_asr_output` strips the `language X<asr_text>` scaffold and returns `(language, text)`.

## 5. Entanglement with competition/DrivenData infra

- `qwen_asr/`: **zero**. It is the official upstream package dropped in as a folder; only requirement is having its parent dir on `PYTHONPATH` (it self-imports as `qwen_asr.*`).
- `csrw/`: moderate but **inference logic is not where the entanglement lives**. Entangled bits: hardcoded `../data/...` relative paths with `os.chdir` at import, `submission_format.jsonl`/`utterance_metadata.jsonl` inputs, pickle dump outputs, model-name-string dispatch (`'qw3asr' in args.model_name`), a ~210-argument global argparse, and the DrivenData `submission/submission.jsonl` layout in `main.py`. The actual per-batch inference is ~40 lines (collate in `QWASRMix._collate` + `model.generate` + `batch_decode`) and is fully reproduced by `qwen_asr.transcribe`.

## Recommended demo.py shape

```python
import sys, torch
sys.path.insert(0, "<path containing qwen_asr/>")
from qwen_asr import Qwen3ASRModel

device = "mps" if torch.backends.mps.is_available() else "cpu"
model = Qwen3ASRModel.from_pretrained(
    "Qwen/Qwen3-ASR-1.7B",
    torch_dtype=torch.float16 if device == "mps" else torch.float32,
    max_new_tokens=144,
)
model.model.to(device)  # wrapper reads device from the module

results = model.transcribe("sample.flac", language="English")
print(results[0].text)
```

Risks (all low): transformers-version window for the vendored modeling internals (test one pinned version); possible MPS op gaps in `generate` (fallback: CPU fp32, feasible for 1.7B); base-model transcription conventions (casing/punctuation) will differ from the fine-tuned soup, so accuracy on children's speech will be noticeably below the winner's — expected and acceptable for an inference-only POC.

## Comparison hooks for other tickets

- Entry point granularity: package API (`Qwen3ASRModel.transcribe`) — cleanest of the harness styles seen so far.
- Weights: fine-tuned soup not released; base hub id is a verified drop-in (same directory format, full fine-tune, no adapters).
- GPU-only deps: vllm + flash-attn, both optional and cleanly skippable.
