# Word-track 1st Place — inference-path analysis

Ticket: #2 · Source analyzed: `upstream/on-top-of-pasketti/word-track/1st Place/` (winner: Kotaro Watanabe, "on-top-of-pasketti" repo). Goal: assess adapting the inference path into a single `demo.py` running the **base** `Qwen/Qwen3-ASR-1.7B` on an Apple M3 / 16 GB / MPS-or-CPU machine (winners' fine-tuned weights are not released).

**Verdict up front: EASY** (details in §8).

---

## 1. Repo layout and what each part is for

| Path | Role | Needed for inference demo? |
|---|---|---|
| `csrc/` | Shared lib: text normalization (Whisper `EnglishTextNormalizer`), WER metric, manifest IO | Only `normalize.py`/`metric.py` (optional, for display normalization) |
| `csrc_prep/` | Dataset prep (flac→mp3, forced alignment, concat) | No |
| `csrc_parakeet/` | Parakeet fine-tuning + prediction — **training-time data filtering only** | No |
| `csrc_qwen/` | Qwen LoRA fine-tuning, adapter/model averaging, `predict_val.py` (vLLM), and a vendored `qwen_asr/` toolkit | Only the vendored `qwen_asr/` package |
| `runtime/` | Competition submission: `src/main.py` + a **second identical copy** of `qwen_asr/` + `pack_submission.sh` | `qwen_asr/` is the piece to reuse |
| `reports/` | 5-page winner documentation PDF | Read, summarized below |

`runtime/src/qwen_asr` and `csrc_qwen/src/csrc_qwen/qwen_asr` are byte-identical (verified with `diff -rq`). It is a vendored copy of Alibaba's official Qwen3-ASR toolkit (Apache-2.0, "Copyright 2026 The Alibaba Qwen team"): a self-contained `transformers` backend (`modeling_qwen3_asr.py`, `processing_qwen3_asr.py`, `configuration_qwen3_asr.py`), an optional vLLM backend, and an inference wrapper `Qwen3ASRModel`.

## 2. Inference entry points

There are three, from most to least competition-entangled:

1. **`runtime/src/main.py`** — the official submission entry. Reads `data/utterance_metadata.jsonl` (fields: `utterance_id`, `audio_path`, `audio_duration_sec`), transcribes, applies `normalize_orthographic`, writes `submission/submission.jsonl` keyed by `data/submission_format.jsonl`. **Caveat: it imports `lib.config` and `lib.model`, which are missing from the repo** — the generic Python `.gitignore` `lib/` rule (plus explicit ignores for `runtime/src/config.yaml` and `runtime/src/model`) swallowed them. `pack_submission.sh` shows `lib/csrc` was populated at pack time, but `lib/config.py` (a small pydantic `Config`) and `lib/model.py` (`ASRModel`/`load_model` dispatcher over qwen/parakeet) never made it into git. They are thin glue (~tens of lines) and trivially re-implementable; the real engine is fully present.
2. **`csrc_qwen/src/csrc_qwen/predict_val.py`** — validation-set predictor. Clean CLI (typer), but hard-wired to the **vLLM backend** (`Qwen3ASRModel.LLM(...)`) — not usable on macOS.
3. **`qwen_asr.inference.qwen3_asr.Qwen3ASRModel`** — the actual engine, competition-agnostic. This is the entry point to use:

```python
from qwen_asr.inference.qwen3_asr import Qwen3ASRModel
asr = Qwen3ASRModel.from_pretrained("Qwen/Qwen3-ASR-1.7B", max_inference_batch_size=4)
results = asr.transcribe(audio=["clip.wav"], language="English")
print(results[0].text)
```

## 3. Model loading — can the checkpoint be swapped for base Qwen/Qwen3-ASR-1.7B?

**Yes, cleanly.** Loading is a plain `AutoModel.from_pretrained(name_or_path)` + `AutoProcessor.from_pretrained(name_or_path, fix_mistral_regex=True)` (`qwen3_asr.py::from_pretrained`). At import time the vendored classes are registered into the Auto* machinery:

```python
AutoConfig.register("qwen3_asr", Qwen3ASRConfig)
AutoModel.register(Qwen3ASRConfig, Qwen3ASRForConditionalGeneration)
AutoProcessor.register(Qwen3ASRConfig, Qwen3ASRProcessor)
```

so any HF repo id or local dir with `model_type: qwen3_asr` works — no `trust_remote_code`, no hardcoded paths. Evidence the base model goes through the identical path: `merge_adapter.py` loads `qwen/Qwen3-ASR-1.7B` itself via `AutoModel.from_pretrained(...)`, and the training configs set `model_name_or_path: "qwen/Qwen3-ASR-1.7B"`. The winner's checkpoint is base-plus-merged-LoRA with an **unchanged architecture/config**, so base weights are a drop-in — just pass `"Qwen/Qwen3-ASR-1.7B"` (or a local snapshot dir) as `name_or_path`. Expect base-model accuracy on children's speech to match the "no finetuning"-tier rows of the README score table (fine-tuned public WER was 0.1885–0.1977).

Attention: the model class supports `sdpa` (default), `flash_attention_2`, and eager. flash-attn is only forced in `finetune.py`; inference `from_pretrained` uses the default → SDPA, which works on MPS/CPU. Suggested Mac kwargs: `torch_dtype=torch.bfloat16` (M3 supports bf16 on MPS; fall back `float32` on CPU), then `.to("mps")`.

Note: `generate()` is a custom override returning `thinker_result` with `.sequences` (it calls the inner thinker with `return_dict_in_generate=True`); the wrapper already decodes `text_ids.sequences[:, input_len:]` — nothing to change.

## 4. Inference-only dependencies and macOS/arm64 viability

From `csrc_qwen/pyproject.toml` + `uv.lock` (workspace, Python `==3.12.*`):

| Package | Pin (lock) | Needed for demo | macOS arm64 wheel in lock? |
|---|---|---|---|
| torch | 2.9.1 | yes | yes (`cp312-none-macosx_11_0_arm64`) |
| transformers | 4.57.6 (`>=4.57.6`) | yes | pure-python |
| librosa | 0.11.0 | yes (audio load/resample) | pure-python |
| soundfile | 0.13.1 | yes (via librosa/utils) | yes |
| numpy | 2.2.6 (`<2.3`) | yes | yes |
| accelerate | 1.13.0 | harmless | pure-python |
| peft | 0.18.1 | **no** (no adapter to merge) | pure-python |
| bitsandbytes | 0.49.2 | **no** (QLoRA training only) | yes (unexpectedly) |
| nagisa | 0.2.11 | **no** (JP tokenization, aligner-side) | — |
| vllm | 0.14.0 (extra `vllm`) | **no** | **none — Linux only** |
| flash-attn | 2.8.3 (extra `flash-attn`) | **no** | **no wheels at all (source, CUDA)** |

Resolution verdict: the core inference set (torch/transformers/librosa/soundfile/numpy) **resolves fine on macOS arm64** — every one has an arm64 or pure-python wheel already in the lock. The two things that cannot install on a Mac (vLLM, flash-attn) are both *optional extras* and both avoidable: use the transformers backend (`from_pretrained`), not `Qwen3ASRModel.LLM`. The vLLM import in `qwen3_asr.py` is inside `try/except: pass`, and the forced-aligner import is `try/except ImportError`, so the module imports cleanly without them. Memory: 1.7 B params @ bf16 ≈ 3.4 GB — comfortable on 16 GB.

For the demo, don't reuse their uv workspace (it drags NeMo/wandb/lightning); a fresh env with ~5 packages suffices.

## 5. Input format and decoding parameters

Input handling (`qwen_asr/inference/utils.py`) is generous:

- **Accepted inputs**: file path (anything librosa/soundfile can decode — wav, flac, mp3, ...), http(s) URL, base64 data-URL, or `(np.ndarray, sr)` tuple.
- **Canonical form**: everything is converted to **mono, 16 kHz, float32 in [-1, 1]** (`SAMPLE_RATE = 16000`); multichannel is mean-downmixed, any sample rate is resampled via librosa, out-of-range/int-scaled audio is peak-normalized. The processor is a `WhisperFeatureExtractor` at `sampling_rate: 16000`.
- **Length limits**: chunks audio > `MAX_ASR_INPUT_SECONDS = 1200` s at low-energy boundaries; zero-pads anything under `MIN_ASR_INPUT_SECONDS = 0.5` s. (Competition clips are short utterances; the winner's mp3s came from `csrc_prep/flac_to_mp3.py`.)

Decoding (submission config `runtime/configs/qwen_config.yaml` + wrapper defaults):

- `language: "English"` — forces the prompt suffix `language English<asr_text>`, making the model emit transcription text only (no language-detection preamble).
- `max_new_tokens: 300` (wrapper default 512; vLLM default 4096).
- **Greedy decoding** — vLLM path pins `temperature 0.0`; transformers path passes only `max_new_tokens`, i.e. default greedy.
- Batch: outer `batch_size 64` / inner `max_inference_batch_size 32` on an RTX 5090; on MPS use 1–4.
- Prompt shape: chat template with empty system context + one audio segment per request.
- Post-processing: `parse_asr_output` strips the `language X<asr_text>` frame and runs `detect_and_fix_repetitions` (collapses >20 char/pattern repeats — a cheap hallucination guard worth keeping); the submission additionally applies `normalize_orthographic` = Whisper's `EnglishTextNormalizer` (from `transformers`), which matches competition scoring but lowercases/strips punctuation — make it optional in a demo.

## 6. Ensemble? What is the minimal single-model path?

**Not a runtime ensemble.** Confirmed by both code and the report PDF (§12: "The solution is already fairly lightweight, consisting of a single Qwen-3-ASR-1.7b with vLLM"). The pieces fit together as:

- **Parakeet is training-time only**: fine-tuned Parakeet predictions provide per-age-bucket WER/CER scores used to *filter the training data* (`csrc/filters.py`) for the Qwen LoRA runs. Parakeet never runs at inference.
- The "ensemble" is **weight averaging**, collapsed to single-model cost before inference: LoRA checkpoint averaging (`average_adapters.py`) → merge into base (`merge_adapter.py`) → element-wise full-model averaging of 4 experiment variants (`average_models.py`) → one merged model dir (`qwen_exp022_023_025_026_model_avg`).
- The submission serves that single merged model via **vLLM**; the transformers backend is the equivalent single-model path.

**Minimal single-model path for the POC**: vendored `qwen_asr` package + `Qwen3ASRModel.from_pretrained("Qwen/Qwen3-ASR-1.7B")` + `transcribe(audio=[...], language="English")`. Roughly 10 lines of user code on top of the vendored package.

## 7. Entanglement with competition/DrivenData infra

Low, and cleanly layered:

- **Entangled (skip)**: `runtime/src/main.py` (DrivenData `data/` layout, `submission_format.jsonl`, smoke-test heuristic, duration-sorted manifest), `pack_submission.sh`, the external `childrens-speech-recognition-runtime` harness it expects, and the missing gitignored `lib/config.py`/`lib/model.py` glue (§2).
- **Clean (reuse)**: the entire `qwen_asr/` package — zero competition imports, standard HF API, optional deps guarded; `csrc/normalize.py` is a 10-line wrapper over transformers' own English normalizer.
- The winners' fine-tuned `model.tar` referenced in the PDF is not in the repo — irrelevant since we target base weights.

## 8. Adaptation-difficulty verdict: **EASY**

Rationale: the inference engine is a self-contained, vendor-provided library with a two-call API; base-weight swap is a string change; all required deps have macOS arm64 wheels; the CUDA-only pieces (vLLM, flash-attn) are optional extras the transformers backend never touches. The only "work" is (a) copying `runtime/src/qwen_asr/` into the POC, (b) writing ~30–60 lines of `demo.py`, (c) `device="mps"`/bf16 handling and small batch size.

Concrete `demo.py` recipe:

1. Copy `runtime/src/qwen_asr/` (drop `core/vllm_backend/` and `inference/qwen3_forced_aligner.py` if desired — both optional).
2. Env: python 3.12, `torch==2.9.1`, `transformers==4.57.6`, `librosa`, `soundfile`, `numpy<2.3`.
3. Load: `Qwen3ASRModel.from_pretrained("Qwen/Qwen3-ASR-1.7B", torch_dtype=torch.bfloat16, max_inference_batch_size=2)`; move model to `mps` if available else CPU (~3.4 GB download, ~4–5 GB RAM at runtime).
4. Transcribe any wav/flac/mp3 at any sample rate; force `language="English"`; `max_new_tokens≈300`; keep `detect_and_fix_repetitions` (built in), expose raw text and optionally `normalize_orthographic`.

Risks (all minor): MPS bf16 numerics may differ slightly from the CUDA runs (the winners themselves saw ±0.002 WER across environments); first-token latency on MPS for the audio encoder is untested; base (non-fine-tuned) accuracy on children's speech will be markedly worse than the winning 0.1885 WER — expected and acceptable for the POC.
