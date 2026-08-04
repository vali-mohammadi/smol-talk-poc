#!/usr/bin/env python3
"""Transcribe a folder of audio clips with the pasketti winners' inference path.

Usage: python demo.py [folder]   (default: ./samples/)

Runs the base Qwen/Qwen3-ASR-1.7B — the winners' fine-tuned weights are not
public until Fall 2026, so expect baseline quality, not the winning WER.
"""
import sys
import time
from pathlib import Path

import torch
from transformers.utils import logging as hf_logging
from qwen_asr import Qwen3ASRModel

hf_logging.set_verbosity_error()

MODEL_ID = "Qwen/Qwen3-ASR-1.7B"
AUDIO_EXTS = {".wav", ".mp3", ".flac"}


def main() -> int:
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "samples")
    clips = sorted(p for p in folder.glob("*") if p.suffix.lower() in AUDIO_EXTS)
    if not clips:
        print(f"No .wav/.mp3/.flac files found in {folder}/ — add audio clips and rerun.")
        return 1

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "cpu":
        print("warning: no MPS GPU detected, running on CPU — this will be slow")

    print(f"Loading {MODEL_ID} on {device} …", flush=True)
    t0 = time.perf_counter()
    model = Qwen3ASRModel.from_pretrained(MODEL_ID, dtype=torch.bfloat16, max_new_tokens=300)
    model.model.to(device)
    print(f"Model ready in {time.perf_counter() - t0:.1f}s\n", flush=True)

    for clip in clips:
        t0 = time.perf_counter()
        # qwen_asr resamples to 16 kHz mono itself; language="English" forces text-only output
        result = model.transcribe(str(clip), language="English")[0]
        elapsed = time.perf_counter() - t0
        print(f"{clip.name}  →  {result.text}  ({elapsed:.2f}s)", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
