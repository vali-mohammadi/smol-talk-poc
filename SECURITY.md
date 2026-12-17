# Security

## Audio

This project processes audio on your device only. Do not commit audio or paste it into an issue, and especially not children's speech. `samples/` and `data/` are git-ignored for this reason.

## Reporting a problem

Report security problems privately through a [GitHub security advisory](https://github.com/vali-mohammadi/smol-talk-poc/security/advisories/new). If that is not available to you, open an issue that says you have a security report, without the details, and you will be contacted.

## Scope

This is a proof of concept, not a hardened service. It downloads the Qwen3-ASR-1.7B weights and the speechocean762 test split from Hugging Face. Dependencies are pinned in `pyproject.toml` and `uv.lock`.
