# Decisions

Binding choices, one per line, with the date and commit that introduced them.
Dates are author dates from `git log`. Commit `39d739c` is the lab build;
`6139c65` is the public README cleanup.

| Date | Commit | Decision |
|---|---|---|
| 2026-11-23 | `c6ca42b` | Pin `airllm==4.0.1` and manage the environment with uv (`uv.lock`, `uv sync --frozen`). |
| 2026-11-23 | `8d064c6` | Pin Python 3.14 (`requires-python >=3.14`, `.python-version`) after verifying macOS arm64 wheels. |
| 2026-11-23 | `eb38d8c` | Add `mlx==0.32.4` for darwin, because `import airllm` fails without it on the MLX backend. |
| 2026-11-23 | `39d739c` | Keep the wrapper to functions only (`load_model`, `generate_text`, `train_surface`), with AirLLM owning every seam. |
| 2026-11-23 | `39d739c` | Route every load through `airllm.AutoModel`, never a concrete backend class, so the macOS architecture gate applies. |
| 2026-11-23 | `39d739c` | Default `device="cpu"`, because the MLX constructor's `cuda:0` default would break a CPU-only host. |
| 2026-11-23 | `39d739c` | Put layer shards under `airllm-shards/<owner__repo>` (ignored) or `$AIRLLM_LAB_SHARDS`. |
| 2026-11-23 | `39d739c` | Record every unmeasurable benchmark cell as `BLOCKED:<verbatim reason>`, never as a guessed number. |
| 2026-11-23 | `39d739c` | Expose CUDA-gated training as a real CLI surface that exits 1 with the upstream message; never fake a training run. |
| 2026-11-23 | `39d739c` | Keep four test tiers: unit (no I/O), component (fakes), live (real dependency), e2e (package root). |
| 2026-11-23 | `39d739c` | Use only tiny, unauthenticated checkpoints; no gated weights and no token. |
| 2026-11-25 | `6139c65` | Keep machine-specific absolute paths out of the public README. |
