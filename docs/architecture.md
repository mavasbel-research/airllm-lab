# Architecture

This document describes the design of `airllm-lab`, its external
dependencies, its failure modes, and what the recorded experiment established.
Binding choices are in [`decisions.md`](decisions.md).

## Purpose

`airllm-lab` wraps AirLLM 4.0.1 so that loading, generation, and the training
surface can be driven from one small API and checked offline. A benchmark
driver records tiny inference results, and a four-tier test suite proves the
wrapper's behaviour without downloading weights.

The lab is a research instrument, not a product. It does not serve requests,
run unattended, or manage model weights beyond the Hugging Face cache and the
layer-shard directory.

## Product tree

```text
airllm-lab/
├── pyproject.toml               dependencies, build, pytest markers
├── uv.lock                      locked graph
├── .python-version              3.14
├── src/airllm_lab/
│   ├── __init__.py              public surface
│   ├── load.py                  AirLLM load with CPU/shard defaults
│   ├── generate.py              raw and chat-template generation
│   └── train.py                 honest training CLI surface
├── bench/
│   ├── run_bench.py             matrix driver (writes results.csv)
│   └── results.csv              recorded measurements
├── notebooks/
│   ├── README.md                map, run order, parameters
│   ├── testing/01-smoke         import + tiny generate
│   ├── inference/02-minimal     wrapper generate
│   ├── inference/03-chat        chat template × profiling × prefetch
│   ├── training/04-train        training surface smoke
│   └── benchmarking/05-matrix   renders results.csv
├── scripts/
│   └── check_granularity.py     tier/scenario/negative coverage check
└── tests/
    ├── fakes.py                 in-process doubles
    ├── conftest.py              scratch workdir fixture
    ├── unit/                    per behaviour, no I/O
    ├── component/               per feature, fakes at the seams
    ├── live/                    Hub, shards, real torch gate
    └── e2e/                     whole stack through the package root
```

## Module responsibilities

- `src/airllm_lab/load.py` — `load_model(hub_id, **kwargs)` calls
  `airllm.AutoModel.from_pretrained`. It supplies two defaults: `device="cpu"`
  and `layer_shards_saving_path`, which resolves to
  `$AIRLLM_LAB_SHARDS/<owner__repo>` or `./airllm-shards/<owner__repo>`.
  Routing through `AutoModel` is what applies AirLLM's macOS architecture gate.
- `src/airllm_lab/generate.py` — `generate_text(model, prompts, max_new_tokens=8,
  use_streamer=False)` returns one string per prompt. A string prompt is sent
  raw; a list of `{role, content}` messages is rendered with the tokenizer's
  chat template. The macOS MLX backend takes token ids positionally and returns
  a string; the generic backend takes transformer ids and returns a tensor.
  The wrapper selects the branch by the model class name `AirLLMLlamaMlx`.
- `src/airllm_lab/train.py` — `train_surface(argv)` exposes AirLLM's training
  CLI. `--help` returns 0. Any other argument first applies the upstream CUDA
  gate: without CUDA it prints the verbatim reason and returns 1. On a CUDA
  host it execs the trainer module if the installed wheel ships one, else
  returns 2.
- `src/airllm_lab/__init__.py` — re-exports `DEFAULT_DEVICE`,
  `default_shard_path`, `generate_text`, `load_model`, `train_surface`.
- `bench/run_bench.py` — runs the PRIMARY 2×2×2 matrix (profiling × prefetch ×
  prompt mode), the ALTERNATE smoke, the NEGATIVE architecture path, and a
  second-load shard observation. Every cell is a CSV row; failures become
  `BLOCKED:` text.
- `scripts/check_granularity.py` — static check that each tier has the expected
  suites, scenario tags, and negative cases.
- Notebooks — paired `.ipynb`/`.py` walkthroughs. Their kernel is `airllm-lab`
  (the local `.venv`). Outputs go to the ignored `notebooks/executed/`.

## External dependencies

| Dependency | Version / pin | Role | Notes |
|---|---|---|---|
| AirLLM | `airllm==4.0.1`, upstream commit `291a93ab45effeb5c2c0353ca0be2f690af7a616` | layer-sharded load and generation | source of the macOS gate and option defaults |
| Python | 3.14 (`.python-version`, `requires-python >=3.14`) | runtime | 3.14.8 in `.venv` |
| uv | 0.13.8 | install and run | `uv sync --frozen`, `uv run --frozen` |
| MLX | `mlx==0.32.4` | macOS AirLLM backend | required for `import airllm` on darwin |
| PyTorch | `torch>=2.4` | tensors, CUDA gate | `device="cpu"` passed; not used by MLX |
| Transformers | `>=4.49,<6` | tokenizers, generic generation | |
| Hugging Face Hub | via `huggingface-hub` | model metadata and weights | unauthenticated; no token |
| GPU / CUDA | none on this host | training only | `torch.cuda.is_available()` is `False` |

The wrapper passes `device="cpu"`. In the macOS MLX backend the constructor
signature says `cuda:0` but the argument is not used in its body, so it does
not select the execution device; MLX chooses that itself. Which MLX device ran
was not measured here.

## Failure modes

| Failure | Observable | Handling |
|---|---|---|
| `mlx` missing on macOS | `ModuleNotFoundError: No module named 'mlx'` at `airllm_llama_mlx.py:11` | pinned `mlx==0.32.4`; import works |
| Non-Llama architecture on macOS | `ValueError: Qwen2ForCausalLM is not supported on macOS yet...` before download | recorded verbatim in `bench/results.csv`; NEGATIVE model |
| Training without CUDA | `CUDA is required for this trainer.` | `train_surface` prints it and exits 1; never fakes a run |
| Trainer missing from wheel | no `airllm.examples.*` module | `train_surface` reports the absence and exits 2 |
| Hub unreachable during load | transport or repository error | live tests skip with a recorded reason |
| Checkpoint without pad token | padded/batched encode would raise | wrapper falls back to `eos_token` |
| `streamer=` on the MLX backend | keyword is swallowed by upstream | wrapper does not pass it and says so |
| 4-bit / 8-bit compression | needs `bitsandbytes` | not available on macOS; covered only by component fakes, not measured live |
| Shard directory growth | shards persist beside the cache | kept under the ignored `airllm-shards/` or `$AIRLLM_LAB_SHARDS` |
| Benchmark scratch dir missing | hard-coded default path from the original machine | set `AIRLLM_LAB_SCRATCH` |
| Granularity check on another machine | plan file path outside the repository | check is not self-contained |

## Recorded measurements

Source: `bench/results.csv`, recorded 2026-11-23 in commit `39d739c`.
Conditions: `device="cpu"` (passed; unused by MLX), 8 new tokens, one run per
cell. A second load confirmed shard reuse; the first download and split were
not timed.

| Model | Cell | Load (s) | Peak RSS (MB) | tok/s |
|---|---|---|---|---|
| TinyLlama-1.1B | profiling off/on × prefetch on/off × raw/chat (8 cells) | 0.33–0.48 | 946.1–994.4 | 0.30–0.43 |
| SmolLM-135M | raw, profiling off, prefetch on | 0.43 | 1007.9 | 0.46 |
| Qwen2-0.5B | raw | `BLOCKED` before load | `BLOCKED` | `BLOCKED` |
| TinyLlama-1.1B | second load | not measured | not measured | not measured |

The `tok/s` column is `8 / wall_seconds`, an upper-bound estimate. It is not a
counted-token rate, and generation may stop before the budget.

### What the measurements established

- AirLLM loads and generates with TinyLlama-1.1B and SmolLM-135M through the
  macOS MLX backend, for the eight PRIMARY cells plus the ALTERNATE cell.
- Peak resident memory for these tiny models stayed near 0.95–1.0 GB.
- Every recorded load completed in under 0.5 s.
- The macOS architecture gate rejects Qwen2-0.5B with the quoted `ValueError`
  before any weights move.
- A second load found the existing shards and printed
  `saved layers already found`; reuse is observational, not timed.

### What remains open

- Cold load, first download, and shard-split time: not measured.
- Token-counted throughput, longer generations, and output quality: not
  measured; the benchmark stops at 8 new tokens and does not score text.
- Run-to-run variance: one run per cell, no repeats or confidence interval.
- Compression (`4bit`, `8bit`): not run live; no `bitsandbytes` on macOS.
- Device behaviour: every recorded cell passed `cpu`; MPS and the unused MLX
  `device` argument were not exercised.
- Training: never ran; upstream is CUDA-only and this host has no CUDA, and the
  published wheel ships no trainer scripts.
- Notebook execution: the five notebooks were not executed during this
  documentation pass (no weights downloaded); only their source pairs were
  inspected.
- Live shard/Hub suites: skipped without network or `AIRLLM_LAB_LIVE_SHARDS=1`.

## Verification

The offline gate is the pytest command in the README `Test` section.

Coverage and mutation gates are not configured in this repository: there is no
`coverage` configuration, no mutation tool in the dependency set, and no CI
workflow. The four tiers exist, but the 100 % coverage and mutation rules are
not enforced by any command here.
