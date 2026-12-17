# airllm-lab

A research lab around [AirLLM](https://github.com/lyogavin/airllm) 4.0.1 on
macOS. It provides a thin Python wrapper, a tiny benchmark matrix, paired
notebooks, and a four-tier test suite.

The lab exists to answer one question with evidence: what does AirLLM's
layer-sharded inference actually do on this machine, and what is blocked? Every
result is either measured and written to `bench/results.csv`, or recorded
verbatim as `BLOCKED:<reason>`. No result is estimated or faked.

Current status: inference works on macOS for 135M–1.1B Llama-style models;
training is blocked by AirLLM's upstream CUDA gate. See
[`docs/architecture.md`](docs/architecture.md) for the measurements and open
questions, and [`docs/decisions.md`](docs/decisions.md) for the binding choices.

## Prerequisites

- macOS on Apple silicon.
- Python 3.14 (pinned in `.python-version`).
- `uv` 0.13.8.
- About twice the model size in free disk, because AirLLM writes layer shards
  beside the model cache.
- Network access for the first Hugging Face download. No token is used.

A GPU is not required. Training needs CUDA, which this host does not have.

Models used (all unauthenticated, safetensors):

| Role | Model | Parameters | Architecture |
|---|---|---|---|
| PRIMARY | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | 1,100,048,384 | Llama |
| ALTERNATE | `HuggingFaceTB/SmolLM-135M-Instruct` | 134,515,008 | Llama |
| NEGATIVE | `Qwen/Qwen2-0.5B` | 494,032,768 | Qwen2 (rejected on macOS) |

## Install

```bash
uv sync --frozen
```

To use the notebooks, register the venv kernel once:

```bash
uv run --frozen -- python -m ipykernel install --user --name airllm-lab \
  --display-name "airllm-lab (.venv)"
```

## Run

Smoke test (loads PRIMARY, generates 8 tokens):

```bash
uv run --frozen -- python -c "from airllm_lab.load import load_model; from airllm_lab.generate import generate_text; print(generate_text(load_model('TinyLlama/TinyLlama-1.1B-Chat-v1.0'), ['Hello world'], max_new_tokens=8))"
```

Benchmark matrix (rewrites `bench/results.csv`):

```bash
uv run --frozen -- python bench/run_bench.py
```

The benchmark writes caches and shards outside the repository. Its default
scratch path is a hard-coded directory from the original machine; set
`AIRLLM_LAB_SCRATCH` to a writable directory when it does not exist.

Training surface:

```bash
uv run --frozen -- python -m airllm_lab.train --help   # exit 0
uv run --frozen -- python -m airllm_lab.train --steps 1 # exit 1 here: CUDA required
```

Notebooks 01 → 05 live under `notebooks/`; `notebooks/README.md` maps each one
to its use case and papermill parameters. Keep the `.ipynb` and `.py` pairs in
sync with `jupytext --sync`.

## Test

Offline suites (unit, component, e2e; no network, no weights):

```bash
uv run --frozen -- pytest tests/unit tests/component tests/e2e -q
```

On 2026-12-16 this printed `69 passed` with exit code 0.

Live suites need the Hugging Face Hub and are skipped by default when
unreachable. The shard load additionally needs `AIRLLM_LAB_LIVE_SHARDS=1`; it
downloads the PRIMARY checkpoint once.

```bash
uv run --frozen -- pytest tests/live -q
```

Granularity check (suite/scenario/negative mapping):

```bash
uv run --frozen -- python scripts/check_granularity.py
```

On 2026-12-16 this printed `zero missing` with exit code 0. The script also
reads a plan file outside this repository, so the check is not self-contained.

## Layout

```text
src/airllm_lab/     thin wrapper: load, generate, train surface
bench/              benchmark driver and recorded results
notebooks/          paired .ipynb/.py walkthroughs (01 smoke → 05 matrix)
scripts/            granularity check over the test tiers
tests/              unit, component, live, e2e suites and fakes
docs/               architecture and decisions
pyproject.toml      dependencies and pytest markers
uv.lock             locked dependency graph
```

## License

No license file or license field is present. Treat the code as all rights
reserved until a license is added.
