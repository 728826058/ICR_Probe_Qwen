# AGENTS

This repository contains the ICR Probe research code.
These notes guide agentic coding changes.

## Repository layout
- `src/`: core Python modules (ICR score + probe).
- `scripts/`: runnable pipelines and analysis helpers.
- `data/`: datasets and annotations (large JSONL/JSON).
- `output/`: generated outputs.
- `README.md`: usage examples and pipeline overview.

## Quick entry points
- `src/icr_score.py`: ICR score computation logic.
- `src/icr_probe.py`: probe model and training loop.
- `scripts/run_icr_pipeline.py`: end-to-end pipeline entry.

## Build / lint / test commands
There is no build system, lint config, or test runner checked in.
Use the commands below as the current source of truth.

### Run pipeline (end-to-end)
```bash
python scripts/run_icr_pipeline.py \
  --model_path /path/to/model \
  --data_jsonl data/halueval_qa_100.jsonl \
  --save_dir runs/halueval_100_fullseq \
  --max_length 128 \
  --top_k 20 --pooling mean \
  --batch_size 8 --num_epochs 1 \
  --learning_rate 1e-3 --weight_decay 1e-5 \
  --halu_threshold 0.5
```

### Analysis scripts
```bash
python scripts/icr_analysis.py
```

### Notebooks
- `scripts/empirical_study.ipynb`
- `scripts/icr_analysis.ipynb`

### Lint / format
- No formatter or linter is configured.
- If you add one, document it here and update existing files consistently.

### Tests
- No tests found in this repo.
- If you add tests, prefer `pytest` and document commands here.
- Example single-test pattern (when tests exist):
```bash
pytest path/to/test_file.py -k test_name
```

## Environment and dependencies
- Python is required (project is pure Python).
- Core libs used in code: `torch`, `transformers`, `numpy`, `scikit-learn`, `tqdm`.
- No lockfile is present; install dependencies via pip/conda as needed.

## Code style guidelines
Follow existing style in `src/` and `scripts/`.

### Formatting
- Use 4-space indentation (PEP 8 style).
- Keep lines reasonably short (~100 chars) unless a longer line is clearer.
- Use trailing commas in multi-line argument lists.
- Prefer explicit parentheses over backslashes for line wraps.
- Keep encoding as UTF-8; some files contain Chinese docstrings/comments.

### Imports
- Order imports: standard library, third-party, local package.
- Use absolute imports for scripts (e.g., `from src.icr_score import ICRScore`).
- Use relative imports within the package (e.g., `from .utils import ICRProbe`).
- Avoid wildcard imports.

### Types and interfaces
- Add type hints for public functions and helpers that cross modules.
- Use `typing` for containers (`List`, `Tuple`, `Dict`, `Optional`).
- Keep Tensor shapes documented in docstrings when non-obvious.
- Prefer dataclasses for configuration (`src/config.py`).

### Naming
- `snake_case` for functions/variables.
- `CamelCase` for classes.
- `UPPER_SNAKE_CASE` for constants.
- Use descriptive names for tensors (`hidden_states`, `attentions`, `icr_scores`).

### Error handling and validation
- Use `ValueError` for invalid user inputs or shape mismatches.
- Use `assert` only for internal invariants (e.g., NaN checks).
- Validate lengths when coupling hidden states + attentions.
- Provide actionable error messages (include expected sizes/keys).

### Torch and numerical practices
- Use `torch.no_grad()` for inference/collection loops.
- `detach()` tensors before storing in lists to avoid autograd overhead.
- Move tensors to the right device early; keep a single device per run.
- Use `torch.nan_to_num` or explicit checks for NaNs/inf.
- Prefer `float32` for divergence calculations to avoid underflow.
- Clear large intermediate tensors when needed to reduce GPU memory.

### Logging
- Use the `logging` module (see `src/icr_probe.py`).
- Avoid `print` for long-running jobs; log progress and metrics.

### Data handling
- JSONL loaders assume one object per line; skip empty lines.
- Large datasets live under `data/`; avoid editing them unintentionally.
- Keep dataset paths configurable via CLI args or config.

### CLI usage
- Use `argparse` for scripts and keep help text updated.
- Prefer `Path` from `pathlib` for filesystem operations.
- Ensure scripts are runnable from repo root.

## Model/ICR specifics
- `ICRScore` expects `len(hidden_states) == len(attentions) + 1`.
- `core_positions` must include `user_prompt_start`, `user_prompt_end`, `response_start`.
- For models using SDPA, set attention implementation to `eager` to enable `output_attentions`.
- When slicing tokens, confirm `prompt_len` and `total_len` are consistent.

## Notebooks and analysis artifacts
- Use notebooks for exploration; prefer scripts for repeatable runs.
- If committing notebooks, consider clearing large outputs.
- Store generated plots/results under `output/` or `runs/`.

## Outputs and storage
- `ICRProbeTrainer.save_model` writes checkpoints to `save_dir` (often `runs/`).
- Avoid committing large binary artifacts unless requested.
- Use relative paths to keep scripts portable across machines.

## Reproducibility and performance
- Set seeds (`torch`, `numpy`) when you need repeatable results.
- Avoid holding full hidden-state tensors longer than necessary.
- Prefer smaller subsets (e.g., `data/halueval_qa_100.jsonl`) for quick tests.
- For long runs, consider detached logging as in `README.md`.

## Safe defaults for agents
- Do not edit `data/` files unless explicitly requested.
- Do not delete `output/` or `runs/` artifacts without approval.
- Make minimal, localized changes in `src/` unless the request says otherwise.

## Cursor/Copilot rules
- No Cursor rules found in `.cursor/rules/` or `.cursorrules`.
- No Copilot instructions found in `.github/copilot-instructions.md`.

## When updating this file
- Keep this document near 150 lines and update with new tooling.
- Add or revise commands when new scripts/tests appear.
- Update style guidelines if formatting tools are adopted.
- Re-check for Cursor/Copilot rules after repo changes.
