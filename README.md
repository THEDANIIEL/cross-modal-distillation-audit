# Cross-modal distillation audit — CPU evaluation reference

**REPRODUCTION STATUS: EVALUATION-METHOD REFERENCE ONLY.** This does *not* reproduce the paper’s Qwen training, model outputs, or benchmark results. It provides CPU-only answer-extraction, paired-comparison, blind-teacher stratification, pooled CHAIR, and tiny-tensor interpolation utilities for auditing already-generated predictions. No GPU is required to run the included unit tests.

Paper: [Where Cross-Modal Reasoning Distillation Hurts, and How to Undo It](https://arxiv.org/abs/2612.44510) — Xin Ren, Jun Huang, and Yanlang Zheng (ICLR 2027).

## Why this scope

The paper’s training/evaluation setup uses Qwen2.5-VL-3B, Qwen3-8B, 52,028 reasoning traces, five multimodal benchmarks, AMBER outputs, and 2× NVIDIA H200 hardware. Its reproducibility statement says the code, protocol, raw predictions, and interpolated checkpoints *will be released*; no such release was located in this check. This project therefore does not invent a model pipeline or claim to reproduce results.

## Implemented

- `src/audit.py` — a shared deterministic answer extractor (boxed answers, choice markers, phrases, free-form fallbacks), normalization/equality, paired accuracy, deterministic paired bootstrap CIs, blind-teacher strata, exact-first CHAIR over supplied object lists, and small numeric interpolation fixtures.
- `tests/test_audit.py` — 10 synthetic unit tests for those mechanics.

**Important:** `exact_chair` takes already-extracted object names; it does not implement a caption noun-phrase extractor or process AMBER annotations. `interpolate_state_dict` is only for tiny fixtures and cannot merge full checkpoints. `forced_conclusion` specifies the suffix decision only; it does not perform token-budget generation.

## Run

Python 3.10+; standard library only:

```bash
python3 -m unittest discover -s tests -v
```

Verified locally: all 10 tests pass in under one second. These are unit tests, not benchmark measurements.

## Not reproduced

- No model loading, training, inference, or GPU use.
- No MathVista/MMStar/LogicVista/WeMath/MathVision raw predictions or actual accuracy/CI results.
- No AMBER captions/object predictions, extractor comparison on real outputs, or CHAIR benchmark number.
- No Qwen checkpoint interpolation or behavior-preservation claim.

The paper’s empirical claims remain author-reported. The utilities here can support a later audit once the authors release outputs/code, or if user-provided prediction files become available.

## Citation

```bibtex
@article{Ren2026_261244510,
  title         = {Where Cross-Modal Reasoning Distillation Hurts, and How to Undo It},
  author        = {Xin Ren and Jun Huang and Yanlang Zheng},
  year          = {2026},
  eprint        = {2612.44510},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.44510}
}
```

## License

MIT; this is a new independent reference and contains no copied paper code.
