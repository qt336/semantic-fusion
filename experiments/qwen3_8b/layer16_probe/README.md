# Layer-15 probe fitting archive

The directory name `layer16_probe` counts layers from one. The model layer index used by the current paper is **15** (zero-based).

- Current paper: `english_idioms/` and `chinese_idioms/` contain the two actual affine readers (`probe.pt`), fixed splits, semantic candidate senses, item predictions and fitting scripts.
- `run.py` contains the frozen-backbone feature extraction and original affine fitting procedure. The current paper uses `attention_plus_native_mlp` only.
- Top-level results and `english_expansion/` document earlier stages, with different test pools. They are retained as dependencies of the original data-construction scripts, not pooled into current Table 18.
- [Current original/comma comparison and reproduction instructions](../comma_probe/README.md).
- `refit.py` refits on the archived split without rebuilding the lexical candidate lists; this wrapper was added during publication packaging. Original fitting computations are reused unchanged.

The base Qwen model weights are not redistributed. Local model paths in metadata were replaced with the public model identifier; tensor weights, splits, and predictions were copied unchanged.
