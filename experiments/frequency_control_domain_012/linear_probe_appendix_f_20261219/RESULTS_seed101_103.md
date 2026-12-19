# Frequency-control models: Appendix F linear probes

Completed 2026-12-19. Frozen final epoch-1199 (1,200 epochs) checkpoints of seeds 101, 102, 103.

## Results

These are probe predictions of the second displayed token, NOT model-generated retrieval answers.

| Seed | Ordinary test | 01 | 02 | 21 | Masked 01 / 02 / 21 | Selected probe epoch |
|---|---:|---:|---:|---:|---|---:|
| 101 | 100.0000% | 100.00% | 100.00% | 100.00% | 100% / 100% / 100% | 1 |
| 102 | 99.9622% | 100.00% | 100.00% | 100.00% | 100% / 100% / 100% | 1 |
| 103 | 100.0000% | 100.00% | 100.00% | 100.00% | 100% / 100% / 100% | 5 |

Each target-pair condition contains 2,560 samples per model. Every baseline and masked target-pair condition has 2,560/2,560 correct, with zero first-token predictions. Ordinary tests have 2,648/2,648, 2,647/2,648 and 2,648/2,648 correct; average 99.9874%. The two ordinary-pair controls also reach 100% under both conditions.

## Protocol

Source: D:/paper_icml2027.pdf, Section 5.4 and Appendix F, pages 17-18.

- Extract z_b = h_b^(1) - e_b after the COMPLETE first block at the displayed second-token position. Attention and MLP inputs are unchanged. No later layers enter the feature.
- Freeze all Transformer parameters. Affine classifier: 256 input features, 331 output classes.
- Ordinary probe examples: 21,184 training (64 per identity), 2,648 validation and 2,648 independent test (8 per identity each). Exclude 01, 02, 21, (9,10), (15,20) from probe fitting. Memory lengths 3-6. Disjoint causal prefixes across train/validation/test.
- Standardize each coordinate using training-only mean and population standard deviation, floored at 1e-6.
- Zero-initialized weights and biases; cross-entropy; AdamW lr=0.01, weight decay=0.01 on weights and zero on bias; batch=2048, 100 epochs; default betas=(0.9,0.999), eps=1e-8.
- Validate after epoch 1 and each multiple of 5; retain earliest highest ordinary validation accuracy. Target pairs never enter selection.
- First-block b<-a edge masked before softmax in all eight heads; reuse the identical selected probe and scaler without refitting.
- Pair-test counts by memory length: 256, 768, 768, 768. All five pair conditions share contexts, query tokens, insertion positions and lengths.
- Feature extraction and fitting use FP32, no TF32, four CPU threads. Dataset RNG=20261219; training shuffle RNG=20261219+model seed.

## Validation

All three models: empty attention mask reproduces the original block exactly (max absolute error 0); changing all tokens after b changes its extracted feature by 0; masked b<-a attention is exactly zero and rows renormalize to 1; every Transformer parameter is frozen. Class counts and cross-split causal-prefix disjointness are asserted.

## Scope and interpretation

The method follows the disclosed Appendix F settings, but applies them to the new domain-controlled arithmetic models, not the paper Appendix E checkpoints. No original probe-example file was located; samples were regenerated with the reported counts/constraints. The paper does not specify data RNG, feature precision, optimizer betas or population-vs-sample standard deviation; the choices above are recorded.

In these current models (9,10) and (15,20) were NOT excluded from Transformer retrieval training; they are ordinary-pair controls, not matched held-out controls. They are excluded from probe training.

For reference, paper Table 15 reports 41.14% operator decoding and 94.34% masked decoding in its original models; current target pairs yield 100% / 100%. This supports preserved linear accessibility of b under this reader in the frequency-controlled models. It does not by itself establish absence of all semantic fusion or isolate a causal semantic effect: model training format, added domain tokens and positions differ.

## Reproduction

Place this directory inside frequency_control_domain_012_20261219 beside original_training.py and seed101..103/last.pt; run python appendix_f_probe.py. Re-running overwrites only probe outputs in this directory. The included dataset, selected probes, scalers, predictions, per-epoch histories, checkpoint SHA256 values and source support auditing.
