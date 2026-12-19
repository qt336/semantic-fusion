# Appendix F probes: all five frequency-control models

Final frozen model checkpoints: seeds 101-105, epoch1199 (1,200 epochs). The added seeds104-105 reuse the exact same saved probe dataset and fitting/intervention settings as seeds101-103.

These are token-identity probe accuracies, not model-generated retrieval accuracies.

| Seed | Ordinary | 01 baseline -> masked | 02 baseline -> masked | 21 baseline -> masked | Selected probe epoch |
|---|---:|---|---|---|---:|
| 101 | 100.0000% | 100.0000% -> 100.0000% | 100.0000% -> 100.0000% | 100.0000% -> 100.0000% | 1 |
| 102 | 99.9622% | 100.0000% -> 100.0000% | 100.0000% -> 100.0000% | 100.0000% -> 100.0000% | 1 |
| 103 | 100.0000% | 100.0000% -> 100.0000% | 100.0000% -> 100.0000% | 100.0000% -> 100.0000% | 5 |
| 104 | 100.0000% | 99.8438% -> 99.6875% | 73.3984% -> 99.9609% | 99.6875% -> 99.6875% | 5 |
| 105 | 99.9622% | 99.2578% -> 100.0000% | 100.0000% -> 100.0000% | 100.0000% -> 100.0000% | 5 |

Five-seed target-pair mean: 98.1458% baseline, 99.9557% masked. Ordinary mean: 99.9849%.

## Important seed differences

Seed104 pair02 has 1,879/2,560 correct (73.3984%) before masking and 2,559/2,560 (99.9609%) after masking. Before masking, 624/2,560 predictions are the first token (24.375%). Seed105 pair01 has 2,541/2,560 correct (99.2578%), improving to 2,560/2,560 after masking. The original three seeds remain 100% on all three target pairs.

The all-five results therefore do NOT support a claim that every seed has perfect target-pair decoding or that all interference disappears after semantic decoupling. High co-occurrence can coexist with high constituent decodability, but substantial seed-specific interference remains for seed104 pair02.

## Protocol

Source: paper_icml2027.pdf Appendix F pp17-18. Freeze all Transformer parameters; extract the complete first-block output at displayed b minus its embedding e_b, preserving normal attention/MLP inputs. Fit an affine 256->331 Softmax classifier to ordinary combinations. Train 21,184 examples (64 per identity); validation/test 2,648 each (8 per identity). Standardize using training-only mean/population std floored at1e-6. AdamW lr0.01, weight decay0.01 on weights only; batch2048, zero initialization, 100 epochs. Select earliest best ordinary validation at epoch1 and multiples5. FP32, four CPU threads.

Mask first-block b<-a before softmax in every head, recompute the block, subtract e_b, then reuse the identical selected probe and standardization. Each pair has2,560 test examples with memory-length counts256/768/768/768. All five pair conditions share contexts and positions. Training/validation/test causal prefixes are disjoint.

All five models pass empty-mask equivalence, future-token invariance, exact-zero masked attention, row-normalization and frozen-parameter checks.

## Scope and artifacts

The probe samples were regenerated from the PDF protocol; the original paper sample file elsewhere in the GitHub repository was not reused. Current domain-controlled models differ from the paper checkpoints. Ordinary pairs(9,10),(15,20) are excluded from probe training but NOT from Transformer retrieval training. Added domain tokens change vocabulary, positions and normalized frequency, so this is not a single-variable semantic intervention.

Results-only publication includes metrics, selection histories, code, and predictions_seed*.json.gz containing actual per-item predictions and labels. Transformer weights, probe weights and full input datasets remain on the experiment server. run_all_seeds.py extends the unchanged core probe implementation to all five models. Original three-seed summaries are preserved with the suffix _seed101_103 for provenance.
