# Frequency-matched domain-only arithmetic
Seeds: 101, 102, 103, 104, 105.
Reference: original 331-value 01/02/21 mixed arithmetic/retrieval experiments, not the later 144-pair alias experiment.

Training: 270000 arithmetic + 135000 retrieval rows per seed.
Arithmetic: BOS D left pair_first pair_second right result EOS.
D0: (left+right)%331. D1: (left-right)%331. D2: (left-right-1)%331.
Pair labels are randomized with 30000 examples in every domain x pair cell.
Boundary strata preserve all adjacent 01/02/21 counts, and all numeric-token marginal counts.
Original operands, results, retrieval training rows, and retrieval tests are preserved exactly.
Retrieval training has zero 01/02/21 in the full serialized sequence (including query-answer boundary).
Held arithmetic evaluation tests every held operand/domain example under all three pairs.

Model: original 4L8H d256 dff1024 RoPE pre-LayerNorm model; 3 domain tokens added.
Optimization: BF16 AdamW, lr1e-3, WD0.1, warmup500, cosine to1e-4.
1200 full epochs, 50 optimizer updates per epoch, nominal global batch8190.
Microbatch2048 with gradient accumulation; shorter final global batch per epoch.
Original role loss weights are retained; the added domain token has weight1.
Seeds run concurrently, one per GPU, using cards sampled below50% utilization with sufficient free memory.
Current process allocator cap:20% of one GPU. Prior jobs are not stopped.

Frequency checks: frequency_audit.json and seed*/data_audit.json.
Training status: queue_status.json and seed*/progress.json.
Accuracy histories: seed*/evals.json.
On completion: summary.json and RESULTS.md, with paired comparisons to each original E1199 result.

Interpretation: target pair frequency is exactly controlled. The added domain token,
vocabulary size and shifted arithmetic positions differ from the old baseline;
the final comparison must not be described as isolating frequency alone.

Frequency denominator: exact matching is by corpus count / training example. Adding 270000 domain tokens increases valid adjacent positions, so target-pair frequencies per adjacent position are lower. See frequency_audit.json for both denominators.

Execution status: parallel_status.json; current assignments: all seeds on40803. The waiting40805 supervisor was stopped before any training started there.
