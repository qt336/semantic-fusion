import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import original_training as base

ROOT = Path(__file__).resolve().parent
PAIRS = np.array([[0, 1], [0, 2], [2, 1]], dtype=np.int64)
DOMAINS = np.array([336, 337, 338], dtype=np.int64)
OLD = ROOT.parent / "mixed_retrieval_arithmetic_331"

def pair_counts(a):
    return {f"{x}{y}": int(((a[:, :-1] == x) & (a[:, 1:] == y)).sum()) for x, y in PAIRS}

def encode_arithmetic(rows, domains, assigned):
    out = np.full_like(rows, 335)
    out[:, 0] = 333
    out[:, 1] = DOMAINS[domains]
    out[:, 2] = rows[:, 1]
    out[:, 3:5] = PAIRS[assigned]
    out[:, 5:8] = rows[:, 4:7]
    expected = np.stack([(out[:, 2]+out[:, 5])%331,
                         (out[:, 2]-out[:, 5])%331,
                         (out[:, 2]-out[:, 5]-1)%331], axis=1)
    assert np.array_equal(out[:, 6], expected[np.arange(len(out)), domains])
    return out

def prepare(seed):
    outdir = ROOT / f"seed{seed}"
    outdir.mkdir(exist_ok=True)
    if (outdir / "data_bundle.pt").exists():
        return json.loads((outdir / "data_audit.json").read_text())
    sources = list(OLD.glob(f"l4_seed*/seed{seed}/data_bundle.pt"))
    assert len(sources) == 1
    bundle = torch.load(sources[0], map_location="cpu", weights_only=False)
    rows = bundle["train_rows"].numpy()
    kinds = bundle["train_types"].numpy()
    a = rows[kinds == 1].copy()
    r = rows[kinds == 0]
    match = (a[:, 2, None] == PAIRS[:, 0]) & (a[:, 3, None] == PAIRS[:, 1])
    assert match.sum() == len(a)
    domain = match.argmax(1)
    rng = np.random.default_rng(seed+91001)
    # Preserve boundary co-occurrences, in addition to the inserted-pair count.
    strata = (a[:, 1] == 0).astype(int)*2 + (a[:, 4] == 1).astype(int)
    assigned = np.empty(len(a), dtype=np.int64)
    for st in [1, 2, 3]:
        idx = np.where(strata == st)[0]
        assigned[idx] = rng.permutation(domain[idx])
    for d in range(3):
        idx = np.where((strata == 0) & (domain == d))[0]
        small = np.bincount(assigned[(strata != 0) & (domain == d)], minlength=3)
        needed = 30000-small
        assert np.all(needed >= 0) and needed.sum() == len(idx)
        assigned[idx] = rng.permutation(np.repeat(np.arange(3), needed))
    matrix = np.zeros((3, 3), dtype=int)
    np.add.at(matrix, (domain, assigned), 1)
    assert np.all(matrix == 30000)
    converted = encode_arithmetic(a, domain, assigned)
    assert pair_counts(a) == pair_counts(converted)
    assert all(v == 0 for v in pair_counts(r).values())
    assert np.array_equal(np.bincount(a[a < 331], minlength=331),
                          np.bincount(converted[converted < 331], minlength=331))
    new_rows = rows.copy()
    new_rows[kinds == 1] = converted
    args = SimpleNamespace(memory_loss_weight=.1, target_loss_weight=2.,
                           answer_loss_weight=10., operand_loss_weight=.1,
                           arithmetic_result_loss_weight=10.)
    weights = base.loss_weights(bundle["train_rows"], bundle["train_types"],
                                base.TokenLayout(331), args)
    weights[kinds == 1, 1:] = weights[kinds == 1, :-1].clone()
    weights[kinds == 1, 0] = 1.0 # next-token supervision of the added domain
    assert torch.equal(weights > 0, torch.from_numpy(new_rows[:, 1:] != 335))
    bundle["train_rows"] = torch.from_numpy(new_rows)
    bundle["train_weights"] = weights
    bundle["arithmetic_domains"] = torch.from_numpy(domain)
    bundle["arithmetic_pair_ids"] = torch.from_numpy(assigned)
    lookup = np.full((3, 331, 331), -1, dtype=np.int64)
    lookup[domain, a[:, 1], a[:, 4]] = assigned
    for split in ["train", "held"]:
        key = f"arith_{split}_eval_rows"
        e = bundle[key].numpy()
        ops = bundle[f"arith_{split}_eval_operation_ids"].numpy()
        if split == "train":
            ids = lookup[ops, e[:, 1], e[:, 4]]
            assert (ids >= 0).all()
            bundle[key] = torch.from_numpy(encode_arithmetic(e, ops, ids))
        else:
            # Test every held arithmetic problem under all three irrelevant pairs.
            ids = np.tile(np.arange(3), len(e))
            e = np.repeat(e, 3, axis=0)
            ops = np.repeat(ops, 3)
            bundle[key] = torch.from_numpy(encode_arithmetic(e, ops, ids))
            bundle[f"arith_{split}_eval_operation_ids"] = torch.from_numpy(ops)
            bundle[f"arith_{split}_eval_answers"] = torch.from_numpy(e[:, 5].copy())
            bundle["arith_held_eval_pair_ids"] = torch.from_numpy(ids)
    baseline = json.loads((sources[0].parent / "evals.json").read_text())
    baseline = next(x for x in baseline if x["epoch"] == 1199)
    base.atomic_json(outdir/"original_e1199.json", baseline)
    audit = dict(seed=seed, source=str(sources[0]), train_rows=len(rows),
                 arithmetic_rows=len(a), retrieval_rows=len(r),
                 domain_pair_matrix=matrix.tolist(), domain_tokens=DOMAINS.tolist(),
                 old_total_adjacent_counts=pair_counts(a),
                 new_total_adjacent_counts=pair_counts(converted),
                 retrieval_forbidden_counts=pair_counts(r),
                 numeric_token_counts_identical=True,
                 operands_and_results_identical=True,
                 retrieval_train_and_test_unchanged=True,
                 arithmetic_format="BOS domain left pair_first pair_second right result EOS",
                 pair_assignment="randomized with exact domain-pair and boundary-count constraints",
                 comparison_limit="Added domain token, vocabulary size, and arithmetic positions differ from original baseline.")
    base.atomic_torch_save(outdir/"data_bundle.pt", bundle)
    base.atomic_json(outdir/"data_audit.json", audit)
    return audit

if __name__ == "__main__":
    torch.set_num_threads(2)
    audits = [prepare(s) for s in range(101, 106)]
    base.atomic_json(ROOT/"frequency_audit.json", audits)
    print(json.dumps(audits), flush=True)
