"""Recompute current Table 15 from saved predictions and independent gold labels."""
from pathlib import Path
import json
import statistics
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SAVED = ROOT / 'results/extended/toy/toy_linear_probe_20261107/attention_mlp_no_embedding'


def verify():
    rows = json.loads((SAVED / 'results.json').read_text())['probe']
    conditions = []
    with np.load(HERE / 'probe_data.npz', allow_pickle=False) as data:
        ordinary = data['test_labels'][:, 1]
        for seed in [101, 102, 103]:
            fit = json.loads((HERE / f'fit_seed{seed}.json').read_text())
            idx = fit['components'].index('block1_minus_embedding')
            assert fit['softmax']['epochs'] == 100
            with np.load(SAVED / f'predictions_seed{seed}.npz', allow_pickle=False) as predictions, np.load(
                ROOT / f'experiments/transformer_controls/datasets/seed{seed}.npz', allow_pickle=False
            ) as gold:
                for mode in ['baseline', 'masked_layer0']:
                    for group in ['ordinary_test', 'operator_0_1', 'operator_0_2', 'operator_2_1', 'ordinary_9_10', 'ordinary_15_20']:
                        pred = predictions[f'{mode}_{group}_softmax'][:, idx, 1]
                        target = ordinary if group == 'ordinary_test' else gold[group + '_answer']
                        accuracy = float(np.mean(pred == target))
                        matched = [r for r in rows if r['seed'] == seed and r['group'] == group and
                                   r['condition'] == mode and r['family'] == 'softmax' and
                                   r['component'] == 'block1_minus_embedding' and r['target'] == 'B']
                        assert len(matched) == 1 and matched[0]['n'] == len(target) == len(pred)
                        assert accuracy == matched[0]['accuracy']
                        conditions.append(dict(seed=seed, group=group, mode=mode, accuracy=accuracy))
    def mean(prefix, mode='baseline'):
        return 100 * statistics.mean(r['accuracy'] for r in conditions if r['mode'] == mode and
                                     (r['group'] == prefix if prefix == 'ordinary_test' else r['group'].startswith(prefix)))
    values = [mean('ordinary_test'), mean('operator_'), mean('operator_', 'masked_layer0'),
              100 * statistics.mean(r['accuracy'] for r in conditions if r['mode'] == 'baseline' and r['group'] in ('ordinary_9_10', 'ordinary_15_20'))]
    table = (ROOT / 'results/paper_tables/table_15_probe-main.tex').read_text()
    assert ' & '.join(f'{x:.2f}' for x in values) in table
    print(json.dumps(dict(status='passed', conditions_checked=len(conditions),
                          columns=['ordinary', 'operators', 'masked', 'heldout'], accuracy_pct=values), indent=2))


if __name__ == '__main__':
    verify()
