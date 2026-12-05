"""Recount Table 18 and verify fixed-reader pair/token alignment without a GPU."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def verify():
    aggregate = {(r['language'], r['format'], r['split'], r['masked']): r
                 for r in rows(ROOT / 'results.csv')}
    checked, paper, all_rows = 0, [], []
    for language, formats in [('en', ['plain', 'comma']), ('zh', ['plain', 'comma', 'comma_space'])]:
        folder = ROOT.parent / 'layer16_probe' / ('english_idioms' if language == 'en' else 'chinese_idioms')
        config = json.loads((ROOT / f'{language}_config.json').read_text())
        assert hashlib.sha256((folder / 'split.csv').read_bytes()).hexdigest() == config['split_sha256']
        split = rows(folder / 'split.csv')
        assert len(split) == len({(r['a'], r['b']) for r in split})
        targets = {r['b'] for r in split if r['split'] == 'idioms'}
        selected = {(r['a'], r['b']): r for r in split if r['split'] in ('random', 'idioms') and r['b'] in targets}
        archived = {(r['a'], r['b'], r['condition']): r['prediction'] for r in rows(folder / 'predictions.csv')}
        for name, count in [('train', 32), ('validation', 8), ('random', 8)]:
            counts = Counter(r['b'] for r in split if r['split'] == name)
            assert set(counts) == set(config['labels']) and set(counts.values()) == {count}
        reference = None
        for fmt in formats:
            data = rows(ROOT / f'{language}_{fmt}.csv')
            all_rows.extend(data)
            key = lambda r: (r['a'], r['b'], r['split'], r['masked'])
            keys = {key(r) for r in data}
            assert len(data) == len(keys) == 2 * len(selected)
            if reference is None:
                reference = {key(r): r for r in data}
            assert keys == reference.keys()
            for r in data:
                assert r['language'] == language and r['format'] == fmt
                source = selected[r['a'], r['b']]
                assert source['split'] == r['split']
                assert int(r['correct']) == int(r['prediction'] == r['b'])
                mode = 'baseline' if r['masked'] == '0' else 'layers1_16'
                assert r['original_prediction'] == archived[r['a'], r['b'], mode]
                assert r['prediction'] in config['labels']
                if fmt == 'plain':
                    assert r['prediction'] == r['original_prediction']
                ids = list(map(int, r['input_ids'].split()))
                if fmt in ('plain', 'comma'):
                    expected = config['prefix'] + [int(source['a_id'])]
                    if fmt == 'comma':
                        expected += [11]
                    expected += [int(source['b_id'])]
                    assert ids == expected
                    assert r['b_ids'] == r['original_b_id'] == source['b_id']
            for group in ['random', 'idioms']:
                for masked in ['0', '1']:
                    part = [r for r in data if r['split'] == group and r['masked'] == masked]
                    ok = sum(r['prediction'] == r['b'] for r in part)
                    saved = aggregate[language, fmt, group, masked]
                    assert len(part) == int(saved['n']) and ok == int(saved['correct'])
                    assert round(100 * ok / len(part), 3) == float(saved['accuracy_pct'])
                    if fmt != 'comma_space':
                        paper.append(dict(language=language, format=fmt, group=group,
                                          masked=int(masked), correct=ok, n=len(part)))
            checked += len(data)
    table = ROOT.parents[2] / 'results/paper_tables/table_18_qwen-layer15-probe.tex'
    text = table.read_text()
    for r in paper:
        assert f"{100*r['correct']/r['n']:.1f} ({r['correct']}/{r['n']})" in text
    for language in ['en', 'zh']:
        for fmt in ['plain', 'comma']:
            selected = [r for r in paper if r['language'] == language and r['format'] == fmt]
            assert ' & '.join(f"{100*r['correct']/r['n']:.1f} ({r['correct']}/{r['n']})" for r in selected) in text
    assert rows(ROOT / 'predictions.csv') == all_rows
    print(json.dumps(dict(status='passed', predictions_checked=checked,
                          paper_conditions=len(paper), token_alignment='exactly one comma inserted; a/b IDs preserved',
                          results=paper), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    verify()
