"""Fit the original affine reader on archived splits, without rebuilding the lexicon."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from english_idioms.experiment import read_csv, score_pairs

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('language', choices=['en', 'zh'])
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    folder = here / ('english_idioms' if args.language == 'en' else 'chinese_idioms')
    config = json.loads((here.parent / 'comma_probe' / f'{args.language}_config.json').read_text())
    assert hashlib.sha256((folder / 'split.csv').read_bytes()).hexdigest() == config['split_sha256']
    items = read_csv(folder / 'split.csv')
    for row in items:
        for name in ['a_id', 'b_id', 'c_id']:
            row[name] = int(row[name])
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    score_pairs(args.weights, items, config['prefix'], args.output)
