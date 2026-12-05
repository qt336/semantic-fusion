"""Read layer 16 of frozen Qwen3-8B. Run with Transformers 4.51.3 and the official weights."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from scipy.optimize import linear_sum_assignment
from tokenizers import Tokenizer
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RotaryEmbedding

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'early16_attention' / 'items.jsonl'
READS = ['attention', 'attention_recomputed_mlp', 'normal_minus_embedding', 'attention_plus_native_mlp']
MASKS = ['baseline', 'layer16_only', 'layers1_16']
SPLITS = ['train', 'validation', 'ordinary', 'repaired', 'semantic']


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def dataset(lang, tokenizer):
    rng = np.random.default_rng(20261125)
    leaders = {}
    semantic = {}
    prefix = None
    for line in SOURCE.read_text().splitlines():
        row = json.loads(line)
        if row['language'] != lang or not row['three_aligned_tokens']:
            continue
        (i,), (j,), (k,) = row['constituent_positions']
        assert i + 1 == j and j + 1 == k
        ids = row['input_ids']
        if prefix is None:
            prefix = ids[:i]
        assert prefix == ids[:i]
        if row['group'] == 'random':
            leaders[row['a']] = ids[i]
        if row['group'] == 'semantic':
            semantic[row['a'], row['b']] = (ids[i], ids[j])

    pairs = sorted(semantic)
    words = dict(leaders)
    targets = {}
    for (a, b), (aid, bid) in semantic.items():
        words[a], targets[b] = aid, bid
    assert len(targets) == len(set(targets.values()))
    prompt_start = tokenizer.decode(prefix, skip_special_tokens=False)
    # The separator before the Chinese sequence is already part of the prefix.
    separator = ' ' if lang == 'en' else ''
    def aligned(a, b):
        text = prompt_start + separator + a + separator + b
        return tokenizer.encode(text, add_special_tokens=False).ids == prefix + [words[a], targets[b]]
    assert all(aligned(a, b) for a, b in pairs)

    # Permute first constituents within the semantic sample, holding both
    # marginals exactly fixed and requiring every control pair to be distinct.
    count = len(pairs)
    allowed = np.array([[a != b and (a, b) not in semantic and aligned(a, b)
                         for a, _ in pairs] for _, b in pairs])
    for _ in range(10000):
        cost = rng.random((count, count))
        cost[~allowed] = 1e6
        rr, cc = linear_sum_assignment(cost)
        controls = [(pairs[j][0], pairs[i][1]) for i, j in zip(rr, cc)]
        if allowed[rr, cc].all() and len(set(controls)) == count:
            break
    else:
        raise RuntimeError('Could not construct unique matched controls')

    rows = []
    def add(split, a, b):
        rows.append(dict(split=split, a=a, b=b, ids=prefix+[words[a], targets[b]]))
    for a, b in pairs:
        add('semantic', a, b)
    for a, b in controls:
        add('repaired', a, b)
    reserved = set(pairs) | set(controls)
    for b in sorted(targets):
        choices = [a for a in sorted(leaders) if a != b and (a, b) not in reserved and aligned(a, b)]
        ix = rng.permutation(len(choices))
        assert len(ix) >= 48
        for n, i in enumerate(ix[:48]):
            split = 'train' if n < 32 else 'validation' if n < 40 else 'ordinary'
            add(split, choices[i], b)
    assert len(rows) == len({tuple(r['ids']) for r in rows})
    return rows


class Backbone:
    def __init__(self, weights, device, read_layer=15):
        config = Qwen3Config.from_json_file(str(weights / 'config.json'))
        assert config.num_hidden_layers == 36
        if not 0 <= read_layer < config.num_hidden_layers:
            raise ValueError(f'Invalid read layer: {read_layer}')
        self.read_layer = read_layer
        config._attn_implementation = 'eager'
        self.device = device
        index = json.loads((weights / 'model.safetensors.index.json').read_text())['weight_map']
        def tensor(name):
            with safe_open(weights / index[name], framework='pt', device='cpu') as handle:
                return handle.get_tensor(name)
        # Keep the embedding on CPU and move only the displayed prefix to GPU.
        self.emb = tensor('model.embed_tokens.weight')
        self.layers = []
        for i in range(read_layer + 1):
            with torch.device('meta'):
                layer = Qwen3DecoderLayer(config, i)
            state = {k: tensor(f'model.layers.{i}.{k}').to(device) for k in layer.state_dict()}
            layer.load_state_dict(state, strict=True, assign=True)
            self.layers.append(layer.eval().requires_grad_(False))
        self.rope = Qwen3RotaryEmbedding(config).to(device)

    @torch.inference_mode()
    def read(self, sequences, mode, check):
        ids = torch.tensor(sequences)
        x0 = self.emb[ids].to(self.device)
        n = ids.size(1)
        mask = torch.full((n, n), -torch.inf, device=self.device, dtype=x0.dtype).triu(1)[None, None]
        blocked = mask.clone()
        blocked[:, :, -1, -2] = -torch.inf
        rot = self.rope(x0, torch.arange(n, device=self.device)[None, :])
        h = x0
        masked_layers = {'baseline': (), 'layer0': (0,), 'layer16_only': (15,), 'layers1_16': range(16)}[mode]
        for i, layer in enumerate(self.layers):
            intervene = i in masked_layers
            m = blocked if intervene else mask
            if i < self.read_layer:
                out = layer(h, attention_mask=m, position_embeddings=rot, output_attentions=check)
                if check and intervene:
                    assert out[1][:, :, -1, -2].count_nonzero() == 0
                h = out[0]
                continue
            o, w = layer.self_attn(layer.input_layernorm(h), attention_mask=m, position_embeddings=rot)
            if check and intervene:
                assert w[:, :, -1, -2].count_nonzero() == 0
            local = o + layer.mlp(layer.post_attention_layernorm(o))
            t = h + o
            native_mlp = layer.mlp(layer.post_attention_layernorm(t))
            normal = t + native_mlp
            if check:
                expected = layer(h, attention_mask=m, position_embeddings=rot)[0]
                assert torch.equal(normal, expected)
            reads = [o[:, -1], local[:, -1], normal[:, -1].float() - x0[:, -1].float(),
                     o[:, -1].float() + native_mlp[:, -1].float()]
        return torch.stack([z.float().cpu() for z in reads], 1)


def fit(x, y, valid_x, valid_y, device):
    mean = x.mean(0)
    sd = x.std(0, unbiased=False).clamp_min(1e-6)
    x = ((x-mean)/sd).to(device)
    valid_x = ((valid_x-mean)/sd).to(device)
    y, valid_y = y.to(device), valid_y.to(device)
    classifier = torch.nn.Linear(x.shape[-1], int(y.max())+1, device=device)
    torch.nn.init.zeros_(classifier.weight)
    torch.nn.init.zeros_(classifier.bias)
    opt = torch.optim.AdamW(classifier.parameters(), lr=0.001, weight_decay=0.01)
    best = (-1, -float('inf'))
    rng = torch.Generator().manual_seed(20261125)
    for epoch in range(1, 101):
        for ids in torch.randperm(len(x), generator=rng).split(256):
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(classifier(x[ids]), y[ids])
            loss.backward()
            opt.step()
        with torch.no_grad():
            scores = classifier(valid_x)
            key = (int((scores.argmax(1)==valid_y).sum()), -float(torch.nn.functional.cross_entropy(scores, valid_y)))
            if key > best:
                best = key
                saved = dict(epoch=epoch, mean=mean, sd=sd, weight=classifier.weight.detach().cpu().clone(),
                             bias=classifier.bias.detach().cpu().clone())
    return saved


def run(weights, device):
    tokenizer = Tokenizer.from_file(str(weights/'tokenizer.json'))
    data = {lang: dataset(lang, tokenizer) for lang in ['en', 'zh']}
    write_json(ROOT/'dataset.json', data)
    backbone = Backbone(weights, device)
    results, preds, probes = [], [], {}
    for lang, rows in data.items():
        labels = sorted({r['b'] for r in rows})
        y = torch.tensor([labels.index(r['b']) for r in rows])
        ii = {s:[i for i,r in enumerate(rows) if r['split']==s] for s in SPLITS}
        test = ii['ordinary'] + ii['repaired'] + ii['semantic']
        features = {}
        for mode in MASKS:
            indices = list(range(len(rows))) if mode=='baseline' else test
            chunks = []
            for n in range(0, len(indices), 32):
                batch = [rows[i]['ids'] for i in indices[n:n+32]]
                chunks.append(backbone.read(batch, mode, n==0))
            features[mode] = dict(zip(indices, torch.cat(chunks)))
            print(lang, mode, len(indices), flush=True)
        baseline = torch.stack(list(features['baseline'].values()))
        for j, name in enumerate(READS):
            f = fit(baseline[ii['train'], j], y[ii['train']], baseline[ii['validation'], j], y[ii['validation']], device)
            probes[lang, name] = dict(**f, labels=labels)
            for mode in MASKS:
                for split in ['ordinary', 'repaired', 'semantic']:
                    idx = ii[split]
                    x = torch.stack([features[mode][i][j] for i in idx])
                    logits = torch.nn.functional.linear((x-f['mean'])/f['sd'], f['weight'], f['bias'])
                    p = logits.argmax(1)
                    n_ok = int((p==y[idx]).sum())
                    results.append(dict(language=lang, read=name, mask=mode, split=split, n=len(idx), correct=n_ok,
                                        accuracy=100*n_ok/len(idx), epoch=f['epoch']))
                    for i, k in zip(idx, p.tolist()):
                        preds.append(dict(language=lang, read=name, mask=mode, split=split, a=rows[i]['a'],
                                          b=rows[i]['b'], predicted=labels[k]))
    write_json(ROOT/'summary.json', results)
    with (ROOT/'predictions.csv').open('w') as fp:
        w = csv.DictWriter(fp, fieldnames=list(preds[0]))
        w.writeheader()
        w.writerows(preds)
    torch.save(probes, ROOT/'probes.pt')
    write_json(ROOT/'metadata.json', dict(seed=20261125, source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
               torch=torch.__version__, device=torch.cuda.get_device_name(device), weights=str(weights), verified_masks=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('weights', type=Path)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.weights, args.device)
