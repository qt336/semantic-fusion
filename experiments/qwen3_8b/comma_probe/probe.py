"""Run one language/format against the archived layer-15 affine reader."""
import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "layer16_probe"))
from run import Backbone


def load_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def input_for(row, prefix, tokenizer, language, fmt):
    lead = " " if language == "en" else ""
    sep = {"plain": lead, "comma": ", " if language == "en" else ",",
           "comma_space": ", "}[fmt]
    start = tokenizer.decode(prefix, skip_special_tokens=False) + lead
    before_b = start + row["a"] + sep
    through_b = before_b + row["b"]
    full = through_b + sep + tokenizer.decode([int(row["c_id"])]).strip() + (". " if language == "en" else "。")
    enc = tokenizer.encode(full, add_special_tokens=False)
    def span(lo, hi):
        return [i for i, (s, e) in enumerate(enc.offsets) if e > lo and s < hi]
    a = span(len(start), len(start) + len(row["a"]))
    b = span(len(before_b), len(through_b))
    ids = enc.ids[:b[-1]+1]
    assert enc.ids[:len(prefix)] == prefix and a == [len(prefix)]
    assert ids[a[0]] == int(row["a_id"])
    if fmt == "plain":
        assert ids == prefix + [int(row["a_id"]), int(row["b_id"])]
    elif language == "en" or fmt == "comma":
        assert ids == prefix + [int(row["a_id"]), 11, int(row["b_id"])]
    return ids, a[0], b


@torch.inference_mode()
def read(model, seq, a, b, masked):
    h = model.emb[torch.tensor(seq)].to(model.device)
    n = h.shape[1]
    mask = torch.full((n, n), -torch.inf, device=h.device, dtype=h.dtype).triu(1)[None, None]
    if masked:
        mask[:, :, b, a] = -torch.inf
    rot = model.rope(h, torch.arange(n, device=h.device)[None, :])
    for i, layer in enumerate(model.layers):
        if i < model.read_layer:
            out = layer(h, attention_mask=mask, position_embeddings=rot, output_attentions=masked)
            if masked:
                assert out[1][:, :, b, a].count_nonzero().item() == 0
            h = out[0]
        else:
            o, attn = layer.self_attn(layer.input_layernorm(h), attention_mask=mask, position_embeddings=rot)
            if masked:
                assert attn[:, :, b, a].count_nonzero().item() == 0
            mlp = layer.mlp(layer.post_attention_layernorm(h + o))
            return (o[:, -1].float() + mlp[:, -1].float()).cpu()


def run(language, fmt, weights, output):
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    folder = ROOT / "layer16_probe" / ("english_idioms" if language == "en" else "chinese_idioms")
    archive = load_csv(folder / "split.csv")
    targets = {r["b"] for r in archive if r["split"] == "idioms"}
    rows = [r for r in archive if r["split"] in {"idioms", "random"} and r["b"] in targets]
    old = {(r["a"], r["b"], r["condition"]): r["prediction"] for r in load_csv(folder / "predictions.csv")}
    config = json.loads((OUT / f"{language}_config.json").read_text())
    assert hashlib.sha256((folder / "split.csv").read_bytes()).hexdigest() == config["split_sha256"]
    tok = Tokenizer.from_file(str(weights / "tokenizer.json"))
    state = torch.load(folder / "probe.pt", map_location="cpu", weights_only=True)
    batches = defaultdict(list)
    for row in rows:
        ids, a, b = input_for(row, config["prefix"], tok, language, fmt)
        batches[len(ids), a, tuple(b)].append((row, ids))
    model = Backbone(weights, "cuda:0")
    output = []
    for (_, a, b), group in batches.items():
        b = list(b)
        for start in range(0, len(group), 32):
            batch = group[start:start+32]
            for masked, mode in [(False, "baseline"), (True, "layers1_16")]:
                x = read(model, [ids for _, ids in batch], a, b, masked)
                logits = torch.nn.functional.linear((x - state["mean"]) / state["sd"], state["weight"], state["bias"])
                for (r, ids), k in zip(batch, logits.argmax(1).tolist()):
                    pred = state["labels"][k]
                    output.append(dict(language=language, format=fmt, split=r["split"], a=r["a"], b=r["b"],
                                       masked=int(masked), prediction=pred, correct=int(pred == r["b"]),
                                       original_prediction=old[r["a"], r["b"], mode], original_b_id=r["b_id"],
                                       b_ids=" ".join(str(ids[i]) for i in b), input_ids=" ".join(map(str, ids))))
    with (output / f"{language}_{fmt}.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=output[0])
        writer.writeheader()
        writer.writerows(output)
    print(language, fmt, len(output), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("language", choices=["en", "zh"])
    parser.add_argument("format", choices=["plain", "comma", "comma_space"])
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/qwen_comma_probe"))
    args = parser.parse_args()
    run(args.language, args.format, args.weights, args.output)
