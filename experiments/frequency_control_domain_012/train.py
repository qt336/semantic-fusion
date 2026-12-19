import argparse, json, math, random, time, os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
import original_training as base

ROOT = Path(os.environ.get("FREQUENCY_RUN_ROOT", Path(__file__).resolve().parent))

def numerator(model, rows, weights):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(rows[:, :-1])
        targets = rows[:, 1:].clone()
        targets[targets == 335] = -100
        ce = F.cross_entropy(logits.reshape(-1,339), targets.reshape(-1),
                             ignore_index=-100, reduction="none").reshape_as(weights)
        return (ce * weights).sum()

def evaluate(model, bundle, batch_size):
    model.eval()
    args = SimpleNamespace(eval_batch_size=batch_size, min_retrieval_len=3, max_retrieval_len=6)
    result = base.evaluate_retrieval(model, torch.device("cuda"), bundle, args, True)
    for split in ["train", "held"]:
        rows = bundle[f"arith_{split}_eval_rows"]
        pos = torch.full((len(rows),), 5, dtype=torch.long)
        probs = base.read_probabilities(model, torch.device("cuda"), rows, pos, batch_size, True)
        predictions = probs.argmax(-1)
        answers = bundle[f"arith_{split}_eval_answers"]
        ops = bundle[f"arith_{split}_eval_operation_ids"]
        for d, name in enumerate(base.OP_NAMES):
            mask = ops == d
            result[f"arith_{name}_{split}"] = float((predictions[mask] == answers[mask]).float().mean())
        if split == "held":
            for p, (x,y) in enumerate(base.HELD_CHUNKS):
                mask = bundle["arith_held_eval_pair_ids"] == p
                result[f"arith_pair{x}{y}_held"] = float((predictions[mask] == answers[mask]).float().mean())
    model.train()
    return result

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--microbatch", type=int, default=512)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(2)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(.20)
    torch.cuda.manual_seed_all(args.seed)
    run = ROOT / f"seed{args.seed}"
    b = torch.load(run/"data_bundle.pt", map_location="cpu", weights_only=False)
    rows, weights = b["train_rows"], b["train_weights"]
    model = base.Model(339,256,8,4).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=.1)
    epochs, batch = 1200, 8190
    steps_per_epoch = math.ceil(len(rows)/batch)
    total_updates = epochs * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda u: base.learning_rate_factor(u,500,total_updates,.1))
    config = dict(seed=args.seed, epochs=epochs, global_batch_size=batch,
                  microbatch_size=args.microbatch, gradient_accumulation=True,
                  steps_per_epoch=steps_per_epoch, total_updates=total_updates,
                  model="4 layers, 8 heads, d_model 256, d_ff 1024, RoPE, pre-LayerNorm",
                  vocab_size=339, parameter_count=sum(p.numel() for p in model.parameters()),
                  precision="bf16", learning_rate=1e-3, min_lr=1e-4, warmup_updates=500,
                  weight_decay=.1, optimizer="AdamW", betas=[.9,.999], eps=1e-8,
                  eval_every=5, gradient_clip=None, domain_loss_weight=1.,
                  gpu_visible_device=__import__("os").environ.get("CUDA_VISIBLE_DEVICES"),
                  inference_batch_size=args.microbatch)
    start_epoch, updates, history = 0, 0, []
    last = run/"last.pt"
    if last.exists() and not args.smoke:
        s = torch.load(last,map_location="cpu",weights_only=False)
        model.load_state_dict(s["model"]);optimizer.load_state_dict(s["optimizer"])
        scheduler.load_state_dict(s["scheduler"])
        start_epoch, updates = s["epoch"]+1, s["optimizer_updates"]
        history = json.loads((run/"evals.json").read_text()) if (run/"evals.json").exists() else []
        history = [h for h in history if h["epoch"] < start_epoch]
    if not args.smoke:
        base.atomic_json(run/"config.json",config)
    print("CONFIG "+json.dumps(config),flush=True)
    start = time.monotonic(); durations=[]
    model.train()
    for epoch in range(start_epoch,epochs):
        order = torch.randperm(len(rows),generator=torch.Generator().manual_seed(args.seed+epoch))
        for offset in range(0,len(rows),batch):
            tick=time.monotonic()
            idx=order[offset:offset+batch]
            macro_rows=rows[idx]; macro_weights=weights[idx]
            denom=float(macro_weights.sum())
            optimizer.zero_grad(set_to_none=True)
            loss_sum=torch.zeros((),device="cuda")
            for m in range(0,len(idx),args.microbatch):
                rr=macro_rows[m:m+args.microbatch].cuda()
                ww=macro_weights[m:m+args.microbatch].cuda()
                loss_n=numerator(model,rr,ww)
                (loss_n/denom).backward()
                loss_sum+=loss_n.detach()
            optimizer.step();scheduler.step()
            torch.cuda.synchronize()
            updates+=1;durations.append(time.monotonic()-tick)
            loss=float(loss_sum)/denom
            if not math.isfinite(loss):raise RuntimeError("Nonfinite training loss")
            status=dict(seed=args.seed,epoch=epoch,optimizer_updates=updates,
                        total_updates=total_updates,loss=loss,lr=optimizer.param_groups[0]["lr"],
                        elapsed_seconds=time.monotonic()-start,
                        recent_seconds_per_update=float(np.median(durations[-50:])),
                        peak_allocated_GB=torch.cuda.max_memory_allocated()/2**30,
                        peak_reserved_GB=torch.cuda.max_memory_reserved()/2**30)
            if args.smoke and updates>=3:
                base.atomic_json(ROOT/"smoke_result.json",status)
                print("SMOKE_OK "+json.dumps(status),flush=True);return
            if not args.smoke and (updates==1 or updates%10==0):
                base.atomic_json(run/"progress.json",status)
                print("PROGRESS "+json.dumps(status),flush=True)
        if epoch%5==0 or epoch==epochs-1:
            metrics=evaluate(model,b,args.microbatch)
            record=dict(epoch=epoch,optimizer_updates=updates,elapsed_seconds=time.monotonic()-start,**metrics)
            history.append(record);base.atomic_json(run/"evals.json",history)
            print("EVAL "+json.dumps(record),flush=True)
        if epoch%25==0 or epoch==epochs-1:
            base.atomic_torch_save(last,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                 scheduler=scheduler.state_dict(),epoch=epoch,optimizer_updates=updates,config=config))
        if epoch==epochs-1:
            base.atomic_json(run/"training_complete.json",dict(epoch=epoch,updates=updates,metrics=history[-1]))
            print("TRAINING_COMPLETE",args.seed,flush=True)

if __name__=="__main__":
    main()
