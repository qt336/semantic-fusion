import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
records=[]
for seed in range(101,106):
    p=ROOT/f"seed{seed}"
    if not (p/"training_complete.json").exists():continue
    new=json.loads((p/"training_complete.json").read_text())["metrics"]
    old=json.loads((p/"original_e1199.json").read_text())
    records.append(dict(seed=seed,new=new,original=old))
keys=["qgen_acc","q01_acc","q02_acc","q21_acc","q01_first","q02_first","q21_first"]
stats={k:{"new_mean":float(np.mean([r["new"][k] for r in records])),
          "new_seed_sd":float(np.std([r["new"][k] for r in records],ddof=1)) if len(records)>1 else None,
          "original_mean":float(np.mean([r["original"][k] for r in records]))} for k in keys} if records else {}
summary=dict(completed=len(records),expected=5,records=records,stats=stats,
 limitation="Numeric-token counts and target-bigram counts match exactly. Added domain token increases the adjacent-position denominator and shifts arithmetic positions; this is not a single-variable frequency intervention.")
(ROOT/"summary.json").write_text(json.dumps(summary,indent=2))
lines=["# Domain-only arithmetic with frequency-matched 01/02/21","",f"Completed seeds: {len(records)}/5","",
"| seed | qgen | q01 | q02 | q21 |","|---|---:|---:|---:|---:|"]
for r in records:lines.append("| "+str(r["seed"])+" | "+" | ".join(f'{r["new"][k]*100:.2f}%' for k in keys[:4])+" |")
lines+=["",summary["limitation"]]
(ROOT/"RESULTS.md").write_text("\n".join(lines)+"\n")
print(json.dumps(summary),flush=True)
