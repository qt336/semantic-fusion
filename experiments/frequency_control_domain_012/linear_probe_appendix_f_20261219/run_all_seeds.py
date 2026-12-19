import pathlib,json,shutil,time
import torch
import appendix_f_probe as m
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
p=m.OUT
p.mkdir(parents=True,exist_ok=True)
data=torch.load(p/'probe_data.pt',map_location='cpu',weights_only=False) if (p/'probe_data.pt').exists() else m.get_data()
for name in ['summary.json','complete.json']:
 backup=p/(name.replace('.json','_seed101_103.json'))
 if not backup.exists() and (p/name).exists():shutil.copy2(p/name,backup)
results=[]
for seed in [101,102,103,104,105]:
 f=p/f'result_seed{seed}.json'
 if not f.exists():m.run(seed,data)
 results.append(json.loads(f.read_text()))
aggregate={'ordinary':sum(r['ordinary']['accuracy'] for r in results)/len(results)}
for mode in ['baseline','masked']:
 aggregate[mode]={key:sum(r['pairs'][key][mode]['accuracy'] for r in results)/len(results) for key in data['pairs']}
 aggregate[mode]['target_pair_mean']=sum(aggregate[mode][key] for key in ['0,1','0,2','2,1'])/3
m.atomic('summary.json',dict(results=results,aggregate=aggregate))
m.atomic('complete.json',dict(completed=time.strftime('%Y-%m-%d %H:%M:%S'),seeds=[101,102,103,104,105]))
print('ALL_FIVE_COMPLETE '+json.dumps(aggregate),flush=True)
