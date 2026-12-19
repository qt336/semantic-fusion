"""Verify archived results without models, datasets, PyTorch or network access."""
import pathlib,json,gzip,hashlib,math
ROOT=pathlib.Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
summary=read(ROOT/'summary.json')
assert summary['completed']==summary['expected']==5
for seed in range(101,106):
 p=ROOT/f'seed{seed}';end=read(p/'training_complete.json');history=read(p/'evals.json')
 assert end['epoch']==1199 and end['updates']==60000 and history[-1]==end['metrics']
 assert [v['epoch'] for v in history]==list(range(0,1200,5))+[1199]
 assert all(v['optimizer_updates']==50*(v['epoch']+1) for v in history)
 with gzip.open(p/'train.log.gz','rt') as f:
  progress=[json.loads(s[9:]) for s in f if s.startswith('PROGRESS ')]
 assert progress[-1]['optimizer_updates']==60000
 audit=read(p/'data_audit.json')
 assert audit['old_total_adjacent_counts']==audit['new_total_adjacent_counts']
 assert all(v==0 for v in audit['retrieval_forbidden_counts'].values())
 assert all(v==30000 for row in audit['domain_pair_matrix'] for v in row)
 assert next(r for r in summary['records'] if r['seed']==seed)['new']==end['metrics']
for key,stat in summary['stats'].items():
 assert abs(sum(r['new'][key] for r in summary['records'])/5-stat['new_mean'])<1e-10
probe=ROOT/'linear_probe_appendix_f_20261219'
predictions=0
for seed in [101,102,103,104,105]:
 result=read(probe/f'result_seed{seed}.json')
 history=read(probe/f'history_seed{seed}.json')
 best=max(x['validation_correct'] for x in history)
 assert result['selected_probe_epoch']==next(x['epoch'] for x in history if x['validation_correct']==best)
 with gzip.open(probe/f'predictions_seed{seed}.json.gz','rt',encoding='utf-8') as f:rows=json.load(f)
 ordinary=rows['ordinary']
 assert len(ordinary['labels'])==len(ordinary['predictions'])==2648
 assert sum(a==b for a,b in zip(ordinary['labels'],ordinary['predictions']))==result['ordinary']['correct']
 predictions+=len(ordinary['labels'])
 for pair,values in rows['pairs'].items():
  a,b=map(int,pair.split(','))
  assert len(values['labels'])==2560 and all(x==b for x in values['labels'])
  for mode in ['baseline','masked']:
   p=values[mode];m=result['pairs'][pair][mode]
   assert len(p)==m['n']==2560
   assert sum(x==b for x in p)==m['correct']
   assert sum(x==a for x in p)==m['first']
   assert abs(m['accuracy']-m['correct']/m['n'])<1e-7
   predictions+=len(p)
count=0
for line in (ROOT/'MANIFEST.sha256').read_text().splitlines():
 h,name=line.split('  ',1)
 assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h,name
 count+=1
print(json.dumps(dict(status='passed',completed_training_seeds=5,probe_seeds=5,predictions_verified=predictions,checksummed_files=count),indent=2))
