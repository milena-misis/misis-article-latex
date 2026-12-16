"""Audit held-out split, parameter selection, paths, and aggregates."""
import csv,gzip,json,math,statistics
import extended as e
import run as b
r=e.OUT
protocol=json.loads((r/'protocol.json').read_text())
assert set(protocol['train_seeds']).isdisjoint(protocol['test_seeds'])
training=json.loads((r/'training.json').read_text());selection=json.loads((r/'selection.json').read_text())
assert len(training)==4140
for sigma in e.SIGMAS:
 for method,grid in e.GRID.items():
  scores=[]
  for i,params in enumerate(grid):
   group=[x for x in training if x['sigma']==sigma and x['method']==method and x['parameter_index']==i]
   assert len(group)==30 and {x['seed'] for x in group}==set(e.TRAIN)
   s=e.stats(group);scores.append((-s['safe'],s['length'] if s['length'] is not None else math.inf,i))
  assert min(scores)[2]==selection[str(sigma)][method]['index']
with gzip.open(r/'maps.json.gz','rt') as f:maps={(x['terrain'],str(x['seed']),str(x['sigma'])):x for x in json.load(f)}
with gzip.open(r/'paths.json.gz','rt') as f:paths=json.load(f)
rows=list(csv.DictReader((r/'runs.csv').open()))
assert len(rows)==4320 and len(maps)==540 and len(paths)==4320
for x in rows:
 assert int(x['seed']) in e.TEST
 path=paths['/'.join(x[k] for k in ('terrain','seed','sigma','method'))]
 p=maps[x['terrain'],x['seed'],x['sigma']]['p']
 if path is None:
  assert x['found']=='False' and x['length']=='' and float(x['expected_success'])==0 and int(x['successes'])==0
  continue
 assert tuple(path[0])==b.START and tuple(path[-1])==b.GOAL
 assert len(set(map(tuple,path)))==len(path)
 method=x['method'].removesuffix('_tuned')
 params=selection[x['sigma']][method]['params'] if x['method'].endswith('_tuned') else {}
 threshold=params.get('threshold',.99) if method=='cell_threshold' else .5
 for a,c in zip(path,path[1:]):assert tuple(c) in dict(b.neighbors(tuple(a),p,threshold))
 length,risk=b.metrics(path,p)
 assert math.isclose(length,float(x['length']),abs_tol=1e-10)
 assert math.isclose(risk,float(x['risk']),abs_tol=1e-10)
 assert math.isclose(float(x['stress_success']),(1-risk)**1.25,abs_tol=1e-12)
 if method=='chance':assert risk<=.1+1e-12
 assert 0<=int(x['successes'])<=1000
for s in json.loads((r/'summary.json').read_text()):
 g=[x for x in rows if float(x['sigma'])==s['sigma'] and x['method']==s['method']]
 assert len(g)==90
 assert sum(x['found']=='True' for x in g)==s['found']
 assert sum(x['found']=='True' and float(x['risk'])<=.1+1e-12 for x in g)==s['safe']
 assert math.isclose(statistics.mean(int(x['successes'])/1000 for x in g),s['success'],abs_tol=1e-12)
print('Verified: disjoint train/test seeds, selection rules, 4140 training cases, 4320 test cases, 540 maps, all paths and summary metrics.')
# Independent minimum-risk Dijkstra certifies infeasibility for the budget search.
import heapq
certificates=[]
for m in maps.values():
 p=m['p'];dist={b.START:0.};queue=[(0.,b.START)]
 while queue:
  risk,v=heapq.heappop(queue)
  if risk>dist[v]:continue
  if v==b.GOAL:break
  for w,_ in b.neighbors(v,p):
   rr=risk-math.log(p[w[0]][w[1]])
   if rr<dist.get(w,math.inf):dist[w]=rr;heapq.heappush(queue,(rr,w))
 minimum=-math.expm1(-dist.get(b.GOAL,math.inf))
 path=paths[f"{m['terrain']}/{m['seed']}/{m['sigma']}/chance"]
 assert (path is not None)==(minimum<=.1+1e-12)
 certificates.append(dict(terrain=m['terrain'],seed=m['seed'],sigma=m['sigma'],minimum_risk=minimum,feasible=path is not None))
(r/'feasibility.json').write_text(json.dumps(certificates,indent=2))
print('Independent minimum-risk Dijkstra confirmed feasibility for all 540 test maps.')
