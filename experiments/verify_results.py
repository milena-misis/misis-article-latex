"""Validate saved benchmark paths, metrics, and reported feasibility."""
import csv, json, math
from pathlib import Path
import run as b
root=Path(__file__).resolve().parents[1]
rows=list(csv.DictReader((root/'results/runs.csv').open()))
maps={(m['terrain'],str(m['seed']),str(m['sigma'])):m for m in json.loads((root/'results/maps.json').read_text())}
paths=json.loads((root/'results/paths.json').read_text())
assert len(rows)==600 and len(maps)==120 and len(paths)==600
for r in rows:
    key='/'.join(r[k] for k in ('terrain','seed','sigma','method'))
    p=maps[r['terrain'],r['seed'],r['sigma']]['p'];path=paths[key]
    if path is None:
        assert r['found']=='0' and r['length_m']=='' and r['risk']=='' and r['successes']=='0'
        continue
    assert tuple(path[0])==b.START and tuple(path[-1])==b.GOAL
    assert len(set(map(tuple,path)))==len(path)
    threshold=b.THRESHOLD if r['method']=='cell_threshold' else .5
    for a,c in zip(path,path[1:]):
        assert tuple(c) in dict(b.neighbors(tuple(a),p,threshold))
    length,risk=b.metrics(path,p)
    assert math.isclose(length,float(r['length_m']),abs_tol=1e-10)
    assert math.isclose(risk,float(r['risk']),abs_tol=1e-10)
    assert 0<=int(r['successes'])<=int(r['trials'])
    if r['method']=='chance': assert risk<=b.DELTA+1e-12
for r in rows:
    if r['found']=='1':
        base=next(q for q in rows if all(q[k]==r[k] for k in ('terrain','seed','sigma')) and q['method']=='shortest')
        assert float(r['length_m'])>=float(base['length_m'])-1e-10
print('Verified 600 runs, 120 maps, path legality, metrics, risk budgets and length lower bounds.')
