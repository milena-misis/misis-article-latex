"""Held-out parameter study. Standard library only; original benchmark retained."""
import csv, gzip, json, math, platform, random, statistics, time
from pathlib import Path
import run as b
OUT=b.ROOT/'results'/'extended'
SIGMAS=(.001,.0025,.005,.015,.03,.05)
TRAIN=range(10,20)
TEST=range(20,50)
KINDS=('hill','step','mixed')
GRID={
 'weighted':[{'weight':x} for x in (0.1,1.,10.,30.,100.,300.)],
 'cell_threshold':[{'threshold':x} for x in (.9,.95,.99,.995,.999)],
 'cvar':[{'weight':w,'alpha':a} for w in (1.,10.,30.,100.) for a in (.5,.9,.95)]}

def solve(p,method,params):
    b.WEIGHT=params.get('weight',10.)
    b.ALPHA=params.get('alpha',.9)
    b.THRESHOLD=params.get('threshold',.99)
    return b.plan(p,method)

def dump(name,data):
    (OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2))

def stats(rows):
    valid=[r for r in rows if r['found']]
    return dict(cases=len(rows),found=len(valid),safe=sum(r['found'] and r['risk']<=.1+1e-12 for r in rows),
        length=statistics.mean(r['length'] for r in valid) if valid else None,
        risk=statistics.mean(r['risk'] for r in valid) if valid else None,
        expected_success=statistics.mean(r['expected_success'] for r in rows),
        stress_success=statistics.mean(r['stress_success'] for r in rows),
        success=statistics.mean(r['successes']/1000 for r in rows) if 'successes' in rows[0] else None,
        median_ms=statistics.median(r['time_ms'] for r in rows) if 'time_ms' in rows[0] else None)

def record(path,p):
    length,risk=b.metrics(path,p) if path else (None,None)
    success=1-risk if path else 0.
    return dict(found=bool(path),length=length,risk=risk,expected_success=success,stress_success=success**1.25)

def main():
    OUT.mkdir(exist_ok=True)
    # Written before any outcomes are computed. No test cases enter selection.
    protocol=dict(train_seeds=list(TRAIN),test_seeds=list(TEST),sigmas=SIGMAS,grid=GRID,
      selection='lexicographic: maximize count of found paths with R<=0.1; then minimize mean length among found paths; then grid order',
      trials=1000,timing_repeats=3,stress='p_eval=p_plan**1.25; hypothetical calibration error, no physical evidence',
      bootstrap='2000 percentile replicates, resample seed clusters containing all three terrains',python=platform.python_version(),platform=platform.platform())
    dump('protocol.json',protocol)
    training=[];selection={}
    for sigma in SIGMAS:
        maps=[b.make_map(k,seed,sigma) for k in KINDS for seed in TRAIN]
        selection[str(sigma)]={}
        for method,grid in GRID.items():
            scores=[]
            for i,params in enumerate(grid):
                group=[]
                for m in maps:
                    r=record(solve(m['p'],method,params),m['p'])
                    r.update(sigma=sigma,method=method,parameter_index=i,terrain=m['terrain'],seed=m['seed'])
                    training.append(r);group.append(r)
                score=stats(group);score.update(params=params,index=i)
                scores.append(score)
            best=min(scores,key=lambda r:(-r['safe'],r['length'] if r['length'] is not None else math.inf,r['index']))
            selection[str(sigma)][method]=best
        print('selected',sigma,selection[str(sigma)],flush=True)
    dump('selection.json',selection);dump('training.json',training)
    rows=[];saved_maps=[];paths={}
    for sigma in SIGMAS:
        for kind in KINDS:
            for seed in TEST:
                m=b.make_map(kind,seed,sigma);saved_maps.append(m);p=m['p']
                case=[]
                variants=[(x,x,{}) for x in b.METHODS]+[(x+'_tuned',x,selection[str(sigma)][x]['params']) for x in GRID]
                for name,method,params in variants:
                    times=[]
                    for _ in range(3):
                        t=time.perf_counter();path=solve(p,method,params);times.append((time.perf_counter()-t)*1000)
                    r=record(path,p);r.update(sigma=sigma,terrain=kind,seed=seed,method=name,time_ms=statistics.median(times),successes=0)
                    case.append((r,path));paths[f'{kind}/{seed}/{sigma}/{name}']=path
                # Common random fields, generated only for cells used by any path.
                cells=sorted(set(tuple(v) for _,path in case if path for v in path))
                rng=random.Random(900000+seed*100+SIGMAS.index(sigma)+10000*KINDS.index(kind))
                for _ in range(1000):
                    good={v:rng.random()<=p[v[0]][v[1]] for v in cells}
                    for r,path in case:
                        if path and all(good[tuple(v)] for v in path):r['successes']+=1
                rows.extend(r for r,_ in case)
        print('tested',sigma,flush=True)
    with (OUT/'runs.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for name,obj in [('maps.json.gz',saved_maps),('paths.json.gz',paths)]:
        with (OUT/name).open('wb') as raw:
            with gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as f:f.write(json.dumps(obj,separators=(',',':')).encode())
    summary=[];terrain_summary=[]
    for sigma in SIGMAS:
        for method,_,_ in variants:
            group=[r for r in rows if r['sigma']==sigma and r['method']==method]
            s=stats(group);s.update(sigma=sigma,method=method);summary.append(s)
            for kind in KINDS:
                ss=stats([r for r in group if r['terrain']==kind]);ss.update(sigma=sigma,method=method,terrain=kind);terrain_summary.append(ss)
    dump('summary.json',summary);dump('by_terrain.json',terrain_summary)
    # Paired, seed-cluster bootstrap for the observed success-rate differences.
    lookup={(r['sigma'],r['method'],r['seed'],r['terrain']):r for r in rows}
    intervals=[]
    for sigma in SIGMAS:
        for method,base in [('weighted_tuned','weighted'),('cvar_tuned','cvar'),('chance','shortest')]:
            clusters=[statistics.mean((lookup[sigma,method,seed,k]['successes']-lookup[sigma,base,seed,k]['successes'])/1000 for k in KINDS) for seed in TEST]
            rng=random.Random(404);boot=sorted(statistics.mean(rng.choices(clusters,k=len(clusters))) for _ in range(2000))
            intervals.append(dict(sigma=sigma,method=method,baseline=base,difference=statistics.mean(clusters),low=boot[49],high=boot[1949]))
    dump('paired_intervals.json',intervals)
    print('Completed',len(training),'training and',len(rows),'test configurations.')
if __name__=='__main__':main()
