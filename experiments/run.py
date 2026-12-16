"""Deterministic synthetic benchmark; Python 3 standard library only.
Run from any directory: python3 experiments/run.py
No physical robot simulation or empirically calibrated terrain probabilities.
"""
import csv, heapq, json, math, platform, random, statistics, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
N, D, TRIALS = 25, .25, 1000
START, GOAL = (12, 1), (12, 23)
SIGMAS = (.005, .015, .03, .05)
METHODS = ('shortest', 'weighted', 'cell_threshold', 'chance', 'cvar')
WEIGHT, ALPHA, DELTA, THRESHOLD = 10., .9, .1, .99

def cdf(x):
    return .5 * math.erfc(-x / math.sqrt(2))

def make_map(kind, seed, sigma):
    rng = random.Random(seed)
    cy, cx = 12 + rng.uniform(-2, 2), 12 + rng.uniform(-2, 2)
    amplitude = rng.uniform(.32, .48)
    z = []
    for y in range(N):
        row = []
        for x in range(N):
            hill = amplitude * math.exp(-((x-cx)**2/12 + (y-cy)**2/24))
            step = amplitude * .48 if abs(x-cx)<3 and abs(y-cy)<5 else 0.
            row.append(hill if kind == 'hill' else step if kind == 'step' else hill + step)
        z.append(row)
    p = []
    for y in range(N):
        row = []
        for x in range(N):
            a, b = max(0,y-1), min(N-1,y+1)
            c, d = max(0,x-1), min(N-1,x+1)
            gx, gy = (z[y][d]-z[y][c])/((d-c)*D), (z[b][x]-z[a][x])/((b-a)*D)
            slope = math.hypot(gx,gy)
            neighbors = [(yy,xx) for yy in range(a,b+1) for xx in range(c,d+1)]
            rough = math.sqrt(sum((z[yy][xx]-z[y][x]-gx*(xx-x)*D-gy*(yy-y)*D)**2 for yy,xx in neighbors)/len(neighbors))
            step_height = max(abs(z[yy][xx]-z[y][x]) for yy,xx in neighbors)
            # Illustrative independent Gaussian feature errors; not a Go2 calibration.
            prob = cdf((.7-slope)/(math.sqrt(2)*sigma/D))*cdf((.25-step_height)/(math.sqrt(2)*sigma))*cdf((.08-rough)/sigma)
            row.append(min(1.,max(1e-15,prob)))
        p.append(row)
    p[START[0]][START[1]] = 1.
    return {'terrain':kind,'seed':seed,'sigma':sigma,'height':z,'p':p}

def neighbors(v,p,threshold=.5):
    y,x=v
    for dy,dx in ((-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)):
        yy,xx=y+dy,x+dx
        if not (0<=yy<N and 0<=xx<N) or p[yy][xx]<threshold:
            continue
        # No diagonal corner cutting through cells excluded by this planner.
        if dy and dx and (p[y][xx]<threshold or p[yy][x]<threshold):
            continue
        yield (yy,xx),D*math.hypot(dy,dx)

def heuristic(v):
    return D*math.hypot(v[0]-GOAL[0],v[1]-GOAL[1])

def plan(p,method):
    if method=='chance':
        return constrained(p)
    threshold = THRESHOLD if method=='cell_threshold' else .5
    if p[GOAL[0]][GOAL[1]]<threshold:
        return None
    costs,parents={START:0.},{}
    queue=[(heuristic(START),0.,START)]
    while queue:
        _,g,v=heapq.heappop(queue)
        if g>costs[v]: continue
        if v==GOAL:
            path=[v]
            while v!=START:
                v=parents[v]; path.append(v)
            return path[::-1]
        for w,length in neighbors(v,p,threshold):
            q=p[w[0]][w[1]]
            penalty = -math.log(q)*WEIGHT if method=='weighted' else WEIGHT*min((1-q)/(1-ALPHA),1.) if method=='cvar' else 0.
            candidate=g+length+penalty
            if candidate<costs.get(w,math.inf):
                costs[w]=candidate;parents[w]=v
                heapq.heappush(queue,(candidate+heuristic(w),candidate,w))
    return None

def constrained(p):
    # Exact nondominated (length, negative log probability) labels.
    # No discretization of risk, no arbitrary cap on label count.
    budget=-math.log1p(-DELTA)
    labels=[(START,0.,0.,None)]
    active={0}; fronts={START:[0]}; queue=[(heuristic(START),0)]
    while queue:
        _,idx=heapq.heappop(queue)
        if idx not in active: continue
        v,length,risk,parent=labels[idx]
        if v==GOAL:
            path=[]
            while idx is not None:
                v,_,_,parent=labels[idx];path.append(v);idx=parent
            return path[::-1]
        for w,step in neighbors(v,p):
            ll,rr=length+step,risk-math.log(p[w[0]][w[1]])
            if rr>budget: continue
            old=fronts.get(w,[])
            if any(labels[j][1]<=ll and labels[j][2]<=rr for j in old): continue
            kept=[]
            for j in old:
                if ll<=labels[j][1] and rr<=labels[j][2]: active.discard(j)
                else: kept.append(j)
            j=len(labels);labels.append((w,ll,rr,idx));active.add(j)
            fronts[w]=kept+[j];heapq.heappush(queue,(ll+heuristic(w),j))
    return None

def metrics(path,p):
    length=sum(D*math.hypot(a[0]-b[0],a[1]-b[1]) for a,b in zip(path,path[1:]))
    success=math.prod(p[y][x] for y,x in path)
    return length,1-success

def run():
    out=ROOT/'results';out.mkdir(exist_ok=True)
    rows=[];maps=[];paths={}
    for kind in ('hill','step','mixed'):
        for seed in range(10):
            for sigma in SIGMAS:
                m=make_map(kind,seed,sigma);maps.append(m);p=m['p']
                # Identical random cell outcomes for all methods in a case.
                rng=random.Random(100000+seed*100+SIGMAS.index(sigma)+10000*('hill','step','mixed').index(kind))
                outcomes=[[rng.random() for _ in range(N*N)] for _ in range(TRIALS)]
                for method in METHODS:
                    t=time.perf_counter();path=plan(p,method);elapsed=(time.perf_counter()-t)*1000
                    key=f'{kind}/{seed}/{sigma}/{method}';paths[key]=path
                    length,risk=metrics(path,p) if path else (None,None)
                    successes=sum(all(u[y*N+x]<=p[y][x] for y,x in path) for u in outcomes) if path else 0
                    rows.append(dict(terrain=kind,seed=seed,sigma=sigma,method=method,found=int(path is not None),length_m=length,risk=risk,time_ms=elapsed,successes=successes,trials=TRIALS))
                print(kind,seed,sigma,flush=True)
    with (out/'runs.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (out/'maps.json').write_text(json.dumps(maps,separators=(',',':')))
    (out/'paths.json').write_text(json.dumps(paths,separators=(',',':')))
    summary=[]
    for sigma in SIGMAS:
        for method in METHODS:
            group=[r for r in rows if r['sigma']==sigma and r['method']==method]
            valid=[r for r in group if r['found']]
            summary.append(dict(sigma=sigma,method=method,found=len(valid),cases=len(group),length=statistics.mean(r['length_m'] for r in valid) if valid else None,risk=statistics.mean(r['risk'] for r in valid) if valid else None,median_ms=statistics.median(r['time_ms'] for r in group),success=sum(r['successes'] for r in group)/(TRIALS*len(group))))
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    (out/'environment.json').write_text(json.dumps(dict(python=platform.python_version(),platform=platform.platform(),processor=platform.processor(),seed_range=[0,9],grid=N,cell_m=D,trials=TRIALS,sigmas=SIGMAS,weight_m=WEIGHT,alpha=ALPHA,delta=DELTA,cell_threshold=THRESHOLD),indent=2))
    print(json.dumps(summary,indent=2))
if __name__=='__main__': run()
