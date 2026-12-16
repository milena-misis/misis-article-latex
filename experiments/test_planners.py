"""Check optimality on an exhaustively enumerated small graph."""
import math
import unittest
import run as b

class PlannerTests(unittest.TestCase):
    def setUp(self):
        self.old = b.N,b.START,b.GOAL
        b.N,b.START,b.GOAL = 3,(1,0),(1,2)
        self.p=[[.999]*3,[1.,.80,.999],[.98]*3]
    def tearDown(self):
        b.N,b.START,b.GOAL = self.old
    def paths(self,p,threshold=.5):
        def visit(path):
            if path[-1]==b.GOAL:
                yield path; return
            for v,_ in b.neighbors(path[-1],p,threshold):
                if v not in path: yield from visit(path+[v])
        return list(visit([b.START]))
    def test_exact_optima(self):
        for method in b.METHODS:
            threshold=b.THRESHOLD if method=='cell_threshold' else .5
            paths=self.paths(self.p,threshold)
            if method=='chance':
                paths=[p for p in paths if b.metrics(p,self.p)[1]<=b.DELTA]
            def objective(path):
                length,risk=b.metrics(path,self.p)
                if method=='weighted': return length-b.WEIGHT*math.log1p(-risk)
                if method=='cvar': return length+b.WEIGHT*sum(min((1-self.p[y][x])/(1-b.ALPHA),1) for y,x in path[1:])
                return length
            actual=b.plan(self.p,method)
            self.assertAlmostEqual(objective(actual),min(map(objective,paths)),places=10)
    def test_infeasible(self):
        p=[[0.]*3 for _ in range(3)];p[1][0]=p[1][2]=1.
        for method in b.METHODS: self.assertIsNone(b.plan(p,method))
    def test_cell_threshold_is_not_path_guarantee(self):
        p=[[.991]*3 for _ in range(3)];p[1][0]=1.
        old=b.DELTA
        try:
            b.DELTA=.01
            path=b.plan(p,'cell_threshold')
            self.assertGreater(b.metrics(path,p)[1],b.DELTA)
            self.assertIsNone(b.plan(p,'chance'))
        finally: b.DELTA=old

if __name__=='__main__': unittest.main()
