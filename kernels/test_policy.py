"""Reproducible boundary examples for the single-context placement rule."""
from policy import Placement,Destination
from itertools import permutations
import math,unittest
class PlacementTests(unittest.TestCase):
    def setUp(self):
        self.p=Placement.load()
        self.shared=Destination(1,.6,.010,True,60.)
        self.empty=Destination(2,.5,.016,False)
    def test_empty(self):
        self.assertIsNone(self.p.choose([],1.))
    def test_deadline_precedes_score(self):
        slow=Destination(0,.500001,0.,False)
        self.assertEqual(self.p.choose([slow,self.empty],.5).node,2)
        self.assertTrue(self.p.choose([slow,self.empty],-.1).exceeds_deadline)
    def test_crossover_example(self):
        self.assertEqual(self.p.choose([self.shared,self.empty],1.).node,2)
        other=Destination(2,.5,.020,False)
        self.assertEqual(self.p.choose([self.shared,other],1.).node,1)
    def test_ties(self):
        nodes=[Destination(i,.5,.05,False,staying=i==3)for i in range(5)]
        for perm in permutations(nodes):self.assertEqual(self.p.choose(perm,1.).node,3)
        self.assertEqual(self.p.choose(nodes[:3][::-1],1.).node,0)
    def test_risk(self):
        self.assertEqual(self.p.context_risk(0),0)
        self.assertEqual(self.p.context_risk(1),1)
        with self.assertRaises(ValueError):self.p.context_risk(-.02)
        with self.assertRaises(ValueError):self.p.choose([Destination(1,math.nan,.2,False)],.1)
        with self.assertRaises(ValueError):self.p.choose([Destination(1,.1,.2,True,-1)],.1)
    def test_lifetime(self):
        self.assertEqual(self.p.overlap(self.empty),0)
        self.assertEqual(self.p.overlap(Destination(1,.1,.2,True)),self.p.stationary_overlap)
        self.assertEqual(self.p.overlap(Destination(1,.1,.2,True,10000.)),self.p.stationary_overlap)
        self.assertTrue(.0077<self.p.late_per_pair_second*self.p.overlap(self.shared)/self.p.miss_if_lost<.0079)
if __name__=='__main__':unittest.main()
