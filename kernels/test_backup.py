import unittest,itertools
from backup import Receiver,allocate,offer,discardable,serial_gap
class Cases(unittest.TestCase):
    def test_history(self):
        r=[(12,21),(43,48),(93,160)]
        for lo in range(165):
            for hi in (lo,lo+1,lo+30,lo+200):
                expect=len({i for a,b in r for i in range(a,b)if lo<=i<hi})
                self.assertEqual(serial_gap(r,lo,hi),expect)
        with self.assertRaises(ValueError):serial_gap([(15,24),(20,36)],0,40)
    def test_threshold(self):
        def stale(n,active=True,busy=False):
            return discardable([(1,1+n)],1,1+n,.07675515,1.,active=active,busy=busy)
        self.assertFalse(stale(13));self.assertTrue(stale(14))
        self.assertFalse(stale(14,busy=True));self.assertFalse(stale(22,active=False))
        self.assertFalse(discardable([(0,8)],0,8,.125,1.,active=True,busy=False))
    def test_margins(self):
        v=dict(new=True,delta=1024,memory=1536,cost=.5,work=.5,credit=1)
        self.assertTrue(offer(**v))
        for extra in [dict(memory=1535),dict(cost=.5001),dict(credit=0),dict(cost=float('inf'))]:
            self.assertFalse(offer(**(v|extra)))
        self.assertTrue(offer(**(v|dict(new=False,memory=1024,credit=0))))
    def test_placement(self):
        nodes=[Receiver(1,12000,1,1,1,0,0,.1),Receiver(2,8192,2,1,0,0,.1,.1),Receiver(3,8192,1,1,0,1,1,.2)]
        self.assertIsNone(allocate([],1000))
        for seq in itertools.permutations(nodes):
            self.assertEqual(allocate(seq,1024).node,3)
        with self.assertRaises(ValueError):allocate(nodes,8193)
if __name__=='__main__':unittest.main()
