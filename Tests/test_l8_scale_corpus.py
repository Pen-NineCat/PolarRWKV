"""Independent checks of sign, scaling and categorical differences."""
import unittest
from Diagnostics import diag_l8_scale_corpus as d


class ScaleTest(unittest.TestCase):
    def test_effects(self):
        y = {(l,v,s):20+s+2*(l==12)+3*(v=="expanded")+4*(l==12 and v=="expanded")
             for l,v in d.CELLS for s in d.SEEDS}
        effects = d.factors(y)
        for k,val in dict(size=4,data=5,data_8=3,data_12=7,size_old=2,size_new=6,did=4,orthogonal=2).items():
            self.assertEqual(effects[k]["delta_by_seed"],[val]*3)

    def test_three_way(self):
        table = {(l,v,s,a):dict(x=5*s+(1+s)*(l==12 and v=="expanded" and a==d.H))
                 for l,v in d.CELLS for s in d.SEEDS for a in d.ARMS}
        q = d.design(table,["x"])
        self.assertEqual(q["between"][d.H+"-"+d.K]["x"]["did"]["delta_by_seed"],[1,2,3])
        self.assertEqual(q["between"][d.K+"-"+d.T]["x"]["did"]["delta"],0)
        self.assertEqual(q["contrasts"][d.H+"-"+d.T]["x"]["12_expanded"]["delta"],2)


if __name__=="__main__":
    unittest.main()
