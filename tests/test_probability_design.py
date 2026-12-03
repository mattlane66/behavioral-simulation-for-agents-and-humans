"""Enumerate every possible sample, independently verify point and variance."""
import itertools
from fractions import Fraction as F
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"behavioral-simulation"/"scripts"))
from mathematical_evaluation import run

def fixture():
    groups={"a":[("1",1,2),("2",3,7)],"b":[("3",2,3)],"c":[("4",8,5)]}
    probs={"a":F(1,2),"b":F(1,3),"c":F(3,4)}
    q={"operation":"bernoulli_cluster_frame_design","weight":.5,
       "design":dict.fromkeys(("complete_frame_attested","independent_cluster_bernoulli_attested","probabilities_frozen_before_sampling",
                              "predictions_frozen_before_sampling","weight_frozen_before_sampling","all_selected_cluster_labels_observed_attested"),True),
       "cluster_inclusion_probabilities":{k:float(v) for k,v in probs.items()},
       "frame":[{"unit_id":i,"cluster_id":k,"prediction":x} for k,rs in groups.items() for i,x,y in rs]}
    return q,groups,probs

class ProbabilityDesignTests(unittest.TestCase):
    def test_exact_enumeration(self):
        q,groups,p=fixture(); truth=F(17,4); points=[]; variances=[]; human=[]; hv=[]; probs=[]
        for flags in itertools.product((False,True),repeat=3):
            selected=[k for k,flag in zip(groups,flags) if flag]
            prob=F(1)
            for k,flag in zip(groups,flags): prob*=p[k] if flag else 1-p[k]
            q["selected_clusters"]=selected; q["labels"]=[{"unit_id":i,"human_outcome":y} for k in selected for i,x,y in groups[k]]
            r=run(q); self.assertFalse(r["grade_promotion"]); x=r["result"]
            self.assertIsNone(x["interval"])
            if not selected: self.assertEqual(x["status"],"EMPTY_SAMPLE_REALIZATION")
            # Explicit realized estimator from exact residual totals.
            exact=F(7,4)+sum(sum(F(y)-F(x,2) for _,x,y in groups[k])/p[k]/4 for k in selected)
            self.assertAlmostEqual(x["estimate"],float(exact))
            points.append(x["estimate"]); variances.append(x["estimated_design_variance"])
            human.append(x["human_only_estimate"]); hv.append(x["human_only_estimated_design_variance"]); probs.append(float(prob))
        for estimates,vs in ((points,variances),(human,hv)):
            self.assertAlmostEqual(sum(a*b for a,b in zip(probs,estimates)),float(truth))
            self.assertAlmostEqual(sum(a*(b-float(truth))**2 for a,b in zip(probs,estimates)),sum(a*b for a,b in zip(probs,vs)))

    def test_partial_cluster_and_certainty_rejected(self):
        q,_,_=fixture(); q["selected_clusters"]=["a"]; q["labels"]=[{"unit_id":"1","human_outcome":2}]
        with self.assertRaises(ValueError): run(q)
        q["selected_clusters"]=[]; q["labels"]=[]; q["cluster_inclusion_probabilities"]["a"]=1
        with self.assertRaises(ValueError): run(q)
        q["cluster_inclusion_probabilities"]["a"]=.5; q["design"]["independent_cluster_bernoulli_attested"]=False
        with self.assertRaises(ValueError): run(q)

if __name__=="__main__": unittest.main()
