import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"behavioral-simulation"/"scripts"))
from evaluation_extensions import *
from agent_primitives import *


class ExtendedSimulationTests(unittest.TestCase):
    def test_w1(self):
        self.assertEqual(ordinal_w1([0,0],[1,1],0,1),1)
    def test_item(self):
        rows=[{"unit_id":str(i),"human":{"a":i},"model":{"a":i+1}} for i in (0,1)]
        r=item_distortion({"rows":rows,"scales":{"a":[0,2]}})
        self.assertAlmostEqual(r["median_sd_ratio"],1)
        self.assertAlmostEqual(r["median_normalized_wasserstein"],.5)
    def test_retest(self):
        r=retest_accuracy({"rows":[{"unit_id":"a","human":[1,2],"model":[1,2],"retest":[1,0]}]})
        self.assertEqual(r["mean_person_retest_ratio"],2)
    def test_joint(self):
        rows=[{"unit_id":"a","human":["0","0"],"model":["0","1"]},
              {"unit_id":"b","human":["1","1"],"model":["1","0"]}]
        r=joint_distortion({"rows":rows})
        self.assertEqual(r["marginal_tvd"],[0,0]); self.assertEqual(r["joint_tvd"],1)
    def test_effect(self):
        control=[{"unit_id":str(i),"prediction":0,"human_outcome":0} for i in range(2)]
        treatment=[{"unit_id":str(i),"prediction":1,"human_outcome":1} for i in range(2,4)]
        r=intervention_effect({"control":control,"treatment":treatment,"design":"INDEPENDENT_ARMS","binary":True})
        self.assertAlmostEqual(r["human_standardized_effect"],math.pi)
        self.assertEqual(r["raw_effect_gap"],0)
    def test_allocation(self):
        r=ppi_allocation({"prediction_variance":1,"residual_variance":1,"weight":1,
                          "human_cost":1,"unlabeled_cost":1,"budget":20})
        self.assertEqual((r["n_human"],r["n_unlabeled"]),(10,10))
    def test_memory_permission(self):
        r=memory_retrieval({"now_hour":10,"k":2,"memories":[
            {"id":"private","permitted":False},
            {"id":"public","permitted":True,"last_access_hour":9,"importance":3,"relevance":.2}]})
        self.assertEqual([x["id"] for x in r["selected"]],["public"])
    def test_diffusion_order(self):
        r=branch_diffusion({"nodes":["a","b","c"],"edges":[["a","b"],["b","c"]],"steps":2,"seed":3,
            "initial_adopters":["a"],"branches":[{"id":"on","transmission":1,"independent_adoption":0,"abandonment":0}]})
        self.assertEqual(r["branches"]["on"][0]["active"],["a","b"])
        self.assertEqual(r["branches"]["on"][1]["active"],["a","b","c"])
