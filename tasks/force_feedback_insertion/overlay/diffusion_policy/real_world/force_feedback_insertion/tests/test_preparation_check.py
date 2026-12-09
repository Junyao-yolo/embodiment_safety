import copy
import unittest
import numpy as np
from force_dp.preparation_check import evaluate, apply_return_result

CONFIG = {"window_s":3,"min_samples":100,"mean_sigma_multiplier":5,"std_ratio_limit":2,"position_error_limit_mm":5,"orientation_error_limit_deg":3,"position_motion_limit_mm":1,"rotation_motion_limit_deg":0.5,"gripper_width_error_limit_mm":2}
class PreparationChecks(unittest.TestCase):
    def setUp(self):
        self.reference = {"mean_raw":[100,200,300,10,20,30], "std_raw":[10,20,30,1,2,3]}
        self.start = {"pose":[.47,-.08,.35,0,0,0,1], "state":{"gripper_pos":.08}}
        raw=np.random.default_rng(7).normal(self.reference["mean_raw"],self.reference["std_raw"],(150,6))
        self.samples=[dict(raw=r.tolist(),mono=i*.02,received_mono=i*.02+.001,
                           bad=0,sequence=i) for i,r in enumerate(raw)]
        self.states=[dict(pose=self.start["pose"].copy(),gripper_pos=.08) for _ in range(30)]
    def check(self):
        return evaluate(self.samples,self.states,self.reference,self.start,CONFIG,3.)
    def test_stationary_noise_passes_without_changing_reference(self):
        saved=copy.deepcopy(self.reference)
        self.assertTrue(self.check()["passed"])
        self.assertEqual(self.reference,saved)
    def test_offset_is_rejected_instead_of_tared(self):
        for s in self.samples:s["raw"][1]+=200
        r=self.check()
        self.assertFalse(r["passed"])
        self.assertIn("force_mean_offset:Fy",r["reasons"])
        self.assertFalse(r["baseline_changed"])
    def test_noisy_window_is_rejected(self):
        for s in self.samples:s["raw"][2]=300+5*(s["raw"][2]-300)
        self.assertIn("force_noise_increase:Fz",self.check()["reasons"])
    def test_stale_data_is_rejected(self):
        r=evaluate(self.samples,self.states,self.reference,self.start,CONFIG,4.)
        self.assertIn("force_stale",r["reasons"])
    def test_wrong_position_and_gripper_are_rejected(self):
        self.states[-1]["pose"][0]+=.006
        self.states[-1]["gripper_pos"]=.03
        r=self.check()
        self.assertIn("preparation_position_error",r["reasons"])
        self.assertIn("gripper_state_differs_from_reference",r["reasons"])
    def test_static_contact_spike_is_rejected(self):
        self.samples[50]["raw"][3]+=40
        self.assertIn("force_static_spike",self.check()["reasons"])
    def test_success_qualifies_once_after_return(self):
        m={"counts":{"success":0},"episodes":[{"status":"success","force_quality":"pending_return"}]}
        apply_return_result(m,{"passed":True},"check1.json")
        apply_return_result(m,{"passed":True},"check2.json")
        self.assertEqual(m["counts"]["success"],1)
        self.assertEqual(m["episodes"][0]["force_quality"],"qualified")
    def test_failed_return_stays_excluded_after_retry(self):
        m={"counts":{"success":0},"episodes":[{"status":"success","force_quality":"pending_return"}]}
        apply_return_result(m,{"passed":False,"reasons":["force_mean_offset:Fy"]},"check1.json")
        apply_return_result(m,{"passed":True},"check2.json")
        self.assertEqual(m["counts"]["success"],0)
        self.assertEqual(m["episodes"][0]["force_quality"],"excluded_return_check")
    def test_pilot_warning_preserves_sample_but_large_offset_blocks(self):
        config=dict(CONFIG,mean_warning_sigma_multiplier=5,mean_sigma_multiplier=10)
        for sample in self.samples:sample["raw"][1]+=120
        report=evaluate(self.samples,self.states,self.reference,self.start,config,3.)
        self.assertTrue(report["passed"])
        self.assertEqual(report["warnings"],["force_mean_offset:Fy"])
        for sample in self.samples:sample["raw"][1]+=120
        report=evaluate(self.samples,self.states,self.reference,self.start,config,3.)
        self.assertFalse(report["passed"])
        self.assertIn("force_mean_offset:Fy",report["reasons"])

if __name__=="__main__":unittest.main()
