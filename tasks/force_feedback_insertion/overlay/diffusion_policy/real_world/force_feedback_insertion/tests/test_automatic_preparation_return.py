import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from force_dp.preparation_check import check_preparation
from force_dp.force import KUNWEI_SOURCE

class AutomaticPreparationReturn(unittest.TestCase):
    def run_case(self, reports):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        (root/"preparation_checks").mkdir()
        store = SimpleNamespace(root=root, flush=Mock(), manifest={
            "start": {}, "counts":{"success":0},
            "episodes":[{"status":"success","force_quality":"pending_return"}]})
        force = SimpleNamespace(source=KUNWEI_SOURCE)
        with patch("force_dp.preparation_check._check_preparation_once", side_effect=reports) as check, \
             patch("force_dp.preparation_check.restore_preparation_joints") as restore:
            result=check_preparation(None,force,store)
        return store,result,check,restore
    def test_success_after_recovery_uses_final_check_for_qualification(self):
        store,result,check,restore=self.run_case([
            {"passed":False,"reasons":["force_mean_offset:Mx"],"path":"preparation_checks/check_0001.json"},
            {"passed":True,"reasons":[],"path":"preparation_checks/check_0002.json"}])
        restore.assert_called_once()
        self.assertEqual(check.call_count,2)
        self.assertEqual(store.manifest["counts"]["success"],1)
        episode=store.manifest["episodes"][0]
        self.assertEqual(episode["qualified_return_check"],"preparation_checks/check_0002.json")
        self.assertEqual(len(episode["post_return_force_checks"]),2)
    def test_persistent_offset_returns_failure_after_one_motion(self):
        reports=[{"passed":False,"reasons":["force_mean_offset:Mx"],"path":f"preparation_checks/check_{i:04d}.json"} for i in (1,2)]
        store,result,check,restore=self.run_case(reports)
        restore.assert_called_once()
        self.assertFalse(result["passed"])
        self.assertEqual(check.call_count,2)
        self.assertEqual(store.manifest["counts"]["success"],0)
    def test_sensor_fault_does_not_trigger_motion(self):
        store,result,check,restore=self.run_case([
            {"passed":False,"reasons":["force_mean_offset:Mx","force_stale"],"path":"preparation_checks/check_0001.json"}])
        restore.assert_not_called()
        self.assertEqual(check.call_count,1)
        self.assertEqual(store.manifest["counts"]["success"],0)
    def test_pass_does_not_trigger_motion(self):
        store,result,check,restore=self.run_case([
            {"passed":True,"reasons":[],"path":"preparation_checks/check_0001.json"}])
        restore.assert_not_called()
        self.assertEqual(store.manifest["counts"]["success"],1)


    def test_orientation_error_triggers_one_recovery(self):
        store,result,check,restore=self.run_case([
            {"passed":False,"reasons":["preparation_orientation_error"],"path":"preparation_checks/check_0001.json"},
            {"passed":True,"reasons":[],"path":"preparation_checks/check_0002.json"}])
        restore.assert_called_once()
        self.assertTrue(result["passed"])
        self.assertEqual(store.manifest["counts"]["success"],1)

    def test_combined_force_and_pose_error_triggers_recovery(self):
        store,result,check,restore=self.run_case([
            {"passed":False,"reasons":["force_mean_offset:My,Mz","preparation_orientation_error","preparation_position_error"],"path":"preparation_checks/check_0001.json"},
            {"passed":True,"reasons":[],"path":"preparation_checks/check_0002.json"}])
        restore.assert_called_once()
        self.assertTrue(result["passed"])
