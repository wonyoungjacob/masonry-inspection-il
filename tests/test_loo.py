"""단일 제거 실험 도구 점검 (2026-12-02). 시뮬레이터 없이 줄별 검측 인자와 WallGatesLoo의 분기만 본다."""
import unittest

import numpy as np

from wall3.gates import WallGates
from wall3.gates_loo import WallGatesLoo
from wall3.gates_real import WallGatesReal
from wall3.rollout_loo import DROPS, FULL, gate_args
from experiments.report_loo_20261202 import PAIRS, ROWS, EXTRA, pair, verdict


class TestRows(unittest.TestCase):
    def test_full_is_final_config(self):
        a = gate_args("none")
        self.assertEqual((a["g1"], a["g2"], a["g3"], a["target"], a["g0"], a["g2t"]), (True, True, True, "held_grasp", "g0v", True))
        self.assertEqual(a["fixes"], ("k2", "k7"))

    def test_each_row_changes_only_its_gate(self):
        want = {"H": {"target"}, "G0v": {"fixes"}, "G1": {"g1"}, "G2": {"g2", "fixes", "g2t"}, "G2t": {"g2t"},
                "G2w": {"fixes"}, "G3": {"g3"}, "G0": {"g0"}}
        for d, keys in want.items():
            a = gate_args(d)
            self.assertEqual({k for k in FULL if a[k] != FULL[k]}, keys, d)
        self.assertEqual(gate_args("G0v")["fixes"], ("k7",))
        self.assertEqual(gate_args("G2w")["fixes"], ("k2",))
        self.assertEqual(gate_args("G2")["fixes"], ("k2",))
        self.assertIsNone(gate_args("all"))
        self.assertEqual(len(DROPS), 10)

    def test_report_rows_and_pairs(self):
        keys = [r[0] for r in ROWS + EXTRA]
        self.assertEqual(len(set(keys)), len(keys))
        for h, c, _ in PAIRS:
            self.assertIn(h, keys); self.assertIn(c, keys)
        self.assertEqual(sum(k.startswith("단일 제거") for _, _, k in PAIRS), 8)


def stub(g1_on, g2_on=True, g2t=True, g0="g0v"):
    """WallGatesLoo without __init__ (no env): records which branch ran."""
    g = object.__new__(WallGatesLoo)
    g.g1 = object() if g1_on else None
    g.on_g2, g.on_g2t, g.g0_mode, g.n_carry_no_g1 = g2_on, g2t, g0, 0
    g.default, g.ev = False, {}
    g.calls = []
    g._g0_mark_taken = lambda: g.calls.append("mark")
    def carry(fail=False):
        g.calls.append("carry")
        g.carrying = fail                       # success clears carrying
    g._carry_and_place = carry
    g._handback = lambda: g.calls.append("handback")
    return g


DEC = (3, None, {"t": 0})
ACT = np.zeros(7)


class TestTake(unittest.TestCase):
    def test_g1_off_still_carries(self):
        g = stub(g1_on=False)
        g._take(ACT, DEC, None)
        self.assertEqual(g.calls, ["mark", "carry"])
        self.assertEqual(g.n_carry_no_g1, 1)
        self.assertEqual(g.tgt, 3)

    def test_g1_off_carry_ik_fail_resets_policy(self):
        g = stub(g1_on=False)
        g._carry_and_place = lambda: g.calls.append("carry")      # leaves carrying True (as on IK failure)
        g._take(ACT, DEC, None)
        self.assertEqual(g.calls, ["mark", "carry", "handback"])

    def test_g1_on_grasped_carries_as_before(self):
        g = stub(g1_on=True)
        g._take(ACT, DEC, True)
        self.assertEqual(g.calls, ["mark", "carry"])
        self.assertEqual(g.n_carry_no_g1, 0)

    def test_g2t_off_never_carries(self):
        for g1_on, ok in ((True, True), (False, None)):
            g = stub(g1_on=g1_on, g2t=False)
            g._take(ACT, DEC, ok)
            self.assertEqual(g.calls, [])
            self.assertTrue(g.carrying)

    def test_g2_off_never_carries(self):
        g = stub(g1_on=False, g2_on=False)
        g._take(ACT, DEC, None)
        self.assertEqual(g.calls, [])

    def test_g0_mode_selects_grasp_code(self):
        self.assertIsNot(WallGates._g0_grasp, WallGatesReal._g0_grasp)
        for mode, fn in (("g0", WallGates._g0_grasp), ("g0v", WallGatesReal._g0_grasp)):
            g = stub(True, g0=mode)
            seen = []
            orig = fn
            try:
                if mode == "g0":
                    WallGates._g0_grasp = lambda self, i: seen.append(("g0", i))
                else:
                    WallGatesReal._g0_grasp = lambda self, i: seen.append(("g0v", i))
                g._g0_grasp(5)
            finally:
                if mode == "g0":
                    WallGates._g0_grasp = orig
                else:
                    WallGatesReal._g0_grasp = orig
            self.assertEqual(seen, [(mode, 5)])


class TestPair(unittest.TestCase):
    def test_pair_units_and_verdict(self):
        n = 100
        vh = {"bricks": np.full(n, 15), "pass_A": np.full(n, 15), "pass_B": np.full(n, 14), "complete": np.zeros(n), "spec": np.zeros(n)}
        vc = {"bricks": np.full(n, 16), "pass_A": np.full(n, 16), "pass_B": np.full(n, 16), "complete": np.ones(n), "spec": np.ones(n)}
        p = pair(vh, vc)
        self.assertAlmostEqual(p["bricks"]["diff"], -100 / 16)
        self.assertEqual(p["bricks"]["diff_count"], -100)
        self.assertAlmostEqual(p["pass_B"]["diff"], -200)
        self.assertAlmostEqual(p["complete"]["diff"], -100)
        self.assertEqual(p["verdict_bricks"], "유의한 감소")
        self.assertEqual(verdict(-1, 1), "유의차 없음")
        self.assertEqual(verdict(0.1, 1), "유의한 증가")


if __name__ == "__main__":
    unittest.main()


class TestTestBatch(unittest.TestCase):
    def test_seed_rules(self):
        from wall3.rollout_loo import seeds_ok
        self.assertTrue(seeds_ok("none", [730000, 730099]))
        self.assertFalse(seeds_ok("G1", [730000]))
        self.assertFalse(seeds_ok("none", [700399, 730000]))
        self.assertFalse(seeds_ok("none", [730100]))
        self.assertTrue(seeds_ok("G1", [700300, 700399]))

    def test_boot_indep(self):
        from experiments.report_loo_20261202 import boot_indep, pair_indep
        self.assertEqual(boot_indep(np.full(50, 3.0), np.full(80, 1.0)), (2.0, 2.0))
        n = 100
        vx = {k: np.full(n, 16) if k in ("bricks", "pass_A", "pass_B") else np.ones(n) for k in ("bricks", "pass_A", "pass_B", "complete", "spec")}
        vy = {k: np.full(n, 15) if k in ("bricks", "pass_A", "pass_B") else np.zeros(n) for k in vx}
        p = pair_indep(vx, vy)
        self.assertAlmostEqual(p["bricks"]["diff"], 100 / 16)
        self.assertAlmostEqual(p["spec"]["diff"], 100)

    def test_plan_has_test_stage_last_before_report(self):
        import experiments.plan_loo_20261202 as P
        names = [n for n, _ in P.STAGES]
        self.assertEqual(names[-2:], ["LOO_test", "LOO_report"])
        cmd = P.STAGES[-2][1][0]["cmd"]
        self.assertEqual(cmd[cmd.index("--seed0") + 1], "730000")
        self.assertEqual(cmd.count("--chunks"), 1)
