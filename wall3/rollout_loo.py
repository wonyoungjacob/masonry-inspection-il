"""최종 구성(⑦) 기준 단일 제거 실험 롤아웃 (2026-12-02, 실험 지시서).

정책 ACT main_train_v2_20261022/act_s1000 (last). 검측은 wall3/gates_loo.WallGatesLoo(⑦ = WallGatesReal, 제약 A · B 끔).
--drop 으로 줄 하나를 고른다(DROPS). 벽 실행 · 채점은 wall3.rollout.run_wall, 제약 주입 호출은 rollout_real과 같은 순서로
(A · B 끔: 오차 0) 그대로 둔다. 벽마다 정책 리셋 횟수(policy_resets)를 기록한다(구현 확인용, 2절).

실행: MUJOCO_GL=egl PYTHONPATH=. venv/bin/python -m wall3.rollout_loo --drop none --env-version main_v1_eval \\
        --seeds 700300 ... --out outputs/wall3/<이름>
"""
import argparse, hashlib, json, os, subprocess, sys
from pathlib import Path

import numpy as np

SIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM))
ALLOWED = (700300, 700399)          # 개발 배치 (2절 10조건)
TEST = (730000, 730099)             # 시험 배치 (2b절, 12-02 사용자 지시): 줄 0(⑦)만, 10조건 뒤 한 번


def seeds_ok(drop, seeds):
    """개발 배치는 모든 줄, 시험 배치는 줄 0(drop none)만. 두 배치를 섞지 않는다."""
    dev = all(ALLOWED[0] <= s <= ALLOWED[1] for s in seeds)
    test = all(TEST[0] <= s <= TEST[1] for s in seeds)
    return dev or (test and drop == "none")
CKPT = "outputs/wall3/main_train_v2_20261022/act_s1000/checkpoints/last/pretrained_model"
FULL = dict(g1=True, g2=True, g3=True, target="held_grasp", fixes=("k2", "k7"), g0="g0v", g2t=True)
# 줄 이름 -> ⑦에서 바꾸는 것 (지시서 2절 표). None = 검측 없음(정책만)
DROPS = {
    "none": {},                                         # 0 ⑦ 최종 구성 (다시 실행)
    "H": {"target": "turn"},                            # 1 기준 자리 = 차례 번호 (11-11 Full − H와 같은 방식)
    "G0v": {"fixes": ("k7",)},                          # 2 집기를 정책이 직접 (11-11 Full − G0와 같은 방식)
    "G1": {"g1": False},                                # 3 쥠 확인 끔 (G2t는 G1 순간에 운반, gates_loo 머리말)
    "G2": {"g2": False, "fixes": ("k2",), "g2t": False},  # 4 G2 · G2w · G2t 함께 끔 (11-11 Full − G2와 같은 방식)
    "G2t": {"g2t": False},                              # 5
    "G2w": {"fixes": ("k2",)},                          # 6
    "G3": {"g3": False},                                # 7
    "all": None,                                        # 8 모든 검측 끔 (정책만)
    "G0": {"g0": "g0"},                                 # 9 추가: G0v → G0 (무게 보상은 도면상 위치 그대로)
}


def sha16(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def gate_args(drop):
    """WallGatesLoo arguments for a row (None = no gates)."""
    d = DROPS[drop]
    if d is None:
        return None
    return {**FULL, **d}


def make_gates(env, policy, drop):
    from wall3.g1 import G1Config
    from wall3.gates import GateConfig, fix_fields
    from wall3.gates_loo import WallGatesLoo
    a = gate_args(drop)
    if a is None:
        return None
    return WallGatesLoo(env, policy, g1=a["g1"], g2=a["g2"], g3=a["g3"], g0=a["g0"], g2t=a["g2t"],
                        g1_cfg=G1Config(thr_load=4.5, thr_angle=0.47),
                        cfg=GateConfig(pose_source="camera", target=a["target"], **fix_fields(list(a["fixes"]))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drop", choices=list(DROPS), required=True)
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--env-version", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--record-first", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if not seeds_ok(a.drop, a.seeds):
        raise SystemExit(f"시작값은 {ALLOWED} (모든 줄) 또는 {TEST} (줄 0만)")
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} 이미 있음: 덮어쓰지 않음")
    out.mkdir(parents=True)
    import torch
    if os.environ.get("OMP_NUM_THREADS"):
        torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    from wall3.config import scene_config, RETRACT_Q
    from wall3.scene import WallEnv
    from wall3.rollout import run_wall, LIMIT_S
    from wall3.realism import make_perturb, shift_pallet, noisy_ft, SALT
    from eval_policy import load_policy
    env = WallEnv(scene_config(a.env_version))
    q_ret = np.array(RETRACT_Q)
    holder = {"pert": None}
    orig_reset = env.reset

    def reset(seed, arm_q=None):
        orig_reset(seed, arm_q=arm_q)
        if holder["pert"] is not None:
            shift_pallet(env, holder["pert"])
        return env
    env.reset = reset
    policy, pcfg, pre, post = load_policy(a.ckpt, a.device, None, None)
    cfg_in = set(pcfg.input_features)
    n_reset = [0]
    orig_preset = policy.reset

    def counted_reset(*x, **k):
        n_reset[0] += 1
        return orig_preset(*x, **k)
    policy.reset = counted_reset
    gates = make_gates(env, policy, a.drop)
    files = ["wall3/rollout_loo.py", "wall3/gates_loo.py", "wall3/gates_real.py", "wall3/realism.py",
             "wall3/gates_carry.py", "wall3/gates.py", "wall3/rollout.py", "wall3/perception.py"]
    meta = {"drop": a.drop, "drop_change": DROPS[a.drop], "controller": "act", "policy_type": pcfg.type, "ckpt": a.ckpt,
            "n_action_steps": pcfg.n_action_steps, "A": False, "B": False, "env_version": a.env_version, "limit_s": LIMIT_S,
            "gates": ({**gates.summary_config(), "ff": "nominal"} if gates is not None else None),
            "git_commit": subprocess.check_output(["git", "-C", str(SIM), "rev-parse", "HEAD"], text=True).strip(),
            "code_sha16": {f: sha16(SIM / f) for f in files},
            "threads": os.environ.get("OMP_NUM_THREADS"),
            "scene_sha256": hashlib.sha256(json.dumps(env.cfg.to_dict(), sort_keys=True, default=float).encode()).hexdigest()}
    res = []
    for i, seed in enumerate(a.seeds):
        p = make_perturb(seed, False, False)
        holder["pert"] = p
        if gates is not None:
            gates.set_perturb(p, np.random.default_rng([seed, SALT, 1]), np.random.default_rng([seed, SALT, 2]))
        noisy_ft(env, p, np.random.default_rng([seed, SALT, 3]))
        rec = None
        if a.record_first and i == 0:
            from wall3.view_collect import Recorder
            rec = Recorder(env, out / f"wall_{seed}.mp4", label=f"LOO drop={a.drop} seed {seed}")
        r0, c0 = n_reset[0], getattr(gates, "n_carry_no_g1", 0)
        r = run_wall(env, policy, pre, post, cfg_in, seed, torch, rec, q_ret, gates)
        if rec is not None:
            rec.close()
        r["perturb"] = p.to_dict()
        r["policy_resets"] = n_reset[0] - r0
        r["carry_without_g1"] = getattr(gates, "n_carry_no_g1", 0) - c0
        res.append(r)
        ev, b = r["eval"], r["bricks"]
        cnt = {g: sum(len(x.get("gates", {}).get(g, [])) for x in b) for g in ("g0", "g1", "g2", "g2t", "g3")}
        print(f"[drop={a.drop}] seed {seed}: filled {sum(ev['slots_filled'])}/16, spec {ev['spec_pass']}, gate events {cnt}, "
              f"policy resets {r['policy_resets']}, wall {r['wall_clock_s']:.0f} s (sim {r['sim_s']:.0f} s)", flush=True)
        (out / "rollout.json").write_text(json.dumps({"meta": meta, "walls": res}, indent=1, default=float))
    env.close()


if __name__ == "__main__":
    main()
