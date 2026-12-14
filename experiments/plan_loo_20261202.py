"""최종 구성(⑦) 기준 단일 제거 실험 계획 (2026-12-02, 실험 지시서). 조건은 결과 전에 정했다.

10조건 × 100벽(700300 ~ 700399), 그 뒤 시험 배치 ⑦ 1조건(730000 ~ 730099, 2b절, 12-02 추가, 프로세스 12개). 단계마다 2조건 동시(조건마다 프로세스 6개 = 최대 12개), 단계는 차례로. 마지막에 집계.
시작값 700300 ~ 700399(개발 배치), 최종 평가 아님. 참값은 검측 · 정책의 판단과 동작에 쓰지 않는다(채점 · 기록에만).

실행: venv/bin/python -m wall3.supervisor --plan experiments.plan_loo_20261202
"""
W = "outputs/wall3"
PY = "venv/bin/python"
SUP_NAME = "supervisor_loo_20261202"
ORDER = [("none", "G0"), ("H", "G0v"), ("G1", "G2"), ("G2t", "G2w"), ("G3", "all")]


def out_of(d):
    return f"{W}/eval_loo_{d}_20261202"


def ev(d, out=None, seed0=700300, name=None, n=6):
    out = out or out_of(d)
    return dict(name=name or f"LOO_{d}", kind="summary", module="wall3.eval_loo", out=out,
                cmd=[PY, "-m", "wall3.eval_loo", "--out", out, "--condition", f"loo_{d}", "--seed0", str(seed0),
                     "--chunks", str(n), "--parallel", str(n), "--env-version", "main_v1_eval"])


TEST_OUT = f"{W}/eval_loo_test_none_20261202"     # 2b절 시험 배치: ⑦ 1조건, 730000 ~ 730099, 10조건 뒤 한 번


REPORT = f"{W}/report_loo_20261202.json"
STAGES = [(f"LOO_{a}_{b}", [ev(a), ev(b)]) for a, b in ORDER] + [
    ("LOO_test", [ev("none", TEST_OUT, 730000, "LOO_test_none", n=12)]),
    ("LOO_report", [dict(name="LOO_report", kind="rc", module="experiments.report_loo_20261202", out=REPORT,
                         cmd=[PY, "-m", "experiments.report_loo_20261202", "--out", REPORT], log=f"{W}/report_loo_20261202.txt")]),
]
