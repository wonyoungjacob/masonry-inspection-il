"""최종 구성(⑦) 기준 단일 제거 실험 집계 (2026-12-02, 실험 지시서 3 · 5절). 결과 파일만 읽는다.

지표 (지시서 3절, 결과 전에 고정)
  ① 벽돌 성공: 설계 자리가 채워짐(eval.slots_filled: 수평 45 mm · 높이 28.5 mm 안, 기울기 45° 미만) / 1600
  ② 3D IoU 통과: 채운 자리의 eval.iou ≥ 기준 A(온장 0.749 · 반장 0.702) · 기준 B(온장 0.959 · 반장 0.953) / 1600
  ③ 벽 완성: 16자리 모두 ① 성공 / 100      ④ 시방 합격: eval.spec_pass / 100
비교: 같은 시작값(벽)끼리 뺀 차이, 벽 단위 부트스트랩 95 % (10000번, 시드 0). ①은 %p(벽돌 성공률), ② · ③ · ④는 100벽 합의 차이.
판정(H3, ①만): 구간 상한 < 0 유의한 감소 · 하한 > 0 유의한 증가 · 그 밖 유의차 없음.

실행: PYTHONPATH=. venv/bin/python -m experiments.report_loo_20261202 --out outputs/experiments/report_loo_20261202.json
"""
import argparse, glob, json
from pathlib import Path

import numpy as np

from wall3.iou_recount import CONDS as OLD, SEEDS, boot, load, per_wall, sha16, summarize, thresholds

W = "outputs/wall3"


def loo(d):
    return f"{W}/eval_loo_{d}_20261202/loo_{d}_part*/rollout.json"


# (줄, 이름, 패턴)
ROWS = [
    ("0", "⑦ 최종 구성 (다시 실행)", loo("none")),
    ("1", "⑦ − H", loo("H")),
    ("2", "⑦ − G0v", loo("G0v")),
    ("3", "⑦ − G1", loo("G1")),
    ("4", "⑦ − G2 (G2w · G2t 포함)", loo("G2")),
    ("5", "⑦ − G2t", loo("G2t")),
    ("6", "⑦ − G2w", loo("G2w")),
    ("7", "⑦ − G3", loo("G3")),
    ("8", "⑦ − 모든 검측 (정책만)", loo("all")),
    ("9", "⑦에서 G0v → G0", loo("G0")),
]
_old = {c[0]: c[2] for c in OLD}
EXTRA = [  # 기존 결과 (다른 날짜): 실행 간 흔들림 · 무게 보상 비교 · 11-11 참고 표
    ("⑦11", "⑦ 최종 구성 (11-17 기록)", _old["⑦ 끝 구성 (11-17)"]),
    ("⑥", "⑥ Full + G2t (11-16 기록)", _old["⑥ Full + G2t (11-16)"]),
    ("⑤", "⑤ Full (11-10 기록)", _old["⑤ Full (11-10)"]),
    ("⑤−H", "⑤ − H", _old["Full − H"]),
    ("⑤−G0", "⑤ − G0", _old["Full − G0"]),
    ("⑤−G1", "⑤ − G1 (11-11 재측정)", _old["Full − G1 (11-11 재측정)"]),
    ("⑤−G2", "⑤ − G2 (G2w 포함)", _old["Full − G2"]),
    ("⑤−G2w", "⑤ − G2w", _old["Full − G2w"]),
    ("⑤−G3", "⑤ − G3", _old["Full − G3"]),
    ("⑤−all", "검측 없음 (정책만, 11-10)", _old["검측 없음 (정책만, 11-10)"]),
]
METRICS = [("bricks", "① 벽돌 성공"), ("pass_A", "② IoU 기준 A"), ("pass_B", "② IoU 기준 B"), ("complete", "③ 벽 완성"), ("spec", "④ 시방 합격")]
PAIRS = ([(r, "0", "단일 제거: 줄 0 대비") for r in "12345678"]
         + [("0", "9", "⑦단계 나누기: G0v 효과 (같은 날)"), ("9", "⑥", "⑦단계 나누기: 무게 보상 변경 효과 (실행 날짜 다름)"),
            ("0", "⑦11", "실행 간 흔들림: 줄 0 − 11-17 ⑦")]
         + [(r, "⑤", "참고: 11-11 ⑤ Full 기준") for r in ("⑤−H", "⑤−G0", "⑤−G1", "⑤−G2", "⑤−G2w", "⑤−G3", "⑤−all")])


TEST_PAT = f"{W}/eval_loo_test_none_20261202/loo_none_part*/rollout.json"     # 2b절 시험 배치 (⑦, 730000 ~ 730099)
TEST_SEEDS = list(range(730000, 730100))


def load_test(pattern=TEST_PAT):
    """{seed: wall}, [(path, sha16)]: exactly the 100 test-batch seeds, each once."""
    walls, files = {}, []
    for f in sorted(glob.glob(pattern)):
        for w in json.loads(Path(f).read_text())["walls"]:
            if w["seed"] in walls:
                raise ValueError(f"시작값 {w['seed']} 중복")
            walls[w["seed"]] = w
        files.append((f, sha16(f)))
    if sorted(walls) != TEST_SEEDS:
        raise ValueError(f"시험 배치 시작값이 730000 ~ 730099 100개가 아님 ({len(walls)}개)")
    return walls, files


def vectors(walls, seeds, half):
    """Per-wall metric vectors (seed order) for any seed list."""
    F, I = zip(*(per_wall(walls[s], half) for s in seeds))
    F, I = np.array(F), np.array(I)
    v = {"bricks": F.sum(1), "complete": (F.sum(1) == 16).astype(int),
         "spec": np.array([int(bool(walls[s]["eval"].get("spec_pass"))) for s in seeds])}
    for k in ("A", "B"):
        v[f"pass_{k}"] = ((I >= thresholds(half, k)[None]) & F).sum(1)
    return v


def boot_indep(x, y, n=10000, seed=0):
    """95 % interval of mean(x) − mean(y), x and y resampled independently (different walls)."""
    r = np.random.default_rng(seed)
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = x[r.integers(0, len(x), (n, len(x)))].mean(1) - y[r.integers(0, len(y), (n, len(y)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def pair_indep(vx, vy):
    out = {}
    for k, _ in METRICS:
        sc = 100 / 16 if k == "bricks" else 100
        lo, hi = boot_indep(vx[k], vy[k])
        out[k] = {"diff": float((np.mean(vx[k]) - np.mean(vy[k])) * sc), "ci": [lo * sc, hi * sc]}
    out["verdict_bricks"] = verdict(*out["bricks"]["ci"])
    return out


def half_flags():
    from wall3.config import design_slots
    return [bool(s["half"]) for s in design_slots()]


def cond_summary(walls, half):
    s, v = summarize(walls, half)
    v = {"bricks": v["filled"], "pass_A": v["pass_A"], "pass_B": v["pass_B"],
         "complete": (v["filled"] == 16).astype(int),
         "spec": np.array([int(bool(walls[x]["eval"].get("spec_pass"))) for x in SEEDS])}
    vals = {"bricks": s["bricks_filled"], "pass_A": s["pass_A"], "pass_B": s["pass_B"], "complete": s["walls_complete"],
            "spec": s["walls_spec_pass"], "iou_mean_1600": s["iou_mean_1600"]}
    return vals, v


def verdict(lo, hi):
    return "유의한 감소" if hi < 0 else ("유의한 증가" if lo > 0 else "유의차 없음")


def pair(vh, vc):
    out = {}
    for k, _ in METRICS:
        d = np.asarray(vh[k], float) - np.asarray(vc[k], float)
        sc = 100 / 16 if k == "bricks" else 100          # ①: %p of 1600 bricks; others: 100-wall sums
        lo, hi = boot(d)
        out[k] = {"diff": float(d.mean() * sc), "ci": [lo * sc, hi * sc], "diff_count": int(d.sum())}
    out["verdict_bricks"] = verdict(*out["bricks"]["ci"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} 이미 있음: 덮어쓰지 않음")
    half = half_flags()
    res = {"note": "개발 배치 100벽(700300 ~ 700399) · 최종 평가 아님 · 구간 = 벽 단위 부트스트랩 95 % (10000번, 시드 0)",
           "rows": {}, "pairs": [], "files": {}}
    vecs, names = {}, {}
    for key, name, pat in ROWS + EXTRA:
        walls, files = load(pat)
        vals, v = cond_summary(walls, half)
        res["rows"][key] = {"name": name, **vals,
                            "policy_resets_mean": (float(np.mean([walls[s].get("policy_resets", np.nan) for s in SEEDS]))
                                                   if "policy_resets" in walls[SEEDS[0]] else None)}
        res["files"][key] = files
        vecs[key], names[key] = v, name
    for h, c, kind in PAIRS:
        res["pairs"].append({"kind": kind, "h": h, "c": c, "name": f"{names[h]} − {names[c]}", **pair(vecs[h], vecs[c])})
    tw, tfiles = load_test()                                          # 2b절: 없으면 실패(감독이 알림)
    vt = vectors(tw, TEST_SEEDS, half)
    res["rows"]["T"] = {"name": "시험 배치: ⑦ 최종 구성 (730000 ~ 730099)", **{k: int(np.sum(vt[k])) for k, _ in METRICS}}
    res["files"]["T"] = tfiles
    assert all(np.array_equal(vectors(load(ROWS[0][2])[0], SEEDS, half)[k], vecs["0"][k]) for k, _ in METRICS)
    res["pairs"].append({"kind": "시험 배치 − 개발 배치 줄 0 (독립 두 표본)", "h": "T", "c": "0",
                         "name": "시험 배치 ⑦ − 개발 배치 ⑦ (줄 0)", **pair_indep(vt, vecs["0"])})
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))

    lines = [res["note"], "", "| 줄 | 조건 | ① 벽돌 성공 / 1600 | ② A | ② B | ③ 완성 / 100 | ④ 시방 / 100 |", "|---|---|---|---|---|---|---|"]
    for key, r in res["rows"].items():
        lines.append(f"| {key} | {r['name']} | {r['bricks']} ({r['bricks'] / 16:.1f} %) | {r['pass_A']} | {r['pass_B']} | {r['complete']} | {r['spec']} |")
    lines += ["", "| 구분 | 비교 | ① 벽돌 %p [95 %] | ① 판정 | ② A (장) | ② B (장) | ③ 완성 (벽) | ④ 시방 (벽) |", "|---|---|---|---|---|---|---|---|"]
    f = lambda m: f"{m['diff']:+.1f} [{m['ci'][0]:+.1f}, {m['ci'][1]:+.1f}]"
    for p in res["pairs"]:
        lines.append(f"| {p['kind']} | {p['name']} | {f(p['bricks'])} | {p['verdict_bricks']} | {f(p['pass_A'])} | {f(p['pass_B'])} | "
                     f"{f(p['complete'])} | {f(p['spec'])} |")
    txt = "\n".join(lines).replace("+-", "−").replace("[-", "[−").replace(", -", ", −").replace("| -", "| −")
    Path(str(out).replace(".json", ".md")).write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
