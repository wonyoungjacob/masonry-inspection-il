# 모방학습 정책 + 검측 제어로 벽돌 쌓기

[![tests](https://github.com/wonyoungjacob/masonry-inspection-il/actions/workflows/tests.yml/badge.svg)](https://github.com/wonyoungjacob/masonry-inspection-il/actions/workflows/tests.yml)

**Imitation-learned policy + inspection control for a three-course masonry wall** · MuJoCo · UR10e + Robotiq 2F-140 · LeRobot ACT
연세대 건설환경공학과 2026-2 사회기반시스템종합설계 (스마트인프라연구실)

> 시연으로 학습한 ACT 정책만으로는 표준 벽돌 3단 16장 벽을 하나도 완성하지 못했다(벽돌 성공 12.5 %).
> 실패를 동작 단위로 추적해 원인마다 대책을 하나씩 더했고, 같은 벽체 100개에서 매번 짝 비교로 효과를 쟀다.
> 최종 구성은 **벽돌 1,600 / 1,600장 성공, 벽 완성 100 / 100, 표준시방서 시공 허용오차(KCS 41 34 00) 합격 96 / 100** 이다.
> 설계에 쓰지 않은 벽체 100개(시험 배치)에서도 **1,600 / 1,600장, 완성 100, 시방 합격 99** 로 같았다.
> 최종 구성에서 검측을 하나씩 빼 본 결과, **하나만 빼도 유의하게 떨어지는 필수 검측 제어는 4개**(H · G1 · G0v · G2)였다.
> 로봇 제어에는 도면 · 카메라 · 로봇 센서만 쓰고, 시뮬레이터의 정답 좌표는 채점에만 썼다.

| 실험 환경 | 최종 구성으로 완성한 벽 (시작값 700300) |
|---|---|
| ![UR10e, 카메라, 공급대, 3단 16자리 벽](docs/images/scene_overview.png) | ![최종 구성으로 완성한 3단 16장 벽](docs/images/final_config_wall_700300.png) |

모든 수치는 **시뮬레이션** 결과다. 따로 적지 않으면 **개발 배치 100벽(시작값 700300 ~ 700399)** 이고, 시험 배치(730000 ~ 730099)는 최종 구성만 한 번 쟀다. [한계](#한계) 참고.

---

## 문제

- 조적은 벽돌을 순서대로 쌓으므로 **한 장의 실패가 벽 전체의 실패**가 된다.
- 성공 시연만 학습한 정책은 잘못 집거나 놓아도 알아채지 못하고 그럴듯한 동작을 이어 간다.
- 로봇 분야의 성공률은 시공 품질을 말해 주지 않는다. 그래서 결과를 **표준시방서의 시공 허용오차 5항목**으로도 판정했다.

## 쌓기 제어 체계 (최종 구성)

정책은 다음 벽돌을 고르고 공급 칸으로 손을 가져간다. mm 정밀도가 필요한 구간은 측정값으로 움직이는 검측 제어가 맡는다.

| 작업 | 담당 (발표 · 보고서의 이름) | 쓰는 정보 |
|---|---|---|
| 다음 벽돌 선택, 공급 칸 접근 | 정책 (ACT) | 카메라 3대(128²), 관절 상태, 현재 차례의 도면 목표 |
| 집기 | **G0v** 카메라 집기 제어 | 손목 카메라 |
| 쥐었는지 확인 | **G1** 집었는지 확인 제어 | 손목 힘 센서, 집게 각도 |
| 든 벽돌의 목표 결정 | **H** 목표 자리 판별 제어 | 도면, 관절값 (쥔 순간 가장 가까운 공급 칸) |
| 운반 | **G2t** 목표 자리 운반 제어 | 도면, 관절값 |
| 놓기 전 보정 | **G2** 놓기 전 위치 맞추기 제어 · **G2w** 맞추기 범위 확대 | 작업대 RGB-D 카메라 |
| 놓은 뒤 확인 · 재배치 | **G3** 놓은 뒤 재배치 제어 | 작업대 RGB-D 카메라 |

**왜 H가 필요한가.** ACT는 짧은 구간만 보고 움직이므로, 16장을 한 번에 배우면 "지금 몇 번째 벽돌인지"가 헷갈린다. 그래서 시연을 벽돌 한 장씩 나눠 학습했다. 그래도 정책은 차례 입력을 무시하고 화면을 보고 집었다(100벽 중 81벽에서 3번째 벽돌을 2번째 차례에 놓음). H는 차례 번호가 아니라 **실제로 집은 위치**로 목표 자리를 정한다(판별 정확도 99.5 %).

## 설계 과정: 13 % → 100 %

한 번에 하나만 바꾸고 같은 100벽에서 다시 쟀다. 구간은 직전 단계 대비 벽 단위 부트스트랩(10,000회) 95 % 신뢰구간이다.

| 단계 | 바꾼 것 (찾은 원인) | 벽돌 성공 | IoU B 통과 | 완성 /100 | 시방 합격 /100 | 직전 대비 벽돌 성공 (%p) |
|---|---|---:|---:|---:|---:|---|
| ① | 처음 학습한 정책 + G1 · G2 · G3 | 13.0 % | 170 | 0 | 0 | – |
| ② | **시연 손목 방향 통일** 후 재학습 — 대칭 벽돌이라 시연의 손목 방향이 505 : 495로 갈려, 정책이 평균을 내 대각선으로 쥠 | 33.6 % | 259 | 0 | 0 | +20.6 [+18.6, +22.6] |
| ③ | **+ H** — 정책이 차례를 건너뛰어(81벽) 검측이 엉뚱한 자리 기준으로 보정함 | 53.4 % | 744 | 12 | 11 | +19.8 [+15.9, +23.9] |
| ④ | **+ G0** — 정책이 공급 벽돌 중심에서 3 ~ 4 cm 벗어난 곳을 겨눠 넘어뜨림 | 83.1 % | 1,139 | 59 | 59 | +29.7 [+23.3, +35.9] |
| ⑤ | + G2w | 85.3 % | 1,172 | 60 | 60 | +2.2 [−0.5, +4.9] 유의차 없음 |
| ⑥ | **+ G2t** — 남은 실패가 정책의 운반 구간에 몰림 | 91.4 % | 1,414 | 83 | 79 | +6.1 [−0.1, +12.2] (완성 +23 %p [+10, +36]) |
| ⑦ | **G0 → G0v** (손목 카메라로 재서 집기) + 무게 보상의 참값 위치 제거 | **100 %** | **1,590** | **100** | **96** | +8.6 [+4.6, +13.1] |
| 참고 | ② 정책에서 검측을 모두 끔 | 12.5 % | 0 | 0 | 0 | |

- 벽돌 성공 = 설계 자리에서 수평 45 mm · 높이 28.5 mm 안, 기울기 45° 미만(자리에 있는가). 정밀도는 3D IoU와 시방 5항목이 판정한다.
- ⑥ G2t는 벽돌 성공 차이의 95 % 구간이 0을 포함하지만, 완성(+23벽)과 IoU B 통과(+242장 [+133, +350])는 유의하게 늘었다.
- 최종 구성의 벽돌별 3D IoU 평균 0.984. 허용 범위(모서리가 수평 6 mm · 높이 3 mm 안) 안이 보장되는 벽돌(IoU 기준 B 통과) 1,590 / 1,600장.
- 불합격 4벽은 16장을 다 쌓았지만 ② 선 및 면 · ③ 수직도가 6 mm를 넘었다. 원인은 아직 확인하지 못했다.
- ⑦의 두 변경은 따로 나눠 쟀다. **G0v 효과 +8.1 %p [+4.2, +12.5]** (같은 날 짝 비교, 완성 +16벽 · 시방 +17벽), 무게 보상 변경 +0.6 %p [−2.8, +4.1] (유의차 없음, 실행 날짜 다름). 즉 ⑦의 향상은 G0v에서 나왔고, 참값을 뺀 무게 보상으로 성능이 떨어지지 않았다.
- 단계별 비교는 실행 날짜가 달라 그 사이 코드도 바뀌었다(초기 조건은 같음).

### 시험 배치 확인

설계에 쓰지 않은 벽체 100개(시작값 730000 ~ 730099)에서 최종 구성을 한 번 실행했다. 결과를 본 뒤 구성을 바꾸지 않았다.

| 실행 | 벽체 | 벽돌 성공 | IoU 기준 B 통과 | 완성 /100 | 시방 합격 /100 |
|---|---|---:|---:|---:|---:|
| 11-17 | 개발 배치 | 100 % | 1,590 | 100 | 96 |
| 12-02 (다시 실행) | 개발 배치 | 100 % | 1,594 | 100 | 98 |
| 12-02 | **시험 배치** | **100 %** | **1,598** | **100** | **99** |

- 시험 배치 − 개발 배치(12-02, 독립 두 표본): 벽돌 성공 0.0 %p, IoU B +4장 [−4, +13], 시방 +1벽 [−2, +5]. 유의차 없음.

## 단계별 기여도 (단일 제거, ⑦ 최종 구성 기준)

최종 구성에서 검측을 하나씩만 빼고, 같은 날 다시 실행한 최종 구성과 같은 100벽에서 짝 비교했다(leave-one-out ablation). 판정은 벽돌 성공 차이의 95 % 구간 상한이 0보다 작으면 유의한 감소.

| 뺀 검측 | 벽돌 성공 | IoU B 통과 | 완성 | 시방 합격 | 차이 (%p) [95 %] | 판정 |
|---|---:|---:|---:|---:|---|---|
| 없음 (⑦, 12-02 다시 실행) | 100 % | 1,594 | 100 | 98 | – | – |
| H 목표 자리 판별 | 12.5 % | 200 | 0 | 0 | −87.5 [−87.5, −87.5] | **유의한 감소** |
| G1 집었는지 확인 | 49.3 % | 713 | 0 | 0 | −50.7 [−51.5, −50.2] | **유의한 감소** |
| G0v 카메라 집기 | 65.0 % | 962 | 29 | 26 | −35.0 [−40.3, −29.8] | **유의한 감소** |
| G2 놓기 전 위치 맞추기 (G2w · G2t 포함) | 94.8 % | 1,304 | 85 | 85 | −5.2 [−8.3, −2.6] | **유의한 감소** |
| G2t 목표 자리 운반 | 99.6 % | 1,579 | 98 | 98 | −0.4 [−1.1, +0.0] | 유의차 없음 (경계값) |
| G2w 맞추기 범위 확대 | 100 % | 1,597 | 100 | 99 | 0.0 [0.0, 0.0] | 유의차 없음 |
| G3 놓은 뒤 재배치 | 100 % | 1,600 | 100 | 100 | 0.0 [0.0, 0.0] | 유의차 없음 |
| 모든 검측 (정책만) | 12.5 % | 0 | 0 | 0 | −87.5 [−87.5, −87.5] | 유의한 감소 |

![최종 구성 기준 단일 제거 실험의 조건별 지표 카드](docs/images/leave_one_out_final_cards.png)

- **가장 중요한 것은 H다.** H를 빼면 100벽 모두 벽당 2장에서 멈춰 정책만 돌린 것(200장)과 같다. 검측의 기준이 틀리면 검측이 쓸모가 없다.
- **G1이 없으면 쥐지 못한 집기도 그대로 운반 · 놓기로 넘어간다.** 벽당 운반이 16번에서 74번으로 늘고 완성 벽은 0이다.
- **G2는 자리에 놓는 것보다 놓는 정밀도에 기여한다.** 벽돌 성공은 5.2 %p 줄지만 IoU B 통과는 290장, 시방 합격은 13벽 준다.
- **G2t · G2w · G3는 하나만 빼면 다른 단계가 대신한다.** "기여가 없다"가 아니라 "하나만 빼서는 대신할 단계가 있었다"로 읽어야 한다. 둘 이상을 함께 빼는 실험은 하지 않았다.
- ⑤ 구성 기준의 이전 결과(11-11)는 [results/ablation_20261111](results/ablation_20261111/tables.md)에 참고로 남겼다.

## 측정 오차를 넣었을 때

최종 구성에 현장에서 생길 오차를 넣었다. A = 벽 등록 ± 3 mm · ± 0.3°, 카메라 보정 오차, 깊이 잡음, 힘 센서 잡음. B = 공급 팔레트 전체 30 mm 이동(도면에 반영 안 함).

| 오차 | 벽돌 성공 | IoU B 통과 | 완성 /100 | 시방 합격 /100 |
|---|---:|---:|---:|---:|
| 없음 | 100 % | 1,590 | 100 | 96 |
| A | 97.8 % (−2.2 %) | 475 (−70.1 %) | 94 (−6.0 %) | 93 (−3.1 %) |
| B | 100 % (0.0 %) | 1,600 (+0.6 %) | 100 (0.0 %) | 100 (+4.2 %) |
| A + B | 97.0 % (−3.0 %) | 476 (−70.1 %) | 92 (−8.0 %) | 92 (−4.2 %) |

괄호는 오차 없음 대비 상대 변화.

- **B (팔레트 이동):** G0v가 손목 카메라로 옮겨진 벽돌을 찾아 집었다. G0v는 도면의 공급 칸 중심 6 cm 안에서 넘겨받고 손 아래 8 cm를 보므로 30 mm 이동은 흡수된다. 오차 없음보다 조금 높은 것은 실행 간 흔들림이다. 30 mm만 확인했다.
- **A에서 IoU B 통과가 크게 준 이유:** 로봇은 오차가 든 벽 등록 위치에 맞춰 쌓으므로 벽 전체가 등록 오차만큼 밀린다(벽돌 중심 오차와 등록 오차의 상관 0.89 ~ 1.00). 밀린 양은 시방 허용오차 6 mm 안이라 시방 합격(93벽)은 유지됐다. 기준 B는 6 mm보다 훨씬 작은 어긋남에서 미달하는 엄격한 기준이다.
- 실패 14벽은 모두 같은 원인이었다: 공급 칸 10에서 **정책이 G0v가 넘겨받기 전에 벽돌을 먼저 건드림**(11벽은 넘어뜨림).

## 한계

면접에서 이 부분을 먼저 물어 주셔도 좋다.

- **시험 배치는 최종 구성만:** 설계 과정 · 단일 제거 · 오차 부여는 구성을 고르는 데 쓴 개발 배치 100벽에서 쟀다. 시험 배치도 같은 조건(공급 흩어짐 ± 10 mm · ± 10°)에서 초기 조건만 바꾼 벽체라 이 조건 밖으로의 일반화는 보여 주지 않는다.
- **시뮬레이션:** 모르타르 · 마찰 · 센서가 모두 모형이다. 넣은 오차가 현실의 오차를 다 담지는 못한다. 실제 로봇 실험은 없다. 벽 형상은 한 가지다.
- **정책의 몫이 작다.** 최종 구성에서 정책은 벽돌 선택과 공급 칸 접근만 한다. 같은 검측에 정책 대신 도면 순서대로 움직이는 대본 제어기를 넣으면 오차 4조건 **모두 완성 100 · 시방 합격 100벽**이었다
  (하이브리드 − 대본: 오차 없음 시방 −4 %p [−8, −1], A 완성 −6 %p [−11, −2], A + B 완성 −8 %p [−14, −3]; [원자료](results/final_config_robustness_20261116/report.txt)).
  공급 위치와 벽 배치가 정해진 이 조건에서는 학습 정책이 필요하다는 것을 보이지 못했다. 정책이 필요한 조건(비정형 공급, 새 배치, 접촉 작업)을 찾는 것이 다음 질문이다.
- **다른 정책으로 일반화 안 됨:** 같은 검측을 Diffusion Policy에 붙이면 벽에서 진행하지 못했다.
- **여러 번의 비교:** 비교마다 95 % 구간을 따로 계산했고(단일 제거 8번, ⑦ 나누기 2번, 시험 배치 1번) 여러 번 비교한 데 대한 보정은 하지 않았다. G2t 제거의 구간 상한 0.0은 경계값이다.
- **다음:** 실제 로봇에서 직접 시연으로 데이터셋을 모으고, 같은 검측 제어 단일 제거 비교를 다시 하는 것.

## 저장소 구조

```
wall3/                 환경 · 시연기 · 검측 · 채점 (재사용 코드)
  config.py            좌표계 · 단위 · 장면/대본/검측 설정 (값마다 근거 주석)
  scene.py             MuJoCo 장면: UR10e + 2F-140 + 벽돌 16장 + 공급대 + 모르타르 층
  ik.py, poses.py      6자유도 감쇠 최소자승 IK, 벽돌 자세 ↔ TCP 자세
  expert.py            IK 대본 시연기 (역동역학 피드포워드로 위치 서보 처짐 보정)
  g1.py, gates.py      검측 G0 · G1 · G2 · G2w · G3 · H
  gates_carry.py       G2t (운반)
  gates_real.py        G0v (손목 카메라 집기), 참값 없는 무게 보상 → 최종 구성
  gates_loo.py         최종 구성에서 검측을 하나씩 끄는 단일 제거 실험용 (rollout_loo.py, eval_loo.py)
  realism.py           오차 A · B 주입
  perception.py        RGB-D에서 벽돌 자세 추정 (참값 미사용)
  spec_metrics.py      KCS 41 34 00 시방 5항목 + 벽돌별 3D IoU (volume.py)
  collect.py           벽 단위 시연 수집 → to_lerobot.py → LeRobotDataset v3
  rollout*.py, eval_*.py  정책 / 대본 롤아웃과 조건 × 100벽 평가
  compare_ladder.py    같은 시작값끼리 짝 차이 + 벽 단위 부트스트랩 95 % 구간
  supervisor.py        여러 날 걸리는 실험을 무인으로 돌리는 감독 (재시작 · 상태 파일)
  fetch_assets.sh      로봇 · 집게 자산을 커밋 고정으로 내려받음
eval_policy.py         학습된 LeRobot 체크포인트 불러오기
experiments/           날짜별 실험 계획(plan_*) · 실패 진단(diag_*) 스크립트
tests/                 단위 · 통합 테스트 (지표, 검측 판정, 모르타르, 대본 제어기의 참값 미사용 등)
results/               위 표들의 원자료 요약(JSON/TXT)과 조건별 실험 계획
```

| results/ 폴더 | 내용 |
|---|---|
| [leave_one_out_final_20261202](results/leave_one_out_final_20261202/table.md) | ⑦ 최종 구성 기준 단일 제거 8조건, G0v 효과 나누기, 시험 배치 (발표 · 최종 보고서의 기여도 수치) |
| [all_stages_iou_recount_20261125](results/all_stages_iou_recount_20261125/iou_recount.txt) | ① ~ ⑦ · ⑤ 기준 역방향 제거 · 오차 조건 전체의 벽돌 성공 · 완성 · 시방 · IoU와 짝 차이 |
| [final_config_robustness_20261116](results/final_config_robustness_20261116/report.txt) | 최종 구성 × 오차 A · B, 하이브리드 대 대본 제어기, 실패 원인 집계 |
| [g2t_and_no_policy_20261116](results/g2t_and_no_policy_20261116/report.txt) | ⑥ G2t, ⑤ 구성의 정책 자리에 대본을 넣은 비교 |
| [ablation_20261111](results/ablation_20261111/tables.md) | 참고: ⑤ 구성 기준 역방향 제거(이전 결과), 추가 · 제외한 대책의 사다리 비교 |

## 실행

```bash
pip install -r requirements.txt          # 시뮬레이션 · 시연 수집 · 채점 (GPU 불필요)
pip install torch                        # 정책 · 대본 제어기 롤아웃에 필요 (대본만이면 CPU판으로 충분)
bash wall3/fetch_assets.sh               # UR10e(Menagerie) · Robotiq 2F-140(robosuite), 커밋 고정
pytest                                   # 91개 (torch 없으면 2개 건너뜀)

# 대본 시연을 MuJoCo 창에서 보기 (디스플레이 필요)
MUJOCO_GL=glfw python -m wall3.view_collect --seed 700000 --walls 1
```

Windows Git Bash에서는 `fetch_assets.sh`의 `/LICENSE` 같은 인자가 경로로 바뀌므로 `MSYS2_ARG_CONV_EXCL='/LICENSE;/robosuite' bash wall3/fetch_assets.sh`로 실행한다.

### 최종 실험 재현 순서 (②단계 이후 · 최종 구성에 쓴 정책)

연구 PC(Ubuntu, RTX 5090, CUDA 12.8)에서 돌린 순서다. 전체를 무인으로 돌리는 스크립트는 [`wall3/pipeline_v2.sh`](wall3/pipeline_v2.sh)(systemd 사용자 서비스 기준)이고, 아래는 같은 단계를 손으로 돌리는 명령이다.

```bash
pip install -r requirements-train.txt    # LeRobot · torch (GPU에 맞는 CUDA 빌드를 먼저 설치)
export PYTHONPATH=. MUJOCO_GL=egl

# 1) 시연 수집: 대본 main_v2(벽돌마다 손목 방향 한 갈래), 장면 main_v1, 시작값 710000부터 시방 합격 1,002벽
python -m wall3.collect --seed0 710000 --n 1100 --target-pass 1002 --workers 14 \
  --env-version main_v1 --expert-version main_v2 --out outputs/wall3/main_v2_20261022
python -m experiments.diag_demo_modes --raw outputs/wall3/main_v2_20261022 --out outputs/wall3/demo_modes.json   # 손목 갈림 없음 확인

# 2) LeRobot 변환: 1,000벽 = 16,000 에피소드 (710462 · 710548은 제외)
bash wall3/convert_parts.sh outputs/wall3/main_v2_20261022 1000 10 outputs/wall3/main_v2_20261022_parts \
  data/wall3_main_v2_20261022 --exclude-seeds 710462 710548

# 3) ACT 학습 (LeRobot 기본 설정 + 아래 인자; chunk 100, 10만 스텝)
lerobot-train --dataset.repo_id=local/wall3_main_v2_20261022 --dataset.root=data/wall3_main_v2_20261022 \
  --dataset.video_backend=torchcodec --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --steps=100000 --batch_size=32 --seed=1000 --num_workers=4 --save_freq=10000 \
  --output_dir=outputs/wall3/main_train_v2_20261022/act_s1000 --wandb.enable=false

# 4) 평가: 최종 구성 100벽 (조건: {act|script}_real_{none|A|B|AB})
python -m wall3.eval_real --out outputs/wall3/eval_final --condition act_real_none
#    최종 구성 기준 단일 제거 10조건 + 시험 배치 + 집계 (보고서 6.1 · 6.2절)
python -m wall3.supervisor --plan experiments.plan_loo_20261202
#    조건 하나만: loo_{none|H|G0v|G1|G2|G2t|G2w|G3|all|G0}
python -m wall3.eval_loo --out outputs/wall3/eval_loo_H --condition loo_H
```

- 설계 과정 ② ~ ⑥ 단계는 `python -m wall3.eval_gates --train-dir outputs/wall3/main_train_v2_20261022 --policies act --conditions all`(②; ③은 `all_held`)과 `experiments/plan_*`(④ ~ ⑥)으로 돌렸고, 조건 정의는 [results/](results/)의 실험 계획 JSON에도 있다. ① 단계만 이전 데이터(대본 main_v1, 손목 방향이 갈린 시연)로 학습한 정책을 썼다. 그 데이터셋은 Hugging Face [wonyoungjacob/ur10e-masonry-wall3-1000](https://huggingface.co/datasets/wonyoungjacob/ur10e-masonry-wall3-1000)에 공개돼 있다.
- `act_real_*` · `loo_*` 조건은 `outputs/wall3/main_train_v2_20261022/act_s1000/` 체크포인트를 읽는다(아래 Hugging Face에서 내려받기). `script_real_*`(대본 제어기)는 체크포인트 없이 돈다(torch는 필요).
- 한 벽에 드는 시간: 시연 수집 약 2.5분, 대본 제어기 + 검측 평가 약 2분(CPU 코어 1개).

### 학습된 정책 · 데이터 · 원자료 (Hugging Face)

| 무엇 | 저장소 | 크기 |
|---|---|---:|
| 최종 구성 정책 (ACT, 설계 과정 ② ~ ⑦ · 단일 제거 · 오차 실험) | [wonyoungjacob/ur10e-masonry-wall3-v2-act-s1000](https://huggingface.co/wonyoungjacob/ur10e-masonry-wall3-v2-act-s1000) | 0.21 GB |
| 같은 데이터의 Diffusion Policy | [wonyoungjacob/ur10e-masonry-wall3-v2-diffusion-s1000](https://huggingface.co/wonyoungjacob/ur10e-masonry-wall3-v2-diffusion-s1000) | 1.17 GB |
| ① 단계 정책 (v1 데이터) | [wonyoungjacob/ur10e-masonry-wall3-act-s1000](https://huggingface.co/wonyoungjacob/ur10e-masonry-wall3-act-s1000) | 0.21 GB |
| v2 시연 데이터셋 (1,000벽, 16,000 에피소드) | [wonyoungjacob/ur10e-masonry-wall3-v2-1000](https://huggingface.co/datasets/wonyoungjacob/ur10e-masonry-wall3-v2-1000) | 13.2 GB |
| v1 시연 데이터셋 (① 단계) | [wonyoungjacob/ur10e-masonry-wall3-1000](https://huggingface.co/datasets/wonyoungjacob/ur10e-masonry-wall3-1000) | 13.2 GB |
| 벽 단위 원자료 (rollout.json 469개 등 591파일, 파일별 sha256 목록) + 실행 환경 | [wonyoungjacob/ur10e-masonry-wall3-results](https://huggingface.co/datasets/wonyoungjacob/ur10e-masonry-wall3-results) | 0.04 GB |

- 최종 구성 정책은 내려받은 파일 7개가 원본과 sha256이 같고, 내려받아 돌린 시작값 700300 1벽이 원래 기록과 같았다(16 / 16장, 시방 합격, IoU 평균 0.985).
- 정책 폴더를 `outputs/wall3/main_train_v2_20261022/act_s1000/checkpoints/last/pretrained_model`에 두면 `act_real_*` · `loo_*` 조건이 그대로 읽는다. 결과 묶음은 저장소 루트에서 풀면 원래 경로(`outputs/wall3/...`)로 들어가고, `experiments/report_*` 집계 스크립트가 읽는 경로와 같다.

### 재현할 때 알아 둘 점

- **다시 학습한 정책은 원래 정책과 같지 않다.** GPU 연산이 매번 조금씩 달라 같은 시드로도 가중치가 달라진다. 그러면 ACT가 들어간 수치(설계 과정 · 단일 제거 · 오차 실험의 하이브리드)는 보고서와 정확히 같게 나오지 않는다. 대본 제어기 결과는 정책을 쓰지 않으므로 같게 나온다(시작값 700300 1벽 재실행으로 확인: 16 / 16장, 시방 합격).
- 그래서 보고서 수치를 확인할 때는 다시 학습하지 말고 위의 최종 구성 정책을 내려받아 쓴다. 데이터셋 · 체크포인트는 용량 때문에 이 저장소가 아니라 Hugging Face에 있다.
- 라이브러리 버전: 실험은 MuJoCo 3.13.0, LeRobot 0.6.1, torch 2.11.0+cu128, torchcodec 0.11.1, RTX 5090(드라이버 595.91)에서 돌렸다. 전체 목록은 [requirements-lock-research-pc.txt](requirements-lock-research-pc.txt), GPU · 드라이버는 [docs/environment_research_pc.json](docs/environment_research_pc.json). 테스트는 MuJoCo 3.13.0과 3.17.0 모두에서 통과한다.

## 만든 사람

- 정원영 (연세대 건설환경공학과, 스마트인프라연구실 학부연구생). 지도교수 김홍조.
- 연구 질문, 실험 설계(조건 · 판정 규칙 사전 고정), 실패 원인 추적, 검측 제어 설계, 결과 검증.
- 2026-2 사회기반시스템종합설계 14조 프로젝트로 진행했고, 최종 발표(2026-12-08)와 최종 보고서(2026-12)로 마무리했다. 이 저장소의 수치는 최종 보고서와 같다. ⑤ 단계 결과는 KSARC 2026에서 발표했다.
- 이 저장소는 팀 작업 저장소(비공개, 실험 지시서 · 보고서 · 발표 자료 포함)에서 **코드와 결과 요약만** 옮긴 정리판이다.

이 연구는 2026년도 정부(과학기술정보통신부)의 재원으로 한국연구재단의 지원을 받아 수행되었다(RS-2024-00457308).
외부 자산의 출처와 라이선스는 [THIRD_PARTY.md](THIRD_PARTY.md).

## 참고문헌

1. Zhao, T. Z. et al. (2023). Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware. RSS. (ACT)
2. Todorov, E. et al. (2012). MuJoCo: A Physics Engine for Model-Based Control. IROS.
3. 국가건설기준센터. KCS 41 34 00 조적공사.
4. Giftthaler, M. et al. (2017). Mobile Robotic Fabrication at 1:1 Scale: the In situ Fabricator. Construction Robotics, 1, 3–14.
