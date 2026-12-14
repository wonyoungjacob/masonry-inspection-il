"""최종 구성(⑦) 기준 단일 제거 실험의 검측 (2026-12-02, 실험 지시서 2절).

⑦ = WallGatesReal(wall3/gates_real.py, 제약 A · B 끔): G0v + G1 + G2 + G2w + G2t + G3 + H, 무게 보상 = 도면상 위치.
기존 파일은 고치지 않는다. 이 하위 클래스는 두 가지만 켜고 끌 수 있게 한다(나머지 G1 · G2 · G3 · G2w · H는 기존 인자로 끈다).
  g0   "g0v" (⑦, 손목 카메라 집기) | "g0" (wall3/gates.py WallGates._g0_grasp: 도면의 공급칸 중심 · 방향에서 집기, ⑥과 같은 코드)
  g2t  True (⑦) | False: G1 '쥠' 뒤 운반을 넘겨받지 않음 → 정책이 운반하고 G2가 놓기 직전에 넘겨받음(WallGates._take, G2w 포함)
G1을 끈 경우 (구현 확인에서 찾은 것): WallGatesCarry는 g1_ok is True일 때만 운반을 넘겨받는다. G1이 꺼지면 g1_ok = None이라
  G2t까지 함께 꺼진다. 단일 제거에서는 G1만 꺼야 하므로, G1이 없으면 G1 순간(닫고 1.5 cm 들림)에 '확인 없이 쥔 것으로' 보고
  (wall3/gates.py `_g1_moment`의 'no check: treat as carrying'과 같은 뜻) G2t가 운반한다. 운반이 IK 실패로 정책에 남으면
  G2t가 팔을 이미 들어 올렸으므로 정책을 리셋한다(G1 켜짐에서는 `_g1_moment` 끝에서 리셋되는 것과 맞춤).
"""
from __future__ import annotations

from wall3.gates import WallGates
from wall3.gates_real import WallGatesReal

G0_MODES = ("g0v", "g0")


class WallGatesLoo(WallGatesReal):
    def __init__(self, env, policy=None, g0: str = "g0v", g2t: bool = True, **kw):
        if g0 not in G0_MODES:
            raise ValueError(f"g0 must be one of {G0_MODES}")
        super().__init__(env, policy, **kw)
        self.g0_mode, self.on_g2t = g0, bool(g2t)
        self.n_carry_no_g1 = 0

    def _take(self, act, dec, g1_ok):
        if not self.on_g2t:
            return WallGates._take(self, act, dec, g1_ok)
        if g1_ok is None and self.g1 is None:
            WallGates._take(self, act, dec, g1_ok)
            if self.on_g2:
                self.n_carry_no_g1 += 1
                self._g0_mark_taken()
                self._carry_and_place()
                if self.carrying:                       # carry IK failed: the brick stays with the policy, arm was lifted
                    self._handback()
            return
        return super()._take(act, dec, g1_ok)

    def _g0_grasp(self, i):
        if self.g0_mode == "g0":
            return WallGates._g0_grasp(self, i)
        return super()._g0_grasp(i)

    def summary_config(self):
        return {**super().summary_config(), "g0_mode": self.g0_mode, "g2t": self.on_g2t}
