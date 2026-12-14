"""학습된 LeRobot 체크포인트(ACT · Diffusion)를 전처리 · 후처리와 함께 불러온다. wall3 롤아웃과 experiments 진단이 쓴다.

팀 작업 저장소의 eval_policy.py(초기 벽돌 환경 평가기)에서 load_policy만 그대로 옮겼다. torch · lerobot이 필요하다(requirements-train.txt).
"""
import os

import torch

# 롤아웃은 MuJoCo 스레드 하나 + 작은 CPU 텐서라 torch 기본 스레드 수를 쓰면 느려진다(원본과 같은 설정).
torch.set_num_threads(int(os.environ.get("EVAL_THREADS", "1")))


def load_policy(ckpt: str, device: str, rename_map: dict | None = None, n_action_steps: int | None = None):
    """Load a LeRobot (>=0.6) checkpoint together with its pre/post-processor pipelines.

    In lerobot 0.6 observation normalisation and action un-normalisation live in the saved
    `policy_preprocessor` / `policy_postprocessor` pipelines, not inside the policy, so calling
    `policy.select_action` on raw observations silently produces garbage actions.
    """
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from lerobot.configs.policies import PreTrainedConfig
    cfg = PreTrainedConfig.from_pretrained(ckpt)
    cfg.device = device
    if n_action_steps:
        # how long the policy runs open loop before it looks again: ACT 100 steps (5 s), SmolVLA 50 (2.5 s),
        # Diffusion 32 (1.6 s).  Lowering it at inference time costs nothing but compute.
        cfg.n_action_steps = n_action_steps
    cls = get_policy_class(cfg.type)
    policy = cls.from_pretrained(ckpt, config=cfg)
    policy.eval()
    overrides = {"device_processor": {"device": device}}
    if rename_map:
        overrides["rename_observations_processor"] = {"rename_map": rename_map}
    pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=ckpt, preprocessor_overrides=overrides)
    return policy, cfg, pre, post
