"""Distal wrist stiffness must agree in training and in a standalone bundle."""
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from s0_assets.registry import get_robot_spec, scale_upper_body_pd
from s0_bridge.export_onnx import Policy, build_deploy_yaml, load_checkpoint
from s0_train.engines.partymimic.robot import get_robot


def test_wrist_pd_train_and_export_preserve_action_space(tmp_path):
    base = get_robot_spec("unitree_g1_plus")
    w7 = dict(arm_pd_scale=.50, waist_pd_scale=.55)
    opts = dict(**w7, distal_wrist_pd_scale=1.25)
    prior = scale_upper_body_pd(base, **w7)
    spec = scale_upper_body_pd(base, **opts)
    assert prior == scale_upper_body_pd(base, **w7, distal_wrist_pd_scale=1.)
    assert spec.action_scale_list() == base.action_scale_list()
    assert spec.effort_limit_list() == base.effort_limit_list()
    assert spec.auxiliary_kp_list() == base.auxiliary_kp_list()
    assert [g.pattern for g in spec.actuators] == [g.pattern for g in base.actuators]
    for old, new in zip(prior.actuators, spec.actuators):
        assert replace(new, stiffness=old.stiffness, damping=old.damping) == old
    by_pattern = {a.target_names_expr[0]: (a.stiffness, a.damping)
                  for a in get_robot(base.name, **opts).robot_cfg().articulation.actuators}
    assert by_pattern[".*_wrist_(pitch|yaw)_joint"] == pytest.approx((25., 1.625))
    assert by_pattern[".*_(shoulder_roll|shoulder_yaw|elbow|wrist_roll)_joint"] == pytest.approx((17.5, 1.1))
    assert by_pattern["waist_(roll|pitch)_joint"][0] == pytest.approx(41.25)
    bundle = dict(out_onnx=Path("policy_s2.onnx"), interface="sparse5", H=10, K=10,
                  input_shapes={"proprio": [1]}, output_shapes={"action": [29]}, global_err="anchor")
    earlier = build_deploy_yaml(spec=prior, **bundle, **w7)
    ckpt = tmp_path / "policy.pt"
    model = Policy(146, 510, 29, obs_err=47, enc_hidden=(16,), dec_hidden=(16,))
    cfg = dict(robot=base.name, interface="sparse5", global_err="anchor", enc_hidden="16", dec_hidden="16")
    torch.save(dict(pi=model.state_dict(), args={**cfg, **opts}), ckpt)
    _, restored_args, restored = load_checkpoint(ckpt)
    assert restored.kp_list() == spec.kp_list() and restored.kd_list() == spec.kd_list()
    export = build_deploy_yaml(spec=restored, **bundle, **{k: restored_args[k] for k in opts})
    assert "distal_wrist_pd_scale" not in earlier and export["distal_wrist_pd_scale"] == 1.25
    for name in ("joint_kp", "joint_kd"):
        for i, joint in enumerate(spec.joint_names):
            scale = 1.25 if joint.endswith(("wrist_pitch_joint", "wrist_yaw_joint")) else 1.
            assert export[name][i] == pytest.approx(earlier[name][i] * scale)
    assert export["action_scale"] == earlier["action_scale"]


def test_invalid_distal_gains_rejected():
    base = get_robot_spec("unitree_g1_plus")
    for v in (0., -1., float("inf"), float("nan")):
        with pytest.raises(ValueError, match="distal_wrist_pd_scale"):
            scale_upper_body_pd(base, distal_wrist_pd_scale=v)
    mixed = tuple(replace(g, pattern=".*_wrist_(pitch|yaw)_joint|neck_pitch_joint")
                  if g.pattern == ".*_wrist_(pitch|yaw)_joint" else g for g in base.actuators)
    with pytest.raises(ValueError, match="mixes distal wrists"):
        scale_upper_body_pd(replace(base, actuators=mixed), distal_wrist_pd_scale=1.25)
