"""Unit tests for distal wrist-payload 3D Steiner DR composition."""

from __future__ import annotations

import mujoco
import numpy as np
import torch

from s0_assets.hands import _quat_wxyz_to_mat, compose_rigid_bodies
from s0_assets.registry import get_robot_spec
from s0_train.engines.partymimic.dr import _PAYLOAD_BOX_UNIT_INERTIA, compose_distal_wrist_payload


def test_compose_distal_wrist_payload_identity_and_steiner_parity() -> None:
    spec = get_robot_spec("agibot_a3")
    model = mujoco.MjModel.from_xml_path(str(spec.mjcf_path))
    bids = [model.body(n).id for n in spec.wrist_bodies]

    m0 = torch.tensor(model.body_mass[bids], dtype=torch.float32)
    c0 = torch.tensor(model.body_ipos[bids], dtype=torch.float32)
    I0 = torch.tensor(model.body_inertia[bids], dtype=torch.float32)
    q0 = torch.tensor(model.body_iquat[bids], dtype=torch.float32)
    kg = torch.tensor([[0.0, 0.0], [1.03, 0.53]], dtype=torch.float32)

    m_new, c_new, I_new, q_new = compose_distal_wrist_payload(m0, c0, I0, q0, kg, offset_x=0.11)

    # Zero-payload rows must preserve exact default mass, COM, inertia, and principal frame.
    assert torch.allclose(m_new[0], m0)
    assert torch.allclose(c_new[0], c0)
    assert torch.allclose(I_new[0], I0)
    assert torch.allclose(q_new[0], q0)

    # Loaded rows must match exact 3D Steiner composition in s0_assets.hands.
    for side_idx, load in enumerate((1.03, 0.53)):
        bid = bids[side_idx]
        R0 = _quat_wxyz_to_mat(model.body_iquat[bid])
        I0_body = R0 @ np.diag(model.body_inertia[bid]) @ R0.T
        Ip_body = load * np.diag(_PAYLOAD_BOX_UNIT_INERTIA)
        ref_m, ref_c, ref_I, ref_q = compose_rigid_bodies(
            [
                (float(model.body_mass[bid]), model.body_ipos[bid], I0_body),
                (load, np.array([0.11, 0.0, 0.0]), Ip_body),
            ]
        )
        assert abs(float(m_new[1, side_idx]) - ref_m) < 1e-5
        assert float(np.max(np.abs(c_new[1, side_idx].numpy() - ref_c))) < 1e-5

        R_got = _quat_wxyz_to_mat(q_new[1, side_idx].numpy())
        I_got_body = R_got @ np.diag(I_new[1, side_idx].numpy()) @ R_got.T
        R_ref = _quat_wxyz_to_mat(ref_q)
        I_ref_body = R_ref @ np.diag(ref_I) @ R_ref.T
        assert float(np.max(np.abs(I_got_body - I_ref_body))) < 1e-5
        # Distal payload must substantially increase transverse rotational inertia and COM x.
        assert float(c_new[1, side_idx, 0]) > float(c0[side_idx, 0]) + 0.05
        assert float(I_new[1, side_idx].max()) > float(I0[side_idx].max()) * 10.0
