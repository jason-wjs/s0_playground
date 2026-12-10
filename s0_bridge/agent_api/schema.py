"""Binary-serialized dataclasses for System-0 <-> Agent Sparse5 command and feedback streams.

Uses pure ``struct`` + contiguous NumPy buffers (no JSON or msgpack overhead).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

SPARSE5_KEYPOINT_NAMES: tuple[str, ...] = (
    "pelvis",
    "torso",
    "left_wrist",
    "right_wrist",
    "left_ankle",
    "right_ankle",
)

_FRAME_MAGIC = b"S5FR"
_FEEDBACK_MAGIC = b"S5FB"
_WIRE_VERSION = 1

# Header: magic(4s), version(B), flags(B), reserved(H), seq(Q), timestamp_s(d), hold(f), hand_len(I), future_len(I)
_FRAME_HDR = struct.Struct("<4sBBHQdfII")
# Header: magic(4s), version(B), flags(B), contact_mask(B), alive(B), seq(Q), timestamp_s(d),
#         pelvis_z(f), tilt_rad(f), wrist_err_m(f), ankle_err_m(f), load_est_len(I)
_FB_HDR = struct.Struct("<4sBBBBQdffffI")

_KP_SHAPE = (6, 7)
_KP_NBYTES = 6 * 7 * 4  # float32


@dataclass
class Sparse5Frame:
    """Upstream Agent Sparse5 target command.

    Attributes:
        keypoints: ``(6, 7)`` float32 world-frame poses ``[x, y, z, qw, qx, qy, qz]`` in order
            ``(pelvis, torso, left_wrist, right_wrist, left_ankle, right_ankle)``.
        timestamp_s: Producer monotonic/wall timestamp in seconds.
        seq: Monotonic sequence number.
        q_hand: Optional 1D float32 hand/gripper targets.
        hold: Optional squeeze-hold flag in ``[0.0, 1.0]``.
        future_keypoints: Optional ``(W+1, 6, 7)`` float32 lookahead window (frame 0 matches ``keypoints``).
    """

    keypoints: np.ndarray
    timestamp_s: float = 0.0
    seq: int = 0
    q_hand: np.ndarray | None = None
    hold: float = 0.0
    future_keypoints: np.ndarray | None = None

    def __post_init__(self) -> None:
        kp = np.ascontiguousarray(self.keypoints, dtype=np.float32)
        if kp.shape != _KP_SHAPE:
            raise ValueError(f"Sparse5Frame.keypoints must have shape {_KP_SHAPE}, got {kp.shape}")
        self.keypoints = kp
        if self.q_hand is not None:
            self.q_hand = np.ascontiguousarray(self.q_hand, dtype=np.float32).reshape(-1)
        if self.future_keypoints is not None:
            fk = np.ascontiguousarray(self.future_keypoints, dtype=np.float32)
            if fk.ndim != 3 or fk.shape[1:] != _KP_SHAPE:
                raise ValueError(f"future_keypoints must have shape (T, 6, 7), got {fk.shape}")
            self.future_keypoints = fk
        self.hold = float(self.hold)
        self.timestamp_s = float(self.timestamp_s)
        self.seq = int(self.seq)

    def to_bytes(self) -> bytes:
        hand_len = 0 if self.q_hand is None else int(self.q_hand.size)
        fut_len = 0 if self.future_keypoints is None else int(self.future_keypoints.shape[0])
        flags = (1 if hand_len > 0 else 0) | (2 if fut_len > 0 else 0)
        hdr = _FRAME_HDR.pack(
            _FRAME_MAGIC,
            _WIRE_VERSION,
            flags,
            0,
            self.seq,
            self.timestamp_s,
            self.hold,
            hand_len,
            fut_len,
        )
        parts = [hdr, self.keypoints.tobytes()]
        if self.q_hand is not None and hand_len > 0:
            parts.append(self.q_hand.tobytes())
        if self.future_keypoints is not None and fut_len > 0:
            parts.append(self.future_keypoints.tobytes())
        return b"".join(parts)

    @classmethod
    def from_bytes(cls, buf: bytes | memoryview) -> Sparse5Frame:
        mv = memoryview(buf)
        if len(mv) < _FRAME_HDR.size + _KP_NBYTES:
            raise ValueError(f"Sparse5Frame buffer too short: {len(mv)} bytes")
        magic, ver, flags, _, seq, ts, hold, hand_len, fut_len = _FRAME_HDR.unpack_from(mv, 0)
        if magic != _FRAME_MAGIC or ver != _WIRE_VERSION:
            raise ValueError(f"Invalid Sparse5Frame header: magic={magic!r}, version={ver}")
        off = _FRAME_HDR.size
        kp = np.frombuffer(mv[off : off + _KP_NBYTES], dtype="<f4").reshape(_KP_SHAPE).copy()
        off += _KP_NBYTES
        q_hand: np.ndarray | None = None
        if (flags & 1) and hand_len > 0:
            nbytes = hand_len * 4
            q_hand = np.frombuffer(mv[off : off + nbytes], dtype="<f4").reshape(hand_len).copy()
            off += nbytes
        future_kp: np.ndarray | None = None
        if (flags & 2) and fut_len > 0:
            nbytes = fut_len * _KP_NBYTES
            future_kp = np.frombuffer(mv[off : off + nbytes], dtype="<f4").reshape(fut_len, 6, 7).copy()
            off += nbytes
        if off != len(mv):
            raise ValueError(f"Sparse5Frame length mismatch: consumed {off}, got {len(mv)}")
        return cls(
            keypoints=kp,
            timestamp_s=ts,
            seq=seq,
            q_hand=q_hand,
            hold=hold,
            future_keypoints=future_kp,
        )


@dataclass
class AgentFeedback:
    """System-0 low-level execution feedback streamed back to the upstream Agent."""

    keypoints: np.ndarray
    pelvis_z: float
    tilt_rad: float
    wrist_err_m: float
    ankle_err_m: float
    foot_contacts: tuple[bool, bool]
    alive: bool
    timestamp_s: float = 0.0
    seq: int = 0
    load_est: np.ndarray | None = None

    def __post_init__(self) -> None:
        kp = np.ascontiguousarray(self.keypoints, dtype=np.float32)
        if kp.shape != _KP_SHAPE:
            raise ValueError(f"AgentFeedback.keypoints must have shape {_KP_SHAPE}, got {kp.shape}")
        self.keypoints = kp
        self.pelvis_z = float(self.pelvis_z)
        self.tilt_rad = float(self.tilt_rad)
        self.wrist_err_m = float(self.wrist_err_m)
        self.ankle_err_m = float(self.ankle_err_m)
        self.foot_contacts = (bool(self.foot_contacts[0]), bool(self.foot_contacts[1]))
        self.alive = bool(self.alive)
        self.timestamp_s = float(self.timestamp_s)
        self.seq = int(self.seq)
        if self.load_est is not None:
            self.load_est = np.ascontiguousarray(self.load_est, dtype=np.float32).reshape(-1)

    def to_bytes(self) -> bytes:
        load_len = 0 if self.load_est is None else int(self.load_est.size)
        flags = 1 if load_len > 0 else 0
        contact_mask = (1 if self.foot_contacts[0] else 0) | (2 if self.foot_contacts[1] else 0)
        hdr = _FB_HDR.pack(
            _FEEDBACK_MAGIC,
            _WIRE_VERSION,
            flags,
            contact_mask,
            1 if self.alive else 0,
            self.seq,
            self.timestamp_s,
            self.pelvis_z,
            self.tilt_rad,
            self.wrist_err_m,
            self.ankle_err_m,
            load_len,
        )
        parts = [hdr, self.keypoints.tobytes()]
        if self.load_est is not None and load_len > 0:
            parts.append(self.load_est.tobytes())
        return b"".join(parts)

    @classmethod
    def from_bytes(cls, buf: bytes | memoryview) -> AgentFeedback:
        mv = memoryview(buf)
        if len(mv) < _FB_HDR.size + _KP_NBYTES:
            raise ValueError(f"AgentFeedback buffer too short: {len(mv)} bytes")
        (
            magic,
            ver,
            flags,
            contact_mask,
            alive_u8,
            seq,
            ts,
            pelvis_z,
            tilt_rad,
            wrist_err,
            ankle_err,
            load_len,
        ) = _FB_HDR.unpack_from(mv, 0)
        if magic != _FEEDBACK_MAGIC or ver != _WIRE_VERSION:
            raise ValueError(f"Invalid AgentFeedback header: magic={magic!r}, version={ver}")
        off = _FB_HDR.size
        kp = np.frombuffer(mv[off : off + _KP_NBYTES], dtype="<f4").reshape(_KP_SHAPE).copy()
        off += _KP_NBYTES
        load_est: np.ndarray | None = None
        if (flags & 1) and load_len > 0:
            nbytes = load_len * 4
            load_est = np.frombuffer(mv[off : off + nbytes], dtype="<f4").reshape(load_len).copy()
            off += nbytes
        if off != len(mv):
            raise ValueError(f"AgentFeedback length mismatch: consumed {off}, got {len(mv)}")
        return cls(
            keypoints=kp,
            pelvis_z=pelvis_z,
            tilt_rad=tilt_rad,
            wrist_err_m=wrist_err,
            ankle_err_m=ankle_err,
            foot_contacts=(bool(contact_mask & 1), bool(contact_mask & 2)),
            alive=bool(alive_u8),
            timestamp_s=ts,
            seq=seq,
            load_est=load_est,
        )
