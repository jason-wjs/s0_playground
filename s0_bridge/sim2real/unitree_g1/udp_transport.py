"""ULDP v1 latest-packet UDP transport matching motion_tracking/sim2real and g1_sim2real C++ bridge.

Wire format (big-endian header + CRC32 + UTF-8 JSON meta + raw contiguous binary buffers):
    Header:  !4sBBHQQII  -> magic='ULDP', version=1, flags=0, reserved=0, seq, send_time_ns, meta_len, payload_len
    CRC32:   !I          -> zlib.crc32(header + meta_bytes + payload) & 0xffffffff
    Meta:    UTF-8 JSON  -> ndarray entries use {"__udp_latest_type__": "ndarray", "dtype", "shape", "offset", "nbytes"}
    Payload: raw bytes
"""

from __future__ import annotations

import copy
import json
import select
import socket
import struct
import threading
import time
import zlib
from dataclasses import dataclass
from typing import Any

import numpy as np

MAGIC = b"ULDP"
VERSION = 1
HEADER_STRUCT = struct.Struct("!4sBBHQQII")
CRC_STRUCT = struct.Struct("!I")
TYPE_KEY = "__udp_latest_type__"
DEFAULT_UDP_BUF_BYTES = 1 << 20


@dataclass(frozen=True)
class LatestPacket:
    seq: int
    send_time_ns: int
    recv_time_ns: int
    addr: tuple[str, int] | None
    data: Any


@dataclass(frozen=True)
class UDPRobotHighConfig:
    state_bind_host: str = "0.0.0.0"
    state_port: int = 55001
    cmd_host: str = "127.0.0.1"
    cmd_port: int = 55002

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> UDPRobotHighConfig:
        return cls(
            state_bind_host=str(raw.get("state_bind_host", "0.0.0.0")),
            state_port=int(raw.get("state_port", 55001)),
            cmd_host=str(raw.get("cmd_host", "127.0.0.1")),
            cmd_port=int(raw.get("cmd_port", 55002)),
        )


@dataclass(frozen=True)
class UDPRobotLowConfig:
    state_host: str = "127.0.0.1"
    state_port: int = 55001
    cmd_bind_host: str = "0.0.0.0"
    cmd_port: int = 55002


def _pack_value(value: Any, buffers: list[bytes]) -> Any:
    if isinstance(value, np.ndarray):
        arr = np.ascontiguousarray(value)
        offset = sum(len(b) for b in buffers)
        raw = arr.view(np.uint8).tobytes()
        buffers.append(raw)
        return {
            TYPE_KEY: "ndarray",
            "dtype": arr.dtype.str,
            "shape": list(arr.shape),
            "offset": offset,
            "nbytes": len(raw),
        }
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, list):
        return [_pack_value(v, buffers) for v in value]
    if isinstance(value, tuple):
        return [_pack_value(v, buffers) for v in value]
    if isinstance(value, dict):
        return {str(k): _pack_value(v, buffers) for k, v in value.items()}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"Unsupported UDP payload type: {type(value)!r}")


def _unpack_value(meta: Any, payload: memoryview) -> Any:
    if isinstance(meta, list):
        return [_unpack_value(v, payload) for v in meta]
    if not isinstance(meta, dict):
        return meta
    if meta.get(TYPE_KEY) == "ndarray":
        offset = int(meta["offset"])
        nbytes = int(meta["nbytes"])
        dtype = np.dtype(meta["dtype"])
        shape = tuple(int(d) for d in meta["shape"])
        arr = np.frombuffer(payload[offset : offset + nbytes], dtype=dtype).reshape(shape).copy()
        return arr
    return {k: _unpack_value(v, payload) for k, v in meta.items()}


def encode_datagram(data: Any, *, seq: int, send_time_ns: int | None = None) -> bytes:
    buffers: list[bytes] = []
    meta_obj = _pack_value(data, buffers)
    meta_bytes = json.dumps(meta_obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    payload = b"".join(buffers)
    ts_ns = time.perf_counter_ns() if send_time_ns is None else int(send_time_ns)
    header = HEADER_STRUCT.pack(MAGIC, VERSION, 0, 0, int(seq), ts_ns, len(meta_bytes), len(payload))
    crc = zlib.crc32(header)
    crc = zlib.crc32(meta_bytes, crc)
    crc = zlib.crc32(payload, crc) & 0xFFFFFFFF
    return header + CRC_STRUCT.pack(crc) + meta_bytes + payload


def decode_datagram(packet: bytes) -> LatestPacket:
    if len(packet) < HEADER_STRUCT.size + CRC_STRUCT.size:
        raise ValueError("packet too short")
    magic, ver, _, _, seq, send_time_ns, meta_len, payload_len = HEADER_STRUCT.unpack_from(packet, 0)
    if magic != MAGIC or ver != VERSION:
        raise ValueError(f"invalid ULDP header: magic={magic!r}, version={ver}")
    expected = HEADER_STRUCT.size + CRC_STRUCT.size + meta_len + payload_len
    if len(packet) != expected:
        raise ValueError(f"packet length mismatch: expected {expected}, got {len(packet)}")
    crc_recv = CRC_STRUCT.unpack_from(packet, HEADER_STRUCT.size)[0]
    start = HEADER_STRUCT.size + CRC_STRUCT.size
    meta_bytes = packet[start : start + meta_len]
    payload = memoryview(packet)[start + meta_len :]
    crc_calc = zlib.crc32(packet[: HEADER_STRUCT.size])
    crc_calc = zlib.crc32(meta_bytes, crc_calc)
    crc_calc = zlib.crc32(payload, crc_calc) & 0xFFFFFFFF
    if crc_calc != crc_recv:
        raise ValueError("crc mismatch")
    data = _unpack_value(json.loads(meta_bytes.decode("utf-8")), payload)
    return LatestPacket(seq=int(seq), send_time_ns=int(send_time_ns), recv_time_ns=0, addr=None, data=data)


class UDPLatestSender:
    def __init__(self, host: str, port: int, *, sndbuf_bytes: int = DEFAULT_UDP_BUF_BYTES) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, int(sndbuf_bytes))
        self._target = (host, int(port))
        self._seq = 0
        self._lock = threading.Lock()

    def close(self) -> None:
        self._sock.close()

    def send(self, data: Any) -> int:
        with self._lock:
            seq = self._seq
            self._seq += 1
        pkt = encode_datagram(data, seq=seq)
        self._sock.sendto(pkt, self._target)
        return seq


class UDPLatestReceiver:
    def __init__(
        self,
        host: str,
        port: int,
        *,
        recvbuf_bytes: int = DEFAULT_UDP_BUF_BYTES,
        max_packet_bytes: int = 65535,
        poll_timeout_s: float = 0.05,
    ) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, int(recvbuf_bytes))
        self._sock.bind((host, int(port)))
        self._sock.setblocking(False)

        self._max_packet_bytes = int(max_packet_bytes)
        self._poll_timeout_s = float(poll_timeout_s)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._latest: LatestPacket | None = None
        self._thread = threading.Thread(target=self._recv_loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=0.5)
        self._sock.close()

    def _recv_loop(self) -> None:
        while not self._stop.is_set():
            readable, _, _ = select.select([self._sock], [], [], self._poll_timeout_s)
            if not readable:
                continue
            last_raw: bytes | None = None
            last_addr: tuple[str, int] | None = None
            recv_ns = 0
            while True:
                try:
                    raw, addr = self._sock.recvfrom(self._max_packet_bytes)
                except BlockingIOError:
                    break
                last_raw = raw
                last_addr = addr
                recv_ns = time.perf_counter_ns()
            if last_raw is None:
                continue
            try:
                decoded = decode_datagram(last_raw)
            except ValueError:
                continue
            pkt = LatestPacket(
                seq=decoded.seq,
                send_time_ns=decoded.send_time_ns,
                recv_time_ns=recv_ns,
                addr=last_addr,
                data=decoded.data,
            )
            with self._cond:
                self._latest = pkt
                self._cond.notify_all()

    def read_latest_data(self, *, with_meta: bool = False, copy_data: bool = False) -> Any:
        with self._lock:
            pkt = self._latest
        if pkt is None:
            return None
        if copy_data:
            pkt = LatestPacket(pkt.seq, pkt.send_time_ns, pkt.recv_time_ns, pkt.addr, copy.deepcopy(pkt.data))
        return pkt if with_meta else pkt.data

    def read_next_data(
        self,
        *,
        after_seq: int | None = None,
        timeout_s: float | None = None,
        with_meta: bool = False,
    ) -> Any:
        deadline = None if timeout_s is None else time.monotonic() + float(timeout_s)
        with self._cond:
            while True:
                pkt = self._latest
                if pkt is not None and (after_seq is None or pkt.seq > after_seq):
                    break
                if self._stop.is_set():
                    return None
                if deadline is None:
                    self._cond.wait()
                    continue
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return None
                self._cond.wait(timeout=rem)
        return pkt if with_meta else pkt.data


class UDPRobotHigh:
    """High-level controller UDP endpoint (receives LowState on 55001, sends LowCmd on 55002)."""

    def __init__(self, cfg: UDPRobotHighConfig | dict[str, Any]) -> None:
        self.cfg = cfg if isinstance(cfg, UDPRobotHighConfig) else UDPRobotHighConfig.from_dict(cfg)
        self.state_receiver = UDPLatestReceiver(self.cfg.state_bind_host, self.cfg.state_port)
        self.command_sender = UDPLatestSender(self.cfg.cmd_host, self.cfg.cmd_port)
        self.state_receiver.start()

    def close(self) -> None:
        self.state_receiver.close()
        self.command_sender.close()

    def read_latest_state(self, *, with_meta: bool = False) -> Any:
        return self.state_receiver.read_latest_data(with_meta=with_meta)

    def read_next_state(
        self,
        *,
        after_seq: int | None = None,
        timeout_s: float | None = None,
        with_meta: bool = False,
    ) -> Any:
        return self.state_receiver.read_next_data(after_seq=after_seq, timeout_s=timeout_s, with_meta=with_meta)

    def send_command(
        self,
        *,
        q_des: np.ndarray,
        qd_des: np.ndarray,
        kp: np.ndarray,
        kd: np.ndarray,
        enable: int,
        extra_command: dict[str, Any] | None = None,
        state_receive_time_ns: int | None = None,
    ) -> int:
        payload: dict[str, Any] = {
            "q_des": np.asarray(q_des, dtype=np.float32),
            "qd_des": np.asarray(qd_des, dtype=np.float32),
            "kp": np.asarray(kp, dtype=np.float32),
            "kd": np.asarray(kd, dtype=np.float32),
            "enable": int(enable),
        }
        if extra_command is not None:
            payload["extra_command"] = extra_command
        if state_receive_time_ns is not None:
            payload["state_receive_time_ns"] = int(state_receive_time_ns)
        return self.command_sender.send(payload)


class UDPRobotLow:
    """Low-level bridge / mock responder endpoint (sends LowState to 55001, receives LowCmd on 55002)."""

    def __init__(self, cfg: UDPRobotLowConfig) -> None:
        self.cfg = cfg
        self.state_sender = UDPLatestSender(self.cfg.state_host, self.cfg.state_port)
        self.command_receiver = UDPLatestReceiver(self.cfg.cmd_bind_host, self.cfg.cmd_port)
        self.command_receiver.start()

    def close(self) -> None:
        self.command_receiver.close()
        self.state_sender.close()

    def read_latest_command(self, *, with_meta: bool = False) -> Any:
        return self.command_receiver.read_latest_data(with_meta=with_meta)

    def send_state(
        self,
        *,
        q: np.ndarray,
        dq: np.ndarray,
        quat_wxyz: np.ndarray,
        gyro: np.ndarray,
        linacc: np.ndarray | None = None,
        buttons: dict[str, bool] | None = None,
        sticks: dict[str, float] | None = None,
        state_receive_time_ns: int | None = None,
    ) -> int:
        payload = {
            "q": np.asarray(q, dtype=np.float32),
            "dq": np.asarray(dq, dtype=np.float32),
            "quat_wxyz": np.asarray(quat_wxyz, dtype=np.float32),
            "gyro": np.asarray(gyro, dtype=np.float32),
            "linacc": np.zeros(3, dtype=np.float32) if linacc is None else np.asarray(linacc, dtype=np.float32),
            "buttons": buttons or {"start": False, "stop": False, "A": False, "up": False, "down": False},
            "sticks": sticks or {"lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0},
            "state_receive_time_ns": int(time.perf_counter_ns() if state_receive_time_ns is None else state_receive_time_ns),
        }
        return self.state_sender.send(payload)
