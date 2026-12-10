"""Lightweight ZeroMQ streaming transport between upstream Agent and System-0 controller."""

from __future__ import annotations

import zmq

from .schema import AgentFeedback, Sparse5Frame


class Sparse5AgentServer:
    """Controller-side ZMQ server: receives streaming Sparse5Frame commands and publishes AgentFeedback."""

    def __init__(
        self,
        cmd_endpoint: str = "tcp://*:5555",
        feedback_endpoint: str = "tcp://*:5556",
        *,
        context: zmq.Context | None = None,
    ) -> None:
        self._owns_ctx = context is None
        self._ctx = context or zmq.Context()

        self._cmd_sock = self._ctx.socket(zmq.PULL)
        self._cmd_sock.setsockopt(zmq.LINGER, 0)
        self._cmd_sock.setsockopt(zmq.RCVHWM, 64)
        self._cmd_sock.bind(cmd_endpoint)

        self._fb_sock = self._ctx.socket(zmq.PUB)
        self._fb_sock.setsockopt(zmq.LINGER, 0)
        self._fb_sock.setsockopt(zmq.SNDHWM, 64)
        self._fb_sock.bind(feedback_endpoint)

    def poll_command(self, *, drain_latest: bool = True) -> Sparse5Frame | None:
        """Non-blocking read of incoming Sparse5Frame; drains queue to latest by default."""
        latest_raw: bytes | None = None
        while True:
            try:
                latest_raw = self._cmd_sock.recv(flags=zmq.NOBLOCK)
            except zmq.Again:
                break
            if not drain_latest:
                break
        if latest_raw is None:
            return None
        return Sparse5Frame.from_bytes(latest_raw)

    def recv_command(self, timeout_ms: int = 100) -> Sparse5Frame | None:
        """Blocking read with timeout (milliseconds), then drains any queued newer frames."""
        if self._cmd_sock.poll(timeout=timeout_ms, flags=zmq.POLLIN) == 0:
            return None
        return self.poll_command(drain_latest=True)

    def publish_feedback(self, feedback: AgentFeedback) -> None:
        self._fb_sock.send(feedback.to_bytes(), flags=zmq.NOBLOCK)

    def close(self) -> None:
        self._cmd_sock.close(linger=0)
        self._fb_sock.close(linger=0)
        if self._owns_ctx:
            self._ctx.term()

    def __enter__(self) -> Sparse5AgentServer:
        return self

    def __exit__(self, *_) -> None:
        self.close()


class Sparse5AgentClient:
    """Upstream Agent-side ZMQ client: sends Sparse5Frame commands and subscribes to AgentFeedback."""

    def __init__(
        self,
        cmd_endpoint: str = "tcp://127.0.0.1:5555",
        feedback_endpoint: str = "tcp://127.0.0.1:5556",
        *,
        context: zmq.Context | None = None,
    ) -> None:
        self._owns_ctx = context is None
        self._ctx = context or zmq.Context()

        self._cmd_sock = self._ctx.socket(zmq.PUSH)
        self._cmd_sock.setsockopt(zmq.LINGER, 0)
        self._cmd_sock.setsockopt(zmq.SNDHWM, 64)
        self._cmd_sock.connect(cmd_endpoint)

        self._fb_sock = self._ctx.socket(zmq.SUB)
        self._fb_sock.setsockopt(zmq.LINGER, 0)
        self._fb_sock.setsockopt(zmq.RCVHWM, 64)
        self._fb_sock.setsockopt(zmq.SUBSCRIBE, b"")
        self._fb_sock.connect(feedback_endpoint)

    def send_command(self, frame: Sparse5Frame) -> None:
        self._cmd_sock.send(frame.to_bytes(), flags=zmq.NOBLOCK)

    def poll_feedback(self, *, drain_latest: bool = True) -> AgentFeedback | None:
        latest_raw: bytes | None = None
        while True:
            try:
                latest_raw = self._fb_sock.recv(flags=zmq.NOBLOCK)
            except zmq.Again:
                break
            if not drain_latest:
                break
        if latest_raw is None:
            return None
        return AgentFeedback.from_bytes(latest_raw)

    def recv_feedback(self, timeout_ms: int = 100) -> AgentFeedback | None:
        if self._fb_sock.poll(timeout=timeout_ms, flags=zmq.POLLIN) == 0:
            return None
        return self.poll_feedback(drain_latest=True)

    def close(self) -> None:
        self._cmd_sock.close(linger=0)
        self._fb_sock.close(linger=0)
        if self._owns_ctx:
            self._ctx.term()

    def __enter__(self) -> Sparse5AgentClient:
        return self

    def __exit__(self, *_) -> None:
        self.close()
