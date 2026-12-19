"""Viser client for live and recorded WebSimSession snapshots."""

import html
import json
import os
import secrets
import socket
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import mujoco as mj
import numpy as np
import viser
from mjviser import ViserMujocoScene

from harness.mcp_server import GAZE_CAPABILITIES
from s0_data.agent_synth.online import se2_from_pelvis, yaw_from_quat_wxyz

from .composer import compose_world
from .drivers import DriverRunConfig, get_driver, list_available_drivers
from .recording import ERRORS
from .registry import ROBOTS, ROOT, available_hands, discover_trackers, get_scenes
from .session import SIDES, WebSimSession

PD = "PD standing only"
CUSTOM = "Custom YAML"
GREEN = (33, 212, 132)
BLUE = (47, 141, 255)


class ViserWebApp:
    def __init__(
        self,
        session=None,
        *,
        host="127.0.0.1",
        port=8080,
        deploy_root=None,
        robot="unitree_g1",
        scene="empty_sandbox",
        hand_id="none",
        policy_yaml=None,
        gaze_capability="full",
        allow_cross_robot=False,
        feedback_mode="b0",
        motion_receipt=False,
    ):
        # Fail synchronously if the host prohibits sockets. Viser binds on a worker.
        with socket.socket():
            pass
        self.deploy_root = deploy_root
        self.session = session or WebSimSession(
            robot=robot, hand_id=hand_id, scene=scene, policy_yaml=policy_yaml,
            gaze_capability=gaze_capability, allow_cross_robot=allow_cross_robot,
            feedback_mode=feedback_mode,
            motion_receipt=motion_receipt,
        )
        self._stop = threading.Event()
        self._view_lock = threading.RLock()
        self._action_lock = threading.Lock()
        self._agent_lock = threading.Lock()
        self._agent_cancel = threading.Event()
        self._agent_thread = None
        self._agent_running = False
        self._active_secret = ""
        self.agent_result = None
        self._replay = None
        self.server = viser.ViserServer(host=host, port=port, label="S0 Playground", verbose=False)
        try:
            self.server.initial_camera.position = (2.6, -2.5, 1.65)
            self.server.initial_camera.look_at = (0.2, 0, 0.8)
            self._build_gui()
            self._mount(self.session.world)
            self._display = threading.Thread(target=self._stream, daemon=True, name="web-viewport")
            self._display.start()
        except Exception:
            self.session.close()
            self.server.stop()
            raise

    def _scrub(self, text: str) -> str:
        out = str(text)
        for secret in (self._active_secret, os.getenv("S0_LLM_KEY", "")):
            if secret:
                out = out.replace(secret, "[REDACTED]")
        return out

    def _message(self, text, error=False):
        color = "#c92a2a" if error else "#087f5b"
        safe = self._scrub(text)
        self.banner.content = (
            f'<div style="color:{color};font-weight:600;padding:6px">{html.escape(safe)}</div>'
        )

    def _button(self, label, action, **kwargs):
        button = self.server.gui.add_button(label, **kwargs)

        @button.on_click
        def clicked(_):
            if not self._action_lock.acquire(blocking=False):
                self._message("Wait for the current action to complete.", True)
                return
            button.disabled = True
            try:
                action()
            except Exception as exc:  # noqa: BLE001 - surface GUI callback failures to the operator
                self._message(str(exc), True)
            finally:
                button.disabled = False
                self._action_lock.release()

        return button

    def _choices(self):
        robot = self.robot.value
        self.gaze_capability.visible = robot == "unitree_g1_plus"
        hands = available_hands(robot)
        self.hand.options = tuple(h for h, installed in hands.items() if installed)
        self.hand.value = "none"
        missing = [h for h, installed in hands.items() if not installed]
        self.hand_note.content = "Unavailable · " + ", ".join(missing) if missing else ""
        self.trackers = {t.name: t.yaml_path for t in discover_trackers(self.deploy_root, robot=robot)}
        self.tracker.options = (*self.trackers, PD, CUSTOM)
        self.tracker.value = next(reversed(self.trackers), PD)

    def _build_gui(self):
        g = self.server.gui
        g.main_panel.dock_right()
        g.configure_theme(
            control_width="large",
            show_logo=False,
            show_share_button=False,
            brand_color=(5, 125, 107),
        )
        s = self.session
        self.banner = g.add_html("")
        with g.add_folder("Session Setup", expand_by_default=False):
            self.robot = g.add_dropdown("Robot", ROBOTS, initial_value=s.robot)
            if s.feedback_mode != "b0":
                g.add_markdown(f"**G1+ feedback** · {s.feedback_mode.upper()}")
            self.gaze_capability = g.add_dropdown(
                "Gaze capability", GAZE_CAPABILITIES,
                initial_value=s.gaze_capability if s.has_neck else "full",
                disabled=s.world.neck_mode != "neutral_pd",
            )
            self.hand = g.add_dropdown("Hand", ["none"])
            self.hand_note = g.add_markdown("")
            self.tracker = g.add_dropdown("Tracker", [PD, CUSTOM])
            self.custom = g.add_text("Policy YAML", str(s.policy_yaml or ""), visible=False)
            self.tracker.on_update(lambda _: setattr(self.custom, "visible", self.tracker.value == CUSTOM))
            self._choices()
            self.hand.value = s.world.hand_id
            self.tracker.value = next(
                (name for name, path in self.trackers.items() if path == s.policy_yaml),
                CUSTOM if s.policy_yaml else PD,
            )
            self.robot.on_update(lambda _: self._choices())
            self.scenes = {f"[{sc.role}] {sc.display_name}": sc.scene_id for sc in get_scenes().values()}
            self.scene_id = g.add_dropdown(
                "Scene",
                tuple(self.scenes),
                initial_value=next(
                    label for label, id_ in self.scenes.items() if id_ == s.world.scene.scene_id
                ),
            )
            self.seed = g.add_number("Seed", s.seed, min=0, step=1)
            self._button(
                "Random Seed",
                lambda: setattr(self.seed, "value", secrets.randbelow(2**31)),
            )
            self.clock = g.add_dropdown(
                "Clock",
                ["Paused", "Unpaused 50Hz"],
                initial_value="Paused" if s.paused else "Unpaused 50Hz",
            )
            self._button("Load / Reset World", self._load, color="teal")
            self._button("Push Perturbation", self._push)
            self.save_button = self._button("Save Episode", self._save)
        self.show_target = g.add_checkbox("Target · green", True)
        self.show_measured = g.add_checkbox("Measured · blue", True)
        self.show_paths = g.add_checkbox("Preview paths", True)
        tabs = g.add_tab_group()
        with tabs.add_tab("Manual Sandbox"):
            self.show_gizmos = g.add_checkbox("Transform gizmos", False)
            with g.add_folder("Quick primitives"):
                self.duration = g.add_number("Duration (s)", 1.6, min=0.1, max=10.0, step=0.1)
                self.dx = g.add_number("Walk dx (m)", 0.25, step=0.05)
                self.dy = g.add_number("Walk dy (m)", 0.0, step=0.05)
                self.turn = g.add_number("Turn (°)", 0.0, step=5.0)
                self.dz = g.add_number("Crouch dz (m)", -0.1, step=0.02)
                self._button("Build walk / crouch", lambda: self._build_command(False))
                self.reach = g.add_dropdown("Reach", ["Right palm", "Left palm", "Both", "Pelvis only"])
                self.grip = g.add_dropdown("Grip", ["hold", "open", "close", "power", "pinch"])
                self._button("Build from gizmos", lambda: self._build_command(True))
                self._button("Align gizmos to robot", self._align)
            self.gaze_folder = g.add_folder("Head camera", expand_by_default=False)
            with self.gaze_folder:
                self.use_target = g.add_checkbox("Aim at a point in O", False)
                self.use_target.on_update(lambda _: self._gaze_controls())
                self.pitch = g.add_slider("Neck pitch (°)", min=-25, max=36, step=1, initial_value=0)
                self.yaw = g.add_slider("Neck yaw (°)", min=-115, max=115, step=1, initial_value=0)
                self.point = g.add_vector3("Target in O (m)", (1.0, 0.0, 0.0), step=0.01)
                self.stabilize = g.add_checkbox("Track during motion", False)
                self.observe_at = g.add_text("Observe at fractions", "", hint="For example, 0.25, 0.75")
                self.pause_after = g.add_checkbox("Stop at first observation", False)
                self._button("Build gaze only", self._build_gaze)
                self._button("Add gaze to command", lambda: self._build_gaze(combine=True))
            self.raw = g.add_text(
                "Sparse5Command",
                json.dumps({"base_move": {"target_xy": [0.25, 0]}, "wait_s": 0.4}, indent=2),
                multiline=True,
            )
            self._button("Preview agent_synth", self.preview_command)
            self._button("Execute on Tracker", self._execute, color="teal")
        with tabs.add_tab("Live Agent"):
            self._driver_panel()
        with tabs.add_tab("Replay & Inspector"):
            self.episode = g.add_text("Episode directory", str(ROOT / "runs/web"))
            self._button("Load replay", self.load_replay)
            self.timeline = g.add_slider("Frame", min=0, max=1, step=1, initial_value=0, disabled=True)
            self._button("Return to live", self._live)
            self.head = g.add_image(np.zeros((360, 480, 3), np.uint8), label="Head RGB", format="jpeg")
            self.telemetry = g.add_markdown("Waiting for telemetry")
            self.verdict = g.add_markdown("Verifier pending")
            self._button("Check verifier", self._check)
        for handle in [
            self.show_target,
            self.show_measured,
            self.show_paths,
            self.show_gizmos,
        ]:
            handle.on_update(lambda _: self._visibility())

    def _driver_panel(self):
        g = self.server.gui
        self.agent_hand_note = g.add_markdown("")
        self.drivers = {info.driver_id: info for info in list_available_drivers()}
        self.driver = g.add_dropdown("Driver", tuple(self.drivers))
        self.driver_note = g.add_markdown("")
        self.suggested_model = g.add_dropdown("Suggested model", ["Custom"])
        self.model_name = g.add_text("Model", "")
        self.effort = g.add_dropdown("Reasoning effort", ("low", "medium", "high"), initial_value="medium")
        self.max_calls = g.add_number("Max Calls", 20, min=1, step=1)
        self.api_base_url = g.add_text("API Base URL", "", visible=False)
        self.api_key = g.add_text(
            "API Key",
            "",
            visible=False,
            hint="Shared plaintext control. Prefer server-side S0_LLM_KEY.",
        )
        self.goal = g.add_text("Custom Goal", self.session.task_prompt, multiline=True)
        self.run_button = g.add_button("Run Agent", color="teal")
        self.stop_button = g.add_button("Stop Agent", disabled=True, color="red")
        self.turn_log = g.add_text("Turn Log", "", multiline=True, disabled=True)
        self.driver.on_update(lambda _: self._driver_changed())
        self.suggested_model.on_update(
            lambda _: setattr(self.model_name, "value", self.suggested_model.value)
        )
        self._driver_changed()

        @self.run_button.on_click
        def run(_):
            try:
                self.start_agent_run()
            except (ValueError, RuntimeError, OSError) as exc:
                self._message(str(exc), True)

        self.stop_button.on_click(lambda _: self.stop_agent_run())

    def _driver_changed(self):
        info = get_driver(self.driver.value).probe()
        self.drivers[info.driver_id] = info
        api = info.requires_api_config
        if info.available:
            detail = (
                "Enter a model and API base URL or use S0_LLM_MODEL and S0_LLM_URL."
                if api
                else (f"`{info.binary_path}` · Sign in with the CLI before running.")
            )
            self.driver_note.content = "**Available** · " + detail
        else:
            self.driver_note.content = "**Unavailable** · " + info.reason
        self.suggested_model.visible = bool(info.suggested_models)
        self.suggested_model.options = tuple(info.suggested_models) or ("Custom",)
        self.suggested_model.value = self.suggested_model.options[0]
        self.model_name.value = info.default_model
        self.api_key.visible = self.api_base_url.visible = api
        if not api:
            self.api_key.value = ""
        self.effort.visible = not api
        self.run_button.disabled = self._agent_running or not info.available

    def _agent_controls(self, running):
        self._agent_running = running
        self.run_button.disabled = running or not self.drivers[self.driver.value].available
        self.stop_button.disabled = not running
        self.save_button.disabled = running
        for control in (
            self.driver,
            self.suggested_model,
            self.model_name,
            self.effort,
            self.max_calls,
            self.goal,
            self.api_base_url,
            self.api_key,
        ):
            control.disabled = running

    def _agent_event(self, event):
        line = f"[{event.kind}] {event.message}"
        if event.kind in ("tool_call", "tool_result"):
            line += " " + json.dumps(event.payload, ensure_ascii=False)
        line = self._scrub(line)
        # Keep websocket updates bounded. The driver retains the complete event stream.
        self.turn_log.value = (self.turn_log.value + line + "\n")[-32000:]

    def start_agent_run(
        self,
        driver_id=None,
        *,
        model=None,
        task_prompt=None,
        reasoning_effort=None,
        max_calls=None,
        api_base_url=None,
        api_key=None,
    ) -> threading.Thread:
        """Run the current panel settings with optional overrides. Join for agent_result."""
        with self._agent_lock:
            if self._stop.is_set() or not self._action_lock.acquire(blocking=False):
                raise RuntimeError("Session is busy or closing.")
            try:
                self._require_live()
                driver = get_driver(driver_id if driver_id is not None else self.driver.value)
                self.driver.value = driver.driver_id
                info = driver.probe()
                if not info.available:
                    raise ValueError(info.reason)
                api = info.requires_api_config
                stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%fZ")
                directory = ROOT / "runs/web" / f"agent_{stamp}"
                cfg = DriverRunConfig(
                    task_prompt=task_prompt if task_prompt is not None else self.goal.value,
                    record_dir=directory,
                    model=model or self.model_name.value.strip(),
                    reasoning_effort=reasoning_effort or self.effort.value,
                    max_calls=int(self.max_calls.value if max_calls is None else max_calls),
                    api_base_url=(api_base_url or self.api_base_url.value.strip()) if api else None,
                    api_key=(api_key or self.api_key.value) if api else None,
                )
                self.api_key.value = ""
                self._active_secret = cfg.api_key or ""
                if cfg.max_calls < 1:
                    raise ValueError("Max Calls must be positive.")
                directory.mkdir(parents=True, mode=0o700)
                self._agent_cancel.clear()
                self.session.clear_cancel()
                self.agent_result = None
                self.turn_log.value = ""
                self.verdict.content = "Verifier pending"
                self._agent_controls(True)
                self._message(f"Running {info.display_name} · {directory.name}")
                thread = threading.Thread(
                    target=self._run_agent,
                    args=(driver, cfg),
                    name="web-agent",
                    daemon=True,
                )
                thread.start()
                self._agent_thread = thread
                return thread
            except Exception:
                self._agent_controls(False)
                self._action_lock.release()
                raise

    def _run_agent(self, driver, cfg):
        original_prompt = self.session.task_prompt
        try:
            # Observations must carry the same goal as the driver's initial prompt.
            self.session.task_prompt = cfg.task_prompt or original_prompt
            result = driver.run(
                self.session,
                cfg,
                on_event=self._agent_event,
                cancel_event=self._agent_cancel,
            )
            self.agent_result = result
            verdict = self.session.finish()["verifier"]
            self._verifier(verdict)
            summary = (
                f"{result.status} · calls_used={result.calls_used} · "
                f"leakage_violations={result.leakage_violations}"
            )
            self.verdict.content += "  \n" + summary
            if result.error:
                summary += " · " + self._scrub(result.error)
            self._message(summary, result.status != "completed" or not verdict["passed"])
            self._align()
        except Exception as exc:  # noqa: BLE001 - avoid exposing configuration or provider errors.
            self._message(f"Agent failed ({type(exc).__name__}).", True)
        finally:
            with self._agent_lock:
                self._active_secret = ""
                self.session.task_prompt = original_prompt
                # The broker cancels even on normal shutdown to drain any outstanding calls.
                self.session.clear_cancel()
                self._agent_controls(False)
                self._action_lock.release()

    def stop_agent_run(self) -> None:
        with self._agent_lock:
            if self._agent_running:
                self._agent_cancel.set()
                self.session.cancel()

    def _mount(self, world):
        self._gaze_controls()
        with self._view_lock:
            scene = self.server.scene
            scene.reset()
            scene.set_up_direction("+z")
            self.view_world = world
            self.view_data = mj.MjData(world.model)
            self.scene = ViserMujocoScene(self.server, world.model, num_envs=1)
            scene.add_grid("/floor", cell_size=0.1, section_size=0.5, position=(0, 0, 0.002))

            def markers(group, color, radius):
                return [
                    scene.add_icosphere(f"/{group}/{i}", radius=radius, color=color, opacity=0.78)
                    for i in range(6)
                ]

            self.targets = markers("target", GREEN, 0.035)
            self.measured = markers("measured", BLUE, 0.023)
            self.gizmos = {
                name: scene.add_transform_controls(
                    f"/edit/{name}", scale=0.18, depth_test=False, visible=False
                )
                for name in ("Pelvis", "Left Palm", "Right Palm")
            }
            self.paths = []
            if self._replay is None:
                self._align()
                self.agent_hand_note.content = (
                    "**Bare wrists cannot grasp.** Select a hand in Session Setup and reset."
                    if world.hand_id == "none" else f"Active hand · {world.hand_id}"
                )
                self._message(
                    f"{self.session.robot} · {self.session.policy_yaml.stem if self.session.policy else PD}"
                )
                self.verdict.content = "Verifier pending"
            self._visibility()
            self._update(self._frame())

    def _align(self):
        s = self.session
        # The editor and preview share the compiler's coordinates. In B2 only
        # the blue telemetry markers and the inspector use the physical pose.
        poses = s._palms(s._control_pose)
        for handle, i in zip(self.gizmos.values(), (0, 2, 3)):
            handle.position = poses[i, :3]
            handle.wxyz = poses[i, 3:]

    def _visibility(self):
        with self._view_lock:
            for group, toggle in [
                (self.targets, self.show_target),
                (self.measured, self.show_measured),
                (self.paths, self.show_paths),
            ]:
                for node in group:
                    node.visible = toggle.value
            for gizmo in self.gizmos.values():
                gizmo.visible = self.show_gizmos.value and self._replay is None

    def _require_live(self):
        if self._agent_running:
            raise RuntimeError("Stop the agent before running a manual action.")
        if self._replay is not None:
            raise ValueError("Return to live before running a command.")

    def _gaze_controls(self):
        capability = self.session.gaze_capability
        self.gaze_folder.visible = capability != "locked"
        self.use_target.visible = capability in ("target", "stabilize", "full")
        spatial = self.use_target.visible and self.use_target.value
        self.pitch.visible = self.yaw.visible = not spatial
        self.point.visible = spatial
        self.stabilize.visible = spatial and capability in ("stabilize", "full")
        self.observe_at.visible = self.pause_after.visible = capability == "full"

    def _build_gaze(self, combine=False):
        self._require_live()
        cmd = json.loads(self.raw.value) if combine else {"duration_s": self.duration.value}
        if self.point.visible:
            cmd["gaze"] = {"target_O": list(self.point.value)}
            if self.stabilize.visible and self.stabilize.value:
                cmd["gaze"]["stabilize"] = True
        else:
            cmd["gaze"] = {"pitch_deg": self.pitch.value, "yaw_deg": self.yaw.value}
        if self.observe_at.visible and self.observe_at.value.strip():
            cmd["observe_at"] = [float(f) for f in self.observe_at.value.split(",")]
            cmd["pause_after_observe"] = self.pause_after.value
        self.raw.value = json.dumps(cmd, indent=2)

    def _build_command(self, gizmos):
        self._require_live()
        root = self.session._control_pose[0]
        frame = se2_from_pelvis(root[:3], root[3:])
        cmd = {"duration_s": self.duration.value, "wait_s": 0.4}
        if gizmos:
            p = self.gizmos["Pelvis"]
            xyz, quat = frame.world_to_O_pose(p.position, p.wxyz)
            xy, turn, z = (
                xyz[:2].tolist(),
                float(np.degrees(yaw_from_quat_wxyz(quat))),
                float(xyz[2]),
            )
            for side, handle in zip(SIDES, list(self.gizmos.values())[1:]):
                if self.reach.value not in ("Both", side.title() + " palm"):
                    continue
                point, quat = frame.world_to_O_pose(handle.position, handle.wxyz)
                hand = {
                    "frame": "O",
                    "waypoints": [{"pos": point.tolist(), "quat_wxyz": quat.tolist()}],
                }
                if self.grip.value != "hold":
                    hand["grip"] = "closed" if self.grip.value == "close" else self.grip.value
                cmd.setdefault("hands", {})[side] = hand
        else:
            xy, turn = [self.dx.value, self.dy.value], self.turn.value
            z = float(root[2] + self.dz.value)
        if np.linalg.norm(xy) > 1e-4 or abs(turn) > 0.01:
            cmd["base_move"] = {"target_xy": xy, "turn_deg": turn}
        cmd["pelvis_z"] = z
        self.raw.value = json.dumps(cmd, indent=2)

    def preview_command(self, command=None):
        self._require_live()
        result = self.session.preview_command(json.loads(self.raw.value) if command is None else command)
        with self._view_lock:
            for node in self.paths:
                node.remove()
            self.paths.clear()
            if result["status"] != "ok":
                self._message(f"{result['reason']} · {result['message']}", True)
                return result
            for i, curve in enumerate(result["positions"].transpose(1, 0, 2)):
                self.paths.append(
                    self.server.scene.add_line_segments(
                        f"/preview/{i}",
                        points=np.stack([curve[:-1], curve[1:]], axis=1),
                        colors=GREEN,
                        thickness=0.005,
                        visible=self.show_paths.value,
                    )
                )
            self._message(
                f"Preview · {result['duration_s']:.2f} s · compiled in {result['compile_ms']:.1f} ms"
            )
        return result

    def _execute(self):
        self._require_live()
        self._message("Executing…")
        result = self.session.execute(
            json.loads(self.raw.value), source="manual", observe=False, realtime=True
        )
        if result["status"] == "paused_for_replan":
            self._message(f"Paused for replan · {result['duration_s']:.2f} s")
        elif result["status"] != "ok":
            self._message(result.get("message", "Robot fell. Reset the world."), True)
        else:
            mode = "Completed" if self.session.policy else PD
            self._message(f"{mode} · {result['duration_s']:.2f} s")
        self._align()
        self._check()

    def _push(self):
        self._require_live()
        self.session.apply_push([50, 0, 0])
        self._check()

    def _load(self):
        tracker = self.tracker.value
        path = self.custom.value if tracker == CUSTOM else self.trackers.get(tracker)
        if tracker == CUSTOM and not path:
            raise ValueError("Enter a policy YAML path.")
        paused = self.clock.value == "Paused"
        live_camera = not paused and self.session.feedback_mode == "b2"
        new = WebSimSession(
            robot=self.robot.value,
            hand_id=self.hand.value,
            scene=self.scenes[self.scene_id.value],
            seed=int(self.seed.value),
            paused=paused or live_camera,
            policy_yaml=path,
            neck_mode=self.session.world.neck_mode,
            gaze_capability=self.gaze_capability.value,
            encoder_noise_std_rad=self.session.encoder_noise_std_rad,
            pd_source=self.session.body.pd_source,
            effort_source=self.session.body.effort_source,
            allow_cross_robot=self.session.body.allow_cross_robot,
            feedback_mode=self.session.feedback_mode,
            motion_receipt=self.session.motion_receipt,
        )
        if live_camera:
            try:
                new.set_paused(False, warm_camera=True)
            except Exception:
                new.close()
                raise
        self.session.close()
        with self._view_lock:
            self.session = new
            self.goal.value = new.task_prompt
            self._live()

    def _save(self):
        self._require_live()
        self.episode.value = str(self.session.save_episode())
        self._message(f"Saved · {self.episode.value}")

    def _check(self):
        self._require_live()
        self._verifier(self.session.finish()["verifier"])

    def _verifier(self, verdict):
        self.verdict.content = "**Verifier · " + ("PASS" if verdict["passed"] else "FAIL") + "**"

    def load_replay(self, episode_dir=None):
        path = Path(episode_dir or self.episode.value).expanduser()
        manifest = json.loads((path / "manifest.json").read_text())
        metrics = json.loads((path / "metrics.json").read_text())
        world = compose_world(
            manifest["robot"],
            manifest["hand"],
            manifest["scene_id"],
            manifest["seed"],
            manifest["closed_chain"],
            legacy_dex3=manifest.get("legacy_dex3", True),
            neck_mode=manifest.get("neck_mode", "neutral_pd"),
        )
        with np.load(path / "trajectory.npz", allow_pickle=False) as z:
            replay = dict(z)
        count = len(replay["qpos"])
        if not count or replay["qpos"].shape[1] != world.model.nq:
            raise ValueError("Empty episode or model mismatch")
        with self._view_lock:
            self._replay = replay
            self.timeline.value = 0
            self.timeline.max = max(1, count - 1)
            self.timeline.disabled = count == 1
            self._mount(world)
            self._verifier(metrics["verifier"])
            self._message(f"Replay · {path.name} · {count} frames")

    def _live(self):
        with self._view_lock:
            self._replay = None
            self.timeline.disabled = True
            self._mount(self.session.world)

    def _frame(self):
        if self._replay is None:
            return self.session.snapshot
        t = min(int(self.timeline.value), len(self._replay["qpos"]) - 1)
        row = {key: values[t] for key, values in self._replay.items()}
        row["cmd_vs_measured"] = {key: row.get(key, np.nan) for key in ERRORS}
        return row

    def _update(self, row):
        data = self.view_data
        data.qpos[:] = row["qpos"]
        data.qvel[:] = row["qvel"]
        mj.mj_forward(self.view_world.model, data)
        self.scene.update_from_mjdata(data)
        for i in range(6):
            self.targets[i].position = row["sparse5_ref_pos"][i]
            self.measured[i].position = row["sparse5_meas_pos"][i]
        err = row["cmd_vs_measured"]
        warnings = "".join(
            f"  \n**{side.title()} finger contact lost during idle at {when:.2f} s**"
            for side, when in zip(SIDES, row.get("idle_touch_loss_s", ()))
            if when >= 0
        )
        self.telemetry.content = (
            f"**{row['sim_time_s']:.2f} s** · {row.get('idle_ticks', 0)} idle ticks  \n"
            f"Pelvis {err['pelvis_pos_err_m'] * 1000:.1f} mm  \n"
            f"L palm {err['left_palm_err_m'] * 1000:.1f} mm · R palm {err['right_palm_err_m'] * 1000:.1f} mm  \n"
            f"Torque saturation {row['torque_sat'] * 100:.1f}% · Self collision {row['self_coll'] * 100:.0f}%{warnings}"
        )

    def _stream(self):
        renderer = last_model = last_frame = last_image = None
        next_image = 0
        try:
            while not self._stop.wait(1 / 40):
                with self._view_lock:
                    row = self._frame()
                    key = (id(self.view_data), row["sim_time_s"])
                    if key != last_frame:
                        self._update(row)
                        last_frame = key
                    if key == last_image or time.monotonic() < next_image or not self.server.get_clients():
                        continue
                    world = self.view_world
                    data = self.view_data
                if last_model is not world.model:
                    if renderer:
                        renderer.close()
                    renderer = mj.Renderer(world.model, height=360, width=480)
                    last_model = world.model
                renderer.update_scene(data, camera=world.head_cam_name)
                self.head.image = renderer.render()
                next_image = time.monotonic() + 0.2
                last_image = key
        finally:
            if renderer:
                renderer.close()

    def close(self):
        self._stop.set()
        self.stop_agent_run()
        if self._agent_thread is not None:
            self._agent_thread.join()
        self._display.join()
        self.session.close()
        self.server.stop()
