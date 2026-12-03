"""NATS request-reply glue for device commands.

Parses/validates the raw message and replies synchronously — actual
command logic lives in command_handler.py, kept separate so it's
testable without a NATS connection.
"""

from __future__ import annotations

import json
from typing import Callable, Optional

from slave.logging.logger import get_logger
from slave.processes.device.command_handler import execute_command
from slave.processes.device.runtime_status import RuntimeStatus

log = get_logger(__name__)


async def _safe_respond(msg, payload: dict) -> None:
    if getattr(msg, "reply", None):
        await msg.respond(json.dumps(payload).encode())


def build_command_handler(
    device_name: str,
    jobs_yaml_path: Optional[str] = None,
    ip: str = "",
    runtime: Optional[RuntimeStatus] = None,
    slave_yaml_path: Optional[str] = None,
    on_reload_needed: Optional[Callable[[], None]] = None,
):
    """Return an async NATS message callback bound to this device_name —
    used for logging context; jobs_yaml_path/ip are passed through to
    execute_command() so get_status can report live running_cameras/
    loaded_models plus device identity.
    """

    async def _handler(msg) -> None:
        try:
            cmd = json.loads(msg.data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            await _safe_respond(msg, {"status": "error", "detail": "bad payload"})
            return

        if not isinstance(cmd, dict):
            await _safe_respond(msg, {"status": "error", "detail": "payload must be a JSON object"})
            return

        log.info("device_name=%s received command: %s", device_name, cmd)
        reload_requested = False

        def _mark_reload() -> None:
            nonlocal reload_requested
            reload_requested = True

        try:
            result = execute_command(
                cmd,
                jobs_yaml_path,
                device_name,
                ip,
                runtime,
                slave_yaml_path=slave_yaml_path,
                on_reload_needed=_mark_reload if on_reload_needed is not None else None,
            )
        except Exception:
            log.exception("command execution failed for device_name=%s", device_name)
            result = {
                "status": "error",
                "op": cmd.get("op"),
                "action": cmd.get("action"),
                "detail": "internal error",
            }

        await _safe_respond(msg, result)
        if reload_requested and on_reload_needed is not None:
            on_reload_needed()

    return _handler
