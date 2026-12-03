"""Executes device-level commands from the Master.

Distinct from job start/stop — those flow through processes/subscriber/
and config/jobs.yaml (CLAUDE.md §5-6). This handles device
administration: status queries, runtime config updates
(``action == "update_slave_config"``), and (eventually) model
preload/reboot, addressed directly at this device rather than at a job.

Command shapes:
  {"op": "get_status", "params": {...}}
  {"action": "update_slave_config", "config": {...}}
Response shape:  {"status": "ok" | "error", "op"|"action": "...", "detail": ...}
"""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, Optional

from slave.config import REPO_ROOT
from slave.logging.logger import get_logger
from slave.processes.device.runtime_status import RuntimeStatus
from slave.processes.device.telemetry import sample_telemetry, uptime_seconds
from slave.storage.yaml.slave_config_store import (
    SlaveConfigValidationError,
    apply_slave_config,
)

log = get_logger(__name__)


def _handle_update_slave_config(
    cmd: Dict[str, Any],
    slave_yaml_path: Optional[str],
    on_reload_needed: Optional[Callable[[], None]],
) -> Dict[str, Any]:
    config_payload = cmd.get("config")
    if not isinstance(config_payload, dict):
        return {
            "status": "error",
            "action": "update_slave_config",
            "detail": "missing or invalid 'config' object",
        }

    target_path = slave_yaml_path or os.path.join(REPO_ROOT, "config", "slave.yaml")
    try:
        result = apply_slave_config(target_path, config_payload)
    except SlaveConfigValidationError as exc:
        log.warning("rejected update_slave_config: %s", exc)
        return {
            "status": "error",
            "action": "update_slave_config",
            "detail": str(exc),
        }

    if result.changed:
        log.info(
            "updated slave.yaml via NATS command (fields=%s, requires_reload=%s)",
            ", ".join(result.changed_fields),
            result.requires_reload,
        )
    else:
        log.info("update_slave_config received: slave.yaml already up to date")

    if result.requires_reload and on_reload_needed is not None:
        on_reload_needed()

    return {
        "status": "ok",
        "action": "update_slave_config",
        "changed": result.changed,
        "restarting": result.requires_reload,
        "changed_fields": list(result.changed_fields),
    }


def execute_command(
    cmd: Dict[str, Any],
    jobs_yaml_path: Optional[str] = None,
    device_name: str = "unknown-device",
    ip: str = "",
    runtime: Optional[RuntimeStatus] = None,
    slave_yaml_path: Optional[str] = None,
    on_reload_needed: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    action = cmd.get("action")
    if action == "update_slave_config":
        return _handle_update_slave_config(cmd, slave_yaml_path, on_reload_needed)
    if action is not None and cmd.get("op") is None:
        log.warning("unknown device action: %s", action)
        return {"status": "error", "action": action, "detail": "unknown action"}

    op = cmd.get("op")
    params = cmd.get("params", {})

    if op == "get_status":
        telemetry = sample_telemetry(jobs_yaml_path, device_name, ip, runtime)
        return {
            "status": "ok",
            "op": op,
            "detail": {
                "device_name": telemetry.get("device_name"),
                "ip": telemetry.get("ip"),
                "cpu": telemetry.get("cpu"),
                "disk": telemetry.get("disk"),
                "running_cameras": telemetry.get("running_cameras"),
                "loaded_models": telemetry.get("loaded_models"),
                "cameras": telemetry.get("cameras"),
                "running_jobs": telemetry.get("running_jobs"),
                "failed_assignments": telemetry.get("failed_assignments"),
                "uptime_s": uptime_seconds(),
            },
        }

    if op == "load_model":
        # Placeholder. Today, model loading happens implicitly per-job
        # via config/jobs.yaml + job_watcher.py (CLAUDE.md §3-4). Wire
        # this up only if the Master needs to pre-load/warm a model
        # independent of an active job.
        model = params.get("model")
        return {"status": "ok", "op": op, "detail": f"{model} load acknowledged (not yet implemented)"}

    if op == "unload_model":
        model = params.get("model")
        return {"status": "ok", "op": op, "detail": f"{model} unload acknowledged (not yet implemented)"}

    if op == "reboot":
        # Deliberately NOT wired to a real reboot syscall — a remote
        # command that actually reboots hardware needs an explicit,
        # separate decision before going live. Acknowledge only.
        log.warning("reboot command received but not wired to a real reboot — acknowledging only")
        return {"status": "ok", "op": op, "detail": "reboot acknowledged (not yet implemented)"}

    log.warning("unknown device command: %s", op)
    return {"status": "error", "op": op, "detail": "unknown command"}
