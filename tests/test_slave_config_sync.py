"""Unit tests for slave.yaml atomic deep-merge, NATS command handling, and startup HTTP recovery."""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import socket
import sys
import threading
import types
import urllib.error
from pathlib import Path
from typing import Any, Dict, List

import pytest
import yaml

from slave.config import load_slave_config
from slave.processes.device import config_sync
from slave.processes.device.command_handler import execute_command
from slave.processes.device.command_subscriber import build_command_handler
from slave.processes.device.config_sync import (
    build_register_slave_payload,
    discover_master_via_zeroconf,
    poll_slave_config_once,
    resolve_backend_url,
    sync_slave_config_on_startup,
)
from slave.storage.yaml import job_store
from slave.storage.yaml.slave_config_store import (
    SlaveConfigValidationError,
    apply_slave_config,
)
from slave.utils.file_utils import atomic_write_text

SAMPLE_SLAVE_YAML = """# Top-level comment should be preserved with ruamel.yaml
device_id: old-device-id
device_name: slave-alpha
password: local-secret-password
device_role: slave
ip: 192.168.1.50
dns_name: slave-alpha.local
mac_id: '40:EC:99:B6:58:55'
serial_no: SN-0001
status: Pending
approval_status: pending

nats:
  host: 127.0.0.1
  port: 4222
  use_websocket: false
  reconnect_wait_seconds: 2
  user: legacy-user
  password: legacy-nats-password
  # Keep permissions untouched!
  permissions:
    publish:
      - devices.*.health
      - devices.*.detections
    subscribe:
      - _INBOX.>
      - '*.jobs.assign'
      - '*.jobs.unassign'
      - devices.*.cmd

device:
  heartbeat_interval_seconds: 7

jobs:
  path: config/jobs.yaml
  poll_interval_seconds: 9

minio:
  endpoint: 127.0.0.1:9000
  access_key: old-key
  secret_key: old-secret
  bucket: old-bucket
  secure: false
  enabled: false

storage_cleanup:
  enabled: true
  threshold_percent: 85
  delete_window:
    amount: 15
    unit: minutes
  check_interval_seconds: 120

video:
  segment_seconds: 45
  temp_dir: storage/tmp/video
  fps: 12
  enabled: false

logging:
  dir: logging_output
  max_bytes: 1048576
  backup_count: 3
  level: DEBUG
"""


def _approval_payload(**overrides: Any) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "device_id": "11111111-2222-3333-4444-555555555555",
        "device_name": "slave-alpha",
        "device_role": "slave",
        "ip": "192.168.1.51",
        "dns_name": "slave-alpha.lan",
        "mac_id": "40:EC:99:B6:58:55",
        "serial_no": "SN-99B65855",
        "status": "Active",
        "approval_status": "approved",
        "nats": {
            "host": "192.168.1.10",
            "port": 4222,
            "use_websocket": False,
            "reconnect_wait_seconds": 3,
            "user": None,
            "password": None,
        },
        "minio": {
            "endpoint": "192.168.1.10:9000",
            "access_key": "prod-access",
            "secret_key": "prod-secret",
            "bucket": "atomo-vision",
            "secure": True,
            "enabled": True,
        },
    }
    payload.update(overrides)
    return payload


class _FakeNatsMsg:
    def __init__(self, subject: str, data: dict | bytes, reply: str = "_INBOX.1") -> None:
        self.subject = subject
        self.data = data if isinstance(data, bytes) else json.dumps(data).encode("utf-8")
        self.reply = reply
        self.responses: List[dict] = []

    async def respond(self, payload: bytes) -> None:
        if not self.reply:
            raise AssertionError("respond() should not be called when msg.reply is empty")
        self.responses.append(json.loads(payload.decode("utf-8")))


@pytest.mark.parametrize("use_ruamel", [True, False])
def test_deep_merge_preserves_permissions_and_local_runtime_sections(tmp_path: Path, use_ruamel: bool) -> None:
    cfg_path = tmp_path / "slave.yaml"
    cfg_path.write_text(SAMPLE_SLAVE_YAML, encoding="utf-8")

    result = apply_slave_config(str(cfg_path), _approval_payload(), use_ruamel=use_ruamel)

    assert result.changed is True
    assert result.requires_reload is True

    text = cfg_path.read_text(encoding="utf-8")
    if use_ruamel:
        assert "# Top-level comment should be preserved with ruamel.yaml" in text
        assert "# Keep permissions untouched!" in text

    merged = yaml.safe_load(text)
    assert merged["device_id"] == "11111111-2222-3333-4444-555555555555"
    assert merged["approval_status"] == "approved"
    assert merged["status"] == "Active"
    assert merged["ip"] == "192.168.1.51"
    # Local device password preserved when absent from payload
    assert merged["password"] == "local-secret-password"

    # NATS updated including null user/password, while permissions stay intact
    assert merged["nats"]["host"] == "192.168.1.10"
    assert merged["nats"]["port"] == 4222
    assert merged["nats"]["reconnect_wait_seconds"] == 3
    assert merged["nats"]["user"] is None
    assert merged["nats"]["password"] is None
    assert merged["nats"]["permissions"] == {
        "publish": ["devices.*.health", "devices.*.detections"],
        "subscribe": ["_INBOX.>", "*.jobs.assign", "*.jobs.unassign", "devices.*.cmd"],
    }

    # MinIO updated
    assert merged["minio"] == {
        "endpoint": "192.168.1.10:9000",
        "access_key": "prod-access",
        "secret_key": "prod-secret",
        "bucket": "atomo-vision",
        "secure": True,
        "enabled": True,
    }

    # Local runtime sections untouched
    assert merged["device"] == {"heartbeat_interval_seconds": 7}
    assert merged["jobs"] == {"path": "config/jobs.yaml", "poll_interval_seconds": 9}
    assert merged["storage_cleanup"] == {
        "enabled": True,
        "threshold_percent": 85,
        "delete_window": {"amount": 15, "unit": "minutes"},
        "check_interval_seconds": 120,
    }
    assert merged["video"] == {
        "segment_seconds": 45,
        "temp_dir": "storage/tmp/video",
        "fps": 12,
        "enabled": False,
    }
    assert merged["logging"] == {
        "dir": "logging_output",
        "max_bytes": 1048576,
        "backup_count": 3,
        "level": "DEBUG",
    }

    # Ensure load_slave_config succeeds without devices.*.register in permissions
    loaded = load_slave_config(str(cfg_path))
    assert loaded.nats.register_subject is None
    assert loaded.nats.user is None
    assert loaded.nats.password is None
    assert loaded.device.approval_status == "approved"

    # Re-applying identical config is a no-op
    second = apply_slave_config(str(cfg_path), _approval_payload(), use_ruamel=use_ruamel)
    assert second.changed is False
    assert second.requires_reload is False


def test_mac_id_mismatch_protection_and_normalization(tmp_path: Path) -> None:
    cfg_path = tmp_path / "slave.yaml"
    cfg_path.write_text(SAMPLE_SLAVE_YAML, encoding="utf-8")

    # Mismatched MAC must be rejected even if device_name matches
    with pytest.raises(SlaveConfigValidationError, match="mac_id mismatch"):
        apply_slave_config(str(cfg_path), _approval_payload(mac_id="AA:BB:CC:DD:EE:FF"))

    # File must remain untouched after rejection
    assert yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["approval_status"] == "pending"

    # Lowercase hyphen-separated MAC matches and allows device_name update
    result = apply_slave_config(
        str(cfg_path),
        _approval_payload(mac_id="40-ec-99-b6-58-55", device_name="slave-renamed"),
    )
    assert result.changed is True
    assert result.requires_reload is True
    assert yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["device_name"] == "slave-renamed"


def test_fallback_to_device_name_when_mac_absent(tmp_path: Path) -> None:
    cfg_path = tmp_path / "slave.yaml"
    cfg_path.write_text(SAMPLE_SLAVE_YAML, encoding="utf-8")

    payload = _approval_payload()
    payload.pop("mac_id")

    # Matching device_name succeeds when mac_id is absent
    res = apply_slave_config(str(cfg_path), payload)
    assert res.changed is True

    # Mismatched device_name fails when mac_id is absent
    with pytest.raises(SlaveConfigValidationError, match="device identity mismatch"):
        apply_slave_config(str(cfg_path), {**payload, "device_name": "other-slave"})


def test_atomic_write_uses_fsync_and_os_replace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "slave.yaml"
    target.write_text("initial: true\n", encoding="utf-8")

    calls: List[str] = []
    real_fsync = os.fsync
    real_replace = os.replace

    def spy_fsync(fd: int) -> None:
        calls.append("fsync")
        real_fsync(fd)

    def spy_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        calls.append("replace")
        real_replace(src, dst)

    monkeypatch.setattr(os, "fsync", spy_fsync)
    monkeypatch.setattr(os, "replace", spy_replace)

    atomic_write_text(str(target), "updated: true\n")
    assert target.read_text(encoding="utf-8") == "updated: true\n"
    assert "fsync" in calls
    assert "replace" in calls
    assert calls.index("fsync") < calls.index("replace")

    # Failure during replace must keep original file intact and clean temp files
    def failing_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", failing_replace)
    with pytest.raises(OSError, match="disk full"):
        atomic_write_text(str(target), "corrupted: true\n")

    assert target.read_text(encoding="utf-8") == "updated: true\n"
    assert [p.name for p in tmp_path.iterdir()] == ["slave.yaml"]


def test_nats_cmd_handler_update_slave_config_and_reload(tmp_path: Path) -> None:
    cfg_path = tmp_path / "slave.yaml"
    cfg_path.write_text(SAMPLE_SLAVE_YAML, encoding="utf-8")

    events: List[str] = []

    def _on_reload() -> None:
        events.append("reload")

    handler = build_command_handler(
        device_name="slave-alpha",
        jobs_yaml_path=None,
        ip="192.168.1.50",
        slave_yaml_path=str(cfg_path),
        on_reload_needed=_on_reload,
    )

    # 1. Valid update_slave_config triggers response BEFORE reload callback
    msg = _FakeNatsMsg(
        subject="devices.slave-alpha.cmd",
        data={"action": "update_slave_config", "config": _approval_payload()},
        reply="_INBOX.reply1",
    )
    asyncio.run(handler(msg))
    assert len(msg.responses) == 1
    assert msg.responses[0]["status"] == "ok"
    assert msg.responses[0]["action"] == "update_slave_config"
    assert msg.responses[0]["changed"] is True
    assert msg.responses[0]["restarting"] is True
    assert events == ["reload"]

    # 2. Fire-and-forget (no reply subject) with non-reload field change (ip only)
    events.clear()
    payload_ip_only = _approval_payload(ip="192.168.1.99")
    msg_no_reply = _FakeNatsMsg(
        subject="devices.slave-alpha.cmd",
        data={"action": "update_slave_config", "config": payload_ip_only},
        reply="",
    )
    asyncio.run(handler(msg_no_reply))
    assert events == []
    assert yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["ip"] == "192.168.1.99"

    # 3. MAC mismatch returns error and does not trigger reload
    msg_bad_mac = _FakeNatsMsg(
        subject="devices.slave-alpha.cmd",
        data={"action": "update_slave_config", "config": _approval_payload(mac_id="00:11:22:33:44:55")},
        reply="_INBOX.reply2",
    )
    asyncio.run(handler(msg_bad_mac))
    assert msg_bad_mac.responses[0]["status"] == "error"
    assert "mac_id mismatch" in msg_bad_mac.responses[0]["detail"]
    assert events == []

    # 4. Legacy op=get_status still works
    res_status = execute_command({"op": "get_status"}, device_name="slave-alpha", ip="192.168.1.99")
    assert res_status["status"] == "ok"
    assert res_status["op"] == "get_status"
    assert res_status["detail"]["device_name"] == "slave-alpha"


def test_startup_http_recovery_applies_and_reloads_config(tmp_path: Path) -> None:
    cfg_path = tmp_path / "slave.yaml"
    cfg_path.write_text(
        SAMPLE_SLAVE_YAML + "\nbackend:\n  host: 192.168.1.10\n  port: 8000\n",
        encoding="utf-8",
    )
    initial = load_slave_config(str(cfg_path))
    assert initial.device.approval_status == "pending"

    requested_urls: List[str] = []

    def fake_fetcher(url: str, timeout: float) -> Dict[str, Any]:
        requested_urls.append(url)
        return _approval_payload()

    updated = sync_slave_config_on_startup(initial, str(cfg_path), fetcher=fake_fetcher)
    assert requested_urls == ["http://192.168.1.10:8000/api/v1/devices/by-name/slave-alpha/slave-config"]
    assert updated.device.approval_status == "approved"
    assert updated.nats.host == "192.168.1.10"
    assert updated.nats.user is None
    assert updated.minio.endpoint == "192.168.1.10:9000"
    assert updated.minio.enabled is True


def test_startup_http_recovery_tolerates_offline_backend(tmp_path: Path) -> None:
    cfg_path = tmp_path / "slave.yaml"
    cfg_path.write_text(SAMPLE_SLAVE_YAML, encoding="utf-8")
    initial = load_slave_config(str(cfg_path))

    def unreachable_fetcher(url: str, timeout: float) -> Dict[str, Any]:
        raise urllib.error.URLError("connection refused")

    result = sync_slave_config_on_startup(
        initial,
        str(cfg_path),
        fetcher=unreachable_fetcher,
        discover_fn=lambda: None,
    )
    assert result is initial
    assert result.device.approval_status == "pending"


def test_empty_and_missing_slave_and_jobs_yaml_use_safe_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DEVICE_NAME", raising=False)
    empty_slave = tmp_path / "slave.yaml"
    empty_slave.write_text("", encoding="utf-8")
    empty_jobs = tmp_path / "jobs.yaml"
    empty_jobs.write_text("", encoding="utf-8")

    expected_hostname = socket.gethostname() or "unknown-device"

    cfg = load_slave_config(str(empty_slave))
    assert cfg.device.device_name == expected_hostname
    assert cfg.device.approval_status == "pending"
    assert cfg.nats.host == ""
    assert cfg.nats.port == 4222
    assert cfg.nats.cmd_subject == "devices.{device_name}.cmd"
    assert cfg.jobs.path == "config/jobs.yaml"
    assert cfg.minio.enabled is False

    # Non-existent slave.yaml also loads with defaults
    missing_slave = tmp_path / "missing_slave.yaml"
    cfg_missing = load_slave_config(str(missing_slave))
    assert cfg_missing.device.device_name == expected_hostname
    assert cfg_missing.nats.host == ""
    assert cfg_missing.minio.enabled is False

    # Empty jobs.yaml loads zero jobs
    assert job_store.load_jobs(str(empty_jobs)) == []

    # Applying an approval payload onto an initially empty slave.yaml works
    res = apply_slave_config(str(empty_slave), _approval_payload(device_name=expected_hostname, mac_id=""))
    assert res.changed is True
    assert res.requires_reload is True
    assert yaml.safe_load(empty_slave.read_text(encoding="utf-8"))["approval_status"] == "approved"


def test_minio_wrapper_tolerates_unconfigured_or_unreachable_server(monkeypatch: pytest.MonkeyPatch) -> None:
    class _StubMinio:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def bucket_exists(self, bucket: str) -> bool:
            raise ConnectionError("minio unreachable")

    fake_minio_mod = types.ModuleType("minio")
    fake_minio_mod.Minio = _StubMinio  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "minio", fake_minio_mod)

    from slave.config import MinioConfig
    from slave.processes.minio.minio_client import MinioClientWrapper

    # Enabled with empty endpoint/bucket disables cleanly instead of crashing
    wrapper_empty = MinioClientWrapper(MinioConfig(endpoint="", access_key="", secret_key="", bucket="", enabled=True))
    assert wrapper_empty.enabled is False

    # Unreachable MinIO server does not crash startup
    wrapper_down = MinioClientWrapper(
        MinioConfig(endpoint="127.0.0.1:9000", access_key="a", secret_key="b", bucket="test", enabled=True)
    )
    assert wrapper_down.client is not None


def test_main_starts_and_stops_cleanly_with_empty_slave_and_jobs_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_slave = tmp_path / "slave.yaml"
    empty_slave.write_text("", encoding="utf-8")
    empty_jobs = tmp_path / "jobs.yaml"
    empty_jobs.write_text("", encoding="utf-8")

    # Stub external runtime packages not installed in system python (nats, minio)
    fake_nats = types.ModuleType("nats")
    fake_nats_aio = types.ModuleType("nats.aio")
    fake_nats_client = types.ModuleType("nats.aio.client")
    fake_nats_client.Client = object  # type: ignore[attr-defined]
    fake_nats.aio = fake_nats_aio  # type: ignore[attr-defined]
    fake_nats_aio.client = fake_nats_client  # type: ignore[attr-defined]

    fake_minio = types.ModuleType("minio")
    fake_minio.Minio = object  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "nats", fake_nats)
    monkeypatch.setitem(sys.modules, "nats.aio", fake_nats_aio)
    monkeypatch.setitem(sys.modules, "nats.aio.client", fake_nats_client)
    monkeypatch.setitem(sys.modules, "minio", fake_minio)

    main_mod = importlib.import_module("slave.main")

    orig_load = load_slave_config

    def _load_temp_config() -> Any:
        cfg = orig_load(str(empty_slave))
        # Redirect jobs, logging, and video temp_dir into tmp_path
        from dataclasses import replace

        return replace(
            cfg,
            jobs=replace(cfg.jobs, path=str(empty_jobs), poll_interval_seconds=1),
            logging=replace(cfg.logging, dir=str(tmp_path / "logs")),
            video=replace(cfg.video, temp_dir=str(tmp_path / "video")),
        )

    enrollment_called = threading.Event()

    def _fake_enrollment_server(models_root: str, stop_evt: threading.Event) -> None:
        enrollment_called.set()
        threading.Timer(0.25, stop_evt.set).start()
        stop_evt.wait(5)

    monkeypatch.setattr(main_mod, "load_slave_config", _load_temp_config)
    monkeypatch.setattr(main_mod, "run_face_enrollment_server", _fake_enrollment_server)
    monkeypatch.setattr(main_mod.signal, "signal", lambda *args, **kwargs: None)
    monkeypatch.setattr(config_sync, "discover_master_via_zeroconf", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        config_sync,
        "_default_http_get_json",
        lambda url, timeout: (_ for _ in ()).throw(urllib.error.URLError("offline")),
    )

    main_mod.main()
    assert enrollment_called.is_set()


def test_empty_slave_yaml_syncs_via_device_name_and_backend_url_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_slave = tmp_path / "slave.yaml"
    empty_slave.write_text("# commented out\n", encoding="utf-8")

    monkeypatch.setenv("DEVICE_NAME", "slave")
    monkeypatch.setenv("BACKEND_URL", "http://localhost:8000")

    initial = load_slave_config(str(empty_slave))
    assert initial.device.device_name == "slave"

    backend_payload = {
        "device_id": "21bbdd77-0f79-4168-ab42-87779520a839",
        "device_name": "slave",
        "device_role": "slave",
        "ip": "192.168.1.38",
        "dns_name": "slave.local",
        "mac_id": "D0:AB:D5:F3:8A:9F",
        "serial_no": "SN-D5F38A9F",
        "status": "Active",
        "approval_status": "approved",
        "nats": {
            "host": "192.168.1.28",
            "port": 4222,
            "use_websocket": False,
            "reconnect_wait_seconds": 2,
            "user": None,
            "password": None,
        },
        "minio": {
            "endpoint": "192.168.1.28:9000",
            "access_key": "minioadmin",
            "secret_key": "minioadmin",
            "bucket": "face",
            "secure": False,
            "enabled": True,
        },
    }

    seen_urls: List[str] = []

    def fake_fetcher(url: str, timeout: float) -> Dict[str, Any]:
        seen_urls.append(url)
        return backend_payload

    synced = sync_slave_config_on_startup(initial, str(empty_slave), fetcher=fake_fetcher)
    assert seen_urls == ["http://localhost:8000/api/v1/devices/by-name/slave/slave-config"]
    assert synced.device.device_id == "21bbdd77-0f79-4168-ab42-87779520a839"
    assert synced.device.approval_status == "approved"
    assert synced.nats.host == "192.168.1.28"
    assert synced.nats.user is None
    assert synced.minio.endpoint == "192.168.1.28:9000"
    assert synced.minio.bucket == "face"
    assert synced.minio.enabled is True


def test_backend_url_resolution_priority_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. BACKEND_URL overrides everything
    cfg_path = tmp_path / "slave.yaml"
    cfg_path.write_text(
        SAMPLE_SLAVE_YAML.replace("approval_status: pending", "approval_status: approved")
        + "\nbackend:\n  host: 192.168.1.10\n  port: 8000\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("BACKEND_URL", "http://10.0.0.5:9001/")
    cfg = load_slave_config(str(cfg_path))
    assert resolve_backend_url(cfg, discover_fn=lambda: "http://192.168.1.99:8000") == "http://10.0.0.5:9001"

    # 2a. backend.host beats nats.host, zeroconf, and master.local
    monkeypatch.delenv("BACKEND_URL", raising=False)
    assert resolve_backend_url(cfg, discover_fn=lambda: "http://192.168.1.99:8000") == "http://192.168.1.10:8000"

    # 2b. Approved nats.host (even 127.0.0.1) is used when backend.host is absent
    cfg_path.write_text(
        SAMPLE_SLAVE_YAML.replace("approval_status: pending", "approval_status: approved"),
        encoding="utf-8",
    )
    cfg_approved = load_slave_config(str(cfg_path))
    assert resolve_backend_url(cfg_approved, discover_fn=lambda: "http://192.168.1.99:8000") == "http://127.0.0.1:8000"

    # 3. Pending slave with loopback/empty nats.host browses zeroconf (_atomo-master._tcp.local.)
    cfg_path.write_text("", encoding="utf-8")
    cfg_empty = load_slave_config(str(cfg_path))
    assert resolve_backend_url(cfg_empty, discover_fn=lambda: "http://192.168.1.28:8000") == "http://192.168.1.28:8000"

    # 4. Fallback to http://master.local:8000 when zeroconf finds nothing
    assert resolve_backend_url(cfg_empty, discover_fn=lambda: None) == "http://master.local:8000"


def test_discover_master_via_zeroconf_parses_service_info(monkeypatch: pytest.MonkeyPatch) -> None:
    import zeroconf

    class _FakeInfo:
        port = 8000

        @staticmethod
        def parsed_addresses(version=None):
            return ["192.168.1.28"]

    class _FakeZeroconf:
        def get_service_info(self, type_: str, name: str, timeout: int = 3000):
            assert type_ == "_atomo-master._tcp.local."
            return _FakeInfo()

        def close(self) -> None:
            pass

    class _FakeBrowser:
        def __init__(self, zc, type_: str, listener) -> None:
            listener.add_service(zc, type_, "master._atomo-master._tcp.local.")

        def cancel(self) -> None:
            pass

    monkeypatch.setattr(zeroconf, "Zeroconf", _FakeZeroconf)
    monkeypatch.setattr(zeroconf, "ServiceBrowser", _FakeBrowser)

    assert discover_master_via_zeroconf(timeout_seconds=0.5) == "http://192.168.1.28:8000"


def test_register_slave_uses_socket_hostname_instead_of_slave_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = tmp_path / "slave.yaml"
    cfg_path.write_text("device_name: slave\n", encoding="utf-8")
    monkeypatch.setattr(socket, "gethostname", lambda: "edge-board-07")

    cfg = load_slave_config(str(cfg_path))
    payload = build_register_slave_payload(cfg, base_url="http://192.168.1.28:8000")
    assert payload["device_name"] == "edge-board-07"
    assert payload["hostname"] == "edge-board-07"

    # Also verify 404 on startup GET triggers POST /api/v1/devices/register-slave with hostname
    cfg_path.write_text("", encoding="utf-8")
    cfg_unregistered = load_slave_config(str(cfg_path))
    assert cfg_unregistered.device.device_name == "edge-board-07"

    posted: List[tuple[str, Dict[str, Any]]] = []

    def not_found_fetcher(url: str, timeout: float) -> Dict[str, Any]:
        raise urllib.error.HTTPError(url, 404, "Not Found", hdrs=None, fp=None)  # type: ignore[arg-type]

    def fake_poster(url: str, body: Dict[str, Any], timeout: float) -> Dict[str, Any]:
        posted.append((url, body))
        return {"device_name": body["device_name"], "approval_status": "pending"}

    sync_slave_config_on_startup(
        cfg_unregistered,
        str(cfg_path),
        fetcher=not_found_fetcher,
        discover_fn=lambda: "http://192.168.1.28:8000",
        poster=fake_poster,
    )
    assert len(posted) == 1
    assert posted[0][0] == "http://192.168.1.28:8000/api/v1/devices/register-slave"
    assert posted[0][1]["device_name"] == "edge-board-07"


def test_poll_slave_config_once_detects_approval_from_empty_db_and_empty_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = tmp_path / "slave.yaml"
    cfg_path.write_text("", encoding="utf-8")
    monkeypatch.setattr(socket, "gethostname", lambda: "edge-board-08")

    # Poll 1: DB is empty (404) -> registers via POST, still unapproved -> no reload yet
    def not_found_fetcher(url: str, timeout: float) -> Dict[str, Any]:
        raise urllib.error.HTTPError(url, 404, "Not Found", hdrs=None, fp=None)  # type: ignore[arg-type]

    def pending_poster(url: str, body: Dict[str, Any], timeout: float) -> Dict[str, Any]:
        return {"device_name": body["device_name"], "approval_status": "pending"}

    assert (
        poll_slave_config_once(
            str(cfg_path),
            fetcher=not_found_fetcher,
            discover_fn=lambda: "http://192.168.1.28:8000",
            poster=pending_poster,
        )
        is False
    )

    # Poll 2: User approved device in backend -> returns approved config -> triggers reload
    def approved_fetcher(url: str, timeout: float) -> Dict[str, Any]:
        return _approval_payload(device_name="edge-board-08", mac_id="AA:BB:CC:DD:EE:08")

    assert (
        poll_slave_config_once(
            str(cfg_path),
            fetcher=approved_fetcher,
            discover_fn=lambda: "http://192.168.1.28:8000",
        )
        is True
    )
    loaded = load_slave_config(str(cfg_path))
    assert loaded.device.approval_status == "approved"
    assert loaded.nats.host == "192.168.1.10"


def test_master_role_skips_register_slave_on_404_and_syncs_master_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = tmp_path / "slave.yaml"
    cfg_path.write_text("", encoding="utf-8")
    monkeypatch.setenv("DEVICE_NAME", "neha-zbook")
    monkeypatch.setenv("DEVICE_ROLE", "master")
    monkeypatch.setenv("BACKEND_URL", "http://127.0.0.1:8000")

    cfg_master = load_slave_config(str(cfg_path))
    assert cfg_master.device.device_role == "master"

    posted: List[tuple[str, Dict[str, Any]]] = []

    def not_found_fetcher(url: str, timeout: float) -> Dict[str, Any]:
        raise urllib.error.HTTPError(url, 404, "Not Found", hdrs=None, fp=None)  # type: ignore[arg-type]

    def fail_if_called_poster(url: str, body: Dict[str, Any], timeout: float) -> Dict[str, Any]:
        posted.append((url, body))
        return {}

    after_404 = sync_slave_config_on_startup(
        cfg_master,
        str(cfg_path),
        fetcher=not_found_fetcher,
        poster=fail_if_called_poster,
    )
    assert after_404 is cfg_master
    assert posted == []

    # Once backend returns master payload from /slave-config, it is applied cleanly.
    master_payload = _approval_payload(
        device_name="neha-zbook",
        device_role="master",
        mac_id="AA:BB:CC:DD:EE:01",
    )
    synced = sync_slave_config_on_startup(
        cfg_master,
        str(cfg_path),
        fetcher=lambda url, timeout: master_payload,
    )
    assert synced.device.device_role == "master"
    assert synced.device.approval_status == "approved"
    assert synced.nats.host == "192.168.1.10"




