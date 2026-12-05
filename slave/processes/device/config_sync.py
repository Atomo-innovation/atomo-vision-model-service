"""Startup / offline recovery sync and HTTP registration against fast-api_backend.

Resolves the master backend URL in priority order:
  1. ``BACKEND_URL`` environment variable (or explicit ``backend.url``)
  2. ``backend.host`` / ``nats.host`` from ``slave.yaml`` (if populated/approved)
  3. Zeroconf mDNS browse for ``_atomo-master._tcp.local.`` (returns ``<master_ip>:<port>``)
  4. Fallback to ``http://master.local:8000``

Fetches ``GET /api/v1/devices/by-name/{device_name}/slave-config`` on startup
(and calls ``POST /api/v1/devices/register-slave`` with ``socket.gethostname()``
on 404 so unregistered slaves appear for approval automatically).
"""

from __future__ import annotations

import json
import platform
import socket
import threading
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any, Callable, Dict, Optional

from slave.config import SlaveConfig, load_slave_config
from slave.logging.logger import get_logger
from slave.storage.yaml.slave_config_store import (
    SlaveConfigValidationError,
    apply_slave_config,
)

log = get_logger(__name__)

MASTER_MDNS_SERVICE = "_atomo-master._tcp.local."
DEFAULT_MASTER_FALLBACK_HOST = "master.local"

HttpFetcher = Callable[[str, float], Dict[str, Any]]
HttpPoster = Callable[[str, Dict[str, Any], float], Dict[str, Any]]
DiscoverFn = Callable[[], Optional[str]]


def _default_http_get_json(url: str, timeout_seconds: float) -> Dict[str, Any]:
    req = urllib.request.Request(url, headers={"Accept": "application/json"}, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
        body = resp.read().decode("utf-8")
    data = json.loads(body)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object from {url}, got {type(data).__name__}")
    return data


def _default_http_post_json(url: str, payload: Dict[str, Any], timeout_seconds: float) -> Dict[str, Any]:
    encoded = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=encoded,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
        body = resp.read().decode("utf-8")
    if not body.strip():
        return {}
    data = json.loads(body)
    return data if isinstance(data, dict) else {}


def _extract_config_payload(data: Dict[str, Any]) -> Dict[str, Any]:
    """HTTP endpoint returns the inner config dict directly; unwrap if wrapped."""
    inner = data.get("config")
    if isinstance(inner, dict) and "device_name" not in data:
        return inner
    return data


def build_slave_config_url(base_url: str, device_name: str) -> str:
    encoded_name = urllib.parse.quote(device_name, safe="")
    return f"{base_url.rstrip('/')}/api/v1/devices/by-name/{encoded_name}/slave-config"


def build_register_slave_url(base_url: str) -> str:
    return f"{base_url.rstrip('/')}/api/v1/devices/register-slave"


def discover_master_via_zeroconf(
    service_type: str = MASTER_MDNS_SERVICE,
    timeout_seconds: float = 2.5,
) -> Optional[str]:
    """Browse ``_atomo-master._tcp.local.`` and return ``http://<ip>:<port>`` if found."""
    try:
        from zeroconf import IPVersion, ServiceBrowser, ServiceListener, Zeroconf
    except ImportError:
        log.debug("zeroconf package not installed — skipping mDNS master discovery")
        return None

    found = threading.Event()
    discovered: list[str] = []

    class _Listener(ServiceListener):
        def add_service(self, zc: Zeroconf, type_: str, name: str) -> None:
            info = zc.get_service_info(type_, name, timeout=int(timeout_seconds * 1000))
            if info is None:
                return
            addrs = info.parsed_addresses(IPVersion.V4Only) or info.parsed_addresses()
            if not addrs:
                return
            non_loopback = [a for a in addrs if not a.startswith("127.") and a != "::1"]
            ip = non_loopback[0] if non_loopback else addrs[0]
            host_part = f"[{ip}]" if ":" in ip else ip
            port = info.port or 8000
            url = f"http://{host_part}:{port}"
            discovered.append(url)
            found.set()

        def update_service(self, zc: Zeroconf, type_: str, name: str) -> None:
            pass

        def remove_service(self, zc: Zeroconf, type_: str, name: str) -> None:
            pass

    zc = None
    browser = None
    try:
        zc = Zeroconf()
        browser = ServiceBrowser(zc, service_type, _Listener())
        found.wait(timeout=timeout_seconds)
    except Exception as exc:
        log.debug("zeroconf discovery failed for %s: %s", service_type, exc)
        return None
    finally:
        if browser is not None:
            try:
                browser.cancel()
            except Exception:
                pass
        if zc is not None:
            try:
                zc.close()
            except Exception:
                pass

    return discovered[0] if discovered else None


def resolve_backend_url(
    config: SlaveConfig,
    discover_fn: Optional[DiscoverFn] = None,
) -> str:
    """Resolve the master backend base URL in priority order:

    1. ``BACKEND_URL`` env var (or explicit ``backend.url``)
    2. ``backend.host`` / ``nats.host`` in ``slave.yaml`` (if populated/approved)
    3. Zeroconf browse for ``_atomo-master._tcp.local.``
    4. Fallback to ``http://master.local:8000``
    """
    direct = config.backend.resolve_base_url(
        nats_host=config.nats.host,
        approval_status=config.device.approval_status,
    )
    if direct:
        return direct

    mdns_lookup = discover_fn or discover_master_via_zeroconf
    discovered = mdns_lookup()
    if discovered:
        log.info("discovered master backend via zeroconf (%s): %s", MASTER_MDNS_SERVICE, discovered)
        return discovered.rstrip("/")

    fallback = f"http://{DEFAULT_MASTER_FALLBACK_HOST}:{config.backend.port}"
    log.info("using fallback master backend URL: %s", fallback)
    return fallback


def _detect_local_ip(target_host: str = "8.8.8.8") -> str:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect((target_host, 80))
        return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


def _detect_mac_address() -> str:
    node = uuid.getnode()
    # Bit 0 of first octet indicates a locally/randomly generated multicast node
    if (node >> 40) & 0x01:
        return ""
    hex_str = f"{node:012X}"
    return ":".join(hex_str[i : i + 2] for i in range(0, 12, 2))


def _resolve_registration_device_name(config: SlaveConfig) -> str:
    """Use socket.gethostname() rather than defaulting to 'slave' or 'unknown-device'."""
    configured = (config.device.device_name or "").strip()
    if configured and configured not in ("unknown-device", "slave"):
        return configured
    return socket.gethostname() or configured or "unknown-device"


def build_register_slave_payload(config: SlaveConfig, base_url: str = "") -> Dict[str, Any]:
    dc = config.device
    device_name = _resolve_registration_device_name(config)
    parsed_host = urllib.parse.urlparse(base_url).hostname or "8.8.8.8"
    ip = dc.ip or _detect_local_ip(parsed_host)
    mac_id = dc.mac_id or _detect_mac_address()
    serial_no = dc.serial_no or (f"SN-{mac_id.replace(':', '')[-8:]}" if mac_id else "")
    dns_name = dc.dns_name or f"{device_name}.local"

    return {
        "device_id": dc.device_id or None,
        "device_name": device_name,
        "device_role": dc.device_role or "slave",
        "hostname": socket.gethostname(),
        "ip": ip,
        "dns_name": dns_name,
        "mac_id": mac_id or None,
        "serial_no": serial_no or None,
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "hardware": {
            "soc": dc.soc,
            "cpu": dc.cpu_model,
            "npu_tops": dc.npu_tops,
            "ram_gb": dc.ram_gb,
            "storage": dc.storage,
            "network": dc.network,
        },
        "ai_capabilities": {
            "model_format": dc.model_format,
            "supported_models": list(dc.supported_models),
        },
    }


def register_slave_with_backend(
    base_url: str,
    config: SlaveConfig,
    poster: Optional[HttpPoster] = None,
) -> Optional[Dict[str, Any]]:
    """Register this slave via ``POST /api/v1/devices/register-slave``."""
    url = build_register_slave_url(base_url)
    payload = build_register_slave_payload(config, base_url=base_url)
    http_post = poster or _default_http_post_json
    try:
        resp = http_post(url, payload, config.backend.timeout_seconds)
        log.info(
            "registered slave via HTTP (url=%s, device_name=%s)",
            url,
            payload["device_name"],
        )
        return resp
    except Exception as exc:
        log.warning(
            "HTTP slave registration failed (url=%s, device_name=%s): %s",
            url,
            payload["device_name"],
            exc,
        )
        return None


def _try_apply_registration_response(
    target_path: str,
    device_name: str,
    reg_resp: Optional[Dict[str, Any]],
) -> Optional[ApplySlaveConfigResult]:
    if not isinstance(reg_resp, dict):
        return None
    reg_cfg = _extract_config_payload(reg_resp)
    has_nats_host = isinstance(reg_cfg.get("nats"), dict) and bool(reg_cfg["nats"].get("host"))
    if reg_cfg.get("approval_status") == "approved" or has_nats_host:
        try:
            return apply_slave_config(target_path, reg_cfg)
        except SlaveConfigValidationError as val_exc:
            log.warning("rejected registration response config for %s: %s", device_name, val_exc)
    return None


def sync_slave_config_on_startup(
    config: SlaveConfig,
    config_path: Optional[str] = None,
    fetcher: Optional[HttpFetcher] = None,
    discover_fn: Optional[DiscoverFn] = None,
    poster: Optional[HttpPoster] = None,
) -> SlaveConfig:
    """Fetch latest slave config from Backend HTTP and apply locally if valid.

    Never raises on network/HTTP/validation errors so an offline slave can
    still start with its existing local ``slave.yaml``.
    """
    device_name = (config.device.device_name or "").strip()
    if not device_name or device_name == "unknown-device":
        log.info("skipping startup backend config sync: device_name is unset")
        return config

    base_url = resolve_backend_url(config, discover_fn=discover_fn)
    target_path = config_path or config.config_path
    url = build_slave_config_url(base_url, device_name)
    needs_approval = config.device.approval_status != "approved" or not config.nats.host
    log.info(
        "checking backend slave-config on startup (url=%s, approval_status=%s, nats_configured=%s)",
        url,
        config.device.approval_status,
        bool(config.nats.host),
    )

    http_get = fetcher or _default_http_get_json
    try:
        raw = http_get(url, config.backend.timeout_seconds)
        payload = _extract_config_payload(raw)
        result = apply_slave_config(target_path, payload)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            role = (config.device.device_role or "slave").strip().lower()
            if role != "slave":
                log.info(
                    "device %s (role=%s) not found via slave-config (404) — skipping /register-slave",
                    device_name,
                    role,
                )
            else:
                log.info("device %s not found in backend (404) — attempting HTTP registration", device_name)
                reg_resp = register_slave_with_backend(base_url, config, poster=poster)
                reg_res = _try_apply_registration_response(target_path, device_name, reg_resp)
                if reg_res is not None and reg_res.changed:
                    return load_slave_config(target_path)
        else:
            level = log.warning if needs_approval else log.info
            level("backend slave-config sync returned HTTP %s for %s: %s", exc.code, device_name, exc.reason)
        return config
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, ValueError) as exc:
        if isinstance(exc, SlaveConfigValidationError):
            log.warning("rejected backend slave-config for %s: %s", device_name, exc)
        else:
            log.warning("backend slave-config sync skipped (unreachable/invalid at %s): %s", url, exc)
        return config
    except Exception:
        log.exception("unexpected error during startup slave-config sync from %s", url)
        return config

    if not result.changed:
        log.info("startup slave-config already up to date (device_name=%s)", device_name)
        return config

    log.info(
        "applied startup slave-config from backend (fields=%s); reloading in-memory config",
        ", ".join(result.changed_fields),
    )
    return load_slave_config(target_path)


def poll_slave_config_once(
    config_path: str,
    fetcher: Optional[HttpFetcher] = None,
    discover_fn: Optional[DiscoverFn] = None,
    poster: Optional[HttpPoster] = None,
) -> bool:
    """Single HTTP poll iteration used when NATS is not yet configured.

    Returns True if ``slave.yaml`` was updated with settings requiring reload
    (e.g. ``nats.host`` or ``approval_status``).
    """
    current = load_slave_config(config_path)
    updated = sync_slave_config_on_startup(
        current,
        config_path=config_path,
        fetcher=fetcher,
        discover_fn=discover_fn,
        poster=poster,
    )
    return bool(
        updated.nats.host != current.nats.host
        or updated.device.approval_status != current.device.approval_status
        or updated.device.device_name != current.device.device_name
        or updated.minio != current.minio
    )
