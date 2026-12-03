"""config/slave.yaml atomic deep-merge persistence.

Updates device identity, NATS connection, and MinIO settings received from
``fast-api_backend`` (via NATS ``devices.<device_name>.cmd`` or HTTP startup
recovery) while preserving local runtime sections (``device``, ``jobs``,
``storage_cleanup``, ``video``, ``logging``), ``nats.permissions``, and the
local device ``password`` unless explicitly provided.
"""

from __future__ import annotations

import copy
import io
import threading
from dataclasses import dataclass
from typing import Any, Dict, Tuple

import yaml

from slave.utils.file_utils import atomic_write_text

try:
    from ruamel.yaml import YAML as _RuamelYAML  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    _RuamelYAML = None

_lock = threading.Lock()

_TOP_LEVEL_KEYS: Tuple[str, ...] = (
    "device_id",
    "device_name",
    "device_role",
    "ip",
    "dns_name",
    "mac_id",
    "serial_no",
    "status",
    "approval_status",
)
_NATS_KEYS: Tuple[str, ...] = (
    "host",
    "port",
    "use_websocket",
    "reconnect_wait_seconds",
    "user",
    "password",
)
_MINIO_KEYS: Tuple[str, ...] = (
    "endpoint",
    "access_key",
    "secret_key",
    "bucket",
    "secure",
    "enabled",
)


class SlaveConfigValidationError(ValueError):
    """Raised when an incoming slave config fails validation checks."""


@dataclass(frozen=True)
class ApplySlaveConfigResult:
    changed: bool
    requires_reload: bool
    changed_fields: Tuple[str, ...]


def _normalize_mac(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip().lower().replace("-", ":")


def _to_plain(obj: Any) -> Any:
    """Convert ruamel.yaml CommentedMap/CommentedSeq into plain dicts/lists."""
    if isinstance(obj, dict):
        return {k: _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_plain(item) for item in obj]
    return obj


def _make_ruamel():
    ryaml = _RuamelYAML(typ="rt")
    ryaml.preserve_quotes = True
    ryaml.indent(mapping=2, sequence=4, offset=2)
    return ryaml


def _load_document(path: str, use_ruamel: bool) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            raw_text = fh.read()
    except FileNotFoundError:
        raw_text = ""
    if use_ruamel and _RuamelYAML is not None:
        doc = _make_ruamel().load(raw_text)
        return doc if doc is not None else {}
    doc = yaml.safe_load(raw_text)
    return doc if doc is not None else {}


def _dump_document(doc: Any, use_ruamel: bool) -> str:
    if use_ruamel and _RuamelYAML is not None:
        buf = io.StringIO()
        _make_ruamel().dump(doc, buf)
        return buf.getvalue()
    return yaml.safe_dump(_to_plain(doc), sort_keys=False, allow_unicode=True)


def validate_target_device(existing: Dict[str, Any], incoming: Dict[str, Any]) -> None:
    """Ensure the incoming config belongs to this physical device.

    If both local and incoming ``mac_id`` are present, they must match
    (case- and separator-insensitive). Otherwise, fall back to requiring an
    exact ``device_name`` match.
    """
    if not isinstance(incoming, dict):
        raise SlaveConfigValidationError("incoming config must be a JSON object")

    local_mac = _normalize_mac(existing.get("mac_id"))
    incoming_mac = _normalize_mac(incoming.get("mac_id"))

    if local_mac and incoming_mac:
        if local_mac != incoming_mac:
            raise SlaveConfigValidationError(
                f"mac_id mismatch: local={existing.get('mac_id')!r}, incoming={incoming.get('mac_id')!r}"
            )
        return

    local_name = str(existing.get("device_name") or "").strip()
    incoming_name = str(incoming.get("device_name") or "").strip()

    # Allow bootstrapping an empty/uninitialized slave.yaml that has neither
    # mac_id nor device_name configured yet, provided incoming identifies itself.
    if not local_mac and not local_name:
        if incoming_mac or incoming_name:
            return
        raise SlaveConfigValidationError("incoming config must specify mac_id or device_name")

    if not local_name or not incoming_name or local_name != incoming_name:
        raise SlaveConfigValidationError(
            f"device identity mismatch: local_name={local_name!r}, incoming_name={incoming_name!r}, "
            f"local_mac={existing.get('mac_id')!r}, incoming_mac={incoming.get('mac_id')!r}"
        )


def _merge_mapping(doc: Any, incoming: Dict[str, Any]) -> None:
    """Deep-merge allowlisted fields from ``incoming`` into ``doc`` in place."""
    for key in _TOP_LEVEL_KEYS:
        if key in incoming:
            doc[key] = incoming[key]

    if "password" in incoming and incoming["password"] not in (None, ""):
        doc["password"] = incoming["password"]

    incoming_nats = incoming.get("nats")
    if isinstance(incoming_nats, dict):
        if "nats" not in doc or not isinstance(doc["nats"], dict):
            doc["nats"] = {}
        nats_section = doc["nats"]
        for key in _NATS_KEYS:
            if key in incoming_nats:
                nats_section[key] = incoming_nats[key]

    incoming_minio = incoming.get("minio")
    if isinstance(incoming_minio, dict):
        if "minio" not in doc or not isinstance(doc["minio"], dict):
            doc["minio"] = {}
        minio_section = doc["minio"]
        for key in _MINIO_KEYS:
            if key in incoming_minio:
                minio_section[key] = incoming_minio[key]


def _diff_fields(before: Dict[str, Any], after: Dict[str, Any]) -> Tuple[str, ...]:
    changed = []
    for key in _TOP_LEVEL_KEYS + ("password",):
        if before.get(key) != after.get(key):
            changed.append(key)

    before_nats = before.get("nats") if isinstance(before.get("nats"), dict) else {}
    after_nats = after.get("nats") if isinstance(after.get("nats"), dict) else {}
    for key in _NATS_KEYS:
        if before_nats.get(key) != after_nats.get(key):
            changed.append(f"nats.{key}")

    before_minio = before.get("minio") if isinstance(before.get("minio"), dict) else {}
    after_minio = after.get("minio") if isinstance(after.get("minio"), dict) else {}
    for key in _MINIO_KEYS:
        if before_minio.get(key) != after_minio.get(key):
            changed.append(f"minio.{key}")

    return tuple(changed)


def _needs_reload(changed_fields: Tuple[str, ...]) -> bool:
    for field in changed_fields:
        if field in ("approval_status", "device_name"):
            return True
        if field.startswith("nats.") or field.startswith("minio."):
            return True
    return False


def apply_slave_config(
    path: str,
    incoming: Dict[str, Any],
    *,
    use_ruamel: bool = True,
) -> ApplySlaveConfigResult:
    """Validate, deep-merge, and atomically write ``incoming`` into ``path``.

    Preserves ``nats.permissions``, local ``password`` (unless explicitly
    provided as a non-empty value), and local runtime sections (``device``,
    ``jobs``, ``storage_cleanup``, ``video``, ``logging``).
    """
    with _lock:
        doc = _load_document(path, use_ruamel=use_ruamel)
        if not isinstance(doc, dict):
            raise SlaveConfigValidationError(f"{path} did not parse to a YAML mapping")

        before = copy.deepcopy(_to_plain(doc))
        validate_target_device(before, incoming)

        _merge_mapping(doc, incoming)
        after = _to_plain(doc)

        changed_fields = _diff_fields(before, after)
        changed = bool(changed_fields)
        if changed:
            rendered = _dump_document(doc, use_ruamel=use_ruamel)
            atomic_write_text(path, rendered)

        return ApplySlaveConfigResult(
            changed=changed,
            requires_reload=_needs_reload(changed_fields),
            changed_fields=changed_fields,
        )
