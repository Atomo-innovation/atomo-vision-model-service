"""Typed access to config/slave.yaml.

This module owns *process*-level configuration (NATS, MinIO, logging,
polling interval, video segmenting). Model-specific configuration
(config/models/person.yaml) is loaded separately by
``processes/model/model_resolver.py`` — it is not mixed in here.
"""

from __future__ import annotations

import os
import socket
from dataclasses import dataclass, field
from typing import Optional

import yaml

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))


@dataclass(frozen=True)
class NatsConfig: # NatsConfig is a dataclass that holds the configuration for connecting to a NATS server, including the host, port, subjects for job control, detection results, and upload events, as well as optional user credentials and reconnect wait time.
    host: str
    port: int
    job_subject: str
    stop_subject: str
    detection_subject: str
    upload_subject: str
    reconnect_wait_seconds: float = 2.0
    user: Optional[str] = None
    password: Optional[str] = None
    use_websocket: bool = False

    # Per-device subject templates for the device health/telemetry/
    # command channel (processes/device/device_agent.py) — {device_name}
    # is filled in at connect time. Broker ACL only grants the exact
    # per-device pattern, not a flat shared topic.
    health_subject: str = "devices.{device_name}.health"
    cmd_subject: str = "devices.{device_name}.cmd"
    register_subject: Optional[str] = "devices.{device_name}.register"

    @property
    def url(self) -> str:
        scheme = "ws" if self.use_websocket else "nats" # picks the ws:// scheme when nats.use_websocket=true (config/slave.yaml), otherwise the plain nats:// scheme
        return f"{scheme}://{self.host}:{self.port}" # url is a property that returns the NATS server URL in the format "scheme://host:port", which can be used to connect to the NATS server.


@dataclass(frozen=True)
class JobsConfig: # JobsConfig is a dataclass that holds the configuration for job management, including the path to the jobs YAML file and the polling interval in seconds for checking for new jobs.
    path: str
    poll_interval_seconds: int = 60


@dataclass(frozen=True)
class MinioConfig: # MinioConfig is a dataclass that holds the configuration for connecting to a MinIO object storage service, including the endpoint, access key, secret key, bucket name, and secure flag.
    endpoint: str
    access_key: str
    secret_key: str
    bucket: str
    secure: bool = False
    enabled: bool = True # when false, MinioClientWrapper skips client construction entirely and frame/video uploaders no-op — see minio_client.py


@dataclass(frozen=True)
class VideoConfig: # VideoConfig is a dataclass that holds the configuration for video processing, including the duration of each video segment in seconds, the temporary directory for storing video segments, and the frames per second (FPS) of the video segments.
    segment_seconds: int = 30
    temp_dir: str = "storage/tmp/video"
    fps: int = 15
    enabled: bool = True # when false, VideoUploader skips the MinIO upload for every finished segment (still records/deletes locally) — independent of minio.enabled, which also gates frame uploads


@dataclass(frozen=True)
class StorageCleanupConfig:
    """Configuration for the storage-occupancy-based MinIO cleanup agent.

    threshold_percent is compared against psutil.disk_usage("/").percent —
    the real used-% of the physical system drive (e.g. a 256 GB SSD).
    No byte cap is needed; psutil reads the actual filesystem stats and
    is already used by processes/device/telemetry.py for the health payload.
    """

    enabled: bool = True
    threshold_percent: float = 89.0    # 0-100; whole-system disk % that triggers cleanup
    delete_window_amount: int = 10       # quantity of time units to delete per cleanup pass
    delete_window_unit: str = "minutes"  # "hours" | "minutes"
    check_interval_seconds: int = 300  # how often to poll disk usage (seconds)


@dataclass(frozen=True)
class LoggingConfig: # LoggingConfig is a dataclass that holds the configuration for logging, including the directory for log files, the maximum size of each log file in bytes, the number of backup log files to keep, and the logging level.
    dir: str = "logging_output"
    max_bytes: int = 10 * 1024 * 1024
    backup_count: int = 5
    level: str = "INFO"


@dataclass(frozen=True) # device_config is a dataclass that holds the configuration for device health, telemetry, and command channels, including the site ID, slave ID, data stream name, data interval in seconds, health bucket name, health time-to-live (TTL) in seconds, and heartbeat interval in seconds.
class DeviceConfig:
    """Identity + timing for the device health/telemetry/command
    channel (processes/device/) — separate from job control.
    """

    # Legacy JetStream/KV identity+plumbing — nothing reads these
    # anymore. Left here only so slave.yaml doesn't need to drop these
    # keys immediately.
    site_id: str = "site1"
    slave_id: str = "slave01"
    data_stream_name: str = "DEVICE_DATA"
    data_interval_seconds: float = 30.0
    health_bucket: str = "device_health"
    health_ttl_seconds: int = 30

    # This device's identity/registration record. In the real system
    # these are auto-generated by an external registration process
    # when the device is first provisioned (device_id, mac_id,
    # serial_no, status, approval_status) — no such process exists
    # yet, so for now they're entered here manually as a stand-in.
    # device_name is the load-bearing one — it builds the NATS
    # subjects (devices.<device_name>.cmd/.health/.register). The rest
    # are carried through into the registration payload
    # (registration_publisher.py) once the Master side is ready to
    # consume it.
    device_id: str = ""
    device_name: str = "unknown-device"
    password: str = ""
    device_role: str = "slave"
    ip: str = ""
    dns_name: str = ""
    mac_id: str = ""
    serial_no: str = ""
    status: str = "Active"
    approval_status: str = "pending"

    heartbeat_interval_seconds: float = 5.0  # device_agent.py's telemetry_loop publish interval

    # Static hardware/capability description, announced once at
    # connect time by registration_publisher.py — not live metrics
    # (those are sample_telemetry()'s job). Defaults describe the
    # current target board (CLAUDE.md "Target NPU board"); override
    # per-device in slave.yaml only if the actual board differs.
    soc: str = "Amlogic A311D"
    cpu_model: str = "Quad-core ARM Cortex-A73"
    npu_tops: float = 5.0
    ram_gb: int = 16
    storage: str = "128GB/256GB"
    network: str = "1Gbps Ethernet"
    model_format: str = "pt/nb/so"
    # Person-only today (CLAUDE.md §"Do Not Do These Things" — no
    # Face/Fire/Fight yet). Extend this list only once those model
    # types are actually implemented, not in anticipation of them.
    supported_models: tuple[str, ...] = ("person",)


@dataclass(frozen=True)
class BackendConfig:
    """HTTP endpoint settings for fast-api_backend startup/offline sync."""

    url: Optional[str] = None
    host: Optional[str] = None
    port: int = 8000
    timeout_seconds: float = 5.0

    def resolve_base_url(
        self,
        nats_host: Optional[str] = None,
        approval_status: Optional[str] = None,
    ) -> Optional[str]:
        env_url = (os.environ.get("BACKEND_URL") or "").strip()
        if env_url:
            return env_url.rstrip("/")
        if self.url and str(self.url).strip():
            return str(self.url).strip().rstrip("/")
        env_host = (os.environ.get("MASTER_IP") or "").strip()
        if self.host and str(self.host).strip():
            return f"http://{str(self.host).strip()}:{self.port}"
        if env_host:
            return f"http://{env_host}:{self.port}"
        nats_clean = (nats_host or "").strip()
        if nats_clean and (
            approval_status == "approved"
            or nats_clean.lower() not in ("127.0.0.1", "localhost", "::1")
        ):
            return f"http://{nats_clean}:{self.port}"
        return None


@dataclass(frozen=True) # slave_config is a dataclass that holds the overall configuration for the slave node, including the NATS configuration, jobs configuration, MinIO configuration, video configuration, logging configuration, device configuration, and the base directory for resolving relative paths.
class SlaveConfig:
    nats: NatsConfig
    jobs: JobsConfig
    minio: MinioConfig
    video: VideoConfig
    logging: LoggingConfig
    device: DeviceConfig
    storage_cleanup: StorageCleanupConfig = field(default_factory=StorageCleanupConfig)  # safe default if key absent from slave.yaml
    backend: BackendConfig = field(default_factory=BackendConfig)
    config_path: str = field(default_factory=lambda: os.path.join(REPO_ROOT, "config", "slave.yaml"))
    _base_dir: str = field(default=REPO_ROOT) # _base_dir is a private field that holds the base directory for resolving relative paths in the configuration. It defaults to the repository root directory, but can be overridden if needed.

    def resolve_path(self, relative_path: str) -> str: # resolve path is a method that takes a relative path as input and resolves it against the base directory of the configuration. If the input path is already absolute, it returns it unchanged; otherwise, it joins the base directory with the relative path to produce an absolute path.
        """Resolve a config-relative path against the repo root."""
        if os.path.isabs(relative_path): # checks if the input relative_path is already an absolute path using os.path.isabs(). If it is, the method returns it unchanged.
            return relative_path
        return os.path.join(self._base_dir, relative_path) # If the input relative_path is not absolute, the method joins the base directory (_base_dir) with the relative_path using os.path.join() to produce an absolute path, which it then returns.


def _load_storage_cleanup_config(raw: dict) -> StorageCleanupConfig:
    """Parse the optional storage_cleanup section from slave.yaml.

    All fields have safe defaults so existing deployments without this key
    are unaffected — the agent will start but only trigger if disk actually
    crosses the threshold (default 90%).
    """
    sc_raw = raw.get("storage_cleanup") or {}
    dw_raw = sc_raw.get("delete_window") or {}
    return StorageCleanupConfig(
        enabled=bool(sc_raw.get("enabled", True)),
        threshold_percent=float(sc_raw.get("threshold_percent", 90.0)),
        delete_window_amount=int(dw_raw.get("amount", 1)),
        delete_window_unit=str(dw_raw.get("unit", "hours")),
        check_interval_seconds=int(sc_raw.get("check_interval_seconds", 300)),
    )


def _load_backend_config(raw: dict) -> BackendConfig:
    backend_raw = raw.get("backend") or {}
    return BackendConfig(
        url=backend_raw.get("url"),
        host=backend_raw.get("host"),
        port=int(backend_raw.get("port", 8000)),
        timeout_seconds=float(backend_raw.get("timeout_seconds", 5.0)),
    )


_DEFAULT_PUBLISH_SUBJECTS = (
    "devices.*.health",
    "devices.*.detections",
)
_DEFAULT_SUBSCRIBE_SUBJECTS = (
    "_INBOX.>",
    "*.jobs.assign",
    "*.jobs.unassign",
    "devices.*.cmd",
)


def load_slave_config(path: str | None = None) -> SlaveConfig: # load_slave_config is a function that loads and validates the configuration from the specified slave.yaml file (or the default path if none is provided) and returns a SlaveConfig object containing the parsed configuration data. Safe defaults are applied when slave.yaml is missing or partially populated.
    """Load config/slave.yaml into a SlaveConfig, applying safe defaults when empty or missing."""
    config_path = path or os.path.join(REPO_ROOT, "config", "slave.yaml") # config_path is the path to the slave.yaml configuration file. If a path is provided as an argument, it uses that; otherwise, it defaults to "config/slave.yaml" in the repository root directory.
    try:
        with open(config_path, "r", encoding="utf-8") as fh: # opens the slave.yaml file for reading with UTF-8 encoding and assigns the file handle to fh.
            loaded_raw = yaml.safe_load(fh)
    except FileNotFoundError:
        loaded_raw = {}

    if loaded_raw is None:
        raw: dict = {}
    elif isinstance(loaded_raw, dict):
        raw = loaded_raw
    else:
        raise ValueError(f"slave.yaml must parse to a YAML mapping, got {type(loaded_raw).__name__}")

    nats_raw = raw.get("nats") or {} # extracts the "nats" section from the parsed YAML dictionary and assigns it to nats_raw.
    jobs_raw = raw.get("jobs") or {} # extracts the "jobs" section from the parsed YAML dictionary and assigns it to jobs_raw.
    minio_raw = raw.get("minio") or {} # extracts the "minio" section from the parsed YAML dictionary and assigns it to minio_raw.

    # Every subject this account uses is derived from nats.permissions
    # (the broker ACL's own publish/subscribe lists) when present, falling
    # back to standard per-device patterns when slave.yaml is unconfigured.
    perms = nats_raw.get("permissions") or {}
    publish_subjects = perms.get("publish") or list(_DEFAULT_PUBLISH_SUBJECTS)
    subscribe_subjects = perms.get("subscribe") or list(_DEFAULT_SUBSCRIBE_SUBJECTS)

    def _pick_or_default(subjects: list, matches, default: str) -> str:
        for s in subjects:
            if matches(s):
                return s
        return default

    def _pick_optional(subjects: list, matches) -> Optional[str]:
        for s in subjects:
            if matches(s):
                return s
        return None

    # job/stop/detection subjects are now per-device
    # ("<device_name>.jobs.assign" / ".jobs.unassign" /
    # "devices.<device_name>.detections") rather than the old flat
    # "slave.jobs.start"/"slave.jobs.stop"/"cam.detection". Unlike
    # health/cmd/register below, subscriber.py uses job_subject/
    # stop_subject as-is with no runtime .format() step, so resolve the
    # "*" wildcard to this device's own device_name right here.
    device_name_for_subjects = str(
        raw.get("device_name")
        or os.environ.get("DEVICE_NAME")
        or socket.gethostname()
        or "unknown-device"
    )
    job_subject = _pick_or_default(subscribe_subjects, lambda s: s.endswith(".jobs.assign"), "*.jobs.assign").replace("*", device_name_for_subjects)
    stop_subject = _pick_or_default(subscribe_subjects, lambda s: s.endswith(".jobs.unassign"), "*.jobs.unassign").replace("*", device_name_for_subjects)
    detection_subject = _pick_or_default(publish_subjects, lambda s: s.startswith("devices.") and s.endswith(".detections"), "devices.*.detections").replace("*", device_name_for_subjects)
    upload_subject = detection_subject  # same subject today, both roles share it
    health_subject = _pick_or_default(publish_subjects, lambda s: s.startswith("devices.") and s.endswith(".health"), "devices.*.health").replace("*", "{device_name}")
    cmd_subject = _pick_or_default(subscribe_subjects, lambda s: s.startswith("devices.") and s.endswith(".cmd"), "devices.*.cmd").replace("*", "{device_name}")
    raw_register_subject = _pick_optional(publish_subjects, lambda s: s.startswith("devices.") and s.endswith(".register"))
    register_subject = raw_register_subject.replace("*", "{device_name}") if raw_register_subject else None

    minio_endpoint = str(minio_raw.get("endpoint") or "")
    minio_bucket = str(minio_raw.get("bucket") or "")
    minio_enabled_raw = minio_raw.get("enabled")
    minio_enabled = bool(minio_enabled_raw) if minio_enabled_raw is not None else bool(minio_endpoint and minio_bucket)

    return SlaveConfig( # returns a new instance of the SlaveConfig dataclass, initialized with the parsed configuration data from the YAML file. Each section of the configuration is passed to the corresponding dataclass constructor (NatsConfig, JobsConfig, MinioConfig, VideoConfig, LoggingConfig, DeviceConfig), and the base directory is set to REPO_ROOT.
        nats=NatsConfig( # NatsConfig is initialized with the values extracted from the "nats" section of the YAML file, including host, port, subjects for job control, detection results, and upload events, as well as optional user credentials and reconnect wait time.
            host=str(nats_raw.get("host") or ""),
            port=int(nats_raw.get("port") or 4222),
            job_subject=job_subject,
            stop_subject=stop_subject,
            detection_subject=detection_subject,
            upload_subject=upload_subject,
            reconnect_wait_seconds=float(nats_raw.get("reconnect_wait_seconds") or 2.0),
            user=nats_raw.get("user"),
            password=nats_raw.get("password"),
            use_websocket=bool(nats_raw.get("use_websocket", False)), # reads nats.use_websocket from slave.yaml (default false) — flips NatsConfig.url between ws:// and nats://
            health_subject=health_subject,
            cmd_subject=cmd_subject,
            register_subject=register_subject,
        ),
        jobs=JobsConfig( # JobsConfig is initialized with the values extracted from the "jobs" section of the YAML file, including the path to the jobs directory and the polling interval.
            path=str(jobs_raw.get("path") or "config/jobs.yaml"),
            poll_interval_seconds=int(jobs_raw.get("poll_interval_seconds") or 60),
        ),
        minio=MinioConfig( # MinioConfig is initialized with the values extracted from the "minio" section of the YAML file, including the endpoint, access key, secret key, and bucket information.
            endpoint=minio_endpoint,
            access_key=str(minio_raw.get("access_key") or ""),
            secret_key=str(minio_raw.get("secret_key") or ""),
            bucket=minio_bucket,
            secure=bool(minio_raw.get("secure", False)),
            enabled=minio_enabled, # reads minio.enabled from slave.yaml (defaults true when endpoint+bucket are configured, false when unconfigured)
        ),
        video=VideoConfig(**(raw.get("video") or {})), # VideoConfig is initialized with the values extracted from the "video" section of the YAML file, or defaults if the section is missing. It includes the duration of each video segment, the temporary directory for storing video segments, and the frames per second (FPS) of the video segments.
        logging=LoggingConfig(**(raw.get("logging") or {})), # LoggingConfig is initialized with the values extracted from the "logging" section of the YAML file, or defaults if the section is missing. It includes the directory for log files, the maximum size of each log file, the number of backup log files to keep, and the logging level.
        storage_cleanup=_load_storage_cleanup_config(raw),
        backend=_load_backend_config(raw),
        device=DeviceConfig( # device identity (device_id/device_name/password/device_role/ip/dns_name/mac_id/serial_no/status/approval_status) lives at slave.yaml's top level, not nested under a "device:" key — matches the flat shape of the auto-generated registration record this stands in for. heartbeat_interval_seconds stays nested under device: (timing, not identity).
            device_id=str(raw.get("device_id") or ""),
            device_name=device_name_for_subjects,
            password=str(raw.get("password") or ""),
            device_role=str(raw.get("device_role") or os.environ.get("DEVICE_ROLE") or "slave"),
            ip=str(raw.get("ip") or ""),
            dns_name=str(raw.get("dns_name") or ""),
            mac_id=str(raw.get("mac_id") or ""),
            serial_no=str(raw.get("serial_no") or ""),
            status=str(raw.get("status") or "Active"),
            approval_status=str(raw.get("approval_status") or "pending"),
            heartbeat_interval_seconds=float((raw.get("device") or {}).get("heartbeat_interval_seconds") or 5.0),
        ),
        config_path=config_path,
        _base_dir=REPO_ROOT, # _base_dir is set to the repository root directory, which is used for resolving relative paths in the configuration. This allows the configuration to reference files and directories relative to the root of the repository.
    )
