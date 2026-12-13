"""DMTF Redfish node/chassis power and energy monitor."""

from __future__ import annotations

import enum
import logging
import os
import threading
import time
import weakref
from dataclasses import dataclass
from typing import Any, Literal

import httpx

from zeus.device.chassis.common import (
    Chassis,
    ChassisMeasurement,
    ZeusChassisAuthError,
    ZeusChassisConnectionError,
    ZeusChassisInitError,
    ZeusChassisNotSupportedError,
)

logger = logging.getLogger(__name__)

_ENV_PREFIX = "ZEUS_REDFISH_"


def _extract_numeric(value: Any) -> float | None:
    """Return `float(value)` if `value` is a real number (not bool), else None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _parse_verify_tls(raw: str) -> bool | str:
    """Parse `ZEUS_REDFISH_VERIFY_TLS` into a bool or CA bundle path."""
    lowered = raw.strip().lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    return raw.strip()


def redfish_is_available() -> bool:
    """Return True if a Redfish endpoint is configured via `ZEUS_REDFISH_ENDPOINT`."""
    return bool(os.environ.get(f"{_ENV_PREFIX}ENDPOINT", "").strip())


@dataclass(frozen=True)
class RedfishConfig:
    """Configuration for connecting to a DMTF Redfish BMC endpoint.

    Attributes:
        endpoint: Base URL of the Redfish BMC (e.g., `"https://10.0.0.100"`).
        username: Optional BMC username for Basic or Session authentication.
        password: Optional BMC password for Basic or Session authentication.
        auth_method: Authentication mode: `"basic"` (HTTP Basic Auth) or
            `"session"` (Redfish SessionService `X-Auth-Token`).
        chassis_id: Explicit Redfish chassis ID (e.g., `"System.Embedded.1"` or `"1"`).
            If `None`, Zeus queries `/redfish/v1/Chassis` and selects the first
            chassis exposing supported power telemetry.
        verify_tls: Whether to verify TLS certificates (`True`/`False`) or path to
            a custom CA bundle file.
        timeout: Per-request HTTP timeout in seconds.
        poll_interval_s: Background polling interval in seconds for energy integration.
        max_consecutive_errors: Maximum consecutive background polling failures before
            halting integration and surfacing a connection error.
    """

    endpoint: str
    username: str | None = None
    password: str | None = None
    auth_method: Literal["basic", "session"] = "basic"
    chassis_id: str | None = None
    verify_tls: bool | str = True
    timeout: float = 5.0
    poll_interval_s: float = 1.0
    max_consecutive_errors: int = 5

    def __post_init__(self) -> None:
        """Validate configuration fields."""
        if not self.endpoint or not self.endpoint.strip():
            raise ValueError("RedfishConfig.endpoint must be a non-empty URL.")
        if self.auth_method not in ("basic", "session"):
            raise ValueError(f"Unsupported auth_method '{self.auth_method}'. Expected 'basic' or 'session'.")
        if self.auth_method == "session" and (not self.username or self.password is None):
            raise ValueError("Redfish session authentication requires both username and password.")
        if self.timeout <= 0:
            raise ValueError("RedfishConfig.timeout must be positive.")
        if self.poll_interval_s <= 0:
            raise ValueError("RedfishConfig.poll_interval_s must be positive.")
        if self.max_consecutive_errors < 1:
            raise ValueError("RedfishConfig.max_consecutive_errors must be at least 1.")

    @classmethod
    def from_env(cls) -> RedfishConfig:
        """Construct a `RedfishConfig` from `ZEUS_REDFISH_*` environment variables.

        Supported variables:
            - `ZEUS_REDFISH_ENDPOINT` (required)
            - `ZEUS_REDFISH_USERNAME`
            - `ZEUS_REDFISH_PASSWORD`
            - `ZEUS_REDFISH_AUTH_METHOD` (`"basic"` or `"session"`, default `"basic"`)
            - `ZEUS_REDFISH_CHASSIS_ID`
            - `ZEUS_REDFISH_VERIFY_TLS` (`"true"`, `"false"`, or CA bundle path)
            - `ZEUS_REDFISH_TIMEOUT` (seconds, float)
            - `ZEUS_REDFISH_POLL_INTERVAL_S` (seconds, float)
            - `ZEUS_REDFISH_MAX_CONSECUTIVE_ERRORS` (int)
        """
        endpoint = os.environ.get(f"{_ENV_PREFIX}ENDPOINT", "").strip()
        if not endpoint:
            raise ZeusChassisInitError(
                "ZEUS_REDFISH_ENDPOINT is not set. Set it to your BMC base URL "
                "(for example, https://bmc.example.com) or pass RedfishConfig explicitly."
            )

        auth_raw = os.environ.get(f"{_ENV_PREFIX}AUTH_METHOD", "basic").strip().lower()
        if auth_raw not in ("basic", "session"):
            raise ZeusChassisInitError(f"Invalid ZEUS_REDFISH_AUTH_METHOD='{auth_raw}'. Expected 'basic' or 'session'.")
        auth_method: Literal["basic", "session"] = "session" if auth_raw == "session" else "basic"

        verify_raw = os.environ.get(f"{_ENV_PREFIX}VERIFY_TLS")
        verify_tls: bool | str = _parse_verify_tls(verify_raw) if verify_raw is not None else True

        timeout_raw = os.environ.get(f"{_ENV_PREFIX}TIMEOUT")
        poll_raw = os.environ.get(f"{_ENV_PREFIX}POLL_INTERVAL_S")
        max_err_raw = os.environ.get(f"{_ENV_PREFIX}MAX_CONSECUTIVE_ERRORS")

        try:
            timeout = float(timeout_raw) if timeout_raw is not None else 5.0
            poll_interval_s = float(poll_raw) if poll_raw is not None else 1.0
            max_consecutive_errors = int(max_err_raw) if max_err_raw is not None else 5
        except ValueError as err:
            raise ZeusChassisInitError(f"Invalid numeric ZEUS_REDFISH_* environment variable: {err}") from err

        chassis_id = os.environ.get(f"{_ENV_PREFIX}CHASSIS_ID", "").strip() or None

        try:
            return cls(
                endpoint=endpoint,
                username=os.environ.get(f"{_ENV_PREFIX}USERNAME"),
                password=os.environ.get(f"{_ENV_PREFIX}PASSWORD"),
                auth_method=auth_method,
                chassis_id=chassis_id,
                verify_tls=verify_tls,
                timeout=timeout,
                poll_interval_s=poll_interval_s,
                max_consecutive_errors=max_consecutive_errors,
            )
        except ValueError as err:
            raise ZeusChassisInitError(str(err)) from err


class _PowerSchema(enum.Enum):
    """Detected Redfish power telemetry schema."""

    POWER_SUBSYSTEM_DIRECT = "power_subsystem_direct"
    POWER_SUBSYSTEM_SUPPLIES = "power_subsystem_supplies"
    LEGACY_POWER_CONTROL = "legacy_power_control"
    LEGACY_POWER_SUPPLIES = "legacy_power_supplies"


@dataclass(frozen=True)
class _PsuMetricSource:
    """Resolved URI and field name for reading power from a single PSU."""

    uri: str
    field: str
    nested_reading: bool


class RedfishClient:
    """HTTP client for querying power telemetry from a DMTF Redfish BMC.

    Handles authentication (HTTP Basic or Redfish SessionService), multi-chassis
    discovery, and automatic schema selection across modern `PowerSubsystem`
    endpoints and legacy `Power` endpoints.
    """

    def __init__(
        self,
        config: RedfishConfig,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """Initialize the Redfish HTTP client.

        Args:
            config: Redfish connection and authentication configuration.
            transport: Optional `httpx.BaseTransport` override (useful for testing).
        """
        self.config = config
        self._base_url = config.endpoint.rstrip("/")
        self._session_token: str | None = None
        self._session_uri: str | None = None
        self._closed = False

        self.chassis_id: str | None = None
        self.power_schema: _PowerSchema | None = None
        self._power_uri: str | None = None
        self._psu_sources: list[_PsuMetricSource] = []

        auth: httpx.Auth | None = None
        if config.auth_method == "basic" and config.username is not None:
            auth = httpx.BasicAuth(config.username, config.password or "")

        client_kwargs: dict[str, Any] = {
            "base_url": self._base_url,
            "auth": auth,
            "timeout": config.timeout,
            "headers": {"Accept": "application/json"},
        }
        if transport is not None:
            client_kwargs["transport"] = transport
        else:
            client_kwargs["verify"] = config.verify_tls

        self._client = httpx.Client(**client_kwargs)

        if config.auth_method == "session":
            self._create_session()

    def _create_session(self) -> None:
        """Authenticate via Redfish SessionService and store `X-Auth-Token`."""
        try:
            response = self._client.post(
                "/redfish/v1/SessionService/Sessions",
                json={
                    "UserName": self.config.username,
                    "Password": self.config.password,
                },
            )
        except httpx.TimeoutException as err:
            raise ZeusChassisConnectionError(f"Timed out creating Redfish session at {self._base_url}: {err}") from err
        except httpx.RequestError as err:
            raise ZeusChassisConnectionError(f"Failed to connect to Redfish BMC at {self._base_url}: {err}") from err

        if response.status_code in (401, 403):
            raise ZeusChassisAuthError(
                f"Redfish session authentication failed at {self._base_url} (HTTP {response.status_code})."
            )
        if response.status_code >= 400:
            raise ZeusChassisConnectionError(
                f"Redfish session creation failed at {self._base_url} (HTTP {response.status_code})."
            )

        token = response.headers.get("X-Auth-Token")
        if not token:
            raise ZeusChassisAuthError(
                f"Redfish session response from {self._base_url} did not include an X-Auth-Token header."
            )

        self._session_token = token
        self._session_uri = response.headers.get("Location")
        self._client.headers["X-Auth-Token"] = token

    def _get_json(self, path: str, *, allow_not_found: bool = False) -> dict[str, Any] | None:
        """Issue a GET request and return the decoded JSON object.

        Args:
            path: Redfish URI path (e.g., `"/redfish/v1/Chassis"`).
            allow_not_found: If True, return `None` on HTTP 404 instead of raising.
        """
        try:
            response = self._client.get(path)
        except httpx.TimeoutException as err:
            raise ZeusChassisConnectionError(f"Timed out requesting {self._base_url}{path}: {err}") from err
        except httpx.RequestError as err:
            raise ZeusChassisConnectionError(f"Request error contacting {self._base_url}{path}: {err}") from err

        if response.status_code in (401, 403):
            raise ZeusChassisAuthError(f"Redfish authentication failed for {path} (HTTP {response.status_code}).")
        if response.status_code == 404 and allow_not_found:
            return None
        if response.status_code >= 400:
            raise ZeusChassisConnectionError(f"Redfish request to {path} failed with HTTP {response.status_code}.")

        try:
            payload = response.json()
        except ValueError as err:
            raise ZeusChassisConnectionError(
                f"Invalid JSON payload received from Redfish endpoint {path}: {err}"
            ) from err

        if not isinstance(payload, dict):
            raise ZeusChassisConnectionError(
                f"Expected JSON object from Redfish endpoint {path}, got {type(payload).__name__}."
            )
        return payload

    def discover_chassis_ids(self) -> list[str]:
        """Query `/redfish/v1/Chassis` and return all discovered chassis IDs."""
        payload = self._get_json("/redfish/v1/Chassis")
        assert payload is not None
        members = payload.get("Members", [])
        if not isinstance(members, list):
            return []

        chassis_ids: list[str] = []
        for member in members:
            if not isinstance(member, dict):
                continue
            odata_id = member.get("@odata.id")
            if isinstance(odata_id, str) and odata_id.strip():
                chassis_id = odata_id.rstrip("/").rsplit("/", 1)[-1]
                if chassis_id:
                    chassis_ids.append(chassis_id)
        return chassis_ids

    def _probe_psu_sources(self, supplies_uri: str) -> list[_PsuMetricSource]:
        """Inspect `/PowerSubsystem/PowerSupplies` members to find PSU power sources."""
        collection = self._get_json(supplies_uri, allow_not_found=True)
        if collection is None:
            return []
        members = collection.get("Members", [])
        if not isinstance(members, list):
            return []

        sources: list[_PsuMetricSource] = []
        for member in members:
            if not isinstance(member, dict):
                continue
            psu_uri = member.get("@odata.id")
            if not isinstance(psu_uri, str) or not psu_uri:
                continue

            psu_payload = self._get_json(psu_uri, allow_not_found=True)
            if psu_payload is None:
                continue

            # Standard PowerSupply.v1_x -> Metrics -> InputPowerWatts.Reading / OutputPowerWatts.Reading
            metrics_link = psu_payload.get("Metrics")
            if isinstance(metrics_link, dict) and isinstance(metrics_link.get("@odata.id"), str):
                metrics_uri = metrics_link["@odata.id"]
                metrics_payload = self._get_json(metrics_uri, allow_not_found=True)
                if metrics_payload is not None:
                    for field in ("InputPowerWatts", "OutputPowerWatts"):
                        field_val = metrics_payload.get(field)
                        if isinstance(field_val, dict) and _extract_numeric(field_val.get("Reading")) is not None:
                            sources.append(_PsuMetricSource(uri=metrics_uri, field=field, nested_reading=True))
                            break
                        if _extract_numeric(field_val) is not None:
                            sources.append(_PsuMetricSource(uri=metrics_uri, field=field, nested_reading=False))
                            break
                    else:
                        # No recognized metric field on this PSU's Metrics resource.
                        pass
                    if sources and sources[-1].uri == metrics_uri:
                        continue

            # Fallback: inline power field directly on the PowerSupply resource.
            for field in ("InputPowerWatts", "PowerInputWatts", "LastPowerOutputWatts"):
                field_val = psu_payload.get(field)
                if isinstance(field_val, dict) and _extract_numeric(field_val.get("Reading")) is not None:
                    sources.append(_PsuMetricSource(uri=psu_uri, field=field, nested_reading=True))
                    break
                if _extract_numeric(field_val) is not None:
                    sources.append(_PsuMetricSource(uri=psu_uri, field=field, nested_reading=False))
                    break

        return sources

    def _probe_chassis_power(self, chassis_id: str) -> bool:
        """Probe modern `PowerSubsystem` and legacy `Power` schemas for a chassis.

        Returns True if a supported power schema was found and cached on this client.
        """
        subsystem_uri = f"/redfish/v1/Chassis/{chassis_id}/PowerSubsystem"
        subsystem = self._get_json(subsystem_uri, allow_not_found=True)
        if subsystem is not None:
            if _extract_numeric(subsystem.get("PowerConsumedWatts")) is not None:
                self.chassis_id = chassis_id
                self.power_schema = _PowerSchema.POWER_SUBSYSTEM_DIRECT
                self._power_uri = subsystem_uri
                self._psu_sources = []
                return True

            supplies_link = subsystem.get("PowerSupplies")
            supplies_uri: str | None = None
            if isinstance(supplies_link, dict) and isinstance(supplies_link.get("@odata.id"), str):
                supplies_uri = supplies_link["@odata.id"]
            else:
                supplies_uri = f"{subsystem_uri}/PowerSupplies"

            psu_sources = self._probe_psu_sources(supplies_uri)
            if psu_sources:
                self.chassis_id = chassis_id
                self.power_schema = _PowerSchema.POWER_SUBSYSTEM_SUPPLIES
                self._power_uri = supplies_uri
                self._psu_sources = psu_sources
                return True

        # Legacy Redfish Power schema fallback: /redfish/v1/Chassis/{id}/Power
        legacy_uri = f"/redfish/v1/Chassis/{chassis_id}/Power"
        legacy = self._get_json(legacy_uri, allow_not_found=True)
        if legacy is not None:
            power_control = legacy.get("PowerControl")
            if isinstance(power_control, list) and any(
                isinstance(entry, dict) and _extract_numeric(entry.get("PowerConsumedWatts")) is not None
                for entry in power_control
            ):
                self.chassis_id = chassis_id
                self.power_schema = _PowerSchema.LEGACY_POWER_CONTROL
                self._power_uri = legacy_uri
                self._psu_sources = []
                return True

            power_supplies = legacy.get("PowerSupplies")
            if isinstance(power_supplies, list) and any(
                isinstance(entry, dict)
                and (
                    _extract_numeric(entry.get("PowerInputWatts")) is not None
                    or _extract_numeric(entry.get("LastPowerOutputWatts")) is not None
                )
                for entry in power_supplies
            ):
                self.chassis_id = chassis_id
                self.power_schema = _PowerSchema.LEGACY_POWER_SUPPLIES
                self._power_uri = legacy_uri
                self._psu_sources = []
                return True

        return False

    def resolve_power_endpoint(self, chassis_id: str | None = None) -> str:
        """Discover and cache the active chassis ID and power telemetry schema.

        Args:
            chassis_id: Explicit chassis ID to use, or `None` to auto-discover.

        Returns:
            The resolved chassis ID.
        """
        if chassis_id is not None:
            if self._probe_chassis_power(chassis_id):
                logger.info(
                    "Resolved Redfish chassis '%s' using schema %s.",
                    chassis_id,
                    self.power_schema.value if self.power_schema else "unknown",
                )
                return chassis_id
            raise ZeusChassisNotSupportedError(
                f"Redfish chassis '{chassis_id}' at {self._base_url} does not expose "
                "supported PowerSubsystem or Power telemetry."
            )

        discovered = self.discover_chassis_ids()
        if not discovered:
            raise ZeusChassisInitError(f"No chassis members were found under {self._base_url}/redfish/v1/Chassis.")

        for candidate in discovered:
            if self._probe_chassis_power(candidate):
                logger.info(
                    "Auto-discovered Redfish chassis '%s' using schema %s.",
                    candidate,
                    self.power_schema.value if self.power_schema else "unknown",
                )
                return candidate

        raise ZeusChassisNotSupportedError(
            f"None of the discovered Redfish chassis {discovered} at {self._base_url} "
            "expose supported PowerSubsystem or Power telemetry."
        )

    def get_power_watts(self) -> float:
        """Read current instantaneous chassis power consumption in Watts."""
        if self.power_schema is None:
            self.resolve_power_endpoint(self.config.chassis_id)

        assert self.power_schema is not None

        if self.power_schema == _PowerSchema.POWER_SUBSYSTEM_DIRECT:
            assert self._power_uri is not None
            payload = self._get_json(self._power_uri)
            assert payload is not None
            watts = _extract_numeric(payload.get("PowerConsumedWatts"))
            if watts is None:
                raise ZeusChassisNotSupportedError(f"Missing numeric PowerConsumedWatts in {self._power_uri}.")
            return watts

        if self.power_schema == _PowerSchema.POWER_SUBSYSTEM_SUPPLIES:
            total_watts = 0.0
            readings = 0
            for source in self._psu_sources:
                payload = self._get_json(source.uri)
                assert payload is not None
                field_val = payload.get(source.field)
                watts = (
                    _extract_numeric(field_val.get("Reading"))
                    if source.nested_reading and isinstance(field_val, dict)
                    else _extract_numeric(field_val)
                )
                if watts is not None:
                    total_watts += watts
                    readings += 1
            if readings == 0:
                raise ZeusChassisNotSupportedError(f"No valid PSU power readings available under {self._power_uri}.")
            return total_watts

        if self.power_schema == _PowerSchema.LEGACY_POWER_CONTROL:
            assert self._power_uri is not None
            payload = self._get_json(self._power_uri)
            assert payload is not None
            power_control = payload.get("PowerControl", [])
            if not isinstance(power_control, list):
                raise ZeusChassisNotSupportedError(f"Malformed PowerControl list in {self._power_uri}.")
            total_watts = 0.0
            readings = 0
            for entry in power_control:
                if not isinstance(entry, dict):
                    continue
                watts = _extract_numeric(entry.get("PowerConsumedWatts"))
                if watts is not None:
                    total_watts += watts
                    readings += 1
            if readings == 0:
                raise ZeusChassisNotSupportedError(f"No numeric PowerConsumedWatts entries found in {self._power_uri}.")
            return total_watts

        if self.power_schema == _PowerSchema.LEGACY_POWER_SUPPLIES:
            assert self._power_uri is not None
            payload = self._get_json(self._power_uri)
            assert payload is not None
            supplies = payload.get("PowerSupplies", [])
            if not isinstance(supplies, list):
                raise ZeusChassisNotSupportedError(f"Malformed PowerSupplies list in {self._power_uri}.")
            total_watts = 0.0
            readings = 0
            for entry in supplies:
                if not isinstance(entry, dict):
                    continue
                watts = _extract_numeric(entry.get("PowerInputWatts"))
                if watts is None:
                    watts = _extract_numeric(entry.get("LastPowerOutputWatts"))
                if watts is not None:
                    total_watts += watts
                    readings += 1
            if readings == 0:
                raise ZeusChassisNotSupportedError(f"No numeric PowerSupplies power fields found in {self._power_uri}.")
            return total_watts

        raise ZeusChassisNotSupportedError(f"Unsupported power schema: {self.power_schema}")

    def close(self) -> None:
        """Delete any active Redfish session and close the underlying HTTP client."""
        if self._closed:
            return
        self._closed = True

        if self._session_token and self._session_uri:
            try:
                self._client.delete(self._session_uri)
            except Exception:
                logger.debug("Ignoring error while closing Redfish session %s.", self._session_uri, exc_info=True)
            finally:
                self._session_token = None
                self._session_uri = None

        self._client.close()


def _finalize_redfish_chassis(
    stop_event: threading.Event,
    thread: threading.Thread | None,
    client: RedfishClient,
) -> None:
    """Best-effort cleanup invoked by `weakref.finalize`."""
    stop_event.set()
    if thread is not None and thread.is_alive() and thread is not threading.current_thread():
        thread.join(timeout=2.0)
    client.close()


class RedfishChassis(Chassis):
    """Node/chassis power and energy monitor backed by DMTF Redfish.

    Polls instantaneous chassis power from a Redfish BMC in a background daemon
    thread and integrates power trapezoidally into cumulative energy (mJ).
    Supports both direct power queries (`get_instant_power_mw`,
    `get_instant_power_watts`) and windowed energy measurements
    (`begin_window` / `end_window`).
    """

    def __init__(
        self,
        config: RedfishConfig,
        *,
        start_polling: bool = True,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """Initialize the Redfish chassis monitor.

        Args:
            config: Redfish BMC connection configuration.
            start_polling: Whether to start the background polling thread for
                continuous trapezoidal energy integration. Defaults to `True`.
            transport: Optional `httpx.BaseTransport` override (useful for testing).
        """
        self.config = config
        self._client = RedfishClient(config, transport=transport)
        try:
            self.chassis_id = self._client.resolve_power_endpoint(config.chassis_id)
            initial_power_mw = self._client.get_power_watts() * 1000.0
        except Exception:
            self._client.close()
            raise

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._last_ts: float = time.monotonic()
        self._last_power_mw: float = initial_power_mw
        self._cumulative_energy_mj: float = 0.0
        self._measurement_states: dict[str, ChassisMeasurement] = {}
        self._consecutive_errors: int = 0
        self._poll_error: ZeusChassisConnectionError | None = None
        self._closed = False

        self._poll_thread: threading.Thread | None = None
        if start_polling:
            self._poll_thread = threading.Thread(
                target=self._poll_loop,
                name=f"zeus-redfish-{self.chassis_id}",
                daemon=True,
            )
            self._poll_thread.start()

        self._finalizer = weakref.finalize(
            self,
            _finalize_redfish_chassis,
            self._stop_event,
            self._poll_thread,
            self._client,
        )

    @property
    def power_schema(self) -> str | None:
        """Return the name of the active Redfish power schema."""
        return self._client.power_schema.value if self._client.power_schema else None

    def _sample_and_integrate_locked(self) -> float:
        """Read instantaneous power (mW) and trapezoidally integrate into cumulative energy.

        Caller must hold `self._lock`.
        """
        power_mw = self._client.get_power_watts() * 1000.0
        now = time.monotonic()
        dt = now - self._last_ts
        if dt > 0.0:
            self._cumulative_energy_mj += 0.5 * (self._last_power_mw + power_mw) * dt
            self._last_ts = now
        self._last_power_mw = power_mw
        self._consecutive_errors = 0
        return power_mw

    def _poll_loop(self) -> None:
        """Background thread polling power on a monotonic schedule."""
        interval = self.config.poll_interval_s
        next_deadline = time.monotonic() + interval

        while not self._stop_event.is_set():
            wait_s = max(0.0, next_deadline - time.monotonic())
            if self._stop_event.wait(timeout=wait_s):
                break

            try:
                with self._lock:
                    if self._stop_event.is_set():
                        break
                    self._sample_and_integrate_locked()
            except Exception as err:
                with self._lock:
                    self._consecutive_errors += 1
                    logger.warning(
                        "Redfish poll failed (%d/%d): %s",
                        self._consecutive_errors,
                        self.config.max_consecutive_errors,
                        err,
                    )
                    if self._consecutive_errors >= self.config.max_consecutive_errors:
                        self._poll_error = (
                            err
                            if isinstance(err, ZeusChassisConnectionError)
                            else ZeusChassisConnectionError(f"Redfish polling stopped after repeated errors: {err}")
                        )
                        break

            now = time.monotonic()
            next_deadline = max(next_deadline + interval, now)

    def get_instant_power_mw(self) -> float:
        """Return the current instantaneous chassis power draw in milliwatts (mW)."""
        with self._lock:
            return self._sample_and_integrate_locked()

    def get_total_energy_consumption(self) -> ChassisMeasurement:
        """Return cumulative chassis energy consumption since monitor start (mJ)."""
        with self._lock:
            if self._poll_error is not None:
                raise self._poll_error
            self._sample_and_integrate_locked()
            return ChassisMeasurement(chassis_energy_mj=self._cumulative_energy_mj)

    def begin_window(self, key: str, restart: bool = False) -> None:
        """Begin a measurement window labeled with `key`.

        Args:
            key: Unique name of the measurement window.
            restart: If True and the window already exists, cancel the existing
                window and start a new one.
        """
        if key in self._measurement_states:
            if not restart:
                raise KeyError(f"Measurement window '{key}' already exists")
            self._measurement_states.pop(key)

        self._measurement_states[key] = self.get_total_energy_consumption()

    def end_window(self, key: str) -> ChassisMeasurement:
        """End a measurement window and return the consumed energy in mJ."""
        try:
            start_measurement = self._measurement_states.pop(key)
        except KeyError:
            raise KeyError(f"Measurement window '{key}' does not exist") from None

        end_measurement = self.get_total_energy_consumption()
        return end_measurement - start_measurement

    def close(self) -> None:
        """Stop the background polling thread and close the Redfish client."""
        if self._closed:
            return
        self._closed = True
        self._finalizer()
