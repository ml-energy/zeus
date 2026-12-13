"""Unit tests for the Redfish chassis/node power and energy monitor."""

from __future__ import annotations

import base64
import json
import time
from typing import Any, Callable

import httpx
import pytest

import zeus.device.chassis as chassis_module
from zeus.device.chassis import (
    ChassisMeasurement,
    EmptyChassis,
    RedfishChassis,
    RedfishClient,
    RedfishConfig,
    ZeusChassisAuthError,
    ZeusChassisConnectionError,
    ZeusChassisInitError,
    ZeusChassisNotSupportedError,
    get_chassis,
    redfish_is_available,
)
from zeus.monitor.energy import ZeusMonitor


class _MockRedfishBMC:
    """In-process mocked DMTF Redfish BMC backed by `httpx.MockTransport`."""

    def __init__(self) -> None:
        self.base_url = "https://bmc.test.local"
        self.routes: dict[str, dict[str, Any] | Callable[[], tuple[int, dict[str, Any]]]] = {}
        self.expected_basic_auth: tuple[str, str] | None = None
        self.session_credentials: tuple[str, str] | None = None
        self.session_token: str = "test-redfish-session-token"
        self.session_uri: str = "/redfish/v1/SessionService/Sessions/1"
        self.active_sessions: set[str] = set()
        self.deleted_sessions: list[str] = []
        self.request_log: list[tuple[str, str, dict[str, str]]] = []
        self.status_override: dict[str, int] = {}
        self.transport = httpx.MockTransport(self._handle_request)

    def _check_auth(self, request: httpx.Request) -> httpx.Response | None:
        if self.expected_basic_auth is not None:
            user, pwd = self.expected_basic_auth
            expected = "Basic " + base64.b64encode(f"{user}:{pwd}".encode()).decode("ascii")
            if request.headers.get("authorization") != expected:
                return httpx.Response(401, json={"error": {"message": "Unauthorized"}})

        if self.session_credentials is not None:
            token = request.headers.get("x-auth-token")
            if not token or token not in self.active_sessions:
                return httpx.Response(401, json={"error": {"message": "Missing or invalid session token"}})
        return None

    def _handle_request(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        headers_dict = dict(request.headers)
        self.request_log.append((request.method, path, headers_dict))

        if request.method == "POST":
            if path == "/redfish/v1/SessionService/Sessions":
                payload = json.loads(request.content.decode("utf-8")) if request.content else {}
                if self.session_credentials is not None:
                    expected_user, expected_pwd = self.session_credentials
                    if payload.get("UserName") != expected_user or payload.get("Password") != expected_pwd:
                        return httpx.Response(401, json={"error": {"message": "Invalid credentials"}})
                self.active_sessions.add(self.session_token)
                return httpx.Response(
                    201,
                    json={"Id": "1", "UserName": payload.get("UserName")},
                    headers={
                        "X-Auth-Token": self.session_token,
                        "Location": self.session_uri,
                    },
                )
            return httpx.Response(404, json={"error": {"message": "Not found"}})

        if request.method == "DELETE":
            if path == self.session_uri:
                token = request.headers.get("x-auth-token")
                if token in self.active_sessions:
                    self.active_sessions.discard(token)
                    self.deleted_sessions.append(path)
                    return httpx.Response(200, json={"message": "Session deleted"})
                return httpx.Response(401, json={"error": {"message": "Unauthorized"}})
            return httpx.Response(404, json={"error": {"message": "Not found"}})

        # GET
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err

        if path in self.status_override:
            code = self.status_override[path]
            return httpx.Response(code, json={"error": {"message": f"HTTP {code}"}})

        route = self.routes.get(path)
        if route is None:
            return httpx.Response(404, json={"error": {"message": f"No route for {path}"}})

        if callable(route):
            status, payload = route()
            return httpx.Response(status, json=payload)
        return httpx.Response(200, json=route)


@pytest.fixture
def mock_bmc() -> _MockRedfishBMC:
    """Return a fresh in-process mocked Redfish BMC."""
    return _MockRedfishBMC()


# ---------------------------------------------------------------------------
# Schema detection & power reading tests
# ---------------------------------------------------------------------------


def test_power_subsystem_direct_schema(mock_bmc: _MockRedfishBMC) -> None:
    """Modern PowerSubsystem with direct PowerConsumedWatts."""
    mock_bmc.routes = {
        "/redfish/v1/Chassis": {
            "Members": [{"@odata.id": "/redfish/v1/Chassis/System.Embedded.1"}],
        },
        "/redfish/v1/Chassis/System.Embedded.1/PowerSubsystem": {
            "PowerConsumedWatts": 342.5,
        },
    }

    config = RedfishConfig(endpoint=mock_bmc.base_url, poll_interval_s=0.05)
    with RedfishChassis(config, start_polling=False, transport=mock_bmc.transport) as chassis:
        assert chassis.chassis_id == "System.Embedded.1"
        assert chassis.power_schema == "power_subsystem_direct"
        assert chassis.get_instant_power_watts() == pytest.approx(342.5)
        assert chassis.get_instant_power_mw() == pytest.approx(342_500.0)


def test_power_subsystem_power_supplies_metrics(mock_bmc: _MockRedfishBMC) -> None:
    """Modern PowerSubsystem/PowerSupplies summing multiple PSU Metrics readings."""
    mock_bmc.routes = {
        "/redfish/v1/Chassis": {
            "Members": [{"@odata.id": "/redfish/v1/Chassis/1"}],
        },
        "/redfish/v1/Chassis/1/PowerSubsystem": {
            "PowerSupplies": {"@odata.id": "/redfish/v1/Chassis/1/PowerSubsystem/PowerSupplies"},
        },
        "/redfish/v1/Chassis/1/PowerSubsystem/PowerSupplies": {
            "Members": [
                {"@odata.id": "/redfish/v1/Chassis/1/PowerSubsystem/PowerSupplies/PSU0"},
                {"@odata.id": "/redfish/v1/Chassis/1/PowerSubsystem/PowerSupplies/PSU1"},
            ],
        },
        "/redfish/v1/Chassis/1/PowerSubsystem/PowerSupplies/PSU0": {
            "Metrics": {"@odata.id": "/redfish/v1/Chassis/1/PowerSubsystem/PowerSupplies/PSU0/Metrics"},
        },
        "/redfish/v1/Chassis/1/PowerSubsystem/PowerSupplies/PSU1": {
            "Metrics": {"@odata.id": "/redfish/v1/Chassis/1/PowerSubsystem/PowerSupplies/PSU1/Metrics"},
        },
        "/redfish/v1/Chassis/1/PowerSubsystem/PowerSupplies/PSU0/Metrics": {
            "InputPowerWatts": {"Reading": 210.0},
        },
        "/redfish/v1/Chassis/1/PowerSubsystem/PowerSupplies/PSU1/Metrics": {
            "OutputPowerWatts": {"Reading": 195.5},
        },
    }

    config = RedfishConfig(endpoint=mock_bmc.base_url)
    with RedfishChassis(config, start_polling=False, transport=mock_bmc.transport) as chassis:
        assert chassis.chassis_id == "1"
        assert chassis.power_schema == "power_subsystem_supplies"
        assert chassis.get_instant_power_watts() == pytest.approx(405.5)
        assert chassis.get_instant_power_mw() == pytest.approx(405_500.0)


def test_legacy_power_control_fallback(mock_bmc: _MockRedfishBMC) -> None:
    """Fallback to legacy /Chassis/{id}/Power PowerControl[].PowerConsumedWatts."""
    mock_bmc.routes = {
        "/redfish/v1/Chassis": {
            "Members": [{"@odata.id": "/redfish/v1/Chassis/Self"}],
        },
        # PowerSubsystem returns 404 -> falls back to legacy /Power.
        "/redfish/v1/Chassis/Self/Power": {
            "PowerControl": [
                {"MemberId": "0", "PowerConsumedWatts": 280},
                {"MemberId": "1", "PowerConsumedWatts": 120.5},
            ],
        },
    }

    config = RedfishConfig(endpoint=mock_bmc.base_url)
    with RedfishChassis(config, start_polling=False, transport=mock_bmc.transport) as chassis:
        assert chassis.chassis_id == "Self"
        assert chassis.power_schema == "legacy_power_control"
        assert chassis.get_instant_power_watts() == pytest.approx(400.5)


def test_legacy_power_supplies_fallback(mock_bmc: _MockRedfishBMC) -> None:
    """Fallback to legacy /Power PowerSupplies[].PowerInputWatts when PowerControl lacks power."""
    mock_bmc.routes = {
        "/redfish/v1/Chassis/Node0/Power": {
            "PowerControl": [{"MemberId": "0", "PowerConsumedWatts": None}],
            "PowerSupplies": [
                {"PowerInputWatts": 150.0},
                {"LastPowerOutputWatts": 140.0},
            ],
        },
    }

    config = RedfishConfig(endpoint=mock_bmc.base_url, chassis_id="Node0")
    with RedfishChassis(config, start_polling=False, transport=mock_bmc.transport) as chassis:
        assert chassis.chassis_id == "Node0"
        assert chassis.power_schema == "legacy_power_supplies"
        assert chassis.get_instant_power_watts() == pytest.approx(290.0)


# ---------------------------------------------------------------------------
# Multi-chassis discovery & explicit chassis ID
# ---------------------------------------------------------------------------


def test_multi_chassis_auto_discovery_skips_non_power_chassis(mock_bmc: _MockRedfishBMC) -> None:
    """Auto-discovery iterates through /Chassis members and picks the first with power telemetry."""
    mock_bmc.routes = {
        "/redfish/v1/Chassis": {
            "Members": [
                {"@odata.id": "/redfish/v1/Chassis/Baseboard"},
                {"@odata.id": "/redfish/v1/Chassis/System.Embedded.1"},
            ],
        },
        # Baseboard has neither PowerSubsystem nor Power.
        "/redfish/v1/Chassis/System.Embedded.1/Power": {
            "PowerControl": [{"PowerConsumedWatts": 512.0}],
        },
    }

    config = RedfishConfig(endpoint=mock_bmc.base_url)
    with RedfishChassis(config, start_polling=False, transport=mock_bmc.transport) as chassis:
        assert chassis.chassis_id == "System.Embedded.1"
        assert chassis.get_instant_power_watts() == pytest.approx(512.0)


def test_explicit_chassis_id_skips_collection_discovery(mock_bmc: _MockRedfishBMC) -> None:
    """Explicit chassis_id directly probes that chassis without querying /redfish/v1/Chassis."""
    mock_bmc.routes = {
        "/redfish/v1/Chassis/Blade2/PowerSubsystem": {
            "PowerConsumedWatts": 275.0,
        },
    }

    config = RedfishConfig(endpoint=mock_bmc.base_url, chassis_id="Blade2")
    with RedfishChassis(config, start_polling=False, transport=mock_bmc.transport) as chassis:
        assert chassis.chassis_id == "Blade2"
        assert chassis.get_instant_power_watts() == pytest.approx(275.0)

    requested_paths = [path for _, path, _ in mock_bmc.request_log]
    assert "/redfish/v1/Chassis" not in requested_paths


def test_unsupported_chassis_raises_not_supported(mock_bmc: _MockRedfishBMC) -> None:
    """A chassis exposing no power telemetry raises ZeusChassisNotSupportedError."""
    mock_bmc.routes = {
        "/redfish/v1/Chassis": {
            "Members": [{"@odata.id": "/redfish/v1/Chassis/NoPower"}],
        },
    }

    config = RedfishConfig(endpoint=mock_bmc.base_url)
    with pytest.raises(ZeusChassisNotSupportedError):
        RedfishChassis(config, start_polling=False, transport=mock_bmc.transport)


def test_empty_chassis_collection_raises_init_error(mock_bmc: _MockRedfishBMC) -> None:
    """An empty /redfish/v1/Chassis collection raises ZeusChassisInitError."""
    mock_bmc.routes = {"/redfish/v1/Chassis": {"Members": []}}

    config = RedfishConfig(endpoint=mock_bmc.base_url)
    with pytest.raises(ZeusChassisInitError):
        RedfishChassis(config, start_polling=False, transport=mock_bmc.transport)


# ---------------------------------------------------------------------------
# Auth headers, session lifecycle, and error handling
# ---------------------------------------------------------------------------


def test_basic_auth_headers_and_401_error(mock_bmc: _MockRedfishBMC) -> None:
    """HTTP Basic Auth sends Authorization header; bad credentials raise ZeusChassisAuthError."""
    mock_bmc.expected_basic_auth = ("admin", "s3cr3t")
    mock_bmc.routes = {
        "/redfish/v1/Chassis/1/PowerSubsystem": {"PowerConsumedWatts": 180.0},
    }

    good_config = RedfishConfig(
        endpoint=mock_bmc.base_url,
        username="admin",
        password="s3cr3t",
        auth_method="basic",
        chassis_id="1",
    )
    with RedfishChassis(good_config, start_polling=False, transport=mock_bmc.transport) as chassis:
        assert chassis.get_instant_power_watts() == pytest.approx(180.0)

    bad_config = RedfishConfig(
        endpoint=mock_bmc.base_url,
        username="admin",
        password="wrong",
        auth_method="basic",
        chassis_id="1",
    )
    with pytest.raises(ZeusChassisAuthError):
        RedfishChassis(bad_config, start_polling=False, transport=mock_bmc.transport)


def test_session_auth_lifecycle(mock_bmc: _MockRedfishBMC) -> None:
    """Session auth creates a session, sends X-Auth-Token, and deletes session on close."""
    mock_bmc.session_credentials = ("operator", "pass123")
    mock_bmc.routes = {
        "/redfish/v1/Chassis/1/PowerSubsystem": {"PowerConsumedWatts": 225.0},
    }

    config = RedfishConfig(
        endpoint=mock_bmc.base_url,
        username="operator",
        password="pass123",
        auth_method="session",
        chassis_id="1",
    )
    with RedfishChassis(config, start_polling=False, transport=mock_bmc.transport) as chassis:
        assert chassis.get_instant_power_watts() == pytest.approx(225.0)
        assert mock_bmc.session_token in mock_bmc.active_sessions

    assert mock_bmc.deleted_sessions == [mock_bmc.session_uri]
    assert mock_bmc.session_token not in mock_bmc.active_sessions


def test_http_500_and_timeout_errors(mock_bmc: _MockRedfishBMC) -> None:
    """HTTP 5xx and httpx.TimeoutException map to ZeusChassisConnectionError."""
    mock_bmc.status_override["/redfish/v1/Chassis"] = 503

    with pytest.raises(ZeusChassisConnectionError):
        RedfishChassis(
            RedfishConfig(endpoint=mock_bmc.base_url),
            start_polling=False,
            transport=mock_bmc.transport,
        )

    def _timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("simulated BMC timeout", request=request)

    timeout_client = RedfishClient(
        RedfishConfig(endpoint="https://bmc.invalid", timeout=0.5),
        transport=httpx.MockTransport(_timeout_handler),
    )
    try:
        with pytest.raises(ZeusChassisConnectionError, match="Timed out"):
            timeout_client.discover_chassis_ids()
    finally:
        timeout_client.close()


# ---------------------------------------------------------------------------
# Energy integration, background polling, and ZeusMonitor integration
# ---------------------------------------------------------------------------


def test_trapezoidal_energy_integration_with_mocked_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify exact trapezoidal energy integration across changing power readings."""
    # First GET is probe_chassis_power; subsequent GETs are init, begin_window, instant, end_window.
    probe_and_samples = iter([200.0, 200.0, 200.0, 400.0, 200.0])
    # Timestamps (s): init=0.0, begin_window=1.0, instant=3.0, end_window=5.0
    # Window [1.0, 5.0]:
    #   [1.0 -> 3.0]: avg(200W, 400W) * 2s = 600 J = 600_000 mJ
    #   [3.0 -> 5.0]: avg(400W, 200W) * 2s = 600 J = 600_000 mJ
    #   Total = 1_200_000 mJ (1200 J)
    timestamps = iter([0.0, 1.0, 3.0, 5.0])

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/redfish/v1/Chassis/1/PowerSubsystem":
            return httpx.Response(200, json={"PowerConsumedWatts": next(probe_and_samples)})
        return httpx.Response(404)

    monkeypatch.setattr("zeus.device.chassis.redfish.time.monotonic", lambda: next(timestamps))

    config = RedfishConfig(endpoint="https://bmc.local", chassis_id="1")
    with RedfishChassis(
        config,
        start_polling=False,
        transport=httpx.MockTransport(_handler),
    ) as chassis:
        chassis.begin_window("step")
        _ = chassis.get_instant_power_mw()  # 400W at t=3.0
        result = chassis.end_window("step")  # 200W at t=5.0

    assert result.chassis_energy_mj == pytest.approx(1_200_000.0)


def test_background_polling_and_window_semantics(mock_bmc: _MockRedfishBMC) -> None:
    """Background polling thread integrates energy continuously and enforces window keys."""
    mock_bmc.routes = {
        "/redfish/v1/Chassis/1/PowerSubsystem": {"PowerConsumedWatts": 300.0},
    }

    config = RedfishConfig(endpoint=mock_bmc.base_url, chassis_id="1", poll_interval_s=0.02)
    with RedfishChassis(config, start_polling=True, transport=mock_bmc.transport) as chassis:
        chassis.begin_window("w1")
        with pytest.raises(KeyError):
            chassis.begin_window("w1")

        # restart=True should succeed.
        chassis.begin_window("w1", restart=True)
        time.sleep(0.12)
        measurement = chassis.end_window("w1")

        with pytest.raises(KeyError):
            chassis.end_window("w1")

    # 300 W * ~0.12 s ~= 36 J = 36_000 mJ (generous bounds for scheduling jitter).
    assert 15_000.0 < measurement.chassis_energy_mj < 200_000.0


def test_background_polling_surfaces_error_after_max_consecutive_failures() -> None:
    """Polling halts after max_consecutive_errors and raises on energy read."""
    call_count = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        # Calls 1 & 2 succeed (probe + initial baseline sample); subsequent polls fail.
        if call_count <= 2:
            return httpx.Response(200, json={"PowerConsumedWatts": 250.0})
        return httpx.Response(503, json={"error": "BMC unavailable"})

    config = RedfishConfig(
        endpoint="https://bmc.local",
        chassis_id="1",
        poll_interval_s=0.01,
        max_consecutive_errors=2,
    )
    with RedfishChassis(
        config,
        start_polling=True,
        transport=httpx.MockTransport(_handler),
    ) as chassis:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if chassis._poll_error is not None:
                break
            time.sleep(0.01)

        assert chassis._poll_error is not None
        with pytest.raises(ZeusChassisConnectionError):
            chassis.get_total_energy_consumption()


def test_zeus_monitor_integration(mock_bmc: _MockRedfishBMC) -> None:
    """ZeusMonitor integrates RedfishChassis and reports chassis_energy in Joules."""
    mock_bmc.routes = {
        "/redfish/v1/Chassis/1/PowerSubsystem": {"PowerConsumedWatts": 400.0},
    }

    config = RedfishConfig(endpoint=mock_bmc.base_url, chassis_id="1", poll_interval_s=0.02)
    with RedfishChassis(config, start_polling=True, transport=mock_bmc.transport) as chassis:
        monitor = ZeusMonitor(gpu_indices=[], cpu_indices=[], chassis=chassis)

        monitor.begin_window("train_step", sync_execution=False)
        time.sleep(0.1)
        result = monitor.end_window("train_step", sync_execution=False)

        assert result.chassis_energy is not None
        # 400 W * ~0.1 s ~= 40 J (reported in Joules, not mJ).
        assert 15.0 < result.chassis_energy < 200.0

        # Cancel should return 0.0 for chassis_energy and drop the window cleanly.
        monitor.begin_window("cancelled_step", sync_execution=False)
        cancelled = monitor.end_window("cancelled_step", sync_execution=False, cancel=True)
        assert cancelled.chassis_energy == 0.0

        # reset_windows should clear active chassis windows without raising.
        monitor.begin_window("dropped_step", sync_execution=False)
        monitor.reset_windows()
        assert "dropped_step" not in chassis._measurement_states


# ---------------------------------------------------------------------------
# Config, factory, and helper unit tests
# ---------------------------------------------------------------------------


def test_redfish_config_from_env_and_factory(
    monkeypatch: pytest.MonkeyPatch,
    mock_bmc: _MockRedfishBMC,
) -> None:
    """RedfishConfig.from_env and get_chassis singleton/factory work as expected."""
    mock_bmc.routes = {
        "/redfish/v1/Chassis/1/PowerSubsystem": {"PowerConsumedWatts": 150.0},
    }

    monkeypatch.setattr(chassis_module, "_chassis", None)
    monkeypatch.delenv("ZEUS_REDFISH_ENDPOINT", raising=False)
    assert not redfish_is_available()
    with pytest.raises(ZeusChassisInitError):
        get_chassis()

    monkeypatch.setenv("ZEUS_REDFISH_ENDPOINT", mock_bmc.base_url)
    monkeypatch.setenv("ZEUS_REDFISH_CHASSIS_ID", "1")
    monkeypatch.setenv("ZEUS_REDFISH_VERIFY_TLS", "false")
    monkeypatch.setenv("ZEUS_REDFISH_TIMEOUT", "3.5")
    monkeypatch.setenv("ZEUS_REDFISH_POLL_INTERVAL_S", "0.25")
    assert redfish_is_available()

    cfg = RedfishConfig.from_env()
    assert cfg.endpoint == mock_bmc.base_url
    assert cfg.chassis_id == "1"
    assert cfg.verify_tls is False
    assert cfg.timeout == 3.5
    assert cfg.poll_interval_s == 0.25

    orig_init = RedfishChassis.__init__

    def _patched_init(self: RedfishChassis, config: RedfishConfig, **kwargs: Any) -> None:
        kwargs.setdefault("transport", mock_bmc.transport)
        kwargs.setdefault("start_polling", False)
        orig_init(self, config, **kwargs)

    monkeypatch.setattr(RedfishChassis, "__init__", _patched_init)

    c1 = get_chassis()
    c2 = get_chassis()
    try:
        assert c1 is c2
        assert c1.get_instant_power_watts() == pytest.approx(150.0)
    finally:
        c1.close()
        monkeypatch.setattr(chassis_module, "_chassis", None)


def test_chassis_measurement_and_empty_chassis() -> None:
    """Verify ChassisMeasurement math and EmptyChassis error semantics."""
    m1 = ChassisMeasurement(chassis_energy_mj=5000.0)
    m2 = ChassisMeasurement(chassis_energy_mj=2000.0)
    assert (m1 - m2).chassis_energy_mj == pytest.approx(3000.0)
    assert (m1 / 1000.0).chassis_energy_mj == pytest.approx(5.0)
    with pytest.raises(ZeroDivisionError):
        _ = m1 / 0
    m1.zero_all_fields()
    assert m1.chassis_energy_mj == 0.0

    empty = EmptyChassis()
    with pytest.raises(ValueError):
        empty.get_instant_power_mw()
    with pytest.raises(ValueError):
        empty.get_total_energy_consumption()
    with pytest.raises(ValueError):
        empty.begin_window("k")
    with pytest.raises(ValueError):
        empty.end_window("k")
