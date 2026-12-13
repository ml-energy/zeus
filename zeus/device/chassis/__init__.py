"""Abstraction layer for node/chassis power monitors (e.g., DMTF Redfish BMC).

The main entry point is [`get_chassis`][zeus.device.chassis.get_chassis], which returns
a [`Chassis`][zeus.device.chassis.common.Chassis] monitor instance.
"""

from __future__ import annotations

from zeus.device.chassis.common import (
    Chassis,
    ChassisMeasurement,
    EmptyChassis,
    ZeusChassisAuthError,
    ZeusChassisConnectionError,
    ZeusChassisInitError,
    ZeusChassisNotSupportedError,
)
from zeus.device.chassis.redfish import (
    RedfishChassis,
    RedfishClient,
    RedfishConfig,
    redfish_is_available,
)

_chassis: Chassis | None = None


def get_chassis(config: RedfishConfig | None = None) -> Chassis:
    """Initialize and return a chassis power monitoring object.

    When `config` is `None`, this returns a process-wide singleton initialized
    from `ZEUS_REDFISH_*` environment variables if configured. When `config` is
    explicitly provided, a new [`RedfishChassis`][zeus.device.chassis.redfish.RedfishChassis]
    instance is created and returned directly.

    Args:
        config: Optional explicit Redfish BMC configuration.

    Raises:
        ZeusChassisInitError: If no supported chassis power monitor is configured
            or initialization fails.
    """
    if config is not None:
        return RedfishChassis(config)

    global _chassis
    if _chassis is not None:
        return _chassis

    if redfish_is_available():
        _chassis = RedfishChassis(RedfishConfig.from_env())
        return _chassis

    raise ZeusChassisInitError(
        "No supported chassis power monitoring backend is configured. "
        "Set ZEUS_REDFISH_ENDPOINT or pass a RedfishConfig to get_chassis()."
    )
