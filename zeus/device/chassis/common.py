"""Error wrappers and abstract base classes common to chassis/node power monitors."""

from __future__ import annotations

import abc
from dataclasses import dataclass
from types import TracebackType

from zeus.device.exception import ZeusBaseChassisError


class ZeusChassisInitError(ZeusBaseChassisError):
    """Chassis power monitor initialization or discovery failure."""

    def __init__(self, message: str) -> None:
        """Initialize the exception."""
        super().__init__(message)


class ZeusChassisAuthError(ZeusBaseChassisError):
    """Authentication or authorization failure when contacting the chassis BMC."""

    def __init__(self, message: str) -> None:
        """Initialize the exception."""
        super().__init__(message)


class ZeusChassisConnectionError(ZeusBaseChassisError):
    """Network, timeout, TLS, or HTTP error when contacting the chassis BMC."""

    def __init__(self, message: str) -> None:
        """Initialize the exception."""
        super().__init__(message)


class ZeusChassisNotSupportedError(ZeusBaseChassisError):
    """The target chassis does not expose supported power telemetry."""

    def __init__(self, message: str) -> None:
        """Initialize the exception."""
        super().__init__(message)


@dataclass
class ChassisMeasurement:
    """Represents whole-chassis energy consumption.

    Attributes:
        chassis_energy_mj: Total chassis energy consumed in millijoules (mJ).
    """

    chassis_energy_mj: float = 0.0

    def __sub__(self, other: ChassisMeasurement) -> ChassisMeasurement:
        """Return the energy difference between two measurements."""
        if not isinstance(other, ChassisMeasurement):
            return NotImplemented
        return ChassisMeasurement(chassis_energy_mj=self.chassis_energy_mj - other.chassis_energy_mj)

    def __truediv__(self, other: int | float) -> ChassisMeasurement:
        """Divide the measurement by a scalar."""
        if isinstance(other, (int, float)):
            if other == 0:
                raise ZeroDivisionError("Division by zero is not allowed.")
            return ChassisMeasurement(chassis_energy_mj=self.chassis_energy_mj / other)
        return NotImplemented

    def zero_all_fields(self) -> None:
        """Reset all measurement fields to zero."""
        self.chassis_energy_mj = 0.0


class Chassis(abc.ABC):
    """Abstract base class for monitoring node/chassis power and energy consumption.

    Implementations (such as [`RedfishChassis`][zeus.device.chassis.redfish.RedfishChassis])
    expose instantaneous chassis power and cumulative / windowed energy consumption.
    """

    @abc.abstractmethod
    def get_instant_power_mw(self) -> float:
        """Return the current instantaneous chassis power draw in milliwatts (mW)."""

    def get_instant_power_watts(self) -> float:
        """Return the current instantaneous chassis power draw in watts (W)."""
        return self.get_instant_power_mw() / 1000.0

    @abc.abstractmethod
    def get_total_energy_consumption(self) -> ChassisMeasurement:
        """Return cumulative chassis energy consumption since monitor start.

        Units: mJ.
        """

    @abc.abstractmethod
    def begin_window(self, key: str, restart: bool = False) -> None:
        """Begin a measurement window labeled with `key`.

        Args:
            key: Unique name of the measurement window.
            restart: If True and the window already exists, cancel the existing
                window and start a new one.
        """

    @abc.abstractmethod
    def end_window(self, key: str) -> ChassisMeasurement:
        """End a measurement window and return the consumed energy in mJ.

        Args:
            key: Name of an active measurement window.
        """

    @abc.abstractmethod
    def close(self) -> None:
        """Release any background resources or open sessions."""

    def __enter__(self) -> Chassis:
        """Enter context manager."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Exit context manager and release resources."""
        self.close()


class EmptyChassis(Chassis):
    """Placeholder chassis monitor used when no chassis backend is available."""

    def get_instant_power_mw(self) -> float:
        """Raise ValueError because no chassis monitor is available."""
        raise ValueError("No chassis power monitor is available.")

    def get_total_energy_consumption(self) -> ChassisMeasurement:
        """Raise ValueError because no chassis monitor is available."""
        raise ValueError("No chassis power monitor is available.")

    def begin_window(self, key: str, restart: bool = False) -> None:
        """Raise ValueError because no chassis monitor is available."""
        raise ValueError("No chassis power monitor is available.")

    def end_window(self, key: str) -> ChassisMeasurement:
        """Raise ValueError because no chassis monitor is available."""
        raise ValueError("No chassis power monitor is available.")

    def close(self) -> None:
        """No-op close for EmptyChassis."""
        return
