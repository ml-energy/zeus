"""Base device exception classes."""

from zeus.exception import ZeusBaseError


class ZeusBaseGPUError(ZeusBaseError):
    """Zeus base GPU exception class."""

    def __init__(self, message: str) -> None:
        """Initialize Base Zeus Exception."""
        super().__init__(message)


class ZeusBaseCPUError(ZeusBaseError):
    """Zeus base CPU exception class."""

    def __init__(self, message: str) -> None:
        """Initialize Base Zeus Exception."""
        super().__init__(message)


class ZeusBaseSoCError(ZeusBaseError):
    """Zeus base SoC exception class."""

    def __init__(self, message: str) -> None:
        """Initialize Base Zeus Exception."""
        super().__init__(message)


class ZeusBaseChassisError(ZeusBaseError):
    """Zeus base chassis/node power exception class."""

    def __init__(self, message: str) -> None:
        """Initialize Base Zeus Exception."""
        super().__init__(message)


class ZeusdError(ZeusBaseGPUError):
    """Exception class for Zeus daemon-related errors."""

    def __init__(self, message: str) -> None:
        """Initialize Zeusd error."""
        super().__init__(message)
