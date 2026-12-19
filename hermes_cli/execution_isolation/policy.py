"""Platform-independent execution isolation policy definitions."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ResourceLimits:
    """Resource limits requested for an isolated execution."""

    wall_time_seconds: int | None = 300
    cpu_time_seconds: int | None = 120
    memory_bytes: int | None = 1_073_741_824
    process_count: int | None = 32
    file_size_bytes: int | None = 104_857_600

    def __post_init__(self) -> None:
        for name, value in (
            ("wall_time_seconds", self.wall_time_seconds),
            ("cpu_time_seconds", self.cpu_time_seconds),
            ("memory_bytes", self.memory_bytes),
            ("process_count", self.process_count),
            ("file_size_bytes", self.file_size_bytes),
        ):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value <= 0
            ):
                raise ValueError(f"{name} must be a positive integer or None")


@dataclass(frozen=True)
class ExecutionPolicy:
    """Declarative security policy for untrusted code execution.

    Paths are interpreted by the selected OS backend. This class does not
    resolve paths or claim that any restriction has been enforced.
    """

    name: str = "default"

    # Filesystem access. Write paths also imply read access.
    filesystem_read_paths: tuple[str, ...] = field(default_factory=tuple)
    filesystem_write_paths: tuple[str, ...] = field(default_factory=tuple)

    # Network is denied unless explicitly enabled.
    network_enabled: bool = False

    # Only explicitly listed variables should be passed to the child.
    environment_allowlist: tuple[str, ...] = field(default_factory=tuple)

    # Resource restrictions requested from the backend.
    resources: ResourceLimits = field(default_factory=ResourceLimits)

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("Policy name cannot be empty")

        for field_name in (
            "filesystem_read_paths",
            "filesystem_write_paths",
            "environment_allowlist",
        ):
            values = getattr(self, field_name)
            if not isinstance(values, tuple):
                raise TypeError(f"{field_name} must be a tuple")

            for value in values:
                if not isinstance(value, str) or not value or "\x00" in value:
                    raise ValueError(f"{field_name} contains an invalid entry")

        if not isinstance(self.network_enabled, bool):
            raise TypeError("network_enabled must be a bool")

        if not isinstance(self.resources, ResourceLimits):
            raise TypeError("resources must be a ResourceLimits instance")
