"""Storage backend ABC and auto-detection by file extension."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar, Protocol

from versionable.errors import BackendError


class TextWriter(Protocol):
    """A writable text stream, such as ``io.StringIO`` or a file opened in text mode."""

    def write(self, s: str, /) -> object: ...


class TextReader(Protocol):
    """A readable text stream, such as ``io.StringIO`` or a file opened in text mode."""

    def read(self) -> str: ...


class Backend(ABC):
    """Abstract base for storage backends.

    ``save`` and ``load`` are required.  ``saveStream`` and ``loadStream``
    are optional: a backend that does not override them refuses streams.
    """

    nativeTypes: ClassVar[set[type]] = set()

    @abstractmethod
    def save(
        self,
        fields: dict[str, Any],
        meta: dict[str, Any],
        path: Path,
        *,
        cls: type,
        **kwargs: Any,
    ) -> None:
        """Write fields and metadata to *path*.

        Args:
            fields: Raw field values (not pre-serialized).
            meta: Metadata dict with ``name``, ``version``, ``hash`` keys.
            path: Output file path.
            cls: The Versionable subclass, used to resolve field types.
        """

    @abstractmethod
    def load(self, path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        """Read fields and metadata from *path*.

        Returns:
            Tuple of (fields_dict, metadata_dict).
            metadata_dict should contain ``version``, ``hash``,
            ``object`` keys.
        """

    def saveStream(
        self,
        fields: dict[str, Any],
        meta: dict[str, Any],
        stream: TextWriter,
        *,
        cls: type,
        **kwargs: Any,
    ) -> None:
        """Write fields and metadata to *stream* without closing or seeking it.

        Takes the same arguments as :meth:`save`, with a text stream in
        place of the path.
        """
        raise BackendError(f"{type(self).__name__} does not support streams; pass a file path instead.")

    def loadStream(self, stream: TextReader) -> tuple[dict[str, Any], dict[str, Any]]:
        """Read fields and metadata from *stream* without closing or seeking it.

        Returns the same tuple as :meth:`load`.
        """
        raise BackendError(f"{type(self).__name__} does not support streams; pass a file path instead.")


# Extension → Backend class mapping
_BACKEND_REGISTRY: dict[str, type[Backend]] = {}


def registerBackend(extensions: list[str], backendCls: type[Backend]) -> None:
    """Register a backend class for the given file extensions."""
    for ext in extensions:
        _BACKEND_REGISTRY[ext.lower()] = backendCls


def getBackend(path: Path | str, explicit: type[Backend] | None = None) -> Backend:
    """Get a backend instance for *path*.

    Args:
        path: File path (extension used for auto-detection).
        explicit: If provided, use this backend class instead of auto-detecting.
    """
    if explicit is not None:
        return explicit()

    path = Path(path)
    ext = path.suffix.lower()
    if ext not in _BACKEND_REGISTRY:
        hint = ""
        if ext == ".toml":
            hint = " Install tomlkit: `pip install tomlkit`"
        elif ext in (".yaml", ".yml"):
            hint = " Install pyyaml: `pip install pyyaml`"
        elif ext in (".h5", ".hdf5"):
            hint = " Install the HDF5 dependencies: `pip install h5py hdf5plugin`"
        raise BackendError(
            f"No backend registered for extension {ext!r}.{hint} Known extensions: {sorted(_BACKEND_REGISTRY.keys())}"
        )
    return _BACKEND_REGISTRY[ext]()
