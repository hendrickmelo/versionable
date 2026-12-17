"""Shared base for backends whose stored form is a single text document.

A text backend converts between field values and text in ``_encode`` and
``_decode``.  This module does the I/O around that pair, for a file path
or for a caller-owned text stream.
"""

from __future__ import annotations

import io
from abc import abstractmethod
from pathlib import Path
from typing import Any, ClassVar

from versionable._backend import Backend, TextReader, TextWriter
from versionable.errors import BackendError

STREAM_SOURCE = "<stream>"

_TEXT_ONLY_HINT = "Only text streams are supported; wrap a binary stream in io.TextIOWrapper(stream, encoding='utf-8')."


def writeText(stream: TextWriter, text: str) -> None:
    """Write *text* to *stream* at its current position, leaving it open."""
    if isinstance(stream, (io.RawIOBase, io.BufferedIOBase)):
        raise BackendError(f"Cannot write to a binary stream ({type(stream).__name__}). {_TEXT_ONLY_HINT}")
    try:
        stream.write(text)
    except TypeError as e:
        raise BackendError(f"Stream {type(stream).__name__} did not accept text: {e}. {_TEXT_ONLY_HINT}") from e
    except (OSError, ValueError) as e:
        # ValueError: write to a closed stream.
        raise BackendError(f"Failed to write to stream: {e}") from e


def readText(stream: TextReader) -> str:
    """Read *stream* from its current position to the end, leaving it open."""
    try:
        # Annotated as object: a binary stream passed at runtime returns bytes.
        text: object = stream.read()
    except (OSError, ValueError) as e:
        # ValueError: read from a closed stream.
        raise BackendError(f"Failed to read from stream: {e}") from e
    if not isinstance(text, str):
        raise BackendError(f"Stream {type(stream).__name__} returned {type(text).__name__}, not str. {_TEXT_ONLY_HINT}")
    return text


class TextBackend(Backend):
    """Base for the JSON, TOML and YAML backends."""

    formatName: ClassVar[str]

    @abstractmethod
    def _encode(
        self,
        fields: dict[str, Any],
        meta: dict[str, Any],
        source: str,
        *,
        cls: type,
        **kwargs: Any,
    ) -> str:
        """Return the complete document for *fields* and *meta*.

        Args:
            fields: Raw field values (not pre-serialized).
            meta: Metadata dict with ``name``, ``version``, ``hash`` keys.
            source: Where the text is going, for error messages.
            cls: The Versionable subclass, used to resolve field types.
        """

    @abstractmethod
    def _decode(self, text: str, source: str) -> tuple[dict[str, Any], dict[str, Any]]:
        """Parse *text* into (fields_dict, metadata_dict).

        Args:
            text: The complete document.
            source: Where the text came from, for error messages.
        """

    def save(
        self,
        fields: dict[str, Any],
        meta: dict[str, Any],
        path: Path,
        *,
        cls: type,
        **kwargs: Any,
    ) -> None:
        text = self._encode(fields, meta, str(path), cls=cls, **kwargs)
        try:
            path.write_text(text, encoding="utf-8")
        except OSError as e:
            raise BackendError(f"Failed to write {self.formatName} to {path}: {e}") from e

    def load(self, path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as e:
            raise BackendError(f"Failed to read {self.formatName} from {path}: {e}") from e
        return self._decode(text, str(path))

    def saveStream(
        self,
        fields: dict[str, Any],
        meta: dict[str, Any],
        stream: TextWriter,
        *,
        cls: type,
        **kwargs: Any,
    ) -> None:
        writeText(stream, self._encode(fields, meta, STREAM_SOURCE, cls=cls, **kwargs))

    def loadStream(self, stream: TextReader) -> tuple[dict[str, Any], dict[str, Any]]:
        return self._decode(readText(stream), STREAM_SOURCE)
