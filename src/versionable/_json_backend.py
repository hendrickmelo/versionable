"""JSON storage backend.

Stores Versionable objects as pretty-printed JSON with metadata
envelope.  Numpy arrays are serialized inline as base64-compressed npz.
"""

from __future__ import annotations

import json
from typing import Any, ClassVar

from versionable._backend import registerBackend
from versionable._base import _resolveFields
from versionable._text_backend import TextBackend
from versionable._types import serialize
from versionable.errors import BackendError


class JsonBackend(TextBackend):
    """JSON backend for small/medium data, to a file or a text stream."""

    nativeTypes: ClassVar[set[type]] = set()
    formatName: ClassVar[str] = "JSON"

    def _encode(
        self,
        fields: dict[str, Any],
        meta: dict[str, Any],
        source: str,
        *,
        cls: type,
        _rootId: int | None = None,
        **kwargs: Any,
    ) -> str:
        fieldTypes = _resolveFields(cls)
        # Seed cycle detection with the root object's id (when provided
        # by ``_api.save``) so a self-reference is reported at the
        # closing edge.  ``_path=k`` puts the top-level field name into
        # the error path.  ``_path``/``_visited``/``_rootId`` are
        # private helpers; custom backends can ignore ``_rootId``.
        visited: set[int] = {_rootId} if _rootId is not None else set()
        fields = {
            k: serialize(v, fieldTypes[k], nativeTypes=self.nativeTypes, _visited=visited, _path=k)
            for k, v in fields.items()
        }

        data = {
            "__versionable__": {
                "object": meta["name"],
                "version": meta["version"],
                "hash": meta["hash"],
            },
            **fields,
        }
        try:
            return json.dumps(data, indent=2, default=str)
        except TypeError as e:
            raise BackendError(f"Failed to write JSON to {source}: {e}") from e

    def _decode(self, text: str, source: str) -> tuple[dict[str, Any], dict[str, Any]]:
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise BackendError(f"Failed to read JSON from {source}: {e}") from e

        if not isinstance(data, dict):
            raise BackendError(f"Expected JSON object in {source}, got {type(data).__name__}")

        metaTable = data.pop("__versionable__", {})
        if not isinstance(metaTable, dict):
            raise BackendError(f"Missing or invalid __versionable__ metadata in {source}")

        fileFormat = metaTable.get("format", metaTable.get("__FORMAT__"))
        if fileFormat is not None:
            raise BackendError(
                f"File {source} uses versionable format {fileFormat!r}, but this version only supports "
                f"format-less files. Upgrade versionable to read this file."
            )

        meta = {
            "object": metaTable.get("object", metaTable.get("__OBJECT__", "")),
            "version": metaTable.get("version", metaTable.get("__VERSION__")),
            "hash": metaTable.get("hash", metaTable.get("__HASH__", "")),
        }

        return data, meta


# Register for .json extension
registerBackend([".json"], JsonBackend)
