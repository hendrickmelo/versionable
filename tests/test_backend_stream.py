"""Tests for the optional stream methods on the Backend base class."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest

from versionable import Backend, BackendError


class _PathOnlyBackend(Backend):
    """A third-party-style backend that implements only the required methods."""

    def save(self, fields: dict[str, Any], meta: dict[str, Any], path: Path, *, cls: type, **kwargs: Any) -> None:
        path.write_text(repr((fields, meta)), encoding="utf-8")

    def load(self, path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        return {}, {}


def test_path_only_backend_refuses_save_stream() -> None:
    stream = io.StringIO()
    with pytest.raises(BackendError, match="_PathOnlyBackend does not support streams"):
        _PathOnlyBackend().saveStream({}, {}, stream, cls=object)
    assert stream.getvalue() == ""


def test_path_only_backend_refuses_load_stream() -> None:
    with pytest.raises(BackendError, match="_PathOnlyBackend does not support streams"):
        _PathOnlyBackend().loadStream(io.StringIO("{}"))
