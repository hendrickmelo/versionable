"""Tests for stream I/O at the text-backend level (JSON, TOML, YAML)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest

from versionable import BackendError, JsonBackend
from versionable._text_backend import TextBackend

from .conftest import SimpleConfig

_BACKENDS: list[type[TextBackend]] = [JsonBackend]
try:
    from versionable import TomlBackend

    _BACKENDS.append(TomlBackend)
except ImportError:
    pass
try:
    from versionable import YamlBackend

    _BACKENDS.append(YamlBackend)
except ImportError:
    pass

_META = {"name": "SimpleConfig", "version": 1, "hash": "ed3a90"}
_FIELDS = {"name": "probe", "debug": True, "retries": 5}


@pytest.fixture(params=_BACKENDS, ids=lambda b: b.__name__)
def backend(request: pytest.FixtureRequest) -> TextBackend:
    backend_cls: type[TextBackend] = request.param
    return backend_cls()


def test_stream_round_trip(backend: TextBackend) -> None:
    stream = io.StringIO()
    backend.saveStream(dict(_FIELDS), _META, stream, cls=SimpleConfig)
    stream.seek(0)

    fields, meta = backend.loadStream(stream)

    assert fields == _FIELDS
    assert meta == {"object": "SimpleConfig", "version": 1, "hash": "ed3a90"}


def test_stream_text_equals_file_text(backend: TextBackend, tmp_path: Path) -> None:
    path = tmp_path / "out.txt"
    backend.save(dict(_FIELDS), _META, path, cls=SimpleConfig)
    stream = io.StringIO()
    backend.saveStream(dict(_FIELDS), _META, stream, cls=SimpleConfig)

    assert stream.getvalue() == path.read_text(encoding="utf-8")


def test_save_stream_refuses_binary_stream(backend: TextBackend) -> None:
    raw = io.BytesIO()
    # Any: the stream hint rejects a binary stream; this exercises the runtime guard.
    stream: Any = raw
    with pytest.raises(BackendError, match="TextIOWrapper"):
        backend.saveStream(dict(_FIELDS), _META, stream, cls=SimpleConfig)
    assert raw.getvalue() == b""


def test_load_stream_refuses_binary_stream(backend: TextBackend) -> None:
    # Any: the stream hint rejects a binary stream; this exercises the runtime guard.
    stream: Any = io.BytesIO(b"{}")
    with pytest.raises(BackendError, match="TextIOWrapper"):
        backend.loadStream(stream)


def test_closed_stream_raises_backend_error(backend: TextBackend) -> None:
    stream = io.StringIO()
    stream.close()
    with pytest.raises(BackendError, match="Failed to write to stream"):
        backend.saveStream(dict(_FIELDS), _META, stream, cls=SimpleConfig)
    with pytest.raises(BackendError, match="Failed to read from stream"):
        backend.loadStream(stream)


def test_parse_error_names_stream() -> None:
    with pytest.raises(BackendError, match="Failed to read JSON from <stream>"):
        JsonBackend().loadStream(io.StringIO("{not json"))
