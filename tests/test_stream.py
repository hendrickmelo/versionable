"""Tests for versionable.save() and versionable.load() through a text stream."""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

try:
    import numpy as np
    import numpy.typing as npt

    _HAS_NUMPY = True
except ImportError:
    _HAS_NUMPY = False

import versionable
from versionable import Backend, BackendError, JsonBackend, Migration, Versionable
from versionable.errors import ConverterError, UpgradeRequiredError, VersionError

from .conftest import Inner, SimpleConfig, WithLiteral, WithNested

_TEXT_BACKENDS: list[tuple[type[Backend], str]] = [(JsonBackend, ".json")]
try:
    from versionable import TomlBackend

    _TEXT_BACKENDS.append((TomlBackend, ".toml"))
except ImportError:
    pass
try:
    from versionable import YamlBackend

    _TEXT_BACKENDS.append((YamlBackend, ".yaml"))
except ImportError:
    pass

text_backends = pytest.mark.parametrize(
    ("backend", "extension"), _TEXT_BACKENDS, ids=[b.__name__ for b, _ in _TEXT_BACKENDS]
)


@dataclass
class _Reading(Versionable, version=2, hash="a70249", name="StreamReading", register=False):
    name: str
    magnitude: float

    class Migrate:
        v1 = Migration().rename("value", "magnitude")


@dataclass
class _GatedReading(Versionable, version=2, hash="a70249", name="StreamGatedReading", register=False):
    name: str
    magnitude: float

    class Migrate:
        v1 = Migration().requiresUpgrade().rename("value", "magnitude")


if _HAS_NUMPY:

    @dataclass
    class _Capture(Versionable, version=1, hash="5c6c00", name="StreamCapture", register=False):
        label: str
        data: npt.NDArray[np.float64]


def _reading_v1_json(**envelope: Any) -> str:
    meta = {"object": "StreamReading", "version": 1, "hash": "4b7866", **envelope}
    return json.dumps({"__versionable__": meta, "name": "probe", "value": 9.81})


@text_backends
def test_round_trip(backend: type[Backend], extension: str) -> None:
    obj = SimpleConfig(name="probe", debug=True, retries=7)
    stream = io.StringIO()

    versionable.save(obj, stream, backend=backend)
    stream.seek(0)

    assert versionable.load(SimpleConfig, stream, backend=backend) == obj


@text_backends
def test_stream_output_equals_file_output(backend: type[Backend], extension: str, tmp_path: Path) -> None:
    obj = WithNested(name="probe", point=Inner(x=1.5, y=-2.0))
    path = tmp_path / f"out{extension}"
    versionable.save(obj, path)
    stream = io.StringIO()

    versionable.save(obj, stream, backend=backend)

    assert stream.getvalue() == path.read_text(encoding="utf-8")


@text_backends
def test_comment_defaults_equals_file_output(backend: type[Backend], extension: str, tmp_path: Path) -> None:
    obj = SimpleConfig(name="probe")
    path = tmp_path / f"out{extension}"
    versionable.save(obj, path, commentDefaults=True)
    stream = io.StringIO()

    versionable.save(obj, stream, backend=backend, commentDefaults=True)

    assert stream.getvalue() == path.read_text(encoding="utf-8")


@text_backends
def test_nested_versionable_round_trip(backend: type[Backend], extension: str) -> None:
    obj = WithNested(name="probe", point=Inner(x=1.5, y=-2.0))
    stream = io.StringIO()

    versionable.save(obj, stream, backend=backend)
    stream.seek(0)
    loaded = versionable.load(WithNested, stream, backend=backend)

    assert loaded == obj
    assert isinstance(loaded.point, Inner)


@pytest.mark.skipif(not _HAS_NUMPY, reason="numpy not installed")
@text_backends
def test_numpy_array_round_trip(backend: type[Backend], extension: str) -> None:
    obj = _Capture(label="burst", data=np.linspace(0.0, 1.0, 12).reshape(3, 4))
    stream = io.StringIO()

    versionable.save(obj, stream, backend=backend)
    stream.seek(0)
    loaded = versionable.load(_Capture, stream, backend=backend)

    assert loaded.label == "burst"
    assert loaded.data.dtype == np.float64
    np.testing.assert_array_equal(loaded.data, obj.data)


def test_older_version_migrates_on_load() -> None:
    loaded = versionable.load(_Reading, io.StringIO(_reading_v1_json()), backend=JsonBackend)

    assert loaded == _Reading(name="probe", magnitude=9.81)


def test_assume_version_applies_migrations() -> None:
    text = json.dumps({"__versionable__": {"object": "StreamReading"}, "name": "probe", "value": 9.81})

    loaded = versionable.load(_Reading, io.StringIO(text), backend=JsonBackend, assumeVersion=1)

    assert loaded == _Reading(name="probe", magnitude=9.81)


def test_missing_version_warns_with_stream_label(caplog: pytest.LogCaptureFixture) -> None:
    text = json.dumps({"name": "probe", "magnitude": 9.81})

    loaded = versionable.load(_Reading, io.StringIO(text), backend=JsonBackend)

    assert loaded == _Reading(name="probe", magnitude=9.81)
    assert "No version found in '<stream>'" in caplog.text


def test_newer_version_raises() -> None:
    with pytest.raises(VersionError, match="newer"):
        versionable.load(_Reading, io.StringIO(_reading_v1_json(version=3)), backend=JsonBackend)


def test_upgrade_in_place_gates_migration_as_for_a_file() -> None:
    text = _reading_v1_json(object="StreamGatedReading")

    with pytest.raises(UpgradeRequiredError):
        versionable.load(_GatedReading, io.StringIO(text), backend=JsonBackend)

    stream = io.StringIO(text)
    loaded = versionable.load(_GatedReading, stream, backend=JsonBackend, upgradeInPlace=True)

    assert loaded == _GatedReading(name="probe", magnitude=9.81)
    assert stream.getvalue() == text


def test_foreign_envelope_hash_loads_as_from_a_file(tmp_path: Path) -> None:
    """load() does not compare the stored hash with the class hash, for a file or a stream."""
    text = json.dumps(
        {"__versionable__": {"object": "SimpleConfig", "version": 1, "hash": "zzzzzz"}, "name": "probe", "retries": 9}
    )
    path = tmp_path / "foreign.json"
    path.write_text(text, encoding="utf-8")

    from_stream = versionable.load(SimpleConfig, io.StringIO(text), backend=JsonBackend)

    assert from_stream == versionable.load(SimpleConfig, path)
    assert from_stream == SimpleConfig(name="probe", retries=9)


def test_invalid_literal_raises() -> None:
    stream = io.StringIO()
    versionable.save(WithLiteral(name="probe", mode="slow"), stream, backend=JsonBackend)
    text = stream.getvalue().replace('"slow"', '"banana"')

    with pytest.raises(ConverterError, match="banana"):
        versionable.load(WithLiteral, io.StringIO(text), backend=JsonBackend)


def test_missing_required_field_names_stream() -> None:
    text = json.dumps({"__versionable__": {"object": "SimpleConfig", "version": 1, "hash": "ed3a90"}})

    with pytest.raises(BackendError, match="missing from '<stream>'"):
        versionable.load(SimpleConfig, io.StringIO(text), backend=JsonBackend)


def test_stream_requires_explicit_backend() -> None:
    stream = io.StringIO()

    with pytest.raises(BackendError, match="backend="):
        versionable.save(SimpleConfig(name="probe"), stream)
    with pytest.raises(BackendError, match="backend="):
        versionable.load(SimpleConfig, io.StringIO("{}"))

    assert stream.getvalue() == ""


def test_save_appends_at_current_position_and_leaves_stream_open() -> None:
    stream = io.StringIO()
    stream.write("prefix\n")

    versionable.save(SimpleConfig(name="probe"), stream, backend=JsonBackend)

    assert not stream.closed
    assert stream.tell() == len(stream.getvalue())
    assert stream.getvalue().startswith('prefix\n{\n  "__versionable__"')


def test_load_reads_from_current_position_and_leaves_stream_open() -> None:
    body = io.StringIO()
    versionable.save(SimpleConfig(name="probe"), body, backend=JsonBackend)
    stream = io.StringIO("prefix\n" + body.getvalue())
    stream.seek(len("prefix\n"))

    loaded = versionable.load(SimpleConfig, stream, backend=JsonBackend)

    assert loaded == SimpleConfig(name="probe")
    assert not stream.closed
    assert stream.tell() == len(stream.getvalue())


def test_text_file_object_round_trip(tmp_path: Path) -> None:
    obj = SimpleConfig(name="probe", retries=2)
    path = tmp_path / "column.txt"

    with path.open("w", encoding="utf-8") as writer:
        versionable.save(obj, writer, backend=JsonBackend)
        assert not writer.closed
    with path.open(encoding="utf-8") as reader:
        loaded = versionable.load(SimpleConfig, reader, backend=JsonBackend)
        assert not reader.closed

    assert loaded == obj


def test_binary_stream_raises_backend_error() -> None:
    raw = io.BytesIO()
    # Any: the stream hint rejects a binary stream; this exercises the runtime guard.
    stream: Any = raw

    with pytest.raises(BackendError, match="TextIOWrapper"):
        versionable.save(SimpleConfig(name="probe"), stream, backend=JsonBackend)
    assert raw.getvalue() == b""

    source: Any = io.BytesIO(b'{"name": "probe"}')
    with pytest.raises(BackendError, match="TextIOWrapper"):
        versionable.load(SimpleConfig, source, backend=JsonBackend)


def test_hdf5_backend_refuses_stream() -> None:
    pytest.importorskip("h5py")
    from versionable import Hdf5Backend

    stream = io.StringIO()
    with pytest.raises(BackendError, match="Hdf5Backend does not support streams; pass a file path"):
        versionable.save(SimpleConfig(name="probe"), stream, backend=Hdf5Backend)
    assert stream.getvalue() == ""

    with pytest.raises(BackendError, match="Hdf5Backend does not support streams; pass a file path"):
        versionable.load(SimpleConfig, io.StringIO("{}"), backend=Hdf5Backend)
