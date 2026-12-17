[//]: # (vim: set ft=markdown:)

# Save and Load Through a Text Stream

- **Created:** 2026-12-17 10:45 EST
- **Last updated:** 2026-12-17 11:40 EST
- **Status:** Implemented, uncommitted
- **Branch:** `feature/json-stream` (worktree: `versionable.worktrees/feature-json-stream/`), cut from `origin/main` at
  `3563f2c`

**Goal:** `versionable.save(obj, stream)` and `versionable.load(cls, stream)` work with `io.StringIO` or any text file
object, producing and consuming the same text as the file-path form. JSON, TOML and YAML support it.

## Current behaviour on `origin/main`

Checked against `3563f2c`. The brief matches, with two exceptions.

- `save()` and `load()` call `Path(path)` first; a stream raises `TypeError`.
- `Backend.save(fields, meta, path, *, cls, **kwargs)` and `Backend.load(path)` are path-only. `getBackend()` picks by
  extension unless `backend=` is passed.
- `JsonBackend`, `TomlBackend` and `YamlBackend` share one shape: build the text, then `path.write_text`;
  `path.read_text`, then parse.
- **`load()` does not compare the file's hash with the class's hash.** The envelope hash is read into `fileMeta` and
  never used. A JSON file whose envelope hash is edited to `"zzzzzz"` loads without error. The only load-time hash
  comparison is in HDF5 session resume (`_hdf5_session.py`). `HashMismatchError` is raised at class definition only.
- **`upgradeInPlace` never rewrites a file.** It only suppresses `UpgradeRequiredError` for migrations marked
  `.requiresUpgrade()`. No backend writes back on load.

## Decisions

Approved 2026-12-17.

| Question                | Proposal                                                                                 |
| ----------------------- | ---------------------------------------------------------------------------------------- |
| Backend for a stream    | `backend=` is required. Omitting it raises `BackendError`.                               |
| Binary streams          | Not accepted. Text streams only; a binary stream raises `BackendError`.                  |
| Backend interface       | Two optional methods on `Backend`: `saveStream` and `loadStream`, raising by default.    |
| Hash-mismatch test      | Parity test: a foreign envelope hash loads the same from a stream as from a file.        |
| `upgradeInPlace`        | Same meaning as for a file: permits `.requiresUpgrade()` migrations. Nothing is written. |
| `preload`/`metadataOnly`| Ignored for a stream, as they already are for JSON files.                                |
| Parameter name          | Stays `path`, so `path=` keyword callers keep working.                                   |
| `loadDynamic`           | Unchanged, path-only. It reads its source twice, which a stream cannot do unrewound.     |
| TOML and YAML streams   | Included, through a shared private `TextBackend` base class.                             |
| `dumps`/`loads`         | Not added. See [Follow-ups](#follow-ups).                                                |

### Backend for a stream

`save(obj, stream, backend=X)` calls `X().saveStream(...)`. Without `backend=` a stream raises `BackendError` naming
the argument; nothing is written. The stream's `name` is not used to guess a format.

### Binary streams

The use case is a JSON column, which is `str`. A caller with a binary stream wraps it:
`io.TextIOWrapper(raw, encoding="utf-8")`. The error message says so.

- Save: an `io.RawIOBase` or `io.BufferedIOBase` instance is refused before anything is written. A duck-typed writer
  that raises `TypeError` on `str` is reported as `BackendError`.
- Load: a `read()` that returns non-`str` is refused. `json.loads` would accept bytes, but accepting them on load and
  not on save is asymmetric.

### Backend interface

```python
class Backend(ABC):
    def saveStream(self, fields: dict[str, Any], meta: dict[str, Any], stream: TextWriter, *, cls: type, **kwargs: Any) -> None:
        raise BackendError(f"{type(self).__name__} does not support streams; pass a file path instead.")

    def loadStream(self, stream: TextReader) -> tuple[dict[str, Any], dict[str, Any]]:
        raise BackendError(f"{type(self).__name__} does not support streams; pass a file path instead.")
```

- Not abstract, so third-party backends registered with `registerBackend` keep working unmodified and never receive a
  stream in `save()`/`load()`.
- `Hdf5Backend` inherits the default, which is the required clear `BackendError`.
- Rejected: widening `path`. An existing backend would receive a stream and fail inside its own `Path` calls.
- Rejected: public `encode`/`decode` text hooks on `Backend`. HDF5 has no text form.

`TextWriter` and `TextReader` are `Protocol` classes in `_backend.py`, exported from `versionable`:

```python
class TextWriter(Protocol):
    def write(self, s: str, /) -> object: ...

class TextReader(Protocol):
    def read(self) -> str: ...
```

`io.StringIO` and the result of `open(..., "w")` satisfy them; `io.BytesIO` does not, so the type checker rejects
binary streams too.

`JsonBackend`, `TomlBackend` and `YamlBackend` derive from a private `TextBackend` (`_text_backend.py`). Each
implements `_encode(fields, meta, source, *, cls, **kwargs) -> str` and `_decode(text, source) -> (fields, meta)`.
`TextBackend` implements `save`, `load`, `saveStream` and `loadStream` over that pair, so file output and stream output
come from the same string. `source` is the path or `"<stream>"`, used in error messages. `commentDefaults` works for
streams unchanged.

### `upgradeInPlace`

The brief assumes it rewrites the file. It does not; it is a consent flag. Raising for a stream would make any stored
value behind a `.requiresUpgrade()` migration unloadable. Ignoring it would raise `UpgradeRequiredError` with no way to
proceed. Keeping its current meaning does neither.

## The hash-mismatch test

"A hash mismatch from a stream raises as it does from a file" cannot be written as stated, because a file does not
raise. The test pins parity instead: a stream and a file holding the same envelope with a foreign hash load to equal
objects. A load-time hash check would change file behaviour and need a rule for migrated data, whose stored hash is the
old one; it is not part of this change.

## Stream contract

- Save writes one `str` at the stream's current position. No flush, close or seek.
- Load calls `read()` once, from the current position to the end. No close or seek.
- The text written equals `Path("x.json").read_text(encoding="utf-8")` for the same object.

## Steps

One commit per step.

### 1. Stream types and `Backend` stream methods

- `_backend.py`: `TextWriter`, `TextReader`, `Backend.saveStream`, `Backend.loadStream`.
- `__init__.py`: export `TextWriter` and `TextReader`.
- `tests/test_backend_stream.py`: a path-only `Backend` subclass refuses both stream methods with `BackendError`.

### 2. `TextBackend` and the three text backends

- `_text_backend.py`: `TextBackend`, plus `writeText` and `readText`, which hold the binary-stream checks.
- `_json_backend.py`, `_toml_backend.py`, `_yaml_backend.py`: `save`/`load` replaced by `_encode`/`_decode`.
- `tests/test_text_backend.py`: round trip, stream text equal to file text, binary and closed streams refused, for each
  backend. Existing backend tests unchanged.

### 3. `save()` and `load()` accept streams

- `_api.py`: `path: str | Path | TextWriter` on `save`, `str | Path | TextReader` on `load`. A `str` or `os.PathLike`
  takes the existing branch; anything else takes the stream branch and requires `backend=`.
- Messages that interpolate `path` use `"<stream>"` for a stream.
- `tests/test_stream.py`:
    - round trip through `io.StringIO`, per text backend;
    - stream output equals file output for the same object, with and without `commentDefaults`;
    - a v1 payload in a stream migrates on load;
    - `assumeVersion`, a newer version and literal validation behave as for a file;
    - foreign envelope hash: stream and file load to equal objects;
    - nested `Versionable` fields round trip;
    - numpy array fields round trip (skipped without numpy);
    - `Hdf5Backend` refuses a stream on save and load with `BackendError` (skipped without h5py);
    - a stream without `backend=` raises `BackendError`;
    - `io.BytesIO` raises `BackendError` on save and load;
    - the stream is left open, and data before the write position is preserved;
    - `upgradeInPlace=True` permits a `.requiresUpgrade()` migration from a stream.

### 4. Docs

- `docs/backends.md`: a "Streams" section, a feature-table row, and a note in the HDF5 section.
- `README.md`: stream form in Quick Start.
- `docs/AGENT.md`: stream form, and the `upgradeInPlace` description corrected.
- `CHANGELOG.md`: entries under Unreleased.

## Follow-ups

- `dumps`/`loads`: trivial after this change. `dumps` is `save` into a `StringIO`; `loads` is `load` from one. Not added.
- `toDict`/`fromDict`: not trivial. `_decode` returns fields and envelope separately, and the migrate-and-construct
  half of `load()` would have to be lifted out of `_api.load` first.
- `loadDynamic` from a stream: needs `loadDynamic` to read once and hand the parsed data on.
- A load-time hash check for files and streams.
