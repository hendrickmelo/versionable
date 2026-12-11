"""Schema hashes of numpy array fields stay the same across numpy versions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Any, Optional

import pytest

from versionable._base import Versionable
from versionable._hash import canonicalTypeName

np = pytest.importorskip("numpy")
npt = pytest.importorskip("numpy.typing")

# The canonical names numpy 2.4 gives; declared hashes in the wild depend on them.
_UINT8_ARRAY = "ndarray[tuple[typing.Any, Ellipsis], numpy.dtype[numpy.uint8]]"
_FLOAT32_ARRAY = "ndarray[tuple[typing.Any, Ellipsis], numpy.dtype[numpy.float32]]"


@pytest.mark.parametrize(
    ("tp", "expected"),
    [
        pytest.param(npt.NDArray[np.uint8], _UINT8_ARRAY, id="NDArray"),
        pytest.param(np.ndarray[tuple[Any, ...], np.dtype[np.uint8]], _UINT8_ARRAY, id="ndarray-subscripted"),
        pytest.param(
            npt.NDArray[Any], "ndarray[tuple[typing.Any, Ellipsis], numpy.dtype[typing.Any]]", id="NDArray-Any"
        ),
        pytest.param(
            np.ndarray[tuple[int], np.dtype[np.float64]],
            "ndarray[tuple[int], numpy.dtype[numpy.float64]]",
            id="ndarray-shape-typed",
        ),
        pytest.param(npt.NDArray, "ndarray[tuple[typing.Any, Ellipsis], numpy.dtype[~_ScalarT]]", id="NDArray-bare"),
        pytest.param(np.ndarray, "ndarray", id="ndarray-bare"),
        pytest.param(npt.NDArray[np.uint8] | None, f"Union[None, {_UINT8_ARRAY}]", id="optional-NDArray"),
        pytest.param(
            Optional[npt.NDArray[np.uint8]],  # noqa: UP045 — typing.Union is rebuilt differently from `X | None`
            f"Union[None, {_UINT8_ARRAY}]",
            id="typing-Optional-NDArray",
        ),
        pytest.param(Annotated[npt.NDArray[np.uint8], "metadata"], _UINT8_ARRAY, id="Annotated-NDArray"),
        pytest.param(list[npt.NDArray[np.float32]], f"list[{_FLOAT32_ARRAY}]", id="list-of-NDArray"),
        pytest.param(npt.ArrayLike, "ArrayLike", id="ArrayLike-not-an-array"),
        pytest.param(np.ndarray[Any, npt.DTypeLike], "ndarray[typing.Any, DTypeLike]", id="DTypeLike-in-ndarray"),
    ],
)
def test_array_canonical_name_matches_numpy_2_4(tp: Any, expected: str) -> None:
    assert canonicalTypeName(tp) == expected


def test_declared_hash_of_array_fields_holds() -> None:
    @dataclass
    class Recording(Versionable, version=1, hash="b67d26", register=False):
        samples: npt.NDArray[np.uint8]
        offsets: npt.NDArray[np.uint64] | None = None

    assert Recording(samples=np.zeros(3, dtype=np.uint8)).offsets is None
