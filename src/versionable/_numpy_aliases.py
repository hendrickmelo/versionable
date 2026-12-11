"""Expansion of numpy's array type aliases.

numpy 2.5 defines ``numpy.typing.NDArray`` (and its shape type) as ``type`` statement
aliases, where earlier versions defined ``NDArray`` as a plain ``ndarray[...]`` generic
alias.  Expanding the aliases gives every numpy version the same field types, so schema
hashes and the converters that dispatch on ``typing.get_origin`` see ``numpy.ndarray``.
"""

from __future__ import annotations

import functools
import operator
import types
import typing
from typing import Any

# A bare ``NDArray`` leaves its scalar type open; numpy 2.4 named that type variable ``_ScalarT``
# where numpy 2.5 names it ``ScalarT``.  Expanding a bare alias with this one keeps the name.
_ScalarT = typing.TypeVar("_ScalarT")


def expandNumpyArrayAliases(tp: Any) -> Any:  # Any: type annotations have no common type
    """Return *tp* with numpy aliases of ndarray types replaced by the ndarray types they stand for.

    ``NDArray[np.uint8]`` becomes ``ndarray[tuple[Any, ...], dtype[np.uint8]]`` wherever it
    appears in *tp*, including inside unions, ``Annotated`` and containers.  Other numpy
    aliases, such as ``ArrayLike``, are left as they are outside an ndarray's arguments.
    """
    # Plain classes, such as int or a Versionable, hold no aliases
    if isinstance(tp, type):
        return tp

    aliasValue = _numpyAliasValue(tp)
    if aliasValue is not None and _isNdarray(typing.get_origin(aliasValue)):
        return _expandArrayArgs(aliasValue)

    origin = typing.get_origin(tp)
    if _isNdarray(origin):
        return _expandArrayArgs(tp)

    args = typing.get_args(tp)
    if origin is None or not args:
        return tp
    newArgs = tuple(expandNumpyArrayAliases(arg) for arg in args)
    if newArgs == args:
        return tp
    return _withArgs(tp, origin, newArgs)


def _expandArrayArgs(arrayType: Any) -> Any:  # Any: an ndarray generic alias
    """Expand the shape alias (numpy 2.5's ``_AnyShape``) and array aliases in an ndarray type's arguments."""
    args = typing.get_args(arrayType)
    newArgs = tuple(expandNumpyArrayAliases(_shapeAliasValue(arg) or arg) for arg in args)
    if newArgs == args:
        return arrayType
    return typing.get_origin(arrayType)[newArgs]


def _shapeAliasValue(tp: Any) -> Any | None:  # Any: type annotations have no common type
    """Return the tuple type that a numpy shape alias stands for, or None if *tp* is not one."""
    value = _numpyAliasValue(tp)
    return value if typing.get_origin(value) is tuple else None


def _numpyAliasValue(tp: Any) -> Any | None:  # Any: type annotations have no common type
    """Return the type that a numpy ``type`` statement alias, bare or subscripted, stands for.

    Returns None when *tp* is not an alias defined by numpy.
    """
    alias = typing.get_origin(tp) or tp
    if not isinstance(alias, typing.TypeAliasType) or (alias.__module__ or "").partition(".")[0] != "numpy":
        return None
    value = alias.__value__
    args = typing.get_args(tp) if alias is not tp else ()
    if not alias.__type_params__:
        return value
    if not args:
        args = (_ScalarT,) * len(alias.__type_params__)
    substitutions = dict(zip(alias.__type_params__, args, strict=True))
    return value[tuple(substitutions[param] for param in value.__parameters__)]


def _isNdarray(tp: Any) -> bool:  # Any: any annotation or typing origin
    """Return True if *tp* is ``numpy.ndarray``, without importing numpy."""
    return isinstance(tp, type) and tp.__module__ == "numpy" and tp.__qualname__ == "ndarray"


def _withArgs(tp: Any, origin: Any, args: tuple[Any, ...]) -> Any:  # Any: type annotations
    """Return the generic type *tp* rebuilt with *args* in place of its arguments."""
    if origin is typing.Annotated:
        return typing.Annotated[(args[0], *tp.__metadata__)]
    if origin is types.UnionType:
        return functools.reduce(operator.or_, args)
    if isinstance(tp, types.GenericAlias):
        return types.GenericAlias(origin, args)
    # typing.Union, typing.List and other typing-module generics
    return tp.copy_with(args)
