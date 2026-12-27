from __future__ import annotations

import typing

type NestedSequence[T] = T | typing.Sequence["NestedSequence[T]"]
type MaybeBlocked[T] = T | typing.Sequence[T]
type MaybeBlockedMatrix[T] = T | typing.Sequence[typing.Sequence[T]]


def as_list[T](obj: MaybeBlocked[T]) -> list[T]:
    """Return ``obj`` if it is a list (blocked), otherwise wrap it in a list of length one."""
    return obj if isinstance(obj, list) else [typing.cast(T, obj)]
