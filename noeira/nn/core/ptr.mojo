"""Ptr — `mptr` origin-erasure chokepoint (framework-agnostic).

Relocated out of the legacy `nn/core/module.mojo` (Phase 0 of the legacy-`nn`
removal — see `docs/STORAGE_NN_LEGACY_REMOVAL_SCOPE.md`). `mptr` is a raw GPU
pointer helper used by framework-agnostic shared infra (replay buffers, batched
envs, dataset loaders) — it has no dependency on the legacy `Module` trait, so it
lives here and survives the legacy framework deletion.

The codebase erases pointer origins to `MutAnyOrigin` constantly (the variadic-
TileTensor limitation is irreducible — see audit §B0). Before this helper that
meant ~800 inline copies of the verbose
    rebind[Pointer[Scalar[DT], MutAnyOrigin]](view.ptr)
drowning the actual math. `mptr` collapses each to `mptr(view.ptr)` (or
`mptr(view)` straight from a TileTensor). Dtype-generic, so it also absorbs the
bf16 AMP rebinds. The unsafe step now lives in ONE place.
"""

from max.gpu.memory import AddressSpace
from std.memory import Pointer
from layout import TileTensor

from ..constants import DT


@always_inline
def mptr[
    dt: DType, o: Origin
](p: Pointer[Scalar[dt], o]) -> Pointer[Scalar[dt], MutAnyOrigin]:
    """Erase a `Scalar[dt]` pointer's origin to `MutAnyOrigin`. Replaces
    the inline `rebind[Pointer[Scalar[dt], MutAnyOrigin]](p)` dance."""
    return rebind[Pointer[Scalar[dt], MutAnyOrigin]](p)


@always_inline
def mptr[
    dt: DType
](mut lst: List[Scalar[dt]]) -> Pointer[Scalar[dt], MutAnyOrigin]:
    """Erased base pointer of a host `List` — `mptr(buf)` instead of
    `buf.unsafe_ptr()`.

    As of the 2026-07 nightly `List.unsafe_ptr()` returns a *safe* pointer
    (`_safe=True`) with a tracked origin, which no longer binds to the
    `Pointer[..., MutAnyOrigin]` parameters that the replay buffers,
    batched envs, and kernel ABIs declare. `unsafe_bitcast` is the only
    documented way back to the unsafe form; this keeps that step in one place
    instead of spelling `.unsafe_bitcast[Scalar[dt]]().as_unsafe_any_origin()`
    at every call site."""
    return lst.unsafe_ptr().unsafe_bitcast[Scalar[dt]]().as_unsafe_any_origin()


@always_inline
def untracked[
    T: AnyType, o: Origin
](p: Pointer[T, o]) -> Pointer[T, MutUntrackedOrigin]:
    """Re-key a pointer's origin to `MutUntrackedOrigin` for storage in a
    struct field (AnyOrigin is banned in fields as of Mojo 1.0; the field owner
    manages the lifetime explicitly). Generic over the pointee `T` so it covers
    both `Scalar` data pointers and borrowed-Module / `env` pointers."""
    return rebind[Pointer[T, MutUntrackedOrigin]](p)


@always_inline
def mptr(
    t: TileTensor[
        dtype=DT,
        address_space=AddressSpace.generic,
        origin=MutAnyOrigin,
        ...,
    ],
) -> Pointer[Scalar[DT], MutAnyOrigin]:
    """Erased base pointer of a TileTensor view — `mptr(view)` instead of
    `rebind[...](view.ptr)`."""
    return rebind[Pointer[Scalar[DT], MutAnyOrigin]](t.unsafe_ptr())
