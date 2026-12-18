"""A C `NULL` for the foreign calls that take one.

`Pointer` is non-nullable. Mojo 1.2 refused a comptime-literal address of 0,
and the repo built its NULLs from a RUNTIME zero instead. Mojo 1.3 checks that
too: `Pointer(unsafe_from_address=a)` aborts on a CPU when `a == 0` ("Use
Optional[Pointer] to model a null pointer"), at run time and in comptime
evaluation alike.

A C function that documents NULL as "none" or "use the default" still needs a
zero in the register. `null_pointer` makes one without the constructor: it
reads an `Int` zero AS a pointer, which is how the stdlib's own
`Optional[Pointer]._unsafe_nullable` produces one.

⚠ Only for values handed straight to C. A Mojo-side placeholder that nobody
dereferences (an unused field, a value set before first use) should not be
NULL: give it a non-zero dangling address, e.g.
`Pointer[T, O](unsafe_from_address=align_of[T]())`.
"""


@always_inline
def null_pointer[T: AnyType, O: Origin]() -> Pointer[T, O]:
    """A zero-address `Pointer`, for a C argument documented as nullable."""
    var zero = 0
    return Pointer(to=zero).unsafe_bitcast[Pointer[T, O]]()[]
