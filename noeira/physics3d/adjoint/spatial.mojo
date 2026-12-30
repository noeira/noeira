"""Spatial vectors: six scalars, the angular three then the linear three.

A MOTION (velocity, acceleration, a dof's axis) is `(w, v)`, `v` being the
velocity of the point of the body that is at the reference point. A FORCE is
`(n, f)`, `n` the moment about that point. Their pairing is the plain dot
product. The reference point is the centre of mass of the body's kinematic
tree, as in `scratch.cdof`.

Scalars and not a `SIMD[DTYPE, 6]`: the same functions are for the device,
where a width that is not a power of two does not compile on Metal, and where
its linker crashes on arithmetic with a literal lane (a `SIMD[DTYPE, 4]` with a
0 in the last): hence `V3` too.
"""

from max.gpu.memory import AddressSpace

comptime Ptr[DTYPE: DType] = Pointer[Scalar[DTYPE], MutAnyOrigin]

# The same, wherever it points: a kernel has its world in shared memory.
comptime AnyPtr[DTYPE: DType, AS: AddressSpace] = Pointer[
    Scalar[DTYPE], MutAnyOrigin, address_space=AS
]



struct V3[DTYPE: DType](ImplicitlyCopyable, Movable):
    """A plain vector."""

    comptime S = Scalar[Self.DTYPE]

    var x: Self.S
    var y: Self.S
    var z: Self.S

    @always_inline
    def __init__(out self, x: Self.S, y: Self.S, z: Self.S):
        self.x = x
        self.y = y
        self.z = z

    @always_inline
    def __init__(out self, all: Self.S):
        self.x = all
        self.y = all
        self.z = all

    @always_inline
    def __getitem__(self, i: Int) -> Self.S:
        return self.x if i == 0 else (self.y if i == 1 else self.z)

    @always_inline
    def __add__(self, o: Self) -> Self:
        return Self(self.x + o.x, self.y + o.y, self.z + o.z)

    @always_inline
    def __sub__(self, o: Self) -> Self:
        return Self(self.x - o.x, self.y - o.y, self.z - o.z)

    @always_inline
    def __neg__(self) -> Self:
        return Self(-self.x, -self.y, -self.z)

    @always_inline
    def __mul__(self, k: Self.S) -> Self:
        return Self(self.x * k, self.y * k, self.z * k)

    @always_inline
    def __truediv__(self, k: Self.S) -> Self:
        return Self(self.x / k, self.y / k, self.z / k)

    @always_inline
    def __iadd__(mut self, o: Self):
        self = self + o

    @always_inline
    def __isub__(mut self, o: Self):
        self = self - o


@always_inline
def dot3[DTYPE: DType](a: V3[DTYPE], b: V3[DTYPE]) -> Scalar[DTYPE]:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@always_inline
def cross3[DTYPE: DType](a: V3[DTYPE], b: V3[DTYPE]) -> V3[DTYPE]:
    return V3[DTYPE](
        a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


@fieldwise_init
struct Sp[DTYPE: DType](ImplicitlyCopyable, Movable):
    var a0: Scalar[Self.DTYPE]
    var a1: Scalar[Self.DTYPE]
    var a2: Scalar[Self.DTYPE]
    var l0: Scalar[Self.DTYPE]
    var l1: Scalar[Self.DTYPE]
    var l2: Scalar[Self.DTYPE]

    @staticmethod
    @always_inline
    def zero() -> Self:
        return Self(0, 0, 0, 0, 0, 0)

    @staticmethod
    @always_inline
    def load[AS: AddressSpace, //](p: AnyPtr[Self.DTYPE, AS], i: Int) -> Self:
        """The `i`-th vector of an array of them."""
        return Self(
            p[unsafe_offset=i * 6], p[unsafe_offset=i * 6 + 1],
            p[unsafe_offset=i * 6 + 2], p[unsafe_offset=i * 6 + 3],
            p[unsafe_offset=i * 6 + 4], p[unsafe_offset=i * 6 + 5],
        )

    @always_inline
    def store[AS: AddressSpace, //](self, p: AnyPtr[Self.DTYPE, AS], i: Int):
        p[unsafe_offset=i * 6] = self.a0
        p[unsafe_offset=i * 6 + 1] = self.a1
        p[unsafe_offset=i * 6 + 2] = self.a2
        p[unsafe_offset=i * 6 + 3] = self.l0
        p[unsafe_offset=i * 6 + 4] = self.l1
        p[unsafe_offset=i * 6 + 5] = self.l2

    @staticmethod
    @always_inline
    def force(t: V3[Self.DTYPE], f: V3[Self.DTYPE], x: V3[Self.DTYPE]) -> Self:
        """The force `f` at the point `x`, with the moment `t` about it."""
        var m = t + cross3(x, f)
        return Self(m[0], m[1], m[2], f[0], f[1], f[2])

    @always_inline
    def w(self) -> V3[Self.DTYPE]:
        return V3[Self.DTYPE](self.a0, self.a1, self.a2)

    @always_inline
    def at(self, x: V3[Self.DTYPE]) -> V3[Self.DTYPE]:
        """A motion's velocity at the point `x`."""
        return V3[Self.DTYPE](self.l0, self.l1, self.l2) + cross3(
            self.w(), x
        )

    @always_inline
    def __add__(self, o: Self) -> Self:
        return Self(
            self.a0 + o.a0, self.a1 + o.a1, self.a2 + o.a2,
            self.l0 + o.l0, self.l1 + o.l1, self.l2 + o.l2,
        )

    @always_inline
    def __sub__(self, o: Self) -> Self:
        return Self(
            self.a0 - o.a0, self.a1 - o.a1, self.a2 - o.a2,
            self.l0 - o.l0, self.l1 - o.l1, self.l2 - o.l2,
        )

    @always_inline
    def __mul__(self, k: Scalar[Self.DTYPE]) -> Self:
        return Self(
            self.a0 * k, self.a1 * k, self.a2 * k,
            self.l0 * k, self.l1 * k, self.l2 * k,
        )

    @always_inline
    def dot(self, o: Self) -> Scalar[Self.DTYPE]:
        return (
            self.a0 * o.a0 + self.a1 * o.a1 + self.a2 * o.a2
            + self.l0 * o.l0 + self.l1 * o.l1 + self.l2 * o.l2
        )

    @always_inline
    def cross_motion(self, m: Self) -> Self:
        """`self x m`: how the motion `m` changes when its body moves by
        `self`."""
        return Self(
            self.a1 * m.a2 - self.a2 * m.a1,
            self.a2 * m.a0 - self.a0 * m.a2,
            self.a0 * m.a1 - self.a1 * m.a0,
            (self.a1 * m.l2 - self.a2 * m.l1) + (self.l1 * m.a2 - self.l2 * m.a1),
            (self.a2 * m.l0 - self.a0 * m.l2) + (self.l2 * m.a0 - self.l0 * m.a2),
            (self.a0 * m.l1 - self.a1 * m.l0) + (self.l0 * m.a1 - self.l1 * m.a0),
        )

    @always_inline
    def cross_force(self, f: Self) -> Self:
        """`self x* f`, the same for a force:
        `self.cross_motion(m).dot(f) == -m.dot(self.cross_force(f))`."""
        return Self(
            (self.a1 * f.a2 - self.a2 * f.a1) + (self.l1 * f.l2 - self.l2 * f.l1),
            (self.a2 * f.a0 - self.a0 * f.a2) + (self.l2 * f.l0 - self.l0 * f.l2),
            (self.a0 * f.a1 - self.a1 * f.a0) + (self.l0 * f.l1 - self.l1 * f.l0),
            self.a1 * f.l2 - self.a2 * f.l1,
            self.a2 * f.l0 - self.a0 * f.l2,
            self.a0 * f.l1 - self.a1 * f.l0,
        )


@fieldwise_init
struct Inertia[DTYPE: DType](ImplicitlyCopyable, Movable):
    """A body's inertia about the reference point: the rotational block
    (xx, yy, zz, xy, xz, yz), mass times the offset of its centre of mass,
    and the mass (`rne._rne_cinert_body`'s ten numbers, in its order)."""

    var xx: Scalar[Self.DTYPE]
    var yy: Scalar[Self.DTYPE]
    var zz: Scalar[Self.DTYPE]
    var xy: Scalar[Self.DTYPE]
    var xz: Scalar[Self.DTYPE]
    var yz: Scalar[Self.DTYPE]
    var mx: Scalar[Self.DTYPE]
    var my: Scalar[Self.DTYPE]
    var mz: Scalar[Self.DTYPE]
    var m: Scalar[Self.DTYPE]

    @always_inline
    def times(self, s: Scalar[Self.DTYPE]) -> Self:
        """The same body, `s` times as dense."""
        return Self(
            self.xx * s, self.yy * s, self.zz * s, self.xy * s, self.xz * s,
            self.yz * s, self.mx * s, self.my * s, self.mz * s, self.m * s,
        )

    @always_inline
    def apply(self, v: Sp[Self.DTYPE]) -> Sp[Self.DTYPE]:
        """The momentum (a force vector) of the motion `v`."""
        return Sp[Self.DTYPE](
            self.xx * v.a0 + self.xy * v.a1 + self.xz * v.a2
            + (self.my * v.l2 - self.mz * v.l1),
            self.xy * v.a0 + self.yy * v.a1 + self.yz * v.a2
            + (self.mz * v.l0 - self.mx * v.l2),
            self.xz * v.a0 + self.yz * v.a1 + self.zz * v.a2
            + (self.mx * v.l1 - self.my * v.l0),
            self.m * v.l0 + (self.mz * v.a1 - self.my * v.a2),
            self.m * v.l1 + (self.mx * v.a2 - self.mz * v.a0),
            self.m * v.l2 + (self.my * v.a0 - self.mx * v.a1),
        )
