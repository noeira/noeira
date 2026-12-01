"""One episode file in the layout the SynthICL reference trainer reads
(`references/synthicl/icil/data/pseudo_demo_dataset.py`; the contract is
the docstring of `examples/so101/icil_generate.mojo`).

    var f = EpisodeFile(path)                       # episode_<n>.h5, truncated
    var g = f.group("trajectory_0")
    write_array[DType.uint8](g, "images_front", [T, H, W, 3], ptr, deflate=4)
    write_array[DType.float32](g, "actions", [T, 7], ptr)
    close_group(g)

The trajectory store's own writer (`noeira/io/hdf5/writer.mojo`) makes flat,
growable, one-file-per-run columns; the trainer wants one file per task with
two GROUPS of fixed N-D arrays. Hence this module: the group calls libhdf5's
bindings lack, and a whole-array write.

⚠ An image array is chunked one frame per chunk and deflated; the masked
frames are mostly black and shrink several-fold. Small arrays are contiguous.
"""

from std.memory import Pointer

from noeira.io.hdf5 import _get_dylib_function, c_char, c_int, c_uint, lib, Ptr
from noeira.io.hdf5.h5_types import (
    H5F_ACC_TRUNC, H5P_DEFAULT, H5S_ALL, herr_t, hid_t, hsize_t,
)
from noeira.io.hdf5.h5d import h5d_close, h5d_create2, h5d_write
from noeira.io.hdf5.h5e import h5e_print_stack
from noeira.io.hdf5.h5f import h5f_close, h5f_create
from noeira.io.hdf5.h5native import native_type
from noeira.io.hdf5.h5p import (
    h5p_close, h5p_create, h5p_dataset_create_class, h5p_set_chunk,
    h5p_set_deflate, h5p_set_shuffle,
)
from noeira.io.hdf5.h5s import h5s_close, h5s_create_simple


def h5g_create2(loc_id: hid_t, var name: String) raises -> hid_t:
    """`H5Gcreate2(loc, name, lcpl, gcpl, gapl)` with default property lists."""
    return _get_dylib_function[
        lib,
        "H5Gcreate2",
        def(
            hid_t, Ptr[c_char, ImmOrigin(origin_of(name))], hid_t, hid_t, hid_t
        ) thin -> hid_t,
    ]()(loc_id, name.as_c_string_span().ptr(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT)


def h5g_close(group_id: hid_t) raises -> herr_t:
    return _get_dylib_function[lib, "H5Gclose", def(hid_t) thin -> herr_t]()(group_id)


struct EpisodeFile(Movable):
    var file_id: hid_t

    def __init__(out self, var path: String) raises:
        self.file_id = h5f_create(path^, H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT)
        if self.file_id < 0:
            raise Error("H5Fcreate failed")

    def __deinit__(deinit self):
        if self.file_id > 0:
            try:
                _ = h5f_close(self.file_id)
            except:
                pass

    def group(self, name: String) raises -> hid_t:
        var g = h5g_create2(self.file_id, name)
        if g < 0:
            raise Error("H5Gcreate2 failed for " + name)
        return g


def close_group(group_id: hid_t) raises:
    _ = h5g_close(group_id)


def write_array[
    dtype: DType
](
    loc: hid_t, name: String, ref dims: List[Int],
    buf: Pointer[Scalar[dtype], MutAnyOrigin], deflate: Int = 0,
) raises:
    """The whole array `name` of shape `dims` under `loc`, row-major from
    `buf`. `deflate` > 0: chunked along the first axis, shuffled, gzipped."""
    var rank = len(dims)
    var hd = List[hsize_t](length=rank, fill=hsize_t(0))
    for i in range(rank):
        hd[i] = hsize_t(dims[i])
    var space = h5s_create_simple(c_int(rank), hd.unsafe_ptr(), hd.unsafe_ptr())
    if space < 0:
        raise Error("H5Screate_simple failed for " + name)
    var dcpl = H5P_DEFAULT
    if deflate > 0:
        dcpl = h5p_create(h5p_dataset_create_class())
        var chunk = hd.copy()
        chunk[0] = hsize_t(1)
        _ = h5p_set_chunk(dcpl, c_int(rank), chunk.unsafe_ptr())
        _ = h5p_set_shuffle(dcpl)
        _ = h5p_set_deflate(dcpl, c_uint(deflate))
    var type_id = native_type[dtype]()
    var dset = h5d_create2(
        loc, name, type_id, space, H5P_DEFAULT, dcpl, H5P_DEFAULT
    )
    if dset < 0:
        h5e_print_stack(String("H5Dcreate2 ") + name)
        raise Error("H5Dcreate2 failed for " + name)
    var ret = h5d_write(
        dset, type_id, H5S_ALL, H5S_ALL, H5P_DEFAULT,
        buf.unsafe_bitcast[NoneType](),
    )
    if ret < 0:
        h5e_print_stack(String("H5Dwrite ") + name)
    _ = h5d_close(dset)
    _ = h5s_close(space)
    if deflate > 0:
        _ = h5p_close(dcpl)
    if ret < 0:
        raise Error("H5Dwrite failed for " + name)
