# x--------------------------------------------------------------------------x #
# | SDL3 Bindings in Mojo
# x--------------------------------------------------------------------------x #
# | Simple DirectMedia Layer
# | Copyright (C) 1997-2025 Sam Lantinga <slouken@libsdl.org>
# |
# | This software is provided 'as-is', without any express or implied
# | warranty.  In no event will the authors be held liable for any damages
# | arising from the use of this software.
# |
# | Permission is granted to anyone to use this software for any purpose,
# | including commercial applications, and to alter it and redistribute it
# | freely, subject to the following restrictions:
# |
# | 1. The origin of this software must not be misrepresented; you must not
# |    claim that you wrote the original software. If you use this software
# |    in a product, an acknowledgment in the product documentation would be
# |    appreciated but is not required.
# | 2. Altered source versions must be plainly marked as such, and must not be
# |    misrepresented as being the original software.
# | 3. This notice may not be removed or altered from any source distribution.
# x--------------------------------------------------------------------------x #

"""Surface.

SDL surfaces are buffers of pixels in system RAM. These are useful for
passing around and manipulating images that are not stored in GPU memory.

SDL_Surface makes serious efforts to manage images in various formats, and
provides a reasonable toolbox for transforming the data, including copying
between surfaces, filling rectangles in the image data, etc.

There is also a simple .bmp loader, SDL_LoadBMP(). SDL itself does not
provide loaders for various other file formats, but there are several
excellent external libraries that do, including its own satellite library,
SDL_image:

https://github.com/libsdl-org/SDL_image
"""

from . import _get_dylib_function, c_char, c_float, c_int, lib, Ptr
from .sdl_blendmode import BlendMode
from .sdl_error import get_error
from .sdl_iostream import IOStream
from .sdl_pixels import Colorspace, Palette, PixelFormat
from .sdl_properties import PropertiesID
from .sdl_rect import Rect


struct SurfaceFlags(Intable, TrivialRegisterPassable):
    """The flags on an SDL_Surface.

    These are generally considered read-only.

    Docs: https://wiki.libsdl.org/SDL3/SDL_SurfaceFlags.
    """

    var value: UInt32

    @always_inline
    def __init__(out self, value: UInt32):
        self.value = value

    @always_inline
    def __int__(self) -> Int:
        return Int(self.value)

    @always_inline
    def __or__(lhs, rhs: Self) -> Self:
        return Self(lhs.value | rhs.value)

    comptime SURFACE_PREALLOCATED = Self(0x00000001)
    """Surface uses preallocated pixel memory."""
    comptime SURFACE_LOCK_NEEDED = Self(0x00000002)
    """Surface needs to be locked to access pixels."""
    comptime SURFACE_LOCKED = Self(0x00000004)
    """Surface is currently locked."""
    comptime SURFACE_SIMD_ALIGNED = Self(0x00000008)
    """Surface uses pixel memory allocated with SDL_aligned_alloc()."""


struct ScaleMode(Indexer, Intable, TrivialRegisterPassable):
    """The scaling mode.

    Docs: https://wiki.libsdl.org/SDL3/SDL_ScaleMode.
    """

    var value: UInt32

    @always_inline
    def __init__(out self, value: UInt32):
        self.value = value

    @always_inline
    def __int__(self) -> Int:
        return Int(self.value)

    @always_inline
    def __eq__(lhs, rhs: Self) -> Bool:
        return lhs.value == rhs.value

    @always_inline("nodebug")
    def __mlir_index__(self) -> __mlir_type.index:
        return Int(self).__mlir_index__()

    comptime SCALEMODE_INVALID = Self(-1)
    comptime SCALEMODE_NEAREST = Self(0)
    """Nearest pixel sampling."""
    comptime SCALEMODE_LINEAR = Self(1)
    """Linear filtering."""


struct FlipMode(Indexer, Intable, TrivialRegisterPassable):
    """The flip mode.

    Docs: https://wiki.libsdl.org/SDL3/SDL_FlipMode.
    """

    var value: UInt32

    @always_inline
    def __init__(out self, value: UInt32):
        self.value = value

    @always_inline
    def __int__(self) -> Int:
        return Int(self.value)

    @always_inline
    def __eq__(lhs, rhs: Self) -> Bool:
        return lhs.value == rhs.value

    @always_inline("nodebug")
    def __mlir_index__(self) -> __mlir_type.index:
        return Int(self).__mlir_index__()

    comptime FLIP_NONE = Self(0)
    """Do not flip."""
    comptime FLIP_HORIZONTAL = Self(1)
    """Flip horizontally."""
    comptime FLIP_VERTICAL = Self(2)
    """Flip vertically."""


@fieldwise_init
struct Surface(ImplicitlyCopyable, Movable):
    """A collection of pixels used in software blitting.

    Pixels are arranged in memory in rows, with the top row first. Each row
    occupies an amount of memory given by the pitch (sometimes known as the row
    stride in non-SDL APIs).

    Within each row, pixels are arranged from left to right until the width is
    reached. Each pixel occupies a number of bits appropriate for its format,
    with most formats representing each pixel as one or more whole bytes (in
    some indexed formats, instead multiple pixels are packed into each byte),
    and a byte order given by the format. After encoding all pixels, any
    remaining bytes to reach the pitch are used as padding to reach a desired
    alignment, and have undefined contents.

    When a surface holds YUV format data, the planes are assumed to be
    contiguous without padding between them, e.g. a 32x32 surface in NV12
    format with a pitch of 32 would consist of 32x32 bytes of Y plane followed
    by 32x16 bytes of UV plane.

    When a surface holds MJPG format data, pixels points at the compressed JPEG
    image and pitch is the length of that data.

    Docs: https://wiki.libsdl.org/SDL3/SDL_Surface.
    """

    var flags: SurfaceFlags
    """The flags of the surface, read-only."""
    var format: PixelFormat
    """The format of the surface, read-only."""
    var w: c_int
    """The width of the surface, read-only."""
    var h: c_int
    """The height of the surface, read-only."""
    var pitch: c_int
    """The distance in bytes between rows of pixels, read-only."""
    var pixels: Ptr[NoneType, MutUntrackedOrigin]
    """A pointer to the pixels of the surface, the pixels are writeable if non-NULL."""

    var refcount: c_int
    """Application reference count, used when freeing surface."""

    var reserved: Ptr[NoneType, MutUntrackedOrigin]
    """Reserved for internal use."""


def create_surface(
    width: c_int,
    height: c_int,
    format: PixelFormat,
    out ret: Ptr[Surface, MutAnyOrigin],
) raises:
    """Allocate a new surface with a specific pixel format.

    The pixels of the new surface are initialized to zero.

    Args:
        width: The width of the surface.
        height: The height of the surface.
        format: The SDL_PixelFormat for the new surface's pixel format.

    Returns:
        The new SDL_Surface structure that is created or NULL on failure;
        call SDL_GetError() for more information.

    Safety:
        It is safe to call this function from any thread.

    Docs: https://wiki.libsdl.org/SDL3/SDL_CreateSurface.
    """

    ret = _get_dylib_function[
        lib,
        "SDL_CreateSurface",
        def(
            width: c_int, height: c_int, format: PixelFormat
        ) thin -> Ptr[Surface, MutAnyOrigin],
    ]()(width, height, format)
    if Int(ret) == 0:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def create_surface_from(
    width: c_int,
    height: c_int,
    format: PixelFormat,
    pixels: Ptr[NoneType, MutAnyOrigin],
    pitch: c_int,
    out ret: Ptr[Surface, MutAnyOrigin],
) raises:
    """Allocate a new surface with a specific pixel format and existing pixel
    data.

    No copy is made of the pixel data. Pixel data is not managed automatically;
    you must free the surface before you free the pixel data.

    Pitch is the offset in bytes from one row of pixels to the next, e.g.
    `width*4` for `SDL_PIXELFORMAT_RGBA8888`.

    You may pass NULL for pixels and 0 for pitch to create a surface that you
    will fill in with valid values later.

    Args:
        width: The width of the surface.
        height: The height of the surface.
        format: The SDL_PixelFormat for the new surface's pixel format.
        pixels: A pointer to existing pixel data.
        pitch: The number of bytes between each row, including padding.

    Returns:
        The new SDL_Surface structure that is created or NULL on failure;
        call SDL_GetError() for more information.

    Safety:
        It is safe to call this function from any thread.

    Docs: https://wiki.libsdl.org/SDL3/SDL_CreateSurfaceFrom.
    """

    ret = _get_dylib_function[
        lib,
        "SDL_CreateSurfaceFrom",
        def(
            width: c_int,
            height: c_int,
            format: PixelFormat,
            pixels: Ptr[NoneType, MutAnyOrigin],
            pitch: c_int,
        ) thin -> Ptr[Surface, MutAnyOrigin],
    ]()(width, height, format, pixels, pitch)
    if Int(ret) == 0:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def destroy_surface(surface: Ptr[Surface, MutAnyOrigin]) raises -> None:
    """Free a surface.

    It is safe to pass NULL to this function.

    Args:
        surface: The SDL_Surface to free.

    Safety:
        No other thread should be using the surface when it is freed.

    Docs: https://wiki.libsdl.org/SDL3/SDL_DestroySurface.
    """

    return _get_dylib_function[
        lib,
        "SDL_DestroySurface",
        def(surface: Ptr[Surface, MutAnyOrigin]) thin -> None,
    ]()(surface)


def get_surface_properties(
    surface: Ptr[Surface, MutAnyOrigin]
) raises -> PropertiesID:
    """Get the properties associated with a surface.

    The following properties are understood by SDL:

    - `SDL_PROP_SURFACE_SDR_WHITE_POINT_FLOAT`: for HDR10 and floating point
      surfaces, this defines the value of 100% diffuse white, with higher
      values being displayed in the High Dynamic Range headroom. This defaults
      to 203 for HDR10 surfaces and 1.0 for floating point surfaces.
    - `SDL_PROP_SURFACE_HDR_HEADROOM_FLOAT`: for HDR10 and floating point
      surfaces, this defines the maximum dynamic range used by the content, in
      terms of the SDR white point. This defaults to 0.0, which disables tone
      mapping.
    - `SDL_PROP_SURFACE_TONEMAP_OPERATOR_STRING`: the tone mapping operator
      used when compressing from a surface with high dynamic range to another
      with lower dynamic range. Currently this supports "chrome", which uses
      the same tone mapping that Chrome uses for HDR content, the form "*=N",
      where N is a floating point scale factor applied in linear space, and
      "none", which disables tone mapping. This defaults to "chrome".
    - `SDL_PROP_SURFACE_HOTSPOT_X_NUMBER`: the hotspot pixel offset from the
      left edge of the image, if this surface is being used as a cursor.
    - `SDL_PROP_SURFACE_HOTSPOT_Y_NUMBER`: the hotspot pixel offset from the
      top edge of the image, if this surface is being used as a cursor.

    Args:
        surface: The SDL_Surface structure to query.

    Returns:
        A valid property ID on success or 0 on failure; call
        SDL_GetError() for more information.

    Safety:
        It is safe to call this function from any thread.

    Docs: https://wiki.libsdl.org/SDL3/SDL_GetSurfaceProperties.
    """

    return _get_dylib_function[
        lib,
        "SDL_GetSurfaceProperties",
        def(surface: Ptr[Surface, MutAnyOrigin]) thin -> PropertiesID,
    ]()(surface)


def set_surface_colorspace(
    surface: Ptr[Surface, MutAnyOrigin], colorspace: Colorspace
) raises:
    """Set the colorspace used by a surface.

    Setting the colorspace doesn't change the pixels, only how they are
    interpreted in color operations.

    Args:
        surface: The SDL_Surface structure to update.
        colorspace: An SDL_Colorspace value describing the surface
                    colorspace.

    Raises:
        Raises on failure; call SDL_GetError() for more
        information.

    Safety:
        This function is not thread safe.

    Docs: https://wiki.libsdl.org/SDL3/SDL_SetSurfaceColorspace.
    """

    var ret = _get_dylib_function[
        lib,
        "SDL_SetSurfaceColorspace",
        def(
            surface: Ptr[Surface, MutAnyOrigin], colorspace: Colorspace
        ) thin -> Bool,
    ]()(surface, colorspace)
    if not ret:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def get_surface_colorspace(
    surface: Ptr[Surface, MutAnyOrigin]
) raises -> Colorspace:
    """Get the colorspace used by a surface.

    The colorspace defaults to SDL_COLORSPACE_SRGB_LINEAR for floating point
    formats, SDL_COLORSPACE_HDR10 for 10-bit formats, SDL_COLORSPACE_SRGB for
    other RGB surfaces and SDL_COLORSPACE_BT709_FULL for YUV textures.

    Args:
        surface: The SDL_Surface structure to query.

    Returns:
        The colorspace used by the surface, or SDL_COLORSPACE_UNKNOWN if
        the surface is NULL.

    Safety:
        This function is not thread safe.

    Docs: https://wiki.libsdl.org/SDL3/SDL_GetSurfaceColorspace.
    """

    return _get_dylib_function[
        lib,
        "SDL_GetSurfaceColorspace",
        def(surface: Ptr[Surface, MutAnyOrigin]) thin -> Colorspace,
    ]()(surface)


def create_surface_palette(
    surface: Ptr[Surface, MutAnyOrigin]
) raises -> Ptr[Palette, MutAnyOrigin]:
    """Create a palette and associate it with a surface.

    This function creates a palette compatible with the provided surface. The
    palette is then returned for you to modify, and the surface will
    automatically use the new palette in future operations. You do not need to
    destroy the returned palette, it will be freed when the reference count
    reaches 0, usually when the surface is destroyed.

    Bitmap surfaces (with format SDL_PIXELFORMAT_INDEX1LSB or
    SDL_PIXELFORMAT_INDEX1MSB) will have the palette initialized with 0 as
    white and 1 as black. Other surfaces will get a palette initialized with
    white in every entry.

    If this function is called for a surface that already has a palette, a new
    palette will be created to replace it.

    Args:
        surface: The SDL_Surface structure to update.

    Returns:
        A new SDL_Palette structure on success or NULL on failure (e.g. if
        the surface didn't have an index format); call SDL_GetError() for
        more information.

    Safety:
        This function is not thread safe.

    Docs: https://wiki.libsdl.org/SDL3/SDL_CreateSurfacePalette.
    """

    return _get_dylib_function[
        lib,
        "SDL_CreateSurfacePalette",
        def(
            surface: Ptr[Surface, MutAnyOrigin]
        ) thin -> Ptr[Palette, MutAnyOrigin],
    ]()(surface)


def set_surface_palette(
    surface: Ptr[Surface, MutAnyOrigin],
    palette: Ptr[Palette, MutAnyOrigin],
) raises:
    """Set the palette used by a surface.

    A single palette can be shared with many surfaces.

    Args:
        surface: The SDL_Surface structure to update.
        palette: The SDL_Palette structure to use.

    Raises:
        Raises on failure; call SDL_GetError() for more
        information.

    Safety:
        This function is not thread safe.

    Docs: https://wiki.libsdl.org/SDL3/SDL_SetSurfacePalette.
    """

    var ret = _get_dylib_function[
        lib,
        "SDL_SetSurfacePalette",
        def(
            surface: Ptr[Surface, MutAnyOrigin],
            palette: Ptr[Palette, MutAnyOrigin],
        ) thin -> Bool,
    ]()(surface, palette)
    if not ret:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def get_surface_palette(
    surface: Ptr[Surface, MutAnyOrigin]
) raises -> Ptr[Palette, MutAnyOrigin]:
    """Get the palette used by a surface.

    Args:
        surface: The SDL_Surface structure to query.

    Returns:
        A pointer to the palette used by the surface, or NULL if there is
        no palette used.

    Safety:
        It is safe to call this function from any thread.

    Docs: https://wiki.libsdl.org/SDL3/SDL_GetSurfacePalette.
    """

    return _get_dylib_function[
        lib,
        "SDL_GetSurfacePalette",
        def(surface: Ptr[Surface, MutAnyOrigin]) thin -> Ptr[Palette, MutAnyOrigin],
    ]()(surface)


def add_surface_alternate_image(
    surface: Ptr[Surface, MutAnyOrigin], image: Ptr[Surface, MutAnyOrigin]
) raises:
    """Add an alternate version of a surface.

    This function adds an alternate version of this surface, usually used for
    content with high DPI representations like cursors or icons. The size,
    format, and content do not need to match the original surface, and these
    alternate versions will not be updated when the original surface changes.

    This function adds a reference to the alternate version, so you should call
    SDL_DestroySurface() on the image after this call.

    Args:
        surface: The SDL_Surface structure to update.
        image: A pointer to an alternate SDL_Surface to associate with this
               surface.

    Raises:
        Raises on failure; call SDL_GetError() for more
        information.

    Safety:
        This function is not thread safe.

    Docs: https://wiki.libsdl.org/SDL3/SDL_AddSurfaceAlternateImage.
    """

    var ret = _get_dylib_function[
        lib,
        "SDL_AddSurfaceAlternateImage",
        def(
            surface: Ptr[Surface, MutAnyOrigin],
            image: Ptr[Surface, MutAnyOrigin],
        ) thin -> Bool,
    ]()(surface, image)
    if not ret:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def surface_has_alternate_images(
    surface: Ptr[Surface, MutAnyOrigin]
) raises -> Bool:
    """Return whether a surface has alternate versions available.

    Args:
        surface: The SDL_Surface structure to query.

    Returns:
        True if alternate versions are available or false otherwise.

    Safety:
        It is safe to call this function from any thread.

    Docs: https://wiki.libsdl.org/SDL3/SDL_SurfaceHasAlternateImages.
    """

    return _get_dylib_function[
        lib,
        "SDL_SurfaceHasAlternateImages",
        def(surface: Ptr[Surface, MutAnyOrigin]) thin -> Bool,
    ]()(surface)


def get_surface_images(
    surface: Ptr[Surface, MutAnyOrigin], count: Ptr[c_int, MutAnyOrigin]
) raises -> Ptr[Ptr[Surface, MutAnyOrigin], MutAnyOrigin]:
    """Get an array including all versions of a surface.

    This returns all versions of a surface, with the surface being queried as
    the first element in the returned array.

    Freeing the array of surfaces does not affect the surfaces in the array.
    They are still referenced by the surface being queried and will be cleaned
    up normally.

    Args:
        surface: The SDL_Surface structure to query.
        count: A pointer filled in with the number of surface pointers
               returned, may be NULL.

    Returns:
        A NULL terminated array of SDL_Surface pointers or NULL on
        failure; call SDL_GetError() for more information. This should be
        freed with SDL_free() when it is no longer needed.

    Safety:
        This function is not thread safe.

    Docs: https://wiki.libsdl.org/SDL3/SDL_GetSurfaceImages.
    """

    return _get_dylib_function[
        lib,
        "SDL_GetSurfaceImages",
        def(
            surface: Ptr[Surface, MutAnyOrigin],
            count: Ptr[c_int, MutAnyOrigin],
        ) thin -> Ptr[Ptr[Surface, MutAnyOrigin], MutAnyOrigin],
    ]()(surface, count)


def remove_surface_alternate_images(
    surface: Ptr[Surface, MutAnyOrigin]
) raises -> None:
    """Remove all alternate versions of a surface.

    This function removes a reference from all the alternative versions,
    destroying them if this is the last reference to them.

    Args:
        surface: The SDL_Surface structure to update.

    Safety:
        This function is not thread safe.

    Docs: https://wiki.libsdl.org/SDL3/SDL_RemoveSurfaceAlternateImages.
    """

    return _get_dylib_function[
        lib,
        "SDL_RemoveSurfaceAlternateImages",
        def(surface: Ptr[Surface, MutAnyOrigin]) thin -> None,
    ]()(surface)


def lock_surface(surface: Ptr[Surface, MutAnyOrigin]) raises:
    """Set up a surface for directly accessing the pixels.

    Between calls to SDL_LockSurface() / SDL_UnlockSurface(), you can write to
    and read from `surface->pixels`, using the pixel format stored in
    `surface->format`. Once you are done accessing the surface, you should use
    SDL_UnlockSurface() to release it.

    Not all surfaces require locking. If `SDL_MUSTLOCK(surface)` evaluates to
    0, then you can read and write to the surface at any time, and the pixel
    format of the surface will not change.

    Args:
        surface: The SDL_Surface structure to be locked.

    Raises:
        Raises on failure; call SDL_GetError() for more
        information.

    Safety:
        This function is not thread safe. The locking referred to by
        this function is making the pixels available for direct
        access, not thread-safe locking.

    Docs: https://wiki.libsdl.org/SDL3/SDL_LockSurface.
    """

    var ret = _get_dylib_function[
        lib,
        "SDL_LockSurface",
        def(surface: Ptr[Surface, MutAnyOrigin]) thin -> Bool,
    ]()(surface)
    if not ret:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def unlock_surface(surface: Ptr[Surface, MutAnyOrigin]) raises -> None:
    """Release a surface after directly accessing the pixels.

    Args:
        surface: The SDL_Surface structure to be unlocked.

    Safety:
        This function is not thread safe. The locking referred to by
        this function is making the pixels available for direct
        access, not thread-safe locking.

    Docs: https://wiki.libsdl.org/SDL3/SDL_UnlockSurface.
    """

    return _get_dylib_function[
        lib,
        "SDL_UnlockSurface",
        def(surface: Ptr[Surface, MutAnyOrigin]) thin -> None,
    ]()(surface)


def load_bmp_io(
    src: Ptr[IOStream, MutAnyOrigin],
    closeio: Bool,
    out ret: Ptr[Surface, MutAnyOrigin],
) raises:
    """Load a BMP image from a seekable SDL data stream.

    The new surface should be freed with SDL_DestroySurface(). Not doing so
    will result in a memory leak.

    Args:
        src: The data stream for the surface.
        closeio: If true, calls SDL_CloseIO() on `src` before returning, even
                 in the case of an error.

    Returns:
        A pointer to a new SDL_Surface structure or NULL on failure; call
        SDL_GetError() for more information.

    Safety:
        It is safe to call this function from any thread.

    Docs: https://wiki.libsdl.org/SDL3/SDL_LoadBMP_IO.
    """

    ret = _get_dylib_function[
        lib,
        "SDL_LoadBMP_IO",
        def(
            src: Ptr[IOStream, MutAnyOrigin], closeio: Bool
        ) thin -> Ptr[Surface, MutAnyOrigin],
    ]()(src, closeio)
    if Int(ret) == 0:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def load_bmp(var file: String, out ret: Ptr[Surface, MutAnyOrigin]) raises:
    """Load a BMP image from a file.

    The new surface should be freed with SDL_DestroySurface(). Not doing so
    will result in a memory leak.

    Args:
        file: The BMP file to load.

    Returns:
        A pointer to a new SDL_Surface structure or NULL on failure; call
        SDL_GetError() for more information.

    Safety:
        It is safe to call this function from any thread.

    Docs: https://wiki.libsdl.org/SDL3/SDL_LoadBMP.
    """

    ret = _get_dylib_function[
        lib,
        "SDL_LoadBMP",
        def(Ptr[c_char, ImmAnyOrigin]) thin -> Ptr[Surface, MutAnyOrigin],
    ]()(file.as_c_string_span().ptr())
    if Int(ret) == 0:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def save_bmp_io(
    surface: Ptr[Surface, MutAnyOrigin],
    dst: Ptr[IOStream, MutAnyOrigin],
    closeio: Bool,
) raises:
    """Save a surface to a seekable SDL data stream in BMP format.

    Surfaces with a 24-bit, 32-bit and paletted 8-bit format get saved in the
    BMP directly. Other RGB formats with 8-bit or higher get converted to a
    24-bit surface or, if they have an alpha mask or a colorkey, to a 32-bit
    surface before they are saved. YUV and paletted 1-bit and 4-bit formats are
    not supported.

    Args:
        surface: The SDL_Surface structure containing the image to be saved.
        dst: A data stream to save to.
        closeio: If true, calls SDL_CloseIO() on `dst` before returning, even
                 in the case of an error.

    Raises:
        Raises on failure; call SDL_GetError() for more
        information.

    Safety:
        This function is not thread safe.

    Docs: https://wiki.libsdl.org/SDL3/SDL_SaveBMP_IO.
    """

    var ret = _get_dylib_function[
        lib,
        "SDL_SaveBMP_IO",
        def(
            surface: Ptr[Surface, MutAnyOrigin],
            dst: Ptr[IOStream, MutAnyOrigin],
            closeio: Bool,
        ) thin -> Bool,
    ]()(surface, dst, closeio)
    if not ret:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def save_bmp(surface: Ptr[Surface, MutAnyOrigin], var file: String) raises:
    """Save a surface to a file.

    Surfaces with a 24-bit, 32-bit and paletted 8-bit format get saved in the
    BMP directly. Other RGB formats with 8-bit or higher get converted to a
    24-bit surface or, if they have an alpha mask or a colorkey, to a 32-bit
    surface before they are saved. YUV and paletted 1-bit and 4-bit formats are
    not supported.

    Args:
        surface: The SDL_Surface structure containing the image to be saved.
        file: A file to save to.

    Raises:
        Raises on failure; call SDL_GetError() for more
        information.

    Safety:
        This function is not thread safe.

    Docs: https://wiki.libsdl.org/SDL3/SDL_SaveBMP.
    """

    var ret = _get_dylib_function[
        lib,
        "SDL_SaveBMP",
        def(
            Ptr[Surface, MutAnyOrigin],
            Ptr[c_char, ImmAnyOrigin],
        ) thin -> Bool,
    ]()(surface, file.as_c_string_span().ptr())
    if not ret:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def set_surface_rle(surface: Ptr[Surface, MutAnyOrigin], enabled: Bool) raises:
    """Set the RLE acceleration hint for a surface.

    If RLE is enabled, color key and alpha blending blits are much faster, but
    the surface must be locked before directly accessing the pixels.

    Args:
        surface: The SDL_Surface structure to optimize.
        enabled: True to enable RLE acceleration, false to disable it.

    Raises:
        Raises on failure; call SDL_GetError() for more
        information.

    Safety:
        This function is not thread safe.

    Docs: https://wiki.libsdl.org/SDL3/SDL_SetSurfaceRLE.
    """

    var ret = _get_dylib_function[
        lib,
        "SDL_SetSurfaceRLE",
        def(surface: Ptr[Surface, MutAnyOrigin], enabled: Bool) thin -> Bool,
    ]()(surface, enabled)
    if not ret:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def surface_has_rle(surface: Ptr[Surface, MutAnyOrigin]) raises -> Bool:
    """Returns whether the surface is RLE enabled.

    It is safe to pass a NULL `surface` here; it will return false.

    Args:
        surface: The SDL_Surface structure to query.

    Returns:
        True if the surface is RLE enabled, false otherwise.

    Safety:
        It is safe to call this function from any thread.

    Docs: https://wiki.libsdl.org/SDL3/SDL_SurfaceHasRLE.
    """

    return _get_dylib_function[
        lib,
        "SDL_SurfaceHasRLE",
        def(surface: Ptr[Surface, MutAnyOrigin]) thin -> Bool,
    ]()(surface)


def set_surface_color_key(
    surface: Ptr[Surface, MutAnyOrigin], enabled: Bool, key: UInt32
) raises:
    """Set the color key (transparent pixel) in a surface.

    The color key defines a pixel value that will be treated as transparent in
    a blit. For example, one can use this to specify that cyan pixels should be
    considered transparent, and therefore not rendered.

    It is a pixel of the format used by the surface, as generated by
    SDL_MapRGB().

    Args:
        surface: The SDL_Surface structure to update.
        enabled: True to enable color key, false to disable color key.
        key: The transparent pixel.

    Raises:
        Raises on failure; call SDL_GetError() for more
        information.

    Safety:
        This function is not thread safe.

    Docs: https://wiki.libsdl.org/SDL3/SDL_SetSurfaceColorKey.
    """

    var ret = _get_dylib_function[
        lib,
        "SDL_SetSurfaceColorKey",
        def(
            surface: Ptr[Surface, MutAnyOrigin], enabled: Bool, key: UInt32
        ) thin -> Bool,
    ]()(surface, enabled, key)
    if not ret:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def surface_has_color_key(surface: Ptr[Surface, MutAnyOrigin]) raises -> Bool:
    """Returns whether the surface has a color key.

    It is safe to pass a NULL `surface` here; it will return false.

    Args:
        surface: The SDL_Surface structure to query.

    Returns:
        True if the surface has a color key, false otherwise.

    Safety:
        It is safe to call this function from any thread.

    Docs: https://wiki.libsdl.org/SDL3/SDL_SurfaceHasColorKey.
    """

    return _get_dylib_function[
        lib,
        "SDL_SurfaceHasColorKey",
        def(surface: Ptr[Surface, MutAnyOrigin]) thin -> Bool,
    ]()(surface)


def get_surface_color_key(
    surface: Ptr[Surface, MutAnyOrigin], key: Ptr[UInt32, MutAnyOrigin]
) raises:
    """Get the color key (transparent pixel) for a surface.

    The color key is a pixel of the format used by the surface, as generated by
    SDL_MapRGB().

    If the surface doesn't have color key enabled this function returns false.

    Args:
        surface: The SDL_Surface structure to query.
        key: A pointer filled in with the transparent pixel.

    Raises:
        Raises on failure; call SDL_GetError() for more
        information.

    Safety:
        It is safe to call this function from any thread.

    Docs: https://wiki.libsdl.org/SDL3/SDL_GetSurfaceColorKey.
    """

    var ret = _get_dylib_function[
        lib,
        "SDL_GetSurfaceColorKey",
        def(
            surface: Ptr[Surface, MutAnyOrigin],
            key: Ptr[UInt32, MutAnyOrigin],
        ) thin -> Bool,
    ]()(surface, key)
    if not ret:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def set_surface_color_mod(
    surface: Ptr[Surface, MutAnyOrigin], r: UInt8, g: UInt8, b: UInt8
) raises:
    """Set an additional color value multiplied into blit operations.

    When this surface is blitted, during the blit operation each source color
    channel is modulated by the appropriate color value according to the
    following formula:

    `srcC = srcC * (color / 255)`

    Args:
        surface: The SDL_Surface structure to update.
        r: The red color value multiplied into blit operations.
        g: The green color value multiplied into blit operations.
        b: The blue color value multiplied into blit operations.

    Raises:
        Raises on failure; call SDL_GetError() for more
        information.

    Safety:
        This function is not thread safe.

    Docs: https://wiki.libsdl.org/SDL3/SDL_SetSurfaceColorMod.
    """

    var ret = _get_dylib_function[
        lib,
        "SDL_SetSurfaceColorMod",
        def(
            surface: Ptr[Surface, MutAnyOrigin], r: UInt8, g: UInt8, b: UInt8
        ) thin -> Bool,
    ]()(surface, r, g, b)
    if not ret:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def get_surface_color_mod(
    surface: Ptr[Surface, MutAnyOrigin],
    r: Ptr[UInt8, MutAnyOrigin],
    g: Ptr[UInt8, MutAnyOrigin],
    b: Ptr[UInt8, MutAnyOrigin],
) raises:
    """Get the additional color value multiplied into blit operations.

    Args:
        surface: The SDL_Surface structure to query.
        r: A pointer filled in with the current red color value.
        g: A pointer filled in with the current green color value.
        b: A pointer filled in with the current blue color value.

    Raises:
        Raises on failure; call SDL_GetError() for more
        information.

    Safety:
        This function is not thread safe.

    Docs: https://wiki.libsdl.org/SDL3/SDL_GetSurfaceColorMod.
    """

    var ret = _get_dylib_function[
        lib,
        "SDL_GetSurfaceColorMod",
        def(
            surface: Ptr[Surface, MutAnyOrigin],
            r: Ptr[UInt8, MutAnyOrigin],
            g: Ptr[UInt8, MutAnyOrigin],
            b: Ptr[UInt8, MutAnyOrigin],
        ) thin -> Bool,
    ]()(surface, r, g, b)
    if not ret:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def set_surface_alpha_mod(
    surface: Ptr[Surface, MutAnyOrigin], alpha: UInt8
) raises:
    """Set an additional alpha value used in blit operations.

    When this surface is blitted, during the blit operation the source alpha
    value is modulated by this alpha value according to the following formula:

    `srcA = srcA * (alpha / 255)`

    Args:
        surface: The SDL_Surface structure to update.
        alpha: The alpha value multiplied into blit operations.

    Raises:
        Raises on failure; call SDL_GetError() for more
        information.

    Safety:
        This function is not thread safe.

    Docs: https://wiki.libsdl.org/SDL3/SDL_SetSurfaceAlphaMod.
    """

    var ret = _get_dylib_function[
        lib,
        "SDL_SetSurfaceAlphaMod",
        def(surface: Ptr[Surface, MutAnyOrigin], alpha: UInt8) thin -> Bool,
    ]()(surface, alpha)
    if not ret:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def get_surface_alpha_mod(
    surface: Ptr[Surface, MutAnyOrigin], alpha: Ptr[UInt8, MutAnyOrigin]
) raises:
    """Get the additional alpha value used in blit operations.

    Args:
        surface: The SDL_Surface structure to query.
        alpha: A pointer filled in with the current alpha value.

    Raises:
        Raises on failure; call SDL_GetError() for more
        information.

    Safety:
        It is safe to call this function from any thread.

    Docs: https://wiki.libsdl.org/SDL3/SDL_GetSurfaceAlphaMod.
    """

    var ret = _get_dylib_function[
        lib,
        "SDL_GetSurfaceAlphaMod",
        def(
            surface: Ptr[Surface, MutAnyOrigin],
            alpha: Ptr[UInt8, MutAnyOrigin],
        ) thin -> Bool,
    ]()(surface, alpha)
    if not ret:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def set_surface_blend_mode(
    surface: Ptr[Surface, MutAnyOrigin], blend_mode: BlendMode
) raises:
    """Set the blend mode used for blit operations.

    To copy a surface to another surface (or texture) without blending with the
    existing data, the blendmode of the SOURCE surface should be set to
    `SDL_BLENDMODE_NONE`.

    Args:
        surface: The SDL_Surface structure to update.
        blend_mode: The SDL_BlendMode to use for blit blending.

    Raises:
        Raises on failure; call SDL_GetError() for more
        information.

    Safety:
        This function is not thread safe.

    Docs: https://wiki.libsdl.org/SDL3/SDL_SetSurfaceBlendMode.
    """

    var ret = _get_dylib_function[
        lib,
        "SDL_SetSurfaceBlendMode",
        def(surface: Ptr[Surface, MutAnyOrigin], blend_mode: BlendMode) thin -> Bool,
    ]()(surface, blend_mode)
    if not ret:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def get_surface_blend_mode(
    surface: Ptr[Surface, MutAnyOrigin],
    blend_mode: Ptr[BlendMode, MutAnyOrigin],
) raises:
    """Get the blend mode used for blit operations.

    Args:
        surface: The SDL_Surface structure to query.
        blend_mode: A pointer filled in with the current SDL_BlendMode.

    Raises:
        Raises on failure; call SDL_GetError() for more
        information.

    Safety:
        It is safe to call this function from any thread.

    Docs: https://wiki.libsdl.org/SDL3/SDL_GetSurfaceBlendMode.
    """

    var ret = _get_dylib_function[
        lib,
        "SDL_GetSurfaceBlendMode",
        def(
            surface: Ptr[Surface, MutAnyOrigin],
            blend_mode: Ptr[BlendMode, MutAnyOrigin],
        ) thin -> Bool,
    ]()(surface, blend_mode)
    if not ret:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def set_surface_clip_rect(
    surface: Ptr[Surface, MutAnyOrigin], rect: Ptr[Rect, ImmAnyOrigin]
) raises -> Bool:
    """Set the clipping rectangle for a surface.

    When `surface` is the destination of a blit, only the area within the clip
    rectangle is drawn into.

    Note that blits are automatically clipped to the edges of the source and
    destination surfaces.

    Args:
        surface: The SDL_Surface structure to be clipped.
        rect: The SDL_Rect structure representing the clipping rectangle, or
              NULL to disable clipping.

    Returns:
        True if the rectangle intersects the surface, otherwise false and
        blits will be completely clipped.

    Safety:
        This function is not thread safe.

    Docs: https://wiki.libsdl.org/SDL3/SDL_SetSurfaceClipRect.
    """

    return _get_dylib_function[
        lib,
        "SDL_SetSurfaceClipRect",
        def(
            surface: Ptr[Surface, MutAnyOrigin],
            rect: Ptr[Rect, ImmAnyOrigin],
        ) thin -> Bool,
    ]()(surface, rect)


def get_surface_clip_rect(
    surface: Ptr[Surface, MutAnyOrigin], rect: Ptr[Rect, MutAnyOrigin]
) raises:
    """Get the clipping rectangle for a surface.

    When `surface` is the destination of a blit, only the area within the clip
    rectangle is drawn into.

    Args:
        surface: The SDL_Surface structure representing the surface to be
                 clipped.
        rect: An SDL_Rect structure filled in with the clipping rectangle for
              the surface.

    Raises:
        Raises on failure; call SDL_GetError() for more
        information.

    Safety:
        This function is not thread safe.

    Docs: https://wiki.libsdl.org/SDL3/SDL_GetSurfaceClipRect.
    """

    var ret = _get_dylib_function[
        lib,
        "SDL_GetSurfaceClipRect",
        def(
            surface: Ptr[Surface, MutAnyOrigin],
            rect: Ptr[Rect, MutAnyOrigin],
        ) thin -> Bool,
    ]()(surface, rect)
    if not ret:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def flip_surface(surface: Ptr[Surface, MutAnyOrigin], flip: FlipMode) raises:
    """Flip a surface vertically or horizontally.

    Args:
        surface: The surface to flip.
        flip: The direction to flip.

    Raises:
        Raises on failure; call SDL_GetError() for more
        information.

    Safety:
        This function is not thread safe.

    Docs: https://wiki.libsdl.org/SDL3/SDL_FlipSurface.
    """

    var ret = _get_dylib_function[
        lib,
        "SDL_FlipSurface",
        def(surface: Ptr[Surface, MutAnyOrigin], flip: FlipMode) thin -> Bool,
    ]()(surface, flip)
    if not ret:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def duplicate_surface(
    surface: Ptr[Surface, MutAnyOrigin],
    out ret: Ptr[Surface, MutAnyOrigin],
) raises:
    """Creates a new surface identical to the existing surface.

    If the original surface has alternate images, the new surface will have a
    reference to them as well.

    The returned surface should be freed with SDL_DestroySurface().

    Args:
        surface: The surface to duplicate.

    Returns:
        A copy of the surface or NULL on failure; call SDL_GetError() for
        more information.

    Safety:
        This function is not thread safe.

    Docs: https://wiki.libsdl.org/SDL3/SDL_DuplicateSurface.
    """

    ret = _get_dylib_function[
        lib,
        "SDL_DuplicateSurface",
        def(surface: Ptr[Surface, MutAnyOrigin]) thin -> Ptr[Surface, MutAnyOrigin],
    ]()(surface)
    if Int(ret) == 0:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def scale_surface(
    surface: Ptr[Surface, MutAnyOrigin],
    width: c_int,
    height: c_int,
    scale_mode: ScaleMode,
    out ret: Ptr[Surface, MutAnyOrigin],
) raises:
    """Creates a new surface identical to the existing surface, scaled to the
    desired size.

    The returned surface should be freed with SDL_DestroySurface().

    Args:
        surface: The surface to duplicate and scale.
        width: The width of the new surface.
        height: The height of the new surface.
        scale_mode: The SDL_ScaleMode to be used.

    Returns:
        A copy of the surface or NULL on failure; call SDL_GetError() for
        more information.

    Safety:
        This function is not thread safe.

    Docs: https://wiki.libsdl.org/SDL3/SDL_ScaleSurface.
    """

    ret = _get_dylib_function[
        lib,
        "SDL_ScaleSurface",
        def(
            surface: Ptr[Surface, MutAnyOrigin],
            width: c_int,
            height: c_int,
            scale_mode: ScaleMode,
        ) thin -> Ptr[Surface, MutAnyOrigin],
    ]()(surface, width, height, scale_mode)
    if Int(ret) == 0:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def convert_surface(
    surface: Ptr[Surface, MutAnyOrigin],
    format: PixelFormat,
    out ret: Ptr[Surface, MutAnyOrigin],
) raises:
    """Copy an existing surface to a new surface of the specified format.

    This function is used to optimize images for faster *repeat* blitting. This
    is accomplished by converting the original and storing the result as a new
    surface. The new, optimized surface can then be used as the source for
    future blits, making them faster.

    If you are converting to an indexed surface and want to map colors to a
    palette, you can use SDL_ConvertSurfaceAndColorspace() instead.

    If the original surface has alternate images, the new surface will have a
    reference to them as well.

    Args:
        surface: The existing SDL_Surface structure to convert.
        format: The new pixel format.

    Returns:
        The new SDL_Surface structure that is created or NULL on failure;
        call SDL_GetError() for more information.

    Safety:
        This function is not thread safe.

    Docs: https://wiki.libsdl.org/SDL3/SDL_ConvertSurface.
    """

    ret = _get_dylib_function[
        lib,
        "SDL_ConvertSurface",
        def(
            surface: Ptr[Surface, MutAnyOrigin], format: PixelFormat
        ) thin -> Ptr[Surface, MutAnyOrigin],
    ]()(surface, format)
    if Int(ret) == 0:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def convert_surface_and_colorspace(
    surface: Ptr[Surface, MutAnyOrigin],
    format: PixelFormat,
    palette: Ptr[Palette, MutAnyOrigin],
    colorspace: Colorspace,
    props: PropertiesID,
    out ret: Ptr[Surface, MutAnyOrigin],
) raises:
    """Copy an existing surface to a new surface of the specified format and
    colorspace.

    This function converts an existing surface to a new format and colorspace
    and returns the new surface. This will perform any pixel format and
    colorspace conversion needed.

    If the original surface has alternate images, the new surface will have a
    reference to them as well.

    Args:
        surface: The existing SDL_Surface structure to convert.
        format: The new pixel format.
        palette: An optional palette to use for indexed formats, may be NULL.
        colorspace: The new colorspace.
        props: An SDL_PropertiesID with additional color properties, or 0.

    Returns:
        The new SDL_Surface structure that is created or NULL on failure;
        call SDL_GetError() for more information.

    Safety:
        This function is not thread safe.

    Docs: https://wiki.libsdl.org/SDL3/SDL_ConvertSurfaceAndColorspace.
    """

    ret = _get_dylib_function[
        lib,
        "SDL_ConvertSurfaceAndColorspace",
        def(
            surface: Ptr[Surface, MutAnyOrigin],
            format: PixelFormat,
            palette: Ptr[Palette, MutAnyOrigin],
            colorspace: Colorspace,
            props: PropertiesID,
        ) thin -> Ptr[Surface, MutAnyOrigin],
    ]()(surface, format, palette, colorspace, props)
    if Int(ret) == 0:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def convert_pixels(
    width: c_int,
    height: c_int,
    src_format: PixelFormat,
    src: Ptr[NoneType, ImmAnyOrigin],
    src_pitch: c_int,
    dst_format: PixelFormat,
    dst: Ptr[NoneType, MutAnyOrigin],
    dst_pitch: c_int,
) raises:
    """Copy a block of pixels of one format to another format.

    Args:
        width: The width of the block to copy, in pixels.
        height: The height of the block to copy, in pixels.
        src_format: An SDL_PixelFormat value of the `src` pixels format.
        src: A pointer to the source pixels.
        src_pitch: The pitch of the source pixels, in bytes.
        dst_format: An SDL_PixelFormat value of the `dst` pixels format.
        dst: A pointer to be filled in with new pixel data.
        dst_pitch: The pitch of the destination pixels, in bytes.

    Raises:
        Raises on failure; call SDL_GetError() for more
        information.

    Safety:
        The same destination pixels should not be used from two
        threads at once. It is safe to use the same source pixels
        from multiple threads.

    Docs: https://wiki.libsdl.org/SDL3/SDL_ConvertPixels.
    """

    var ret = _get_dylib_function[
        lib,
        "SDL_ConvertPixels",
        def(
            width: c_int,
            height: c_int,
            src_format: PixelFormat,
            src: Ptr[NoneType, ImmAnyOrigin],
            src_pitch: c_int,
            dst_format: PixelFormat,
            dst: Ptr[NoneType, MutAnyOrigin],
            dst_pitch: c_int,
        ) thin -> Bool,
    ]()(width, height, src_format, src, src_pitch, dst_format, dst, dst_pitch)
    if not ret:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def convert_pixels_and_colorspace(
    width: c_int,
    height: c_int,
    src_format: PixelFormat,
    src_colorspace: Colorspace,
    src_properties: PropertiesID,
    src: Ptr[NoneType, ImmAnyOrigin],
    src_pitch: c_int,
    dst_format: PixelFormat,
    dst_colorspace: Colorspace,
    dst_properties: PropertiesID,
    dst: Ptr[NoneType, MutAnyOrigin],
    dst_pitch: c_int,
) raises:
    """Copy a block of pixels of one format and colorspace to another format and
    colorspace.

    Args:
        width: The width of the block to copy, in pixels.
        height: The height of the block to copy, in pixels.
        src_format: An SDL_PixelFormat value of the `src` pixels format.
        src_colorspace: An SDL_Colorspace value describing the colorspace of
                        the `src` pixels.
        src_properties: An SDL_PropertiesID with additional source color
                        properties, or 0.
        src: A pointer to the source pixels.
        src_pitch: The pitch of the source pixels, in bytes.
        dst_format: An SDL_PixelFormat value of the `dst` pixels format.
        dst_colorspace: An SDL_Colorspace value describing the colorspace of
                        the `dst` pixels.
        dst_properties: An SDL_PropertiesID with additional destination color
                        properties, or 0.
        dst: A pointer to be filled in with new pixel data.
        dst_pitch: The pitch of the destination pixels, in bytes.

    Raises:
        Raises on failure; call SDL_GetError() for more
        information.

    Safety:
        The same destination pixels should not be used from two
        threads at once. It is safe to use the same source pixels
        from multiple threads.

    Docs: https://wiki.libsdl.org/SDL3/SDL_ConvertPixelsAndColorspace.
    """

    var ret = _get_dylib_function[
        lib,
        "SDL_ConvertPixelsAndColorspace",
        def(
            width: c_int,
            height: c_int,
            src_format: PixelFormat,
            src_colorspace: Colorspace,
            src_properties: PropertiesID,
            src: Ptr[NoneType, ImmAnyOrigin],
            src_pitch: c_int,
            dst_format: PixelFormat,
            dst_colorspace: Colorspace,
            dst_properties: PropertiesID,
            dst: Ptr[NoneType, MutAnyOrigin],
            dst_pitch: c_int,
        ) thin -> Bool,
    ]()(
        width,
        height,
        src_format,
        src_colorspace,
        src_properties,
        src,
        src_pitch,
        dst_format,
        dst_colorspace,
        dst_properties,
        dst,
        dst_pitch,
    )
    if not ret:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def premultiply_alpha(
    width: c_int,
    height: c_int,
    src_format: PixelFormat,
    src: Ptr[NoneType, ImmAnyOrigin],
    src_pitch: c_int,
    dst_format: PixelFormat,
    dst: Ptr[NoneType, MutAnyOrigin],
    dst_pitch: c_int,
    linear: Bool,
) raises:
    """Premultiply the alpha on a block of pixels.

    This is safe to use with src == dst, but not for other overlapping areas.

    Args:
        width: The width of the block to convert, in pixels.
        height: The height of the block to convert, in pixels.
        src_format: An SDL_PixelFormat value of the `src` pixels format.
        src: A pointer to the source pixels.
        src_pitch: The pitch of the source pixels, in bytes.
        dst_format: An SDL_PixelFormat value of the `dst` pixels format.
        dst: A pointer to be filled in with premultiplied pixel data.
        dst_pitch: The pitch of the destination pixels, in bytes.
        linear: True to convert from sRGB to linear space for the alpha
                multiplication, false to do multiplication in sRGB space.

    Raises:
        Raises on failure; call SDL_GetError() for more
        information.

    Safety:
        The same destination pixels should not be used from two
        threads at once. It is safe to use the same source pixels
        from multiple threads.

    Docs: https://wiki.libsdl.org/SDL3/SDL_PremultiplyAlpha.
    """

    var ret = _get_dylib_function[
        lib,
        "SDL_PremultiplyAlpha",
        def(
            width: c_int,
            height: c_int,
            src_format: PixelFormat,
            src: Ptr[NoneType, ImmAnyOrigin],
            src_pitch: c_int,
            dst_format: PixelFormat,
            dst: Ptr[NoneType, MutAnyOrigin],
            dst_pitch: c_int,
            linear: Bool,
        ) thin -> Bool,
    ]()(
        width,
        height,
        src_format,
        src,
        src_pitch,
        dst_format,
        dst,
        dst_pitch,
        linear,
    )
    if not ret:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def premultiply_surface_alpha(
    surface: Ptr[Surface, MutAnyOrigin], linear: Bool
) raises:
    """Premultiply the alpha in a surface.

    This is safe to use with src == dst, but not for other overlapping areas.

    Args:
        surface: The surface to modify.
        linear: True to convert from sRGB to linear space for the alpha
                multiplication, false to do multiplication in sRGB space.

    Raises:
        Raises on failure; call SDL_GetError() for more
        information.

    Safety:
        This function is not thread safe.

    Docs: https://wiki.libsdl.org/SDL3/SDL_PremultiplySurfaceAlpha.
    """

    var ret = _get_dylib_function[
        lib,
        "SDL_PremultiplySurfaceAlpha",
        def(surface: Ptr[Surface, MutAnyOrigin], linear: Bool) thin -> Bool,
    ]()(surface, linear)
    if not ret:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def clear_surface(
    surface: Ptr[Surface, MutAnyOrigin],
    r: c_float,
    g: c_float,
    b: c_float,
    a: c_float,
) raises:
    """Clear a surface with a specific color, with floating point precision.

    This function handles all surface formats, and ignores any clip rectangle.

    If the surface is YUV, the color is assumed to be in the sRGB colorspace,
    otherwise the color is assumed to be in the colorspace of the suface.

    Args:
        surface: The SDL_Surface to clear.
        r: The red component of the pixel, normally in the range 0-1.
        g: The green component of the pixel, normally in the range 0-1.
        b: The blue component of the pixel, normally in the range 0-1.
        a: The alpha component of the pixel, normally in the range 0-1.

    Raises:
        Raises on failure; call SDL_GetError() for more
        information.

    Safety:
        This function is not thread safe.

    Docs: https://wiki.libsdl.org/SDL3/SDL_ClearSurface.
    """

    var ret = _get_dylib_function[
        lib,
        "SDL_ClearSurface",
        def(
            surface: Ptr[Surface, MutAnyOrigin],
            r: c_float,
            g: c_float,
            b: c_float,
            a: c_float,
        ) thin -> Bool,
    ]()(surface, r, g, b, a)
    if not ret:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def fill_surface_rect(
    dst: Ptr[Surface, MutAnyOrigin],
    rect: Ptr[Rect, ImmAnyOrigin],
    color: UInt32,
) raises:
    """Perform a fast fill of a rectangle with a specific color.

    `color` should be a pixel of the format used by the surface, and can be
    generated by SDL_MapRGB() or SDL_MapRGBA(). If the color value contains an
    alpha component then the destination is simply filled with that alpha
    information, no blending takes place.

    If there is a clip rectangle set on the destination (set via
    SDL_SetSurfaceClipRect()), then this function will fill based on the
    intersection of the clip rectangle and `rect`.

    Args:
        dst: The SDL_Surface structure that is the drawing target.
        rect: The SDL_Rect structure representing the rectangle to fill, or
              NULL to fill the entire surface.
        color: The color to fill with.

    Raises:
        Raises on failure; call SDL_GetError() for more
        information.

    Safety:
        This function is not thread safe.

    Docs: https://wiki.libsdl.org/SDL3/SDL_FillSurfaceRect.
    """

    var ret = _get_dylib_function[
        lib,
        "SDL_FillSurfaceRect",
        def(
            dst: Ptr[Surface, MutAnyOrigin],
            rect: Ptr[Rect, ImmAnyOrigin],
            color: UInt32,
        ) thin -> Bool,
    ]()(dst, rect, color)
    if not ret:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def fill_surface_rects(
    dst: Ptr[Surface, MutAnyOrigin],
    rects: Ptr[Rect, ImmAnyOrigin],
    count: c_int,
    color: UInt32,
) raises:
    """Perform a fast fill of a set of rectangles with a specific color.

    `color` should be a pixel of the format used by the surface, and can be
    generated by SDL_MapRGB() or SDL_MapRGBA(). If the color value contains an
    alpha component then the destination is simply filled with that alpha
    information, no blending takes place.

    If there is a clip rectangle set on the destination (set via
    SDL_SetSurfaceClipRect()), then this function will fill based on the
    intersection of the clip rectangle and `rect`.

    Args:
        dst: The SDL_Surface structure that is the drawing target.
        rects: An array of SDL_Rects representing the rectangles to fill.
        count: The number of rectangles in the array.
        color: The color to fill with.

    Raises:
        Raises on failure; call SDL_GetError() for more
        information.

    Safety:
        This function is not thread safe.

    Docs: https://wiki.libsdl.org/SDL3/SDL_FillSurfaceRects.
    """

    var ret = _get_dylib_function[
        lib,
        "SDL_FillSurfaceRects",
        def(
            dst: Ptr[Surface, MutAnyOrigin],
            rects: Ptr[Rect, ImmAnyOrigin],
            count: c_int,
            color: UInt32,
        ) thin -> Bool,
    ]()(dst, rects, count, color)
    if not ret:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def blit_surface(
    src: Ptr[Surface, MutAnyOrigin],
    srcrect: Ptr[Rect, ImmAnyOrigin],
    dst: Ptr[Surface, MutAnyOrigin],
    dstrect: Ptr[Rect, ImmAnyOrigin],
) raises:
    """Performs a fast blit from the source surface to the destination surface
    with clipping.

    If either `srcrect` or `dstrect` are NULL, the entire surface (`src` or
    `dst`) is copied while ensuring clipping to `dst->clip_rect`.

    The blit function should not be called on a locked surface.

    The blit semantics for surfaces with and without blending and colorkey are
    defined as follows:

    ```
       RGBA->RGB:
         Source surface blend mode set to SDL_BLENDMODE_BLEND:
          alpha-blend (using the source alpha-channel and per-surface alpha)
          SDL_SRCCOLORKEY ignored.
        Source surface blend mode set to SDL_BLENDMODE_NONE:
          copy RGB.
          if SDL_SRCCOLORKEY set, only copy the pixels that do not match the
          RGB values of the source color key, ignoring alpha in the
          comparison.

      RGB->RGBA:
        Source surface blend mode set to SDL_BLENDMODE_BLEND:
          alpha-blend (using the source per-surface alpha)
        Source surface blend mode set to SDL_BLENDMODE_NONE:
          copy RGB, set destination alpha to source per-surface alpha value.
        both:
          if SDL_SRCCOLORKEY set, only copy the pixels that do not match the
          source color key.

      RGBA->RGBA:
        Source surface blend mode set to SDL_BLENDMODE_BLEND:
          alpha-blend (using the source alpha-channel and per-surface alpha)
          SDL_SRCCOLORKEY ignored.
        Source surface blend mode set to SDL_BLENDMODE_NONE:
          copy all of RGBA to the destination.
          if SDL_SRCCOLORKEY set, only copy the pixels that do not match the
          RGB values of the source color key, ignoring alpha in the
          comparison.

      RGB->RGB:
        Source surface blend mode set to SDL_BLENDMODE_BLEND:
          alpha-blend (using the source per-surface alpha)
        Source surface blend mode set to SDL_BLENDMODE_NONE:
          copy RGB.
        both:
          if SDL_SRCCOLORKEY set, only copy the pixels that do not match the
          source color key.
    ```

    Args:
        src: The SDL_Surface structure to be copied from.
        srcrect: The SDL_Rect structure representing the rectangle to be
                 copied, or NULL to copy the entire surface.
        dst: The SDL_Surface structure that is the blit target.
        dstrect: The SDL_Rect structure representing the x and y position in
                 the destination surface, or NULL for (0,0). The width and
                 height are ignored, and are copied from `srcrect`. If you
                 want a specific width and height, you should use
                 SDL_BlitSurfaceScaled().

    Raises:
        Raises on failure; call SDL_GetError() for more
        information.

    Safety:
        Only one thread should be using the `src` and `dst` surfaces
        at any given time.

    Docs: https://wiki.libsdl.org/SDL3/SDL_BlitSurface.
    """

    var ret = _get_dylib_function[
        lib,
        "SDL_BlitSurface",
        def(
            src: Ptr[Surface, MutAnyOrigin],
            srcrect: Ptr[Rect, ImmAnyOrigin],
            dst: Ptr[Surface, MutAnyOrigin],
            dstrect: Ptr[Rect, ImmAnyOrigin],
        ) thin -> Bool,
    ]()(src, srcrect, dst, dstrect)
    if not ret:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def blit_surface_unchecked(
    src: Ptr[Surface, MutAnyOrigin],
    srcrect: Ptr[Rect, ImmAnyOrigin],
    dst: Ptr[Surface, MutAnyOrigin],
    dstrect: Ptr[Rect, ImmAnyOrigin],
) raises:
    """Perform low-level surface blitting only.

    This is a semi-private blit function and it performs low-level surface
    blitting, assuming the input rectangles have already been clipped.

    Args:
        src: The SDL_Surface structure to be copied from.
        srcrect: The SDL_Rect structure representing the rectangle to be
                 copied, may not be NULL.
        dst: The SDL_Surface structure that is the blit target.
        dstrect: The SDL_Rect structure representing the target rectangle in
                 the destination surface, may not be NULL.

    Raises:
        Raises on failure; call SDL_GetError() for more
        information.

    Safety:
        Only one thread should be using the `src` and `dst` surfaces
        at any given time.

    Docs: https://wiki.libsdl.org/SDL3/SDL_BlitSurfaceUnchecked.
    """

    var ret = _get_dylib_function[
        lib,
        "SDL_BlitSurfaceUnchecked",
        def(
            src: Ptr[Surface, MutAnyOrigin],
            srcrect: Ptr[Rect, ImmAnyOrigin],
            dst: Ptr[Surface, MutAnyOrigin],
            dstrect: Ptr[Rect, ImmAnyOrigin],
        ) thin -> Bool,
    ]()(src, srcrect, dst, dstrect)
    if not ret:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def blit_surface_scaled(
    src: Ptr[Surface, MutAnyOrigin],
    srcrect: Ptr[Rect, ImmAnyOrigin],
    dst: Ptr[Surface, MutAnyOrigin],
    dstrect: Ptr[Rect, ImmAnyOrigin],
    scale_mode: ScaleMode,
) raises:
    """Perform a scaled blit to a destination surface, which may be of a different
    format.

    Args:
        src: The SDL_Surface structure to be copied from.
        srcrect: The SDL_Rect structure representing the rectangle to be
                 copied, or NULL to copy the entire surface.
        dst: The SDL_Surface structure that is the blit target.
        dstrect: The SDL_Rect structure representing the target rectangle in
                 the destination surface, or NULL to fill the entire
                 destination surface.
        scale_mode: The SDL_ScaleMode to be used.

    Raises:
        Raises on failure; call SDL_GetError() for more
        information.

    Safety:
        Only one thread should be using the `src` and `dst` surfaces
        at any given time.

    Docs: https://wiki.libsdl.org/SDL3/SDL_BlitSurfaceScaled.
    """

    var ret = _get_dylib_function[
        lib,
        "SDL_BlitSurfaceScaled",
        def(
            src: Ptr[Surface, MutAnyOrigin],
            srcrect: Ptr[Rect, ImmAnyOrigin],
            dst: Ptr[Surface, MutAnyOrigin],
            dstrect: Ptr[Rect, ImmAnyOrigin],
            scale_mode: ScaleMode,
        ) thin -> Bool,
    ]()(src, srcrect, dst, dstrect, scale_mode)
    if not ret:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def blit_surface_unchecked_scaled(
    src: Ptr[Surface, MutAnyOrigin],
    srcrect: Ptr[Rect, ImmAnyOrigin],
    dst: Ptr[Surface, MutAnyOrigin],
    dstrect: Ptr[Rect, ImmAnyOrigin],
    scale_mode: ScaleMode,
) raises:
    """Perform low-level surface scaled blitting only.

    This is a semi-private function and it performs low-level surface blitting,
    assuming the input rectangles have already been clipped.

    Args:
        src: The SDL_Surface structure to be copied from.
        srcrect: The SDL_Rect structure representing the rectangle to be
                 copied, may not be NULL.
        dst: The SDL_Surface structure that is the blit target.
        dstrect: The SDL_Rect structure representing the target rectangle in
                 the destination surface, may not be NULL.
        scale_mode: The SDL_ScaleMode to be used.

    Raises:
        Raises on failure; call SDL_GetError() for more
        information.

    Safety:
        Only one thread should be using the `src` and `dst` surfaces
        at any given time.

    Docs: https://wiki.libsdl.org/SDL3/SDL_BlitSurfaceUncheckedScaled.
    """

    var ret = _get_dylib_function[
        lib,
        "SDL_BlitSurfaceUncheckedScaled",
        def(
            src: Ptr[Surface, MutAnyOrigin],
            srcrect: Ptr[Rect, ImmAnyOrigin],
            dst: Ptr[Surface, MutAnyOrigin],
            dstrect: Ptr[Rect, ImmAnyOrigin],
            scale_mode: ScaleMode,
        ) thin -> Bool,
    ]()(src, srcrect, dst, dstrect, scale_mode)
    if not ret:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def stretch_surface(
    src: Ptr[Surface, MutAnyOrigin],
    srcrect: Ptr[Rect, ImmAnyOrigin],
    dst: Ptr[Surface, MutAnyOrigin],
    dstrect: Ptr[Rect, ImmAnyOrigin],
    scale_mode: ScaleMode,
) raises:
    """Perform a stretched pixel copy from one surface to another.

    Args:
        src: The SDL_Surface structure to be copied from.
        srcrect: The SDL_Rect structure representing the rectangle to be
                 copied, or NULL to copy the entire surface.
        dst: The SDL_Surface structure that is the blit target.
        dstrect: The SDL_Rect structure representing the target rectangle in
                 the destination surface, or NULL to fill the entire
                 destination surface.
        scale_mode: The SDL_ScaleMode to be used.

    Raises:
        Raises on failure; call SDL_GetError() for more
        information.

    Safety:
        Only one thread should be using the `src` and `dst` surfaces
        at any given time.

    Docs: https://wiki.libsdl.org/SDL3/SDL_StretchSurface.
    """

    var ret = _get_dylib_function[
        lib,
        "SDL_StretchSurface",
        def(
            src: Ptr[Surface, MutAnyOrigin],
            srcrect: Ptr[Rect, ImmAnyOrigin],
            dst: Ptr[Surface, MutAnyOrigin],
            dstrect: Ptr[Rect, ImmAnyOrigin],
            scale_mode: ScaleMode,
        ) thin -> Bool,
    ]()(src, srcrect, dst, dstrect, scale_mode)
    if not ret:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def blit_surface_tiled(
    src: Ptr[Surface, MutAnyOrigin],
    srcrect: Ptr[Rect, ImmAnyOrigin],
    dst: Ptr[Surface, MutAnyOrigin],
    dstrect: Ptr[Rect, ImmAnyOrigin],
) raises:
    """Perform a tiled blit to a destination surface, which may be of a different
    format.

    The pixels in `srcrect` will be repeated as many times as needed to
    completely fill `dstrect`.

    Args:
        src: The SDL_Surface structure to be copied from.
        srcrect: The SDL_Rect structure representing the rectangle to be
                 copied, or NULL to copy the entire surface.
        dst: The SDL_Surface structure that is the blit target.
        dstrect: The SDL_Rect structure representing the target rectangle in
                 the destination surface, or NULL to fill the entire surface.

    Raises:
        Raises on failure; call SDL_GetError() for more
        information.

    Safety:
        Only one thread should be using the `src` and `dst` surfaces
        at any given time.

    Docs: https://wiki.libsdl.org/SDL3/SDL_BlitSurfaceTiled.
    """

    var ret = _get_dylib_function[
        lib,
        "SDL_BlitSurfaceTiled",
        def(
            src: Ptr[Surface, MutAnyOrigin],
            srcrect: Ptr[Rect, ImmAnyOrigin],
            dst: Ptr[Surface, MutAnyOrigin],
            dstrect: Ptr[Rect, ImmAnyOrigin],
        ) thin -> Bool,
    ]()(src, srcrect, dst, dstrect)
    if not ret:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def blit_surface_tiled_with_scale(
    src: Ptr[Surface, MutAnyOrigin],
    srcrect: Ptr[Rect, ImmAnyOrigin],
    scale: c_float,
    scale_mode: ScaleMode,
    dst: Ptr[Surface, MutAnyOrigin],
    dstrect: Ptr[Rect, ImmAnyOrigin],
) raises:
    """Perform a scaled and tiled blit to a destination surface, which may be of a
    different format.

    The pixels in `srcrect` will be scaled and repeated as many times as needed
    to completely fill `dstrect`.

    Args:
        src: The SDL_Surface structure to be copied from.
        srcrect: The SDL_Rect structure representing the rectangle to be
                 copied, or NULL to copy the entire surface.
        scale: The scale used to transform srcrect into the destination
               rectangle, e.g. a 32x32 texture with a scale of 2 would fill
               64x64 tiles.
        scale_mode: Scale algorithm to be used.
        dst: The SDL_Surface structure that is the blit target.
        dstrect: The SDL_Rect structure representing the target rectangle in
                 the destination surface, or NULL to fill the entire surface.

    Raises:
        Raises on failure; call SDL_GetError() for more
        information.

    Safety:
        Only one thread should be using the `src` and `dst` surfaces
        at any given time.

    Docs: https://wiki.libsdl.org/SDL3/SDL_BlitSurfaceTiledWithScale.
    """

    var ret = _get_dylib_function[
        lib,
        "SDL_BlitSurfaceTiledWithScale",
        def(
            src: Ptr[Surface, MutAnyOrigin],
            srcrect: Ptr[Rect, ImmAnyOrigin],
            scale: c_float,
            scale_mode: ScaleMode,
            dst: Ptr[Surface, MutAnyOrigin],
            dstrect: Ptr[Rect, ImmAnyOrigin],
        ) thin -> Bool,
    ]()(src, srcrect, scale, scale_mode, dst, dstrect)
    if not ret:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def blit_surface_9grid(
    src: Ptr[Surface, MutAnyOrigin],
    srcrect: Ptr[Rect, ImmAnyOrigin],
    left_width: c_int,
    right_width: c_int,
    top_height: c_int,
    bottom_height: c_int,
    scale: c_float,
    scale_mode: ScaleMode,
    dst: Ptr[Surface, MutAnyOrigin],
    dstrect: Ptr[Rect, ImmAnyOrigin],
) raises:
    """Perform a scaled blit using the 9-grid algorithm to a destination surface,
    which may be of a different format.

    The pixels in the source surface are split into a 3x3 grid, using the
    different corner sizes for each corner, and the sides and center making up
    the remaining pixels. The corners are then scaled using `scale` and fit
    into the corners of the destination rectangle. The sides and center are
    then stretched into place to cover the remaining destination rectangle.

    Args:
        src: The SDL_Surface structure to be copied from.
        srcrect: The SDL_Rect structure representing the rectangle to be used
                 for the 9-grid, or NULL to use the entire surface.
        left_width: The width, in pixels, of the left corners in `srcrect`.
        right_width: The width, in pixels, of the right corners in `srcrect`.
        top_height: The height, in pixels, of the top corners in `srcrect`.
        bottom_height: The height, in pixels, of the bottom corners in
                       `srcrect`.
        scale: The scale used to transform the corner of `srcrect` into the
               corner of `dstrect`, or 0.0f for an unscaled blit.
        scale_mode: Scale algorithm to be used.
        dst: The SDL_Surface structure that is the blit target.
        dstrect: The SDL_Rect structure representing the target rectangle in
                 the destination surface, or NULL to fill the entire surface.

    Raises:
        Raises on failure; call SDL_GetError() for more
        information.

    Safety:
        Only one thread should be using the `src` and `dst` surfaces
        at any given time.

    Docs: https://wiki.libsdl.org/SDL3/SDL_BlitSurface9Grid.
    """

    var ret = _get_dylib_function[
        lib,
        "SDL_BlitSurface9Grid",
        def(
            src: Ptr[Surface, MutAnyOrigin],
            srcrect: Ptr[Rect, ImmAnyOrigin],
            left_width: c_int,
            right_width: c_int,
            top_height: c_int,
            bottom_height: c_int,
            scale: c_float,
            scale_mode: ScaleMode,
            dst: Ptr[Surface, MutAnyOrigin],
            dstrect: Ptr[Rect, ImmAnyOrigin],
        ) thin -> Bool,
    ]()(
        src,
        srcrect,
        left_width,
        right_width,
        top_height,
        bottom_height,
        scale,
        scale_mode,
        dst,
        dstrect,
    )
    if not ret:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def map_surface_rgb(
    surface: Ptr[Surface, MutAnyOrigin], r: UInt8, g: UInt8, b: UInt8
) raises -> UInt32:
    """Map an RGB triple to an opaque pixel value for a surface.

    This function maps the RGB color value to the specified pixel format and
    returns the pixel value best approximating the given RGB color value for
    the given pixel format.

    If the surface has a palette, the index of the closest matching color in
    the palette will be returned.

    If the surface pixel format has an alpha component it will be returned as
    all 1 bits (fully opaque).

    If the pixel format bpp (color depth) is less than 32-bpp then the unused
    upper bits of the return value can safely be ignored (e.g., with a 16-bpp
    format the return value can be assigned to a Uint16, and similarly a Uint8
    for an 8-bpp format).

    Args:
        surface: The surface to use for the pixel format and palette.
        r: The red component of the pixel in the range 0-255.
        g: The green component of the pixel in the range 0-255.
        b: The blue component of the pixel in the range 0-255.

    Returns:
        A pixel value.

    Safety:
        It is safe to call this function from any thread.

    Docs: https://wiki.libsdl.org/SDL3/SDL_MapSurfaceRGB.
    """

    return _get_dylib_function[
        lib,
        "SDL_MapSurfaceRGB",
        def(
            surface: Ptr[Surface, MutAnyOrigin], r: UInt8, g: UInt8, b: UInt8
        ) thin -> UInt32,
    ]()(surface, r, g, b)


def map_surface_rgba(
    surface: Ptr[Surface, MutAnyOrigin],
    r: UInt8,
    g: UInt8,
    b: UInt8,
    a: UInt8,
) raises -> UInt32:
    """Map an RGBA quadruple to a pixel value for a surface.

    This function maps the RGBA color value to the specified pixel format and
    returns the pixel value best approximating the given RGBA color value for
    the given pixel format.

    If the surface pixel format has no alpha component the alpha value will be
    ignored (as it will be in formats with a palette).

    If the surface has a palette, the index of the closest matching color in
    the palette will be returned.

    If the pixel format bpp (color depth) is less than 32-bpp then the unused
    upper bits of the return value can safely be ignored (e.g., with a 16-bpp
    format the return value can be assigned to a Uint16, and similarly a Uint8
    for an 8-bpp format).

    Args:
        surface: The surface to use for the pixel format and palette.
        r: The red component of the pixel in the range 0-255.
        g: The green component of the pixel in the range 0-255.
        b: The blue component of the pixel in the range 0-255.
        a: The alpha component of the pixel in the range 0-255.

    Returns:
        A pixel value.

    Safety:
        It is safe to call this function from any thread.

    Docs: https://wiki.libsdl.org/SDL3/SDL_MapSurfaceRGBA.
    """

    return _get_dylib_function[
        lib,
        "SDL_MapSurfaceRGBA",
        def(
            surface: Ptr[Surface, MutAnyOrigin],
            r: UInt8,
            g: UInt8,
            b: UInt8,
            a: UInt8,
        ) thin -> UInt32,
    ]()(surface, r, g, b, a)


def read_surface_pixel(
    surface: Ptr[Surface, MutAnyOrigin],
    x: c_int,
    y: c_int,
    r: Ptr[UInt8, MutAnyOrigin],
    g: Ptr[UInt8, MutAnyOrigin],
    b: Ptr[UInt8, MutAnyOrigin],
    a: Ptr[UInt8, MutAnyOrigin],
) raises:
    """Retrieves a single pixel from a surface.

    This function prioritizes correctness over speed: it is suitable for unit
    tests, but is not intended for use in a game engine.

    Like SDL_GetRGBA, this uses the entire 0..255 range when converting color
    components from pixel formats with less than 8 bits per RGB component.

    Args:
        surface: The surface to read.
        x: The horizontal coordinate, 0 <= x < width.
        y: The vertical coordinate, 0 <= y < height.
        r: A pointer filled in with the red channel, 0-255, or NULL to ignore
           this channel.
        g: A pointer filled in with the green channel, 0-255, or NULL to
           ignore this channel.
        b: A pointer filled in with the blue channel, 0-255, or NULL to
           ignore this channel.
        a: A pointer filled in with the alpha channel, 0-255, or NULL to
           ignore this channel.

    Raises:
        Raises on failure; call SDL_GetError() for more
        information.

    Safety:
        This function is not thread safe.

    Docs: https://wiki.libsdl.org/SDL3/SDL_ReadSurfacePixel.
    """

    var ret = _get_dylib_function[
        lib,
        "SDL_ReadSurfacePixel",
        def(
            surface: Ptr[Surface, MutAnyOrigin],
            x: c_int,
            y: c_int,
            r: Ptr[UInt8, MutAnyOrigin],
            g: Ptr[UInt8, MutAnyOrigin],
            b: Ptr[UInt8, MutAnyOrigin],
            a: Ptr[UInt8, MutAnyOrigin],
        ) thin -> Bool,
    ]()(surface, x, y, r, g, b, a)
    if not ret:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def read_surface_pixel_float(
    surface: Ptr[Surface, MutAnyOrigin],
    x: c_int,
    y: c_int,
    r: Ptr[c_float, MutAnyOrigin],
    g: Ptr[c_float, MutAnyOrigin],
    b: Ptr[c_float, MutAnyOrigin],
    a: Ptr[c_float, MutAnyOrigin],
) raises:
    """Retrieves a single pixel from a surface.

    This function prioritizes correctness over speed: it is suitable for unit
    tests, but is not intended for use in a game engine.

    Args:
        surface: The surface to read.
        x: The horizontal coordinate, 0 <= x < width.
        y: The vertical coordinate, 0 <= y < height.
        r: A pointer filled in with the red channel, normally in the range
           0-1, or NULL to ignore this channel.
        g: A pointer filled in with the green channel, normally in the range
           0-1, or NULL to ignore this channel.
        b: A pointer filled in with the blue channel, normally in the range
           0-1, or NULL to ignore this channel.
        a: A pointer filled in with the alpha channel, normally in the range
           0-1, or NULL to ignore this channel.

    Raises:
        Raises on failure; call SDL_GetError() for more
        information.

    Safety:
        This function is not thread safe.

    Docs: https://wiki.libsdl.org/SDL3/SDL_ReadSurfacePixelFloat.
    """

    var ret = _get_dylib_function[
        lib,
        "SDL_ReadSurfacePixelFloat",
        def(
            surface: Ptr[Surface, MutAnyOrigin],
            x: c_int,
            y: c_int,
            r: Ptr[c_float, MutAnyOrigin],
            g: Ptr[c_float, MutAnyOrigin],
            b: Ptr[c_float, MutAnyOrigin],
            a: Ptr[c_float, MutAnyOrigin],
        ) thin -> Bool,
    ]()(surface, x, y, r, g, b, a)
    if not ret:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def write_surface_pixel(
    surface: Ptr[Surface, MutAnyOrigin],
    x: c_int,
    y: c_int,
    r: UInt8,
    g: UInt8,
    b: UInt8,
    a: UInt8,
) raises:
    """Writes a single pixel to a surface.

    This function prioritizes correctness over speed: it is suitable for unit
    tests, but is not intended for use in a game engine.

    Like SDL_MapRGBA, this uses the entire 0..255 range when converting color
    components from pixel formats with less than 8 bits per RGB component.

    Args:
        surface: The surface to write.
        x: The horizontal coordinate, 0 <= x < width.
        y: The vertical coordinate, 0 <= y < height.
        r: The red channel value, 0-255.
        g: The green channel value, 0-255.
        b: The blue channel value, 0-255.
        a: The alpha channel value, 0-255.

    Raises:
        Raises on failure; call SDL_GetError() for more
        information.

    Safety:
        This function is not thread safe.

    Docs: https://wiki.libsdl.org/SDL3/SDL_WriteSurfacePixel.
    """

    var ret = _get_dylib_function[
        lib,
        "SDL_WriteSurfacePixel",
        def(
            surface: Ptr[Surface, MutAnyOrigin],
            x: c_int,
            y: c_int,
            r: UInt8,
            g: UInt8,
            b: UInt8,
            a: UInt8,
        ) thin -> Bool,
    ]()(surface, x, y, r, g, b, a)
    if not ret:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))


def write_surface_pixel_float(
    surface: Ptr[Surface, MutAnyOrigin],
    x: c_int,
    y: c_int,
    r: c_float,
    g: c_float,
    b: c_float,
    a: c_float,
) raises:
    """Writes a single pixel to a surface.

    This function prioritizes correctness over speed: it is suitable for unit
    tests, but is not intended for use in a game engine.

    Args:
        surface: The surface to write.
        x: The horizontal coordinate, 0 <= x < width.
        y: The vertical coordinate, 0 <= y < height.
        r: The red channel value, normally in the range 0-1.
        g: The green channel value, normally in the range 0-1.
        b: The blue channel value, normally in the range 0-1.
        a: The alpha channel value, normally in the range 0-1.

    Raises:
        Raises on failure; call SDL_GetError() for more
        information.

    Safety:
        This function is not thread safe.

    Docs: https://wiki.libsdl.org/SDL3/SDL_WriteSurfacePixelFloat.
    """

    var ret = _get_dylib_function[
        lib,
        "SDL_WriteSurfacePixelFloat",
        def(
            surface: Ptr[Surface, MutAnyOrigin],
            x: c_int,
            y: c_int,
            r: c_float,
            g: c_float,
            b: c_float,
            a: c_float,
        ) thin -> Bool,
    ]()(surface, x, y, r, g, b, a)
    if not ret:
        raise Error(String(unsafe_from_utf8_ptr=get_error()))
