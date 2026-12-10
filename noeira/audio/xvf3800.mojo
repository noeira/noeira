# +--------------------------------------------------------------------------+ #
# | The reSpeaker XVF3800 microphone array's control interface, over USB
# +--------------------------------------------------------------------------+ #
"""Where the voice comes from, read from the reSpeaker XVF3800 (USB 2886:001a)
while it streams audio to the sound card.

    var mic = Xvf3800()                   # opens the device; raises without permission
    mic.version()                         # "2.0.6"
    var d = mic.doa()                     # (degrees 0..359, speech detected)
    var az = mic.selected_azimuths()      # (processed DoA, auto-selected beam), radians; NaN = no speech

THE PROTOCOL (Seeed's `python_control/xvf_host.py`, github.com/respeaker/
reSpeaker_XVF3800_USB_4MIC_ARRAY): a vendor control transfer to the device,
IN, request 0, `wValue` = 0x80 | command id, `wIndex` = resource id, `wLength`
= the payload + one status byte first. Status 0 = done, 64 = "ask again"
(the firmware's servicer was busy), anything else an error.

| Name | Resource | Command | Payload |
|---|---|---|---|
| `VERSION` | 48 | 0 | 3 bytes: major, minor, patch |
| `DOA_VALUE` | 20 | 18 | 2 uint16: degrees 0 to 359, speech detected 0/1 |
| `AUDIO_MGR_SELECTED_AZIMUTHS` | 35 | 11 | 2 float32 radians: the processed DoA (speech energy over the fixed beams; NaN without speech), the auto-selected beam's |
| `AEC_AZIMUTH_VALUES` | 33 | 75 | 4 float32 radians: focused beam 1, focused beam 2, the free-running beam, the auto-selected beam |
| `AEC_SPENERGY_VALUES` | 33 | 80 | 4 float32: speech energy in the same four beams (> 0 = speech) |
| `AEC_FIXEDBEAMSONOFF` | 33 | 37 | int32: fixed focused beams on (1) or off (0) |

THE FOCUSED BEAMS LAG. The free-running beam scans the room and moves one of
the two focused beams to a speaker it found; `DOA_VALUE` and the processed DoA
follow the focused beams. In the first measurement on the head (2026-12-04)
both stayed at 56° through most of a walk around it, and once at 218°.

Through libusb (`libusb-1.0.so.0`, on the Jetson's image): no interface is
claimed, so the kernel's sound driver keeps streaming the audio.

⚠ THE DEVICE NODE IS ROOT'S BY DEFAULT (`/dev/bus/usb/<bus>/<dev>`, crw-rw-r--):
`libusb_open_device_with_vid_pid` then returns NULL with no reason. A udev rule
gives it to `plugdev`:

    SUBSYSTEM=="usb", ATTR{idVendor}=="2886", ATTR{idProduct}=="001a", MODE="0660", GROUP="plugdev"

⚠ THE ANGLE IS THE ARRAY'S, not the robot's: where its 0 points and which way
it counts depend on how the board is mounted. On the head it sits on top, so
the angle turns with the neck's pan.
"""

from std.ffi import OwnedDLHandle
from std.memory import bitcast
from std.time import sleep

comptime XVF3800_VID: Int = 0x2886
comptime XVF3800_PID: Int = 0x001A

comptime _STATUS_OK: Int = 0
comptime _STATUS_RETRY: Int = 64


def _open_libusb() raises -> OwnedDLHandle:
    var names: List[String] = ["libusb-1.0.so.0", "libusb-1.0.so", "libusb-1.0.0.dylib", "/opt/homebrew/lib/libusb-1.0.0.dylib"]
    var why = String("")
    for n in names:
        try:
            return OwnedDLHandle(n)
        except e:
            why = String(e)
    raise Error("xvf3800: libusb-1.0 not found (" + why + ")")


struct Xvf3800(Movable):
    var lib: OwnedDLHandle
    var ctx: Int
    var dev: Int

    def __init__(out self) raises:
        var lib = _open_libusb()
        var c = Array[Int, 1](fill=0)
        var rc = lib.get_function[Int32]("libusb_init")(c.unsafe_ptr())
        if rc != 0:
            raise Error("xvf3800: libusb_init failed (" + String(rc) + ")")
        var dev = lib.get_function[Int]("libusb_open_device_with_vid_pid")(c[0], UInt16(XVF3800_VID), UInt16(XVF3800_PID))
        if dev == 0:
            lib.get_function[NoneType]("libusb_exit")(c[0])
            raise Error("xvf3800: cannot open USB 2886:001a: not plugged in, or no permission on its device node "
                        + "(a udev rule giving it to plugdev: see noeira/audio/xvf3800.mojo)")
        self.lib = lib^
        self.ctx = c[0]
        self.dev = dev

    def __init__(out self, *, deinit move: Self):
        self.lib = move.lib^
        self.ctx = move.ctx
        self.dev = move.dev

    def __deinit__(deinit self):
        try:
            if self.dev != 0:
                self.lib.get_function[NoneType]("libusb_close")(self.dev)
            if self.ctx != 0:
                self.lib.get_function[NoneType]("libusb_exit")(self.ctx)
        except:
            pass

    def read(self, resid: Int, cmdid: Int, n: Int) raises -> List[UInt8]:
        """The `n` payload bytes of one read command (the status byte checked and dropped)."""
        var buf = List[UInt8](length=n + 1, fill=0)
        var io_errors = 0
        for _ in range(100):
            var got = self.lib.get_function[Int32]("libusb_control_transfer")(
                self.dev, UInt8(0xC0), UInt8(0), UInt16(0x80 | cmdid), UInt16(resid), buf.unsafe_ptr(),
                UInt16(n + 1), UInt32(1000))
            if got == -1 and io_errors < 3:
                # LIBUSB_ERROR_IO, once in ~1200 reads on the head (the array did not reset): ask again
                io_errors += 1
                sleep(0.005)
                continue
            if got < 0:
                raise Error("xvf3800: control transfer (resource " + String(resid) + ", command " + String(cmdid)
                            + ") failed: libusb error " + String(got))
            var st = Int(buf[0])
            if st == _STATUS_OK:
                var out = List[UInt8](capacity=n)
                for i in range(n):
                    out.append(buf[i + 1])
                return out^
            if st != _STATUS_RETRY:
                raise Error("xvf3800: status " + String(st) + " for resource " + String(resid) + ", command " + String(cmdid))
            sleep(0.002)
        raise Error("xvf3800: still busy after 100 tries (resource " + String(resid) + ", command " + String(cmdid) + ")")

    def version(self) raises -> String:
        var b = self.read(48, 0, 3)
        return String(Int(b[0])) + "." + String(Int(b[1])) + "." + String(Int(b[2]))

    def doa(self) raises -> Tuple[Int, Bool]:
        """`DOA_VALUE`: the direction the LED ring shows (degrees, 0 to 359), and whether the array hears speech."""
        var b = self.read(20, 18, 4)
        return (Int(b[0]) | (Int(b[1]) << 8), (Int(b[2]) | (Int(b[3]) << 8)) != 0)

    def selected_azimuths(self) raises -> Tuple[Float64, Float64]:
        """`AUDIO_MGR_SELECTED_AZIMUTHS`, radians: the processed DoA (NaN when no fixed beam holds speech) and
        the auto-selected beam's."""
        var b = self.read(35, 11, 8)
        return (_f32(b, 0), _f32(b, 4))


    def aec_azimuths(self) raises -> List[Float64]:
        """`AEC_AZIMUTH_VALUES`, radians: focused beam 1, focused beam 2, free-running beam, auto-selected beam."""
        var b = self.read(33, 75, 16)
        var out = List[Float64]()
        for i in range(4):
            out.append(_f32(b, 4 * i))
        return out^

    def aec_speech_energy(self) raises -> List[Float64]:
        """`AEC_SPENERGY_VALUES`: speech energy in the same four beams; above 0 = speech."""
        var b = self.read(33, 80, 16)
        var out = List[Float64]()
        for i in range(4):
            out.append(_f32(b, 4 * i))
        return out^

    def fixed_beams_on(self) raises -> Bool:
        var b = self.read(33, 37, 4)
        return (Int(b[0]) | Int(b[1]) | Int(b[2]) | Int(b[3])) != 0


def _f32(ref b: List[UInt8], at: Int) -> Float64:
    var u = UInt32(b[at]) | (UInt32(b[at + 1]) << 8) | (UInt32(b[at + 2]) << 16) | (UInt32(b[at + 3]) << 24)
    return Float64(bitcast[DType.float32, 1](SIMD[DType.uint32, 1](u)))
