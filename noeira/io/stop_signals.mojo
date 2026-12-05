# +--------------------------------------------------------------------------+ #
# | Ctrl-C and `kill` as a request to stop, read by the main loop
# +--------------------------------------------------------------------------+ #
"""`StopSignals`: SIGINT and SIGTERM recorded instead of killing the process,
so a loop that drives hardware ends through its own exit path (torque off,
files closed).

    var stop = StopSignals()
    while True:
        if stop.requested():
            break
        ...
    neck.release()                # runs on Ctrl-C and on `pkill -INT` too

A second signal, once the first has been seen, ends the process at once
(`_exit(128 + signal)`): a stop that hangs can still be forced.

HOW. The handler is a Mojo function with the C calling convention. It writes
the signal's number into a pipe (`write` is safe in a signal handler) whose
write end sits at a fixed descriptor, `STOP_FD`: the handler captures
nothing, so it cannot be given one. `requested()` polls the read end with a
zero timeout.

WHY NOT A SIGNAL MASK. Blocking the two signals in `main` and taking them with
`sigtimedwait` passed its test and failed in the demo: the Mojo runtime starts
its worker threads (`🔥 Thread0` ...) before `main`, with nothing blocked, and
the kernel delivered the signal to one of them (2026-12-05). A handler is per
process, whichever thread runs it.

⚠ 2026-12-05: `pkill -INT head_demo` killed the demo between a neck goal and
its release; the neck was left holding torque until a separate tool turned it
off.

⚠ `STOP_FD` (987) IS TAKEN: whatever was open there is closed. On Linux it is
close-on-exec, so `popen`'s children do not inherit it.
"""

from std.ffi import external_call
from std.sys import CompilationTarget

comptime SIGINT: Int32 = 2
comptime SIGTERM: Int32 = 15
comptime STOP_FD: Int32 = 987
comptime _O_CLOEXEC_LINUX: Int32 = 0o2000000
comptime _POLLIN: Int32 = 1


def _on_stop(sig: Int32) abi("C"):
    var b = Array[UInt8, 1](fill=UInt8(sig))
    _ = external_call["write", Int](STOP_FD, b.unsafe_ptr(), Int(1))


def _on_second(sig: Int32) abi("C"):
    # ⚠ NOT `signal(sig, SIG_DFL)`: `external_call["signal"]` takes ONE signature per module, and the handler's is a
    # function, not the integer 0 ("existing function with conflicting signature")
    external_call["_exit", NoneType](Int32(128) + sig)


struct StopSignals(Movable):
    var read_fd: Int32
    """The pipe's read end; -1 when it could not be made (then a signal kills the process as usual)."""
    var seen: Int32
    """The first signal taken, 0 while none."""

    def __init__(out self):
        self.read_fd = -1
        self.seen = 0
        var fds = Array[Int32, 2](fill=-1)
        if external_call["pipe", Int32](fds.unsafe_ptr()) != 0:
            return
        var w: Int32
        comptime if CompilationTarget.is_linux():
            w = external_call["dup3", Int32](fds[1], STOP_FD, _O_CLOEXEC_LINUX)
        else:
            w = external_call["dup2", Int32](fds[1], STOP_FD)
        _ = external_call["close", Int32](fds[1])
        if w != STOP_FD:
            _ = external_call["close", Int32](fds[0])
            return
        self.read_fd = fds[0]
        var h = _on_stop
        _ = external_call["signal", Int](SIGINT, h)
        _ = external_call["signal", Int](SIGTERM, h)

    def armed(self) -> Bool:
        return self.read_fd >= 0

    def requested(mut self) -> Bool:
        """True once SIGINT or SIGTERM has arrived (and stays true). Never waits."""
        if self.seen != 0 or self.read_fd < 0:
            return self.seen != 0
        var pfd = Array[Int32, 2](fill=0)
        pfd[0] = self.read_fd
        pfd[1] = _POLLIN  # events in the low half, revents in the high half (little-endian)
        if external_call["poll", Int32](pfd.unsafe_ptr(), Int(1), Int32(0)) <= 0:
            return False
        var b = Array[UInt8, 1](fill=0)
        if external_call["read", Int](self.read_fd, b.unsafe_ptr(), Int(1)) == 1:
            self.seen = Int32(b[0])
            # the next one is not caught: a stop that hangs can be forced
            var h2 = _on_second
            _ = external_call["signal", Int](SIGINT, h2)
            _ = external_call["signal", Int](SIGTERM, h2)
        return self.seen != 0

    def name(self) -> String:
        if self.seen == SIGINT:
            return String("SIGINT")
        if self.seen == SIGTERM:
            return String("SIGTERM")
        return String("none")
