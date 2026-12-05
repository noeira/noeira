"""`StopSignals`: a SIGINT or SIGTERM sent to the process is taken by `requested()` instead of killing it.

    pixi run mojo run -I . tests/io/test_stop_signals.mojo      (CPU, instant; sends itself the signals)
"""

from std.ffi import external_call
from std.sys import exit

from noeira.io.stop_signals import StopSignals, SIGINT, SIGTERM


def check(mut fails: Int, ok: Bool, what: String):
    if ok:
        print("  ok  :", what)
    else:
        print("  FAIL:", what)
        fails += 1


def main() raises:
    var fails = 0
    var stop = StopSignals()
    check(fails, stop.armed(), "the handler is installed")
    check(fails, not stop.requested(), "no stop before a signal")
    var pid = external_call["getpid", Int32]()
    _ = external_call["kill", Int32](pid, SIGINT)
    # still alive here: the handler took it
    check(fails, stop.requested() and stop.name() == "SIGINT", "SIGINT is taken: " + stop.name())
    check(fails, stop.requested(), "and stays requested")
    check(fails, stop.seen == SIGINT, "the first signal is kept")

    var stop2 = StopSignals()
    _ = external_call["kill", Int32](pid, SIGTERM)
    check(fails, stop2.requested() and stop2.name() == "SIGTERM", "SIGTERM is taken: " + stop2.name())

    print("ALL PASS" if fails == 0 else String(fails) + " FAILED")
    if fails != 0:
        exit(1)
