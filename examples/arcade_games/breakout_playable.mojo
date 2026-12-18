"""Playable Breakout — LEFT/RIGHT arrows to move, SPACE to fire."""

from std.memory import alloc
from noeira.envs.arcade_games.breakout import BreakoutEnv
from noeira.render.sdl.sdl_keyboard import get_keyboard_state
from noeira.render.sdl.sdl_scancode import Scancode
from std.memory.alloc import unsafe_alloc


def main() raises:
    print("=== Playable Breakout ===")
    print(
        "Controls: LEFT/RIGHT arrows to move, SPACE to fire, close window to"
        " quit"
    )

    var env = BreakoutEnv[DType.float64]()
    _ = env.init_renderer()
    _ = env.reset_obs_list()

    var numkeys_ptr = unsafe_alloc[Int32](1)
    numkeys_ptr[] = 0

    while env.is_renderer_open():
        # Render first — pumps SDL events
        env.render_frame()

        # Read keyboard
        var keys = get_keyboard_state(numkeys_ptr)

        # Actions: 0=NOOP, 1=FIRE, 2=LEFT, 3=RIGHT
        var action = 0
        if keys[unsafe_offset=Int(Scancode.SCANCODE_SPACE)]:
            action = 1
        elif keys[unsafe_offset=Int(Scancode.SCANCODE_LEFT)]:
            action = 2
        elif keys[unsafe_offset=Int(Scancode.SCANCODE_RIGHT)]:
            action = 3

        var result = env.step_obs(action)
        var done = result[2]

        if done:
            print(
                "Game over! Score:",
                Int(env.state[49]),
                " Lives left:",
                Int(env.state[6]),
            )
            _ = env.reset_obs_list()

        env.renderer_delay(16)  # ~60 fps

    numkeys_ptr.unsafe_free()
    env.close_renderer()
    print("=== Done ===")
