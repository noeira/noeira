"""The Unitree G1 following a joystick (after NablaPO's demo).

    task.mojo     rewards, observations, their derivatives: one world
    gait.mojo     the clock and the gait a command asks for
    chance.mojo   commands, pushes, starts, robots that differ
    env.mojo      `G1JoystickEnv`, a `DiffBatchedEnv`
"""

from .env import G1JoystickEnv, JoystickOptions
