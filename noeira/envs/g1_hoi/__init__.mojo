"""The Unitree G1 carrying a box along a clip (after NablaPO's "hoi" demo).

    clip.mojo     OmniRetarget's clip at the control rate
    task.mojo     rewards, observations, endings, their derivatives: one world
    env.mojo      `G1HoiEnv`: the worlds on the device, forwards and back
    starts.mojo   the clip's frames that an episode may start at
"""
