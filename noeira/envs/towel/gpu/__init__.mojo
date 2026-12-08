"""The SO-101 and a towel on an NVIDIA GPU, N worlds at once
(`towel_gpu_env.So101TowelBatchedGpuEnv`, a `BatchedEnv`): the CPU env's
definition (`So101TowelEnv`) over a physics step that runs entirely on the
device.

Modules: `towel_gpu_env` (the env), `tables` (its host tables from the CPU
env's model), `env_kernels` (action, reset, observation and reward),
`chain` (the step's glue kernels), `shell`, `flex_contacts`, `arm_rows`,
`newton` (the step's stages), `params` (the worlds' physical parameters),
`config` (the dtype switch).
"""
