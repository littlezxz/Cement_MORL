# cement_kiln_env/__init__.py

from gymnasium.envs.registration import register

register(
    id="CementKiln-v2",
    entry_point="CementKilnEnv.CementKilnEnv:CementKilnEnvV2"
)

register(
    id="CementKiln-v3",
    entry_point="CementKilnEnv.CementKilnEnvjingjian:CementKilnEnvV3"
)

