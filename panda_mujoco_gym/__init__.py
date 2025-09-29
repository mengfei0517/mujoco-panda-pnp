import os
from gymnasium.envs.registration import register

ENV_IDS = []

# 注册基础环境
for task in ["ShelfPNP"]:
    for reward_type in ["sparse", "dense"]:
        reward_suffix = "Dense" if reward_type == "dense" else "Sparse"
        env_id = f"Franka{task}{reward_suffix}-v0"

        register(
            id=env_id,
            entry_point=f"panda_mujoco_gym.envs:Franka{task}Env",
            kwargs={"reward_type": reward_type},
            max_episode_steps=300,
        )

        ENV_IDS.append(env_id)

# 注册视觉环境
for task in ["ShelfPNP"]:
    for reward_type in ["sparse", "dense"]:
        reward_suffix = "Dense" if reward_type == "dense" else "Sparse"
        env_id = f"VisionBasedFranka{task}{reward_suffix}-v0"

        register(
            id=env_id,
            entry_point=f"panda_mujoco_gym.envs:VisionBasedFranka{task}Env",
            kwargs={"reward_type": reward_type},
            max_episode_steps=300,
        )

        ENV_IDS.append(env_id)


