"""Greedy-policy evaluation of a trained Confounders agent checkpoint.

Training-time reward is noisy because actions are sampled from the policy for
exploration. This script instead runs the trained policy greedily (argmax
action every step) over many held-out seeds, giving a clean read on how often
the agent actually reaches the reward.

Run from the parent directory of this repo:
    python agent_debugger/evaluate_confounders_agent.py
"""
import argparse

import pycolab_numpy2_compat  # noqa: F401  (must run before pycoworld env is built)
import dill
import jax
import jax.numpy as jnp
import numpy as np

from agent_debugger.src.pycoworld import environment as pcw_env
from agent_debugger.train_confounders_agent import (
    CHECKPOINT_PATH,
    EPISODE_LENGTH,
    LEVEL,
    forward_t,
    initial_state_t,
)

N_EVAL_EPISODES = 200


def run_episode(params, seed):
    env = pcw_env.build_environment(level=LEVEL, seed=seed, episode_length=EPISODE_LENGTH)
    timestep = env.reset()
    state = initial_state_t.apply(params, jax.random.PRNGKey(0), batch_size=1)

    total_reward = 0.0
    for _ in range(EPISODE_LENGTH):
        net_out, state = forward_t.apply(params, timestep, state)
        action = int(jnp.argmax(net_out.policy_logits))
        timestep = env.step(action)
        total_reward += timestep.reward if timestep.reward is not None else 0.0
        if timestep.step_type.last():
            break
    return total_reward


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=CHECKPOINT_PATH)
    parser.add_argument("--episodes", type=int, default=N_EVAL_EPISODES)
    args = parser.parse_args()

    with open(args.checkpoint, "rb") as f:
        params = dill.load(f)

    rewards = [run_episode(params, seed=10_000 + i) for i in range(args.episodes)]
    rewards = np.array(rewards)

    print(f"Evaluated {args.episodes} greedy episodes on '{LEVEL}' using {args.checkpoint}")
    print(f"Mean reward:    {rewards.mean():.3f}")
    print(f"Success rate:   {(rewards > 0).mean():.3f}  (fraction of episodes reward > 0)")
    print(f"Reward std:     {rewards.std():.3f}")


if __name__ == "__main__":
    main()
