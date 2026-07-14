"""Trains a fresh agent for the "Confounders" Pycoworld level from scratch.

The original repo only ships inference code (impala_net.py, impala_agent.py)
plus pretrained checkpoints hosted on a GCS bucket that is no longer publicly
accessible (returns 403 for every object as of 2026). This script trains a
replacement agent using the same RecurrentConvNet architecture, so the causal
analysis experiments in this repo can be reproduced without those checkpoints.

Algorithm: on-policy actor-critic (REINFORCE with a learned value baseline),
computed over full episodes with Monte Carlo returns. This is a single-actor
reduction of IMPALA -- V-trace's off-policy correction is a no-op when the
behavior policy exactly matches the target policy, which holds here since we
collect one episode and update on it immediately.

Run from the parent directory of this repo:
    python agent_debugger/train_confounders_agent.py
"""
import time

import pycolab_numpy2_compat  # noqa: F401  (must run before pycoworld env is built)
import dill
import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import optax

from agent_debugger.src import impala_net
from agent_debugger.src.pycoworld import environment as pcw_env

LEVEL = "grass_sand_uncorrelated"
NUM_ACTIONS = 4
EPISODE_LENGTH = 20
LEARNING_RATE = 5e-4
NUM_EPISODES = 8000
GAMMA = 0.97
ENTROPY_COST = 0.01
VALUE_COST = 0.5
LOG_EVERY = 200
CHECKPOINT_PATH = "confounders_b_trained.dill"


def net_factory():
    return impala_net.RecurrentConvNet(
        num_actions=NUM_ACTIONS,
        conv_widths=(128, 128, 128),
        conv_kernels=(3, 3, 3),
        padding="SAME",
        torso_widths=(128,),
        lstm_width=128,
        head_widths=(128,),
    )


def _forward(timestep, state):
    return net_factory()(timestep, state)


def _initial_state(batch_size):
    return net_factory().initial_state(batch_size)


forward_t = hk.without_apply_rng(hk.transform(_forward))
initial_state_t = hk.transform(_initial_state)


def build_env(seed: int):
    return pcw_env.build_environment(level=LEVEL, seed=seed, episode_length=EPISODE_LENGTH)


def make_timestep(board: np.ndarray):
    return type("TS", (), {"observation": {"board": board}})()


def collect_episode(params, rng, episode_idx):
    """Rolls out one episode with the current policy (no gradient tracking)."""
    env = build_env(seed=episode_idx)
    timestep = env.reset()

    state_rng, act_rng = jax.random.split(rng)
    state = initial_state_t.apply(params, state_rng, batch_size=1)

    boards, actions, rewards = [], [], []
    for _ in range(EPISODE_LENGTH):
        board = timestep.observation["board"].astype(np.float32)
        net_out, state = forward_t.apply(params, timestep, state)

        act_rng, sample_rng = jax.random.split(act_rng)
        action = int(jax.random.categorical(sample_rng, net_out.policy_logits))

        boards.append(board)
        actions.append(action)

        timestep = env.step(action)
        reward = timestep.reward if timestep.reward is not None else 0.0
        rewards.append(reward)

        if timestep.step_type.last():
            break

    length = len(actions)
    pad = EPISODE_LENGTH - length
    board_shape = boards[0].shape
    boards = np.stack(boards + [np.zeros(board_shape, dtype=np.float32)] * pad)
    actions = np.array(actions + [0] * pad, dtype=np.int32)
    rewards = np.array(rewards + [0.0] * pad, dtype=np.float32)
    mask = np.array([1.0] * length + [0.0] * pad, dtype=np.float32)
    return boards, actions, rewards, mask, sum(rewards[:length])


def discounted_returns(rewards):
    def scan_fn(carry, reward):
        new_carry = reward + GAMMA * carry
        return new_carry, new_carry

    _, returns = jax.lax.scan(scan_fn, 0.0, rewards[::-1])
    return returns[::-1]


def loss_fn(params, init_state, boards, actions, rewards, mask):
    returns = discounted_returns(rewards)

    def step(state, board):
        timestep = make_timestep(board)
        net_out, next_state = forward_t.apply(params, timestep, state)
        return next_state, net_out

    _, net_outs = jax.lax.scan(step, init_state, boards)
    policy_logits, values = net_outs.policy_logits, net_outs.value

    log_probs_all = jax.nn.log_softmax(policy_logits)
    log_probs = jnp.take_along_axis(log_probs_all, actions[:, None], axis=-1).squeeze(-1)

    advantages = jax.lax.stop_gradient(returns - values)
    policy_loss = -jnp.sum(mask * log_probs * advantages)
    value_loss = jnp.sum(mask * jnp.square(returns - values))

    probs = jax.nn.softmax(policy_logits)
    entropy = -jnp.sum(probs * log_probs_all, axis=-1)
    entropy_loss = -jnp.sum(mask * entropy)

    n_valid = jnp.sum(mask)
    total = (policy_loss + VALUE_COST * value_loss + ENTROPY_COST * entropy_loss) / jnp.maximum(
        n_valid, 1.0
    )
    return total


def make_update_fn(optimizer):
    @jax.jit
    def update(params, opt_state, init_state, boards, actions, rewards, mask):
        grads = jax.grad(loss_fn)(params, init_state, boards, actions, rewards, mask)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state

    return update


def main():
    rng = jax.random.PRNGKey(0)
    env = build_env(seed=0)
    first_timestep = env.reset()

    init_state_rng, init_params_rng = jax.random.split(rng)
    dummy_params = initial_state_t.init(init_state_rng, batch_size=1)
    zero_state = initial_state_t.apply(dummy_params, init_state_rng, batch_size=1)
    params = forward_t.init(init_params_rng, first_timestep, zero_state)

    optimizer = optax.adam(LEARNING_RATE)
    opt_state = optimizer.init(params)
    update = make_update_fn(optimizer)

    print(f"Training on level '{LEVEL}' for {NUM_EPISODES} episodes...")
    start = time.time()
    recent_rewards = []
    for episode_idx in range(NUM_EPISODES):
        rng, episode_rng = jax.random.split(rng)
        boards, actions, rewards, mask, total_reward = collect_episode(
            params, episode_rng, episode_idx
        )
        recent_rewards.append(total_reward)

        state_rng = jax.random.fold_in(rng, episode_idx)
        init_state = initial_state_t.apply(params, state_rng, batch_size=1)

        params, opt_state = update(
            params, opt_state, init_state, jnp.array(boards), jnp.array(actions),
            jnp.array(rewards), jnp.array(mask),
        )

        if (episode_idx + 1) % LOG_EVERY == 0:
            avg_reward = np.mean(recent_rewards[-LOG_EVERY:])
            elapsed = time.time() - start
            print(
                f"episode {episode_idx + 1}/{NUM_EPISODES} | "
                f"avg reward (last {LOG_EVERY}) = {avg_reward:.3f} | "
                f"elapsed = {elapsed:.1f}s"
            )

    with open(CHECKPOINT_PATH, "wb") as f:
        dill.dump(params, f)
    print(f"\nSaved trained params to {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()
