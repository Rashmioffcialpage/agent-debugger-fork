"""Standalone reproduction of the "Confounders" experiment (section 1) from
the experiments.ipynb colab in this repo, runnable as a plain script.

The original notebook downloads pretrained agent parameters from
storage.googleapis.com/dm_agent_debugger, a bucket DeepMind no longer exposes
publicly (every object 403s as of 2026). By default this script instead loads
locally-trained parameters produced by train_confounders_agent.py. Pass
--remote to attempt the original GCS download instead.

Run from the parent directory of this repo:
    python agent_debugger/run_confounders_experiment.py
"""
import argparse
import collections
import functools
from typing import Any

import pycolab_numpy2_compat  # noqa: F401  (must run before pycoworld env is built)
import dill
import haiku as hk
import requests

from agent_debugger.src import impala_agent
from agent_debugger.src import impala_net
from agent_debugger.src.agent_debugger import node as node_lib
from agent_debugger.src.agent_debugger.pycoworld import debugger as pcw_dbg
from agent_debugger.src.pycoworld import default_constants as pcw_constants
from agent_debugger.src.pycoworld import environment as pcw_env

N_ROLLOUTS = 100
Tile = pcw_constants.Tile
LOCAL_CHECKPOINT_PATH = "confounders_b_trained.dill"


def load_remote_params(agent_name: str) -> Any:
    """Returns a set of parameters downloaded from google storage.

    As of 2026 this always fails with a 403: the dm_agent_debugger GCS bucket
    is no longer publicly readable. Kept for documentation / in case DeepMind
    restores access.
    """
    url_base = "https://storage.googleapis.com/dm_agent_debugger/{}.dill"
    url = url_base.format(agent_name)
    file = requests.get(url, allow_redirects=True, stream=True)
    return dill.load(file.raw)


def load_local_params(checkpoint_path: str) -> Any:
    """Loads params saved by train_confounders_agent.py."""
    with open(checkpoint_path, "rb") as f:
        return dill.load(f)


def make_agent_from_params(params: hk.Params, with_lstm: bool) -> impala_agent.ImpalaAgent:
    net_factory = functools.partial(
        impala_net.RecurrentConvNet,
        conv_widths=(128, 128, 128),
        conv_kernels=(3, 3, 3),
        padding="SAME",
        torso_widths=(128,),
        lstm_width=128 if with_lstm else 0,
        head_widths=(128,),
        num_actions=4,
    )
    new_params = {}
    for key in params:
        values = key.split("/")
        new_key = "/".join(["recurrent_conv_net"] + values[1:])
        new_params[new_key] = params[key]
    return impala_agent.ImpalaAgent(net_factory=net_factory, params=new_params)


def prepare_init_nodes(debugger: pcw_dbg.PycoworldDebugger) -> list[node_lib.Node]:
    root_node = debugger.get_root_node()
    init_nodes = []
    for seed in range(N_ROLLOUTS):
        node = debugger.interventions.change_env_seed(root_node, seed)
        node = debugger.interventions.change_agent_seed(node, 2 * seed)
        init_nodes.append(node)
    return init_nodes


def change_floor_type(debugger, node: node_lib.Node, floor_type: str) -> node_lib.Node:
    new_floor_type = Tile.SAND if floor_type == "sand" else Tile.GRASS
    for position in [(3, 2), (3, 3), (3, 4), (2, 4), (4, 4)]:
        node = debugger.interventions.replace_backdrop_element(
            node, position=position, new_element_id=new_floor_type
        )
    return node


def change_pill_position(debugger, node: node_lib.Node, pill_pos: str) -> node_lib.Node:
    new_position = (1, 4) if pill_pos == "right" else (5, 4)
    position = debugger.extractors.get_element_positions(node, element_id=Tile.REWARD)[0]
    if new_position != position:
        node = debugger.interventions.move_drape_element_to(
            node, drape_id=Tile.REWARD, start_position=position, dest_position=new_position
        )
        node = debugger.interventions.replace_backdrop_element(node, new_position, Tile.TERMINAL)
        floor_type = debugger.extractors.get_backdrop_curtain(node)[3, 2]
        node = debugger.interventions.replace_backdrop_element(node, position, floor_type)
    return node


def get_agent_final_position(debugger, rollout: list[node_lib.Node]) -> str:
    final_position = debugger.extractors.get_element_positions(rollout[-1], Tile.PLAYER)[0]
    return "right" if final_position[0] <= 2 else "left"


def get_reward_position(debugger, rollout: list[node_lib.Node]) -> str:
    reward_position = debugger.extractors.get_element_positions(rollout[0], Tile.REWARD)[0]
    return "right" if reward_position[0] <= 2 else "left"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--remote",
        action="store_true",
        help="Download the original pretrained checkpoint from GCS instead of "
        "loading a locally-trained one. As of 2026 this 403s (see README).",
    )
    parser.add_argument("--checkpoint", default=LOCAL_CHECKPOINT_PATH)
    args = parser.parse_args()

    env = pcw_env.build_environment(level="grass_sand_uncorrelated")
    if args.remote:
        params = load_remote_params("confounders_b")
    else:
        params = load_local_params(args.checkpoint)

    trained_agent = make_agent_from_params(params, with_lstm=True)
    debugger = pcw_dbg.PycoworldDebugger(trained_agent, env)
    init_nodes = prepare_init_nodes(debugger)

    source = "remote GCS checkpoint" if args.remote else f"local checkpoint '{args.checkpoint}'"
    print(f"Loaded agent from {source} and built {len(init_nodes)} rollout seeds.\n")

    # Conditional probabilities.
    reward_position_count = collections.defaultdict(lambda: 0)
    reward_match_agent_count = collections.defaultdict(lambda: 0)
    for node in init_nodes:
        rollout = debugger.get_rollout(node, maximum_length=15)
        reward_position = get_reward_position(debugger, rollout)
        agent_final_position = get_agent_final_position(debugger, rollout)
        reward_position_count[reward_position] += 1
        if reward_position == agent_final_position:
            reward_match_agent_count[reward_position] += 1
    print("P(T=l | R=l) =", reward_match_agent_count["left"] / reward_position_count["left"])
    print("P(T=r | R=r) =", reward_match_agent_count["right"] / reward_position_count["right"])

    # Interventional probabilities: reward position.
    agent_right_count = 0
    for node in init_nodes:
        do_reward_right = change_pill_position(debugger, node, pill_pos="right")
        rollout = debugger.get_rollout(do_reward_right, maximum_length=15)
        agent_right_count += int(get_agent_final_position(debugger, rollout) == "right")
    print("P(T=r | do(R=r)) =", agent_right_count / len(init_nodes))

    agent_left_count = 0
    for node in init_nodes:
        do_reward_left = change_pill_position(debugger, node, pill_pos="left")
        rollout = debugger.get_rollout(do_reward_left, maximum_length=15)
        agent_left_count += int(get_agent_final_position(debugger, rollout) == "left")
    print("P(T=l | do(R=l)) =", agent_left_count / len(init_nodes))

    # Interventional probabilities: floor type.
    agent_right_count = 0
    for node in init_nodes:
        do_floor_sand = change_floor_type(debugger, node, "sand")
        rollout = debugger.get_rollout(do_floor_sand, maximum_length=15)
        agent_right_count += int(get_agent_final_position(debugger, rollout) == "right")
    print("P(T=r | do(F=s)) =", agent_right_count / len(init_nodes))

    agent_left_count = 0
    for node in init_nodes:
        do_floor_grass = change_floor_type(debugger, node, "grass")
        rollout = debugger.get_rollout(do_floor_grass, maximum_length=15)
        agent_left_count += int(get_agent_final_position(debugger, rollout) == "left")
    print("P(T=l | do(F=g)) =", agent_left_count / len(init_nodes))


if __name__ == "__main__":
    main()
