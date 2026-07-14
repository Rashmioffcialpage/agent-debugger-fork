# Causal Analysis of Agent Behavior for AI Safety (fork, with working setup)

This is a fork of [google-deepmind/agent_debugger](https://github.com/google-deepmind/agent_debugger),
updated to actually run in 2026. The original README follows below; this
section documents what changed and why.

## Why this fork exists

The original repo's `experiments.ipynb` colab downloads pretrained agent
weights from `storage.googleapis.com/dm_agent_debugger`. **That bucket is no
longer publicly readable** — every object 403s with `AccessDenied` as of
2026-07, for anonymous requests. Since every one of the notebook's 6
experiment sections calls the same `load_params()` against that bucket, none
of them can be reproduced as originally written.

On top of that, the repo hasn't been touched since June 2023 and its
`requirements.txt` pins nothing, so `pip install -r requirements.txt` today
pulls current numpy/jax, which breaks the (equally unmaintained) `pycolab`
dependency in three separate ways. See `pycolab_numpy2_compat.py` for details
and fixes:

1. `ascii_art_to_uint8_nparray` passes a generator to `np.vstack`, which
   numpy 2.x's dispatcher rejects.
2. `ascii_art_to_game` calls `int()` on 1-element numpy arrays, which numpy
   2.x also rejects (`only 0-dimensional arrays can be converted to Python
   scalars`).
3. `pycolab.engine.Palette.__getattr__` recurses infinitely when
   `copy.deepcopy` (used internally by `PycoworldDebugger` to snapshot
   environment state) probes a bare, not-yet-initialized instance.

### What's new in this fork

- **`pycolab_numpy2_compat.py`** — monkey-patches the three breaks above.
  Import it before building any pycoworld environment.
- **`train_confounders_agent.py`** — trains a replacement agent for the
  "Confounders" experiment (section 1) from scratch, since the original
  checkpoint is unreachable. Uses the repo's existing `RecurrentConvNet`
  architecture with an on-policy actor-critic (REINFORCE + value baseline,
  Monte Carlo returns) — a single-actor reduction of IMPALA, since V-trace's
  off-policy correction is a no-op when the behavior and target policies are
  identical, which holds here (one episode collected, then one update, per
  iteration).
- **`evaluate_confounders_agent.py`** — greedy (non-sampling) policy
  evaluation, separate from the noisy training-time reward.
- **`run_confounders_experiment.py`** — the notebook's section-1 causal
  analysis (conditional + interventional probabilities), rewritten as a
  plain script that loads the locally-trained checkpoint by default
  (`--remote` attempts the original, currently-dead GCS download).
- **`confounders_b_trained.dill`** — the trained checkpoint itself, committed
  so the analysis script runs without retraining.
- **`requirements.txt`** — pinned to exact versions that are verified to
  work together (the original was unpinned).

### Results — read this before trusting the numbers

Training ran for 8,000 episodes (single process, no hyperparameter tuning,
~12 minutes on a laptop CPU). Final policy, evaluated greedily over 200 held
out seeds:

| | Random policy | Trained agent |
|---|---|---|
| Success rate | 16.5% | 52.5% |

The trained agent is clearly better than random (3.2x), so real learning
happened. But it has **not** converged to the near-perfect, reward-seeking
behavior the paper's fully-trained IMPALA agents show. Running the causal
analysis against it confirms this concretely:

```
P(T=l | R=l) = 0.057
P(T=r | R=r) = 0.979
P(T=r | do(R=r)) = 0.96
P(T=l | do(R=l)) = 0.04
P(T=r | do(F=s)) = 0.96
P(T=l | do(F=g)) = 0.04
```

`P(T=r | do(R=r))` and `P(T=r | do(R=l))` are both ≈0.96 — the agent's final
position barely changes whether the reward is forced right *or* left. It has
learned a fixed "always go right" policy, not a reward-seeking one; its 52.5%
success rate is close to the base rate of the reward randomly landing on the
right side. This is itself a valid (if unglamorous) causal-analysis result —
it demonstrates the methodology correctly identifying that this particular
agent's behavior is **not** causally driven by the reward's location — but it
is not a reproduction of the paper's published numbers, which describe a
properly reward-seeking agent.

Improving on this (more episodes, a proper distributed IMPALA setup with
multiple parallel actors, learning rate/entropy tuning, reward shaping) is
possible but out of scope for what's here now — see `train_confounders_agent.py`
if you want to pick that up.

### Running it

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Train from scratch (~12 min on CPU; writes confounders_b_trained.dill):
python train_confounders_agent.py

# Or use the checkpoint already committed in this repo. Evaluate it:
python evaluate_confounders_agent.py

# Run the causal analysis:
python run_confounders_experiment.py
```

All three must be run with the *parent* directory of this repo on
`PYTHONPATH` (the original notebook's import style, `from agent_debugger.src
import ...`, expects that):

```bash
cd ..
PYTHONPATH=. python agent_debugger/train_confounders_agent.py
```

---

## Original README

<p align="center">
  <img src="https://raw.githubusercontent.com/deepmind/agent_debugger/master/overview.jpg" alt="Overview figure"/>
</p>

This repository provides an implementation of our paper [Causal Analysis of Agent Behavior for AI Safety](https://arxiv.org/abs/2103.03938).

>As machine learning systems become more powerful they also become increasingly unpredictable and opaque.
Yet, finding human-understandable explanations of how they work is essential for their safe deployment.
This technical report illustrates a methodology for investigating the causal mechanisms that drive the behaviour of artificial agents.
Six use cases are covered, each addressing a typical question an analyst might ask about an agent.
In particular, we show that each question cannot be addressed by pure observation alone, but instead requires conducting experiments with systematically chosen manipulations so as to generate the correct causal evidence.

The main tool is the "Agent Debugger", which can be used to perform causal interventions on the environment to infer the causal model of an agent.
We currently only support the environment Pycoworld, a 2D gridworld based on the open source game engine [Pycolab](https://github.com/deepmind/pycolab).


## Usage

To reproduce the experiments of the paper, run the [experiments notebook](https://colab.research.google.com/github/deepmind/agent_debugger/blob/master/colabs/experiments.ipynb).


## Citing this work

```bibtex
@article{deletang2021causal,
  author       = {Gr{\'{e}}goire Del{\'{e}}tang and
                  Jordi Grau{-}Moya and
                  Miljan Martic and
                  Tim Genewein and
                  Tom McGrath and
                  Vladimir Mikulik and
                  Markus Kunesch and
                  Shane Legg and
                  Pedro A. Ortega},
  title        = {Causal Analysis of Agent Behavior for {AI} Safety},
  journal      = {arXiv:2103.03938},
  year         = {2021},
}
```


## License and disclaimer

Copyright 2022 DeepMind Technologies Limited

All software is licensed under the Apache License, Version 2.0 (Apache 2.0);
you may not use this file except in compliance with the Apache 2.0 license.
You may obtain a copy of the Apache 2.0 license at:
https://www.apache.org/licenses/LICENSE-2.0

All other materials are licensed under the Creative Commons Attribution 4.0
International License (CC-BY). You may obtain a copy of the CC-BY license at:
https://creativecommons.org/licenses/by/4.0/legalcode

Unless required by applicable law or agreed to in writing, all software and
materials distributed here under the Apache 2.0 or CC-BY licenses are
distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
either express or implied. See the licenses for the specific language governing
permissions and limitations under those licenses.

This is not an official Google product.
