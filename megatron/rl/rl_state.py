# Copyright (c) 2026, OpenEuroLLM. All rights reserved.
"""RL checkpoint state: what a resumed RL run needs besides the Megatron checkpoint.

Saved by rank 0 next to every Megatron checkpoint (``<save>/iter_XXXXXXX/rl_state.pkl``) and
restored when the rollout agent is first built after a (non-finetune) load:

- per sub-agent: the task sampler position (``TaskSet.state_dict``: RNG state + the rest of the
  current epoch), the adaptive-sampling collection counter (it seeds the NGU coins), and the NGU
  carry-over queue (``agent._ngu_pending``): each carried prompt's task, its kept completions
  (tokens, vLLM logprobs, rewards, the collection each was generated in), evicted-reward counts,
  and the completions cut by the collection deadline, which are continued after the resume;
- rank 0's Python and NumPy global RNG states.

Megatron's own checkpoint holds the weights, the optimizer, the iteration and the torch / CUDA
RNG (unless ``--no-save-rng``).

"Exact" resume (rl_validation.md): the RL state digest after a restore equals the digest the
uninterrupted run had at the same iteration, so the resumed run continues with the same task
sequence, the same carried prompts and the same partial completions. The completions sampled
after the resume are not bit-identical to the uninterrupted run's: vLLM sampling is not
reproducible across server restarts and batch compositions (and with NGU every later decision
depends on those samples).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import pickle
import random
from collections import deque
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

VERSION = 1
FILENAME = "rl_state.pkl"


def sub_agents(agent) -> list:
    return list(getattr(agent, "agents", None) or [agent])


def _prompt_state_dict(state) -> dict:
    if state.task is None:
        raise ValueError(
            "an NGU carry-over prompt has no task (its agent's prepare_group_rollout does not set "
            "GroupRolloutParams.task), so it cannot be checkpointed")
    return {f.name: getattr(state, f.name) for f in dataclasses.fields(state) if f.name != "params"}


def agent_state(agent) -> dict:
    out: dict[str, Any] = {"env_id": getattr(agent, "env_id", None)}
    ds = getattr(agent, "_train", None)
    if ds is not None and hasattr(ds, "state_dict"):
        out["train"] = ds.state_dict()
    if hasattr(agent, "_adaptive_collection"):
        out["collection"] = agent._adaptive_collection
    out["pending"] = [_prompt_state_dict(s) for s in (getattr(agent, "_ngu_pending", None) or [])]
    return out


def load_agent_state(agent, state: dict) -> None:
    from .agent.adaptive_sampling import PromptState

    if state.get("env_id") != getattr(agent, "env_id", None):
        raise ValueError(f"RL state of env {state.get('env_id')!r} for agent {getattr(agent, 'env_id', None)!r}")
    if "train" in state:
        agent._train.load_state_dict(state["train"])
    if "collection" in state:
        agent._adaptive_collection = state["collection"]
    agent._ngu_pending = deque(PromptState(params=None, **d) for d in state.get("pending", []))


def rl_state(agent) -> dict:
    return {
        "version": VERSION,
        "agents": [agent_state(a) for a in sub_agents(agent)],
        "py_random": random.getstate(),
        "np_random": np.random.get_state(),
    }


def dumps(agent) -> bytes:
    return pickle.dumps(rl_state(agent), protocol=pickle.HIGHEST_PROTOCOL)


def restore(agent, blob: bytes) -> dict:
    state = pickle.loads(blob)
    if state.get("version") != VERSION:
        raise ValueError(f"RL state version {state.get('version')} (expected {VERSION})")
    subs = sub_agents(agent)
    if len(subs) != len(state["agents"]):
        raise ValueError(f"RL state has {len(state['agents'])} agents, the run {len(subs)}")
    for a, s in zip(subs, state["agents"]):
        load_agent_state(a, s)
    random.setstate(state["py_random"])
    np.random.set_state(state["np_random"])
    return state


def _canonical(obj):
    """A JSON-able canonical form (pickle bytes depend on hash seeds via pydantic's field sets)."""
    if hasattr(obj, "model_dump"):
        d = obj.model_dump()
        d.pop("routed_experts", None)
        return _canonical(d)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _canonical({f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)})
    if isinstance(obj, dict):
        return {str(k): _canonical(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple, deque)):
        return [_canonical(x) for x in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(_canonical(x) for x in obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    if isinstance(obj, float):
        return repr(obj)
    if obj is None or isinstance(obj, (str, int, bool)):
        return obj
    if hasattr(obj, "_asdict"):  # NamedTuple (EpisodeResult)
        return _canonical(obj._asdict())
    return repr(obj)


def digest(state_or_blob) -> str:
    state = pickle.loads(state_or_blob) if isinstance(state_or_blob, bytes) else state_or_blob
    text = json.dumps(_canonical(state), sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def summary(state_or_blob) -> str:
    state = pickle.loads(state_or_blob) if isinstance(state_or_blob, bytes) else state_or_blob
    parts = []
    for a in state["agents"]:
        pend = a.get("pending", [])
        cut = sum(len(p.get("round_cut") or []) for p in pend)
        kept = sum(len(p.get("kept") or []) for p in pend)
        left = len(a["train"]["order"]) if "train" in a else None
        parts.append(f"{a.get('env_id')}: collection={a.get('collection')} pending={len(pend)} "
                     f"kept={kept} cut={cut} epoch_left={left}")
    return "; ".join(parts)


def state_path(root: str, iteration: int) -> str:
    return os.path.join(root, f"iter_{iteration:07d}", FILENAME)


def write(path: str, blob: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(blob)
    os.replace(tmp, path)
