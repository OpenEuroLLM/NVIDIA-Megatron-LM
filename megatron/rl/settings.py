# Copyright (c) 2026, OpenEuroLLM.
"""OELLM RL switches: Megatron flags with the older ``OELLM_RL_*`` environment variables as
overrides (back-compat for the GPU test suites and job scripts).

An environment variable that is set and non-empty wins over the flag; otherwise the flag's value
(``args.<attr>``), otherwise ``default`` (args without the attribute, e.g. unit-test namespaces).
"""

import os
from typing import Any, Callable

# flag attribute -> (environment variable, default)
ENV_OVERRIDES = {
    'rl_async_max_ahead': ('OELLM_RL_ASYNC_MAX_AHEAD', 0),
    'rl_vllm_server_wait_s': ('OELLM_RL_VLLM_SERVER_WAIT_S', 600.0),
    'rl_vllm_probe_timeout': ('OELLM_RL_VLLM_PROBE_TIMEOUT', 10.0),
    'rl_vllm_pause_mode': ('OELLM_RL_VLLM_PAUSE_MODE', 'wait'),
    'rl_vllm_dp_ranks': ('OELLM_RL_VLLM_DP_RANKS', None),
    'rl_vllm_prefix_affinity': ('OELLM_RL_VLLM_AFFINITY', True),
    'rl_vllm_mode_flag': ('OELLM_RL_VLLM_MODE_FLAG', False),
    'rl_state_digest': ('OELLM_RL_STATE_DIGEST', False),
    'rl_freeze': ('OELLM_RL_FREEZE', 'none'),
    'rl_push_mtp': ('OELLM_RL_PUSH_MTP', False),
    'rl_infra_recollect': ('OELLM_RL_INFRA_RECOLLECT', 3),
    'rl_infra_wait_s': ('OELLM_RL_INFRA_WAIT_S', 30.0),
    # admitted-group mix guard (megatron/rl/mix_guard.py): tolerance in share units, window
    'rl_mix_guard_tol': ('OELLM_RL_MIX_GUARD_TOL', 0.10),
    'rl_mix_guard_window': ('OELLM_RL_MIX_GUARD_WINDOW', 8),
}


def _as_bool(v: str) -> bool:
    return v.strip().lower() not in ('0', 'false', 'no', 'off', '')


def rl_setting(attr: str, args: Any = None) -> Any:
    """The value of the RL switch ``attr`` (see ``ENV_OVERRIDES``)."""
    env, default = ENV_OVERRIDES[attr]
    if args is None:
        try:
            from megatron.training.global_vars import get_args

            args = get_args()
        except Exception:  # args not initialised (unit tests)
            args = None
    value = getattr(args, attr, None) if args is not None else None
    if value is None:
        value = default
    raw = os.environ.get(env)
    if raw is None or raw == '':
        return value
    cast: Callable[[str], Any]
    if isinstance(default, bool):
        cast = _as_bool
    elif isinstance(default, int):
        cast = int
    elif isinstance(default, float):
        cast = float
    elif attr == 'rl_vllm_dp_ranks':
        cast = int
    else:
        cast = str
    return cast(raw)
