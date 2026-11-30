# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
from dataclasses import dataclass
from typing import Literal

from megatron.core.fault_injector import FaultInjectorConfig


@dataclass(kw_only=True)
class RerunStateMachineConfig:
    """Configuration for the rerun state machine used for result validation or stats."""

    error_injection_rate: int = 0
    """Rate at which to inject unexpected results, e.g. 1000 means
    once every 1000 result validations"""

    error_injection_type: Literal["correct_result", "transient_error", "persistent_error"] = (
        "transient_error"
    )
    """Type of error to inject. """

    rerun_mode: Literal["disabled", "validate_results", "report_stats", "retry_transient"] = (
        "validate_results"
    )
    """Use re-run engine to validate results (default) or to emit stats
    on variability of computations due to non-deterministic algorithms.
    retry_transient: rerun a step whose validation failed (e.g. one rank's NaN loss) in place and
    continue when the rerun passes; a failure that repeats in the rerun is fatal."""

    rerun_skip_reproducible_max: int = 0
    """With rerun_mode retry_transient: a failure that repeats in the in-place rerun skips the
    step (no optimizer update, data consumed) instead of failing the job, at most this many times
    per job; 0 keeps such a failure fatal."""

    check_for_nan_in_loss: bool = True
    """Check for NaN in the loss."""

    check_for_spiky_loss: bool = False
    """Check for spiky loss."""


@dataclass(kw_only=True)
class StragglerDetectionConfig:
    """Configuration settings for detecting and logging GPU stragglers."""

    log_straggler: bool = False
    """If set, tracks and logs straggler per GPU."""

    straggler_ctrlr_port: int = 65535
    """Port number to toggle StragglerDetector on/off at runtime"""

    straggler_minmax_count: int = 1
    """Number of ranks to report with high/low estimated throughput"""

    disable_straggler_on_startup: bool = False
    """If set, StragglerDetector is disabled on startup."""
