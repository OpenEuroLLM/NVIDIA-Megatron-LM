# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""RerunMode.RETRY_TRANSIENT: a step whose validation fails (one rank's NaN loss) is rerun in place on
the same micro-batches and training continues when the rerun passes; a failure in the rerun raises.

Single process: the cross-rank any-reduction is replaced by the identity.
"""

import math

import pytest
import torch

from megatron.core.rerun_state_machine import (
    RerunDataIterator,
    RerunDiagnostic,
    RerunErrorInjector,
    RerunMode,
    RerunState,
    RerunStateMachine,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="saves the CUDA RNG state")


def _machine(**kwargs):
    machine = RerunStateMachine(mode=RerunMode.RETRY_TRANSIENT, **kwargs)
    machine._reduce_any = lambda value: tuple(value) if isinstance(value, list) else value
    return machine


def _step(machine, data, losses, grad_ok=None):
    """One train_step: the loop of training.train_step with a loss check and a later 'grad' check.
    ``losses`` yields the loss of each pass; returns the batches every pass consumed."""
    passes = []
    while machine.should_run_forward_backward(data):
        batch = next(data)
        passes.append(batch)
        loss = torch.tensor(next(losses))
        machine.validate_result(
            result=loss, rejection_func=torch.isnan, message="found NaN in loss", fatal=True
        )
        if grad_ok is not None:
            machine.validate_result(
                result=torch.tensor(next(grad_ok)),
                rejection_func=torch.isnan,
                message="found NaN in grad",
                fatal=True,
            )
    return passes


def _monitor():
    import megatron.core.rerun_state_machine as rsm

    return rsm


@pytest.fixture(autouse=True)
def _global_machine(monkeypatch):
    # RerunDataIterator asks the global machine whether to keep the batches for a replay
    holder = {}

    def get():
        return holder["machine"]

    monkeypatch.setattr(_monitor(), "get_rerun_state_machine", get)
    yield holder


def test_clean_step_runs_once(_global_machine):
    machine = _global_machine["machine"] = _machine()
    data = RerunDataIterator(iter(range(10)))
    assert _step(machine, data, iter([1.0])) == [0]
    assert _step(machine, data, iter([1.0])) == [1]
    assert machine.should_checkpoint_and_exit() == (False, False, 0)
    assert machine.retries == 0


def test_transient_nan_is_rerun_on_the_same_batch_and_training_continues(_global_machine):
    machine = _global_machine["machine"] = _machine()
    data = RerunDataIterator(iter(range(10)))
    assert _step(machine, data, iter([1.0])) == [0]
    passes = _step(machine, data, iter([math.nan, 1.0]))
    assert passes == [1, 1], "the rerun must replay the failed step's micro-batch"
    assert machine.retries == 1
    assert machine.state == RerunState.NOT_RUNNING_YET
    assert machine.should_checkpoint_and_exit() == (False, False, 0)
    assert _step(machine, data, iter([1.0])) == [2], "the next step reads the next batch"


def test_nan_on_the_first_step_of_a_job_is_retried_too(_global_machine):
    """Upstream's validate mode skips the first iteration (checkpoint concerns that do not apply to
    an in-place retry); a first-step NaN must neither pass silently nor be lost."""
    machine = _global_machine["machine"] = _machine()
    data = RerunDataIterator(iter(range(10)))
    assert _step(machine, data, iter([math.nan, 1.0])) == [0, 0]
    assert machine.retries == 1


def test_reproducible_nan_raises_in_the_rerun(_global_machine):
    machine = _global_machine["machine"] = _machine()
    data = RerunDataIterator(iter(range(10)))
    with pytest.raises(RuntimeError, match="again in the in-place rerun"):
        _step(machine, data, iter([math.nan, math.nan]))


def test_any_other_failure_in_the_rerun_raises(_global_machine):
    """The rerun's loss is fine but its gradients are not: nothing non-finite may reach the
    optimizer, whichever check fires."""
    machine = _global_machine["machine"] = _machine()
    data = RerunDataIterator(iter(range(10)))
    with pytest.raises(RuntimeError, match="found NaN in grad"):
        _step(machine, data, iter([math.nan, 1.0]), grad_ok=iter([math.nan, math.nan]))


def test_nan_gradients_after_a_nan_loss_request_one_rerun(_global_machine):
    """In the failed pass the NaN reaches the gradients too (reduced to every rank): one rerun."""
    machine = _global_machine["machine"] = _machine()
    data = RerunDataIterator(iter(range(10)))
    passes = _step(machine, data, iter([math.nan, 1.0]), grad_ok=iter([math.nan, 1.0]))
    assert passes == [0, 0]
    assert machine.retries == 1


def test_validation_outside_the_step_behaves_like_disabled(_global_machine):
    machine = _global_machine["machine"] = _machine()
    with pytest.raises(RuntimeError, match="Unexpected result"):
        machine.validate_result(
            result=torch.tensor(math.nan), rejection_func=torch.isnan, message="x", fatal=True
        )
    machine.validate_result(
        result=torch.tensor(math.nan), rejection_func=torch.isnan, message="x", fatal=False
    )


def test_injected_transient_error_is_retried_every_time(_global_machine):
    machine = _global_machine["machine"] = _machine(
        error_injector=RerunErrorInjector(
            error_injection_rate=1, error_injection_type=RerunDiagnostic.TRANSIENT_ERROR
        )
    )
    data = RerunDataIterator(iter(range(10)))
    assert _step(machine, data, iter([1.0, 1.0])) == [0, 0]
    assert _step(machine, data, iter([1.0, 1.0])) == [1, 1]
    assert machine.retries == 2


def test_reproducible_failure_skips_the_step_within_the_budget(_global_machine):
    machine = _global_machine["machine"] = _machine()
    machine.skip_reproducible_max = 1
    data = RerunDataIterator(iter(range(10)))
    assert _step(machine, data, iter([math.nan, math.nan])) == [0, 0]
    assert machine.consume_skip_step() is True
    assert machine.consume_skip_step() is False, "the skip is consumed once"
    assert machine.skips == 1 and machine.retries == 0
    assert machine.should_checkpoint_and_exit() == (False, False, 0)
    assert _step(machine, data, iter([1.0])) == [1], "training goes on with the next batch"
    assert machine.consume_skip_step() is False
    # the budget is spent: the next reproducible failure is fatal again
    with pytest.raises(RuntimeError, match="again in the in-place rerun"):
        _step(machine, data, iter([math.nan, math.nan]))


def test_skip_budget_zero_keeps_reproducible_failures_fatal(_global_machine):
    machine = _global_machine["machine"] = _machine()
    data = RerunDataIterator(iter(range(10)))
    with pytest.raises(RuntimeError):
        _step(machine, data, iter([math.nan, math.nan]))


def test_transient_failure_does_not_spend_the_skip_budget(_global_machine):
    machine = _global_machine["machine"] = _machine()
    machine.skip_reproducible_max = 1
    data = RerunDataIterator(iter(range(10)))
    _step(machine, data, iter([math.nan, 1.0]))
    assert machine.consume_skip_step() is False and machine.skips == 0 and machine.retries == 1


def test_rng_state_is_restored_for_the_rerun(_global_machine):
    machine = _global_machine["machine"] = _machine()
    data = RerunDataIterator(iter(range(10)))
    draws = []
    losses = iter([math.nan, 1.0])
    while machine.should_run_forward_backward(data):
        next(data)
        draws.append(torch.rand(3, device="cuda").tolist())
        machine.validate_result(
            result=torch.tensor(next(losses)), rejection_func=torch.isnan, message="m", fatal=True
        )
    assert draws[0] == draws[1]
