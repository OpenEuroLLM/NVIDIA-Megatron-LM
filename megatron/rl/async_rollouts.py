# Copyright (c) 2026, OpenEuroLLM. All rights reserved.
"""Full asynchronous RL: rollout collection decoupled from training (rl_validation.md §4).

A producer thread on rank 0 runs its own asyncio loop and collects one batch (= one collection of
``grpo_prompts_per_step`` groups, through the same agent / adaptive-sampling / deadline code as the
synchronous path) after another, while the trainer computes the update of the previous batch.

- **Bounded staleness.** The producer may start batch b only while fewer than ``max_ahead``
  batches are started but not yet taken by the trainer. ``max_ahead`` 1: batch b+1 is generated
  while the trainer updates on batch b ("one step off-policy"); its tokens were sampled by policy
  versions >= v - max_ahead, v = the version the trainer updates.
- **In-flight weight updates.** The trainer pushes new weights at the start of every iteration
  with ``/pause?mode=keep`` (requests freeze, their KV / CKDA state stays), push, ``/resume``:
  generation pauses only for the push. A request frozen across a push continues under the new
  weights; vLLM's per-token logprobs are those of the weights that sampled each token, so the
  IS correction pi_old / pi_inference stays exact. ``policy_epoch`` labels tokens at segment
  granularity (the epoch at a segment's first request).
- **Checkpoints.** After each batch the producer snapshots the RL state (rl_state.dumps); a
  checkpoint saves the snapshot of the last batch the trainer *took*, so a resume regenerates
  the batches that were in flight from the same sampler / carry-over state.
"""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

logger = logging.getLogger(__name__)


@dataclass
class AsyncBatch:
    index: int
    groups: list
    snapshot: bytes | None
    stats: dict = field(default_factory=dict)  # per-env adaptive stats of this collection
    started_epoch: int = 0
    finished_epoch: int = 0
    gen_seconds: float = 0.0
    started_at: float = 0.0
    finished_at: float = 0.0


class AsyncRolloutProducer:
    """Collect batches on a background thread; ``take()`` hands them to the trainer in order."""

    def __init__(self, collect: Callable[[asyncio.AbstractEventLoop], list],
                 snapshot: Callable[[], bytes | None], stats: Callable[[], dict],
                 epoch: Callable[[], int], max_ahead: int = 1) -> None:
        if max_ahead < 1:
            raise ValueError("max_ahead must be >= 1")
        self.collect, self.snapshot, self.stats, self.epoch = collect, snapshot, stats, epoch
        self.max_ahead = max_ahead
        self._slots = threading.Semaphore(max_ahead)
        self._out: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self.loop = asyncio.new_event_loop()
        self.error: BaseException | None = None
        self.taken = 0
        self.wait_seconds = 0.0
        self._thread = threading.Thread(target=self._run, name="rl-async-rollouts", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        asyncio.set_event_loop(self.loop)
        b = 0
        try:
            while not self._stop.is_set():
                while not self._slots.acquire(timeout=1.0):
                    if self._stop.is_set():
                        return
                started, e0 = time.time(), self.epoch()
                groups = self.collect(self.loop)
                batch = AsyncBatch(index=b, groups=groups, snapshot=self.snapshot(), stats=self.stats(),
                                   started_epoch=e0, finished_epoch=self.epoch(),
                                   gen_seconds=time.time() - started, started_at=started,
                                   finished_at=time.time())
                self._out.put(batch)
                b += 1
        except BaseException as exc:  # noqa: BLE001 - handed to the trainer
            logger.exception("async rollout producer failed")
            self.error = exc
            self._out.put(None)

    def take(self) -> AsyncBatch:
        """The next batch (blocks until it is complete); frees a slot for the producer."""
        t0 = time.time()
        batch = self._out.get()
        self.wait_seconds = time.time() - t0
        if batch is None:
            raise RuntimeError(f"async rollout producer failed: {self.error!r}") from self.error
        self.taken += 1
        self._slots.release()
        return batch

    def stop(self) -> None:
        self._stop.set()
