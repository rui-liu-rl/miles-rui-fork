"""A trainer cell dies while it updates the engine's weights. Can a healthy cell take over?

Real: the controller's choice of cell and its retries, the handling of a failed cell, and the session calls to the
engine. Stand-ins: the engine, the two trainer processes and the weights, so no GPU is needed.
"""

import asyncio
from types import SimpleNamespace

import pytest
from tests.fast.ray.train.conftest import make_alive_cell

from miles.backends.training_utils.weight_update import session
from miles.backends.training_utils.weight_update.rollout_cell_updater import create_rollout_cell_updaters
from miles.ray.rollout.inference_controller import UpdatableEngines
from miles.ray.train.group import TrainerController
from miles.utils.workers.worker_handle import BaseWorkerHandle

pytestmark = pytest.mark.asyncio

# The two moments at which trainer 0 can die
BEFORE_SESSION = "before it opens the session"
WHILE_SENDING = "while it sends the weights"

_ARGS = SimpleNamespace(
    ft_components=["train"],
    fully_async=False,
    colocate=False,
    update_weight_transfer_mode="broadcast",
    custom_weight_transfer_protocol_path=None,
    update_weights_timeout=60,
    update_weight_engine_request_timeout=10,
    pause_generation_mode="abort",
)


class FakeEngine:
    """Serves version 7. Like SGLang, it allows one weight-update session at a time."""

    def __init__(self) -> None:
        self.version = "7"
        self.paused = False
        self.session_open = False

    async def pause_generation(self, mode: str) -> None:
        self.paused = True

    async def flush_cache(self) -> None:
        pass

    async def begin_weight_update(self, **_) -> None:
        if self.session_open:
            raise RuntimeError("a weight-update session is already open")
        self.session_open = True

    async def end_weight_update(self, **_) -> None:
        if not self.session_open:
            raise RuntimeError("no weight-update session is open")
        self.session_open = False

    async def update_weight_version(self, weight_version: str) -> None:
        self.version = weight_version

    async def continue_generation(self) -> None:
        self.paused = False


class _FakeTrainer(BaseWorkerHandle):
    """Sends version 8, with the same engine calls in the same order as the real ``WeightUpdater``."""

    def __init__(self, engine: FakeEngine, dies: str | None) -> None:
        self._engine = engine
        self._dies = dies  # the moment it dies; None for a healthy trainer
        self.is_dead = False

    async def update_weights(self, **_) -> str:
        return await asyncio.to_thread(self._send_version_8)

    def _send_version_8(self) -> str:
        self._maybe_die(BEFORE_SESSION)
        updaters = list(create_rollout_cell_updaters(_ARGS, [self._engine], ["engine-0"]).values())
        session.maybe_pause_engines(_ARGS, updaters)
        session.begin_weight_update(updaters)
        self._maybe_die(WHILE_SENDING)
        session.end_weight_update(updaters)
        session.set_weight_version(updaters, 8)
        session.maybe_resume_engines(_ARGS, updaters)
        return "sent"

    def _maybe_die(self, moment: str) -> None:
        if self._dies == moment:
            self.is_dead = True
            raise RuntimeError("trainer process died")

    async def kill_self(self) -> None:
        self.is_dead = True

    async def wait_ready(self, *, timeout: float, allow_server_uuid_change: bool = False) -> None:
        pass

    async def probe_is_dead(self) -> bool:
        return self.is_dead


class _Controller(TrainerController):
    """The real controller, plus the engines that the tests update."""

    engines: UpdatableEngines


def make_controller(engine: FakeEngine, *, trainer_0_dies: str) -> _Controller:
    """A controller with two trainers. Trainer 0 sends first and dies at the given moment; trainer 1 is healthy."""
    controller = _Controller.__new__(_Controller)
    controller.engines = UpdatableEngines(
        rollout_engines=[engine],
        engine_gpu_counts=[1],
        engine_gpu_offsets=[0],
        engine_cell_ids=["engine-0"],
        snapshot_cell_id_to_hashes={"engine-0": "hash"},
    )
    controller.args = _ARGS
    controller._weights_export = None
    controller._cells_by_id = {}
    for index, dies in enumerate([trainer_0_dies, None]):
        cell = make_alive_cell(index, alive_cell_indices=[0, 1])
        cell._state.worker_handles[:] = [_FakeTrainer(engine, dies)]
        controller._cells_by_id[cell.cell_id] = cell
    return controller


async def update_weights(controller: _Controller) -> Exception | None:
    """Run one weight update. Returns None on success, or the error the controller gave up with."""
    try:
        await controller._update_weights_on_first_alive_cell(
            controller.engines, debug_weight_update_id="id", rollout_id=1, export_dir=None
        )
    except Exception as error:
        return error
    return None


def alive_trainers(controller: TrainerController) -> list[int]:
    return [cell.cell_index for cell in controller._cells if cell.is_alive]


async def test_trainer_0_dies_before_it_opens_the_session():
    engine = FakeEngine()
    controller = make_controller(engine, trainer_0_dies=BEFORE_SESSION)

    error = await update_weights(controller)

    assert error is None
    assert alive_trainers(controller) == [1]
    assert engine.version == "8"


async def test_trainer_0_dies_after_it_opens_the_session():
    engine = FakeEngine()
    controller = make_controller(engine, trainer_0_dies=WHILE_SENDING)

    error = await update_weights(controller)

    assert error is None
    assert alive_trainers(controller) == [1]
    assert engine.version == "8"
    assert not engine.paused
    assert not engine.session_open
