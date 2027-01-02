"""A trainer cell dies while it updates the engine's weights. Can a healthy cell take over?

Real: the controller's choice of cell and its retries, the handling of a failed cell, and the session calls to the
engine. Stand-ins: the engine, the two trainer processes and the weights, so no GPU is needed.
"""

import asyncio
import functools
from types import SimpleNamespace

import pytest
from tests.fast.ray.train.conftest import make_alive_cell

from miles.backends.training_utils.weight_update import session
from miles.backends.training_utils.weight_update.rollout_cell_updater import create_rollout_cell_updaters
from miles.ray.rollout.inference_controller import UpdatableEngines
from miles.ray.train import group as group_module
from miles.ray.train.group import TrainerController
from miles.utils.retry_utils import NonRetryableError, retry
from miles.utils.workers.worker_handle import BaseWorkerHandle

pytestmark = pytest.mark.asyncio

# The moments at which trainer 0 can die
BEFORE_SESSION = "before it opens the session"
WHILE_SENDING = "while it sends the weights"
AFTER_SESSION = "after it closes the session"
BEFORE_RESUME = "before it resumes the engine"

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


@pytest.fixture(autouse=True)
def _no_retry_delay(monkeypatch):
    monkeypatch.setattr(group_module, "retry", functools.partial(retry, sleep_fn=lambda _: asyncio.sleep(0)))


class FakeEngine:
    """Serves version 7. Like SGLang, it allows one weight-update session at a time."""

    def __init__(self) -> None:
        self.version = "7"
        self.paused = False
        self.session_open = False
        self.begin_calls = 0

    async def pause_generation(self, mode: str) -> None:
        self.paused = True

    async def flush_cache(self) -> None:
        pass

    async def begin_weight_update(self, **_) -> None:
        self.begin_calls += 1
        if self.session_open:
            raise RuntimeError("a weight-update session is already open")
        self.session_open = True

    async def end_weight_update(self, **_) -> None:
        if not self.session_open:
            raise RuntimeError("no weight-update session is open")
        self.session_open = False

    async def abort_weight_update(self) -> None:
        self.session_open = False

    async def update_weight_version(self, weight_version: str) -> None:
        self.version = weight_version

    async def continue_generation(self) -> None:
        self.paused = False


class UnreachableEngine(FakeEngine):
    """Refuses connections once the first sender is dead, so nobody can tell whether its session is open."""

    async def abort_weight_update(self) -> None:
        raise ConnectionError("connection refused")


class HungEngine(FakeEngine):
    """Never answers, for example while it waits for the dead sender's next tensor."""

    async def abort_weight_update(self) -> None:
        await asyncio.Event().wait()


class _FakeTrainer(BaseWorkerHandle):
    """Sends version 8, with the same engine calls in the same order as the real ``WeightUpdater``."""

    def __init__(self, engines: list[FakeEngine], dies: str | None) -> None:
        self._engines = engines
        self._dies = dies  # the moment it dies; None for a healthy trainer
        self.is_dead = False

    async def update_weights(self, **_) -> str:
        return await asyncio.to_thread(self._send_version_8)

    def _send_version_8(self) -> str:
        self._maybe_die(BEFORE_SESSION)
        updaters = list(create_rollout_cell_updaters(_ARGS, self._engines, _cell_ids(self._engines)).values())
        session.maybe_pause_engines(_ARGS, updaters)
        session.begin_weight_update(updaters)
        self._maybe_die(WHILE_SENDING)
        session.end_weight_update(updaters)
        self._maybe_die(AFTER_SESSION)
        session.set_weight_version(updaters, 8)
        self._maybe_die(BEFORE_RESUME)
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


def _cell_ids(engines: list[FakeEngine]) -> list[str]:
    return [f"engine-{i}" for i in range(len(engines))]


def make_controller(*engines: FakeEngine, trainer_0_dies: str) -> _Controller:
    """A controller with two trainers. Trainer 0 sends first and dies at the given moment; trainer 1 is healthy."""
    controller = _Controller.__new__(_Controller)
    controller.engines = UpdatableEngines(
        rollout_engines=list(engines),
        engine_gpu_counts=[1] * len(engines),
        engine_gpu_offsets=list(range(len(engines))),
        engine_cell_ids=_cell_ids(engines),
        snapshot_cell_id_to_hashes={cell_id: "hash" for cell_id in _cell_ids(engines)},
    )
    controller.args = _ARGS
    controller._weights_export = None
    controller._cells_by_id = {}
    for index, dies in enumerate([trainer_0_dies, None]):
        cell = make_alive_cell(index, alive_cell_indices=[0, 1])
        cell._state.worker_handles[:] = [_FakeTrainer(list(engines), dies)]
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


@pytest.mark.parametrize("moment", [BEFORE_SESSION, WHILE_SENDING, AFTER_SESSION, BEFORE_RESUME])
async def test_a_healthy_trainer_takes_over_whenever_the_first_one_dies(moment):
    engines = [FakeEngine(), FakeEngine()]
    controller = make_controller(*engines, trainer_0_dies=moment)

    error = await update_weights(controller)

    assert error is None
    assert alive_trainers(controller) == [1]
    for engine in engines:
        assert engine.version == "8"
        assert not engine.paused
        assert not engine.session_open


@pytest.mark.parametrize("engine_class", [UnreachableEngine, HungEngine])
async def test_a_healthy_trainer_survives_when_the_old_session_cannot_be_closed(monkeypatch, engine_class):
    """The engine failed, not the trainer: the update stops, and trainer 1 is neither sent nor killed."""
    monkeypatch.setattr(_ARGS, "update_weight_engine_request_timeout", 0.5)
    broken, healthy = engine_class(), FakeEngine()
    controller = make_controller(broken, healthy, trainer_0_dies=WHILE_SENDING)

    error = await update_weights(controller)

    assert isinstance(error, NonRetryableError)
    assert "engine-0" in str(error) and "engine-1" not in str(error)
    assert alive_trainers(controller) == [1]
    assert [broken.begin_calls, healthy.begin_calls] == [1, 1], "trainer 1 must not be sent"
    assert broken.paused and healthy.paused, "half-updated engines must not generate"
