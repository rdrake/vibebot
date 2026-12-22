"""The background poller: one pass at a time, always re-armed."""

from __future__ import annotations

import pytest
from llm.polling import Poller


@pytest.fixture
def env(mocker):
    """A poller on a stub executor, with the scheduler and clock pinned."""
    sched = mocker.patch("llm.polling.schedule")
    mocker.patch("llm.polling.time.time", return_value=1000.0)
    executor = mocker.MagicMock(closing=False)
    poll = mocker.MagicMock()
    return Poller(executor, "demo", 120, poll), executor, sched, poll


def _finish(executor) -> None:
    fut = executor.submit.return_value
    for call in fut.add_done_callback.call_args_list:
        call.args[0](fut)


def test_arm_schedules_one_interval_ahead(env) -> None:
    poller, _executor, sched, _poll = env

    poller.arm()

    sched.removeEvent.assert_called_once_with("llm_demo")
    assert sched.addEvent.call_args.args == (poller.submit, 1120.0)
    assert sched.addEvent.call_args.kwargs == {"name": "llm_demo"}


def test_a_second_submit_waits_for_the_first_to_finish(env) -> None:
    poller, executor, sched, poll = env

    poller.submit()
    poller.submit()

    executor.submit.assert_called_once_with("demo", poll)
    assert not sched.addEvent.called

    _finish(executor)
    assert sched.addEvent.call_count == 1
    poller.submit()
    assert executor.submit.call_count == 2


def test_a_failed_submit_rearms_and_frees_the_slot(env) -> None:
    poller, executor, sched, _poll = env
    executor.submit.side_effect = RuntimeError("pool gone")

    with pytest.raises(RuntimeError):
        poller.submit()

    assert sched.addEvent.called
    executor.submit.side_effect = None
    poller.submit()
    assert executor.submit.call_count == 2


def test_nothing_happens_once_shutdown_has_begun(env) -> None:
    poller, executor, sched, _poll = env
    executor.closing = True

    poller.arm()
    poller.submit()

    assert not executor.submit.called
    assert not sched.addEvent.called
