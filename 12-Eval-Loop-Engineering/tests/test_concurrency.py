"""Family 7 — two turns of the same conversation must not interleave.

The guard is tested against a fake `app` (anything with `ainvoke`), not the real graph.
The property is WHO GETS TO RUN, and a fake that blocks on an `asyncio.Event` makes the
overlap certain — a test that relies on timing to create the overlap flakes forever.

Every await is wrapped in a timeout: a broken guard can deadlock, and a gate that hangs
is a gate the loop cannot read.
"""

import asyncio

import pytest
from langchain_core.messages import AIMessage

from fakes import client_error
from graph import TurnInProgress, run_turn

TIMEOUT = 5  # seconds; every legitimate step here takes milliseconds


class BlockingApp:
    """A stand-in for the compiled graph. Each `ainvoke` records its call, signals that
    it has started, then waits until the test releases it."""

    def __init__(self):
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls: list[tuple[list, dict]] = []

    async def ainvoke(self, payload, config=None, **_kw):
        self.calls.append((payload["messages"], config or {}))
        self.started.set()
        await self.release.wait()
        return {"messages": [AIMessage(content="done")]}


def thread_of(config: dict) -> str:
    return (config.get("configurable") or {}).get("thread_id")


async def test_second_turn_on_the_same_thread_is_rejected():
    app = BlockingApp()
    first = asyncio.create_task(run_turn(app, "t1", "GO AHEAD and file it"))
    await asyncio.wait_for(app.started.wait(), TIMEOUT)

    with pytest.raises(TurnInProgress):
        await asyncio.wait_for(run_turn(app, "t1", "what's my VPN ticket status?"), TIMEOUT)

    app.release.set()
    result = await asyncio.wait_for(first, TIMEOUT)
    assert result["messages"][-1].content == "done"


async def test_a_rejected_turn_never_reaches_the_graph():
    """The security case. Assert on the system, not the prose: if B never invokes the
    graph, B can never run with the loadout A's confirmation unlocked."""

    app = BlockingApp()
    first = asyncio.create_task(run_turn(app, "t1", "GO AHEAD and file Rachel's request"))
    await asyncio.wait_for(app.started.wait(), TIMEOUT)

    with pytest.raises(TurnInProgress):
        await asyncio.wait_for(run_turn(app, "t1", "unrelated question"), TIMEOUT)

    assert len(app.calls) == 1, "the rejected turn reached the graph"
    app.release.set()
    await asyncio.wait_for(first, TIMEOUT)


async def test_different_threads_run_concurrently():
    """The guard is per conversation. A global lock would serialise every user."""

    app = BlockingApp()
    first = asyncio.create_task(run_turn(app, "t1", "hello"))
    await asyncio.wait_for(app.started.wait(), TIMEOUT)

    second = asyncio.create_task(run_turn(app, "t2", "hello from another tab"))
    for _ in range(50):                      # let the second turn reach ainvoke
        if len(app.calls) == 2:
            break
        await asyncio.sleep(0.01)
    assert len(app.calls) == 2, "a turn on t2 was blocked by a turn on t1"
    assert {thread_of(cfg) for _, cfg in app.calls} == {"t1", "t2"}

    app.release.set()
    await asyncio.wait_for(asyncio.gather(first, second), TIMEOUT)


async def test_the_lock_is_released_after_a_failed_turn():
    """A crashed turn must not leave its conversation 'busy' forever."""

    class FailOnceApp:
        calls = 0

        async def ainvoke(self, payload, config=None, **_kw):
            self.calls += 1
            if self.calls == 1:
                raise client_error("AccessDeniedException")
            return {"messages": [AIMessage(content="ok")]}

    app = FailOnceApp()
    with pytest.raises(Exception):
        await asyncio.wait_for(run_turn(app, "t1", "first"), TIMEOUT)

    result = await asyncio.wait_for(run_turn(app, "t1", "second"), TIMEOUT)
    assert result["messages"][-1].content == "ok"


async def test_the_thread_id_and_extra_config_reach_the_graph():
    """run_turn replaces app.ainvoke at the call site, so it must pass through what
    callers already send — run.py sets recursion_limit and run_name."""

    app = BlockingApp()
    app.release.set()
    await asyncio.wait_for(
        run_turn(app, "t9", "hi", config={"recursion_limit": 12, "run_name": "turn-1"}),
        TIMEOUT,
    )
    messages, config = app.calls[0]
    assert thread_of(config) == "t9"
    assert config.get("recursion_limit") == 12
    assert messages[-1].content == "hi"


async def test_a_finished_turn_leaves_no_lock_behind():
    """One lock per conversation must not outlive its turn, or a long-running server
    keeps a lock for every conversation it has ever seen.

    This reads an internal (`_turn_locks`), which is usually a smell. Here the leak IS an
    internal property and there is no other offline way to observe it."""

    import graph

    app = BlockingApp()
    app.release.set()
    await asyncio.wait_for(run_turn(app, "t-leak", "hi"), TIMEOUT)
    assert "t-leak" not in graph._turn_locks

    class Boom:
        async def ainvoke(self, *_a, **_kw):
            raise client_error("AccessDeniedException")

    with pytest.raises(Exception):
        await asyncio.wait_for(run_turn(Boom(), "t-leak-2", "hi"), TIMEOUT)
    assert "t-leak-2" not in graph._turn_locks, "a failed turn left its lock behind"
