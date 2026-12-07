"""The docs tools answer within a time limit and never hold the event loop; the
embedding client gives up in time; `/health` answers without a session."""
from __future__ import annotations

import asyncio
import importlib
import threading
import time

import anyio
import pytest

import tools.time_limit as tl


@pytest.fixture
def events(monkeypatch):
    got = []
    monkeypatch.setattr(tl, "emit", lambda event, fields, **kw: got.append((event, fields, kw)))
    return got


@pytest.fixture
def release():
    # Work cut off by the limit keeps its thread; let it end with the test.
    ev = threading.Event()
    yield ev
    ev.set()


def test_the_result_of_work_that_finishes_in_time_comes_back(events):
    assert asyncio.run(tl.run_limited("t", "u", lambda a, b: a + b, 2, 3)) == 5
    assert events == []


def test_work_past_the_limit_is_answered_at_the_limit_with_what_to_do(monkeypatch, events, release):
    monkeypatch.setattr(tl, "TOOL_TIME_LIMIT", 0.2)
    start = time.monotonic()
    with pytest.raises(tl.ToolTimeLimit) as exc:
        asyncio.run(tl.run_limited("lsfusion_get_guidance", "the documentation site",
                                   release.wait, 10))
    assert time.monotonic() - start < 2
    text = str(exc.value)
    assert text.startswith("TIMED OUT: lsfusion_get_guidance got no answer from the documentation site")
    assert "Retry once" in text and f"{tl.GUIDANCE_BASE_URL}<name>.md" in text
    assert "Rules_<area>.md" in text and "Brief_<area>.md" in text  # an area's are not at <name>.md
    [(event, fields, kw)] = events
    assert event == "tool_time_limit" and kw == {"stream": "retrieval", "ok": False}
    assert fields["tool"] == "lsfusion_get_guidance" and fields["limit_s"] == 0.2
    assert fields["via"] == "dev"  # caller fields are there


def test_an_upstream_timeout_of_the_work_is_not_mistaken_for_the_limit(events):
    # socket and urllib timeouts are TimeoutError, the same class anyio's own
    # fail_after raises; it must come back as the work's error, unchanged.
    def work():
        raise TimeoutError("timed out")
    with pytest.raises(TimeoutError, match="timed out") as exc:
        asyncio.run(tl.run_limited("t", "u", work))
    assert not isinstance(exc.value, tl.ToolTimeLimit)
    assert events == []


def test_slow_work_does_not_hold_the_event_loop():
    async def main():
        ticks = []

        async def ticker():
            for _ in range(5):
                await anyio.sleep(0.02)
                ticks.append(time.monotonic())

        start = time.monotonic()
        async with anyio.create_task_group() as tg:
            tg.start_soon(ticker)
            await tl.run_limited("t", "u", time.sleep, 0.6)
        return ticks[-1] - start

    assert asyncio.run(main()) < 0.4


def test_the_caller_context_reaches_the_worker_thread(caller_context):
    # Logs and the guidance kind read the request context; in the thread it
    # must still be the caller's.
    from tools.caller import resolve_via
    caller_context(via="idedev")
    assert asyncio.run(tl.run_limited("t", "u", lambda: resolve_via().kind)) == "idedev"


def test_a_cancel_that_lands_after_the_work_ended_is_not_answered_twice():
    # The SDK answers a cancel itself ("Request cancelled"). One that arrives
    # once the thread's result is ready, but before the task resumes, is not
    # delivered by anyio; returning the result then would be a second answer.
    async def main():
        loop = asyncio.get_running_loop()
        with anyio.CancelScope() as scope:
            def hold_then_cancel():
                # Holds the loop while the thread returns and queues its result,
                # so the cancel is queued strictly behind that result. Cancelling
                # any sooner is an ordinary cancel, which passes without the fix.
                time.sleep(0.05)
                loop.call_soon(scope.cancel)

            def work():
                loop.call_soon_threadsafe(hold_then_cancel)
                return "result"
            return await tl.run_limited("t", "u", work)
        return "cancelled"

    assert asyncio.run(main()) == "cancelled"


@pytest.fixture(scope="module")
def server():
    return importlib.import_module("server")


def test_get_guidance_answers_at_the_limit(server, monkeypatch, events, release):
    # The whole read is replaced, not one fetch: the cut-off thread resumes when
    # the test ends, and a real fetch after it would go to the network.
    monkeypatch.setattr(tl, "TOOL_TIME_LIMIT", 0.2)
    monkeypatch.setattr(server, "stamped_guidance", lambda: release.wait(10) and "")
    from mcp.server.fastmcp.exceptions import ToolError
    with pytest.raises(ToolError, match="TIMED OUT: lsfusion_get_guidance got no answer from the documentation site"):
        asyncio.run(server.mcp._tool_manager.call_tool("lsfusion_get_guidance", {}, context=None,
                                                       convert_result=True))
    assert [e for e, _, _ in events] == ["tool_time_limit"]


def test_retrieve_docs_answers_at_the_limit(server, monkeypatch, events, release):
    monkeypatch.setattr(tl, "TOOL_TIME_LIMIT", 0.2)
    monkeypatch.setattr(server, "retrieve_docs_tool", lambda *a: release.wait(10))
    from mcp.server.fastmcp.exceptions import ToolError
    with pytest.raises(ToolError, match="TIMED OUT: lsfusion_retrieve_docs got no answer from the embedding service"):
        asyncio.run(server.mcp._tool_manager.call_tool("lsfusion_retrieve_docs", {"query": "x"},
                                                       context=None, convert_result=True))
    assert [e for e, _, _ in events] == ["tool_time_limit"]


def test_a_hung_embedding_request_gives_up_within_the_tool_limit():
    # The OpenAI client's defaults are 600 s and 2 retries. Against a hung
    # upstream every attempt waits the timeout once, plus well under a second
    # of back-off. A reply that trickles in, or a Retry-After, can take longer;
    # run_limited answers the caller at the limit regardless.
    import tools.rag_retrieve as rr
    from settings import EMBEDDING_MAX_RETRIES, EMBEDDING_TIMEOUT, TOOL_TIME_LIMIT
    assert rr.client.timeout == EMBEDDING_TIMEOUT
    assert rr.client.max_retries == EMBEDDING_MAX_RETRIES == 1
    assert EMBEDDING_TIMEOUT * (EMBEDDING_MAX_RETRIES + 1) + 1 < TOOL_TIME_LIMIT


def test_health_answers_without_a_session(server):
    from starlette.testclient import TestClient
    from settings import SERVER_VERSION
    resp = TestClient(server.mcp.streamable_http_app()).get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "server_version": SERVER_VERSION}
