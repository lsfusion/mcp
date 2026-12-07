"""Answer a docs tool call within TOOL_TIME_LIMIT, whatever its upstream does.

The work of `lsfusion_retrieve_docs` and `lsfusion_get_guidance` blocks: an
embedding request, page reads from the docs site. Run in the event loop, one
slow upstream call stalled every other client of the server (an `initialize`
waited as long as the embedding did), and nothing bounded how long the caller
waited. So the work runs in a worker thread, and the caller gets an answer by
the limit at the latest: the result, or an error that says what timed out and
what to do instead.

The thread is not stopped at the limit — Python cannot stop one. It ends on its
upstream's own timeouts (EMBEDDING_TIMEOUT, GUIDANCE_FETCH_TIMEOUT), and its own
event still records how the work ended; a `tool_time_limit` event records what
the caller got.
"""
from __future__ import annotations

import anyio
import anyio.lowlevel

from settings import TOOL_TIME_LIMIT
from tools.caller import caller_fields
from tools.event_log import emit
from tools.guidance import GUIDANCE_BASE_URL

TIMED_OUT = (
    "TIMED OUT: {tool} got no answer from {upstream} within {limit:g} s, and "
    "nothing came back. This is not a finding about the documentation: nothing "
    "was searched or read to the end, so nothing is ruled out. Retry once in a "
    "few seconds; if it times out again, read the articles straight from the "
    "documentation site as {site}<name>.md (an area's rules are "
    "Rules_<area>.md, its brief Brief_<area>.md) and carry on."
)


class ToolTimeLimit(RuntimeError):
    """The work did not finish within TOOL_TIME_LIMIT; the text says what to do."""


async def run_limited(tool: str, upstream: str, fn, *args):
    """`fn(*args)` in a worker thread; its result, or ToolTimeLimit at the limit.

    An exception of `fn` propagates unchanged — a TimeoutError of its own
    included, which is the upstream's timeout, not this limit.
    """
    try:
        with anyio.move_on_after(TOOL_TIME_LIMIT):
            # The request context goes with it: anyio runs `fn` in a copy of
            # this context, so the caller's identity still reaches the logs.
            return await anyio.to_thread.run_sync(fn, *args, abandon_on_cancel=True)
    finally:
        # A client's cancel can reach the SDK after the thread finished but
        # before this task resumed; anyio then lets the task run on, though
        # the SDK has already answered "Request cancelled". A second answer
        # would fail the SDK's "already responded" check and drop the
        # session, so a checkpoint lets that cancellation through first.
        await anyio.lowlevel.checkpoint()
    # Only the limit leaves the block without a return or an exception.
    emit("tool_time_limit", {"tool": tool, "limit_s": TOOL_TIME_LIMIT, **caller_fields()},
         stream="retrieval", ok=False)
    raise ToolTimeLimit(TIMED_OUT.format(tool=tool, upstream=upstream,
                                         limit=TOOL_TIME_LIMIT, site=GUIDANCE_BASE_URL))
