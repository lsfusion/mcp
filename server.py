
from __future__ import annotations
import os
from typing import Annotated, Literal

from pydantic import Field

# FastMCP implements both stdio and Streamable HTTP transports
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from tools.guidance import SERVER_INSTRUCTIONS

# `instructions` is returned at the `initialize` handshake and clients embed it
# in the system prompt. It holds a POINTER to lsfusion_get_guidance, not the
# guidance itself: clients cap this field (Claude Code at ~2 KB), so shipping the
# ~50 KB body here delivers a silently mutilated copy with no recoverable tail.
# The tool is the only channel that can carry the whole thing.
#
# === Initialize MCP server ===
mcp = FastMCP(
    name="lsfusion-mcp",
    instructions=SERVER_INSTRUCTIONS,
    host=os.getenv("MCP_HOST", "0.0.0.0"),
    port=int(os.getenv("MCP_PORT", "8000")),
    streamable_http_path="/mcp",
    sse_path="/sse",
)


# MCP's hint that a tool only reads - a hint: what a client asks the user before
# is the client's to decide.
# The application's /mcp, which proxies these tools, gives the same hint
# (platform MCPDispatcher), and its page passes it on to a browser's agent.
READ_ONLY = ToolAnnotations(readOnlyHint=True)

# Import tools; keep this file minimal so you can add more tools later
from tools.rag_retrieve import retrieve_docs_tool, RetrieveDocsOutput
from tools.time_limit import run_limited
from settings import BATCH_MAX_QUERIES
# Both docs tools are async and hand their blocking work to `run_limited`: a
# slow upstream then holds only its own call, never the event loop that every
# other client is served from, and the caller has an answer by TOOL_TIME_LIMIT.
@mcp.tool(structured_output=True, annotations=READ_ONLY)
async def lsfusion_retrieve_docs(
    query: Annotated[
        # The list branch carries the cap in the schema itself (maxItems), from
        # the same constant the runtime enforces, so a client sees the limit
        # before it sends six and learns about it from the error.
        str | Annotated[list[str], Field(max_length=BATCH_MAX_QUERIES)] | None,
        Field(description=f"One short technical question, or a list of at most {BATCH_MAX_QUERIES} DISTINCT queries for independent needs already known before this call — beyond that each one gets too small a share of one call's result budget to be worth asking, so split larger sets across calls. State what you need to learn or achieve; include a construct or module name when you know it, plus the behaviour or constraint that matters. Prefer `NEWSESSION APPLY behaviour when a nested session is canceled` to `sessions`: a bare noun is what every article in a branch is about, and the search answers it with whichever one is closest to that whole topic. Search is semantic, not literal — exact documentation wording is not required, and rephrasing beats retrying the same query. Batch only independent lookups, never alternative phrasings of one need; when one answer can determine or refine the next query, call again instead. In a batch, `type` and `exclude_ids` apply to every query, all queries share one result cap, a chunk answering two of them is returned once, and each result names the query it is credited to."),
    ] = None,
    type: Annotated[
        Literal["language", "paradigm", "how-to"] | None,
        Field(default=None, description="Optional branch filter; in a batch it applies to every query. Omit or pass null unless you specifically need answers from one branch. Choose by the ANSWER you need, not by the words in your query: `language` — the exact syntax, parameters and behaviour of a construct; `paradigm` — how the platform works: its concepts, its mechanisms and how they relate; `how-to` — a worked recipe for a task. An operator name in the query does not by itself justify `language`. For a mixed or uncertain need, omit the filter. `brief` and `rules` are not here at all: an area's capability map and its coding rules are read whole, by name, with `lsfusion_get_guidance`."),
    ] = None,
    exclude_ids: Annotated[
        list[str] | None,
        Field(default=None, description="Chunk `id` values you already hold. In a batch they apply to every query. They are excluded server-side BEFORE ranking, so the quota is spent on material you do not have. Use this to page deeper on the same information need. Do NOT use it to rephrase a query for a better ranking, or to ask a different question about the same area: the filter ignores the new query, so a chunk that is now the most relevant one would be dropped before ranking. Leave empty on the first call."),
    ] = None,
    article: Annotated[
        str | list[str] | None,
        Field(default=None, description="Name of the article to read instead of searching the whole corpus — one name, or a list of at most 12. Give it ALONE to WALK those articles from the top in DOCUMENT order; that is what you want when a chunk was on the right subject but plainly partial, because the constraint it depends on, the case it omits and the table it points at all sit elsewhere in the same article. Give it WITH `query` to SEARCH inside that set instead. Three shapes are accepted, all of which you are already holding: a published slug (`Interactive_view`); any chunk `id` verbatim (`Interactive_view::examples`) — everything from `::` names the section, the article is what gets read; or the DESTINATION of any `.md` link in chunk text (`../paradigm/Actions.md` and `Actions.md` both mean `Actions`) — the destination, never the visible label. Naming an article already picks its branch, so do not also pass `type`. Articles are PAGED, not delivered whole: every one named gets at least its next chunk, `status` says in words which of them are finished and which are not, and when any remain it gives you the exact call that continues — repeat it until `status` stops offering one."),
    ] = None,
) -> RetrieveDocsOutput:
    """Search official lsFusion documentation, or read articles of it by name. TWO SELECTORS, at least one required, and which you pass decides what you get: `query` alone searches all three branches by meaning and returns ranked chunks; `article` alone WALKS the named articles from the top in document order — omit `query` to traverse; both together search inside them. Keeping `query` while adding `article` gets you a ranked search, not a traversal. Returns `{docs:[{id,source,text,score,query}], status}`; `status` is one sentence saying whether this response is the whole answer and, when it is not, the exact call that continues it. `score` is cosine similarity and is NULL in a traversal, which has nothing to be similar to; when it is null the list is in document order. ROUTING: reach for `article` after a search, when a chunk is on the right subject but visibly partial — the constraint it depends on, the case it omits and the table it points at are elsewhere in the SAME article and invisible from inside the chunk. Its name is already in front of you: the part of the chunk `id` before `::`, or the basename of any `.md` link in the text. Searching again with different wording is the move this replaces. Omit `type` by default: each branch has its own share of the response, so setting `type` only removes the other two branches — it does not improve the branch it keeps — and naming an article picks its branch already. For capability maps and coding rules use `lsfusion_get_guidance`, which returns whole articles; reading the rules of an area you are about to work in is mandatory. The corpus is English-only (`docs/en/`) — cross-lingual embeddings make non-English queries work, but English wording gives the best recall."""
    return await run_limited("lsfusion_retrieve_docs", "the embedding service",
                             retrieve_docs_tool, query, type, exclude_ids, article)


import time
from tools.guidance import stamped_guidance, read_article, _log_guidance
# structured_output=False keeps the result a plain TextContent block. Two
# reasons, and both bite here. With the default schema (`{"result": <str>}`) a
# client that persists an oversized result writes it as ONE JSON line with
# escaped newlines, which file readers that cap line length cannot read back —
# stranding the guidance entirely. And a client that receives `structuredContent`
# may prefer it and DISCARD the text blocks, re-serializing with JSON.stringify;
# a Markdown article delivered that way reaches the model as one escaped line.
@mcp.tool(structured_output=False, annotations=READ_ONLY)
async def lsfusion_get_guidance(
    rules: Annotated[
        str | None,
        Field(default=None, description="Name of the `rules` area whose article you need — the short name in the FIRST COLUMN of the map inside the top `rules` article, not a slug (`Rules_logic`) and not a title. The whole article comes back: no search, no ranking, no excerpt. An area's article carries the current constraints and prescribed practices of that area — the traps accepted without a diagnostic that still change behaviour, the performance and structural choices already made, and the procedures whose order matters — and it is the authoritative source for them, so it is read rather than reconstructed from general lsFusion knowledge. Reading it is BINDING wherever the map states a trigger for it — the map's one-line summary is an index entry, not the rule, and an area you did not fetch is not an area without rules. Its silence is not evidence either: that an article states no rule about a construct does not make the construct valid, supported or safe. Omit BOTH parameters to get the top article of each branch, which is the start-of-session call and the only way to obtain the maps."),
    ] = None,
    brief: Annotated[
        str | None,
        Field(default=None, description="Name of the `brief` area whose article you need — the short name from the map inside the top `brief` article. Same shape as `rules`, and only one of the two may be given per call: one call delivers one whole article. Read an area's brief when the material already present does not identify a likely platform mechanism for the job — it is what stops you inventing a mechanism the platform already has. It is a survey, not an inventory: an article arrives whole, but a capability it does not mention is UNKNOWN, not absent, and that silence never supports a claim that lsFusion lacks something. Search `language` / `paradigm` / `how-to` with `lsfusion_retrieve_docs` before reporting that no documented mechanism exists. And the brief says WHAT exists; those three branches say how to write it."),
    ] = None,
) -> str:
    """Read ONE lsFusion guidance article WHOLE — the coding rules of an area (`rules`) or its capability map (`brief`). These two branches are a small hierarchy of articles, not a search corpus: you name an article and receive all of it, so nothing relevant can be silently withheld the way a top-N chunk retrieval withholds it. Call with NO arguments at the start of any lsFusion task: that returns the top article of both branches, each carrying the base material plus the complete map of its branch, and the `rules` map states per area the point at which reading that area's article stops being optional. ROUTING for `brief`: read an area's brief when the task describes an outcome and nothing already in hand names a likely lsFusion construct for it — that is what stops a mechanism being reinvented. When candidate constructs are already named, use `lsfusion_retrieve_docs` to assess them (`paradigm` for how they differ, `how-to` for what the usual scenario picks), and read the area's brief if none looks suitable. Apply each rule at its stated strength (MUST / MUST NOT are binding; SHOULD / SHOULD NOT are recommendations). The reference documentation — syntax (`language`), concepts (`paradigm`), recipes (`how-to`) — is a different tool, `lsfusion_retrieve_docs`, and so is reading one of ITS articles by name: that is its `article` parameter, which this tool does not have. Every article is fenced by `=== BEGIN ... ===` / `=== END ... ===`; the END fence is what proves you are holding the complete text, so if it is missing — or your client saved the result to a file and showed you a preview — read the full file before using anything from it."""
    given = [n for n, v in (("rules", rules), ("brief", brief)) if v is not None]
    if len(given) > 1:
        # Still one call of the tool, so still one event — otherwise the
        # commonest misuse would be the one thing the adoption numbers miss.
        _log_guidance("both", None, "error", time.monotonic(),
                      error=ValueError(f"{' and '.join(given)} given together"))
        raise ValueError(
            "Pass either `rules` or `brief`, not both: one call delivers one whole "
            "article. Call twice, or omit both for the top article of each branch."
        )
    if rules is not None:
        work, args = read_article, ("rules", rules)
    elif brief is not None:
        work, args = read_article, ("brief", brief)
    else:
        work, args = stamped_guidance, ()
    return await run_limited("lsfusion_get_guidance", "the documentation site", work, *args)


from tools.feedback import report_feedback_tool, FeedbackReport, FeedbackOutput
from settings import (REPORT_CODE_EXCERPT_MAX_CHARS, REPORT_MAX_EVAL_ERRORS,
                      REPORT_MAX_QUERIES, REPORT_MAX_TOTAL_CHARS)


def _size(n: int) -> str:
    return f"{n // 1024} KiB" if n % 1024 == 0 else f"{n} bytes"


# Not a docstring: the limits it names are the ones this server enforces,
# settings included, so the text is built from them. The consent wording is the
# workflow rule's (C.5 of the top `rules` article). The proxies copy the text
# verbatim, numbers and all, and the drift test compares it.
REPORT_FEEDBACK_DESCRIPTION = (
    "Submit ONE anonymous, depersonalized reinforcement-quality signal so lsFusion docs / RAG / eval diagnostics / the platform can be improved. "
    "Use `signal_type` to say what kind: a documentation gap, an expectation-mismatch (you expected lsFusion to behave/mean X but it was actually Y — fill `expectation`), an unclear/unactionable `eval` error, a missing capability, a RAG miss, or other. "
    "Follow the workflow rule from `lsfusion_get_guidance`: at the end of a task that hit action-affecting friction, OFFER the report in one line instead of silently skipping it, and call this after the user consents (consent may be given in advance, by the user or by the project's rules). One call per finding. "
    "Send NO source code, file paths, schema/table/customer names, or secrets — only the depersonalized journey (eval errors, the doc queries you tried, expected-vs-actual, how you resolved it) and a recommendation. "
    "The feedback is a suggestion, not a decision. "
    f"LIMITS: the schema gives the cap on the length of each text field and list — `code_excerpt` takes at most {REPORT_CODE_EXCERPT_MAX_CHARS} characters, `eval_errors` at most {REPORT_MAX_EVAL_ERRORS} entries, `retrieve_queries` at most {REPORT_MAX_QUERIES} — and the whole report, as UTF-8 JSON, may take at most {_size(REPORT_MAX_TOTAL_CHARS)}. "
    "Returns `{report_id, status, dedup_fingerprint, detail}`. "
    "`status` is one of three: `recorded` — the report is stored; `rejected` — it is not, and `detail` says why: when a part of the report is over its limit, shorten that part and send the report again, while any other reason is a problem on the server's side, so do not keep resending; `disabled` — this server takes no reports, so send none."
)


@mcp.tool(structured_output=True, description=REPORT_FEEDBACK_DESCRIPTION)
def lsfusion_report_feedback(report: FeedbackReport) -> FeedbackOutput:
    return report_feedback_tool(report)


from starlette.requests import Request
from starlette.responses import JSONResponse
from settings import SERVER_VERSION


# For a monitor: answers without an MCP session and asks no upstream, so it says
# that the process is up and serving HTTP, and which build it runs — not that
# OpenAI or the docs site are reachable.
@mcp.custom_route("/health", methods=["GET"])
async def health(request: Request) -> JSONResponse:
    return JSONResponse({"status": "ok", "server_version": SERVER_VERSION})


# Template for future tools:
# @mcp.tool()
# def lint_code(language: str, code: str) -> dict:
#     """Run a basic syntax check or lint for the given language."""
#     return {"language": language, "issues": []}


if __name__ == "__main__":
    transport = os.getenv("MCP_TRANSPORT", "")
    if transport == "stdio":
        mcp.run()
    else:
        mcp.run("streamable-http")
