"""get_guidance source — fetch a published Brief/Rules article WHOLE.

A thin proxy over the docs site's per-page Markdown twins, emitted by
`@signalwire/docusaurus-plugin-llms-txt` at `/<slug>.md` (e.g.
https://docs.lsfusion.org/Brief.md, https://docs.lsfusion.org/Rules_logic.md).
The published site is the single source of truth: no cache, no packaged
fallback. If a page is unreachable the call fails (the timeout prevents a hang)
rather than returning stale guidance.

The `brief` and `rules` branches are NOT a search corpus. Relevance there is
not probabilistic: a rules article is only useful whole, and a top-N chunk
retrieval cannot say which chunk it withheld — an assistant that received 3 of
an article's 4 chunks has no way to know the 4th existed. So these two branches
are addressed by NAME and delivered entire; `retrieve_docs` keeps the branches
where ranked excerpts are the right answer.

Kept free of FastMCP/SDK imports so it is unit-testable on its own; `server.py`
just wires `lsfusion_get_guidance` to `fetch_guidance()`.
"""
from __future__ import annotations

import hashlib
import os
import re
import time
import urllib.error
import urllib.request

from tools.caller import caller_fields, resolve_via
from tools.event_log import emit

GUIDANCE_BASE_URL = os.getenv("GUIDANCE_BASE_URL", "https://docs.lsfusion.org/")
BRIEF_URL = os.getenv("GUIDANCE_BRIEF_URL", f"{GUIDANCE_BASE_URL}Brief.md")
RULES_URL = os.getenv("GUIDANCE_RULES_URL", f"{GUIDANCE_BASE_URL}Rules.md")
FETCH_TIMEOUT = float(os.getenv("GUIDANCE_FETCH_TIMEOUT", "10"))

# The two branches served by name, and the slug prefix each one's articles use.
BRANCH_PREFIX = {"rules": "Rules", "brief": "Brief"}

# An area name, as written in the map inside the branch's top article. Anchored
# and deliberately narrow: the prefix is supplied by us, so no name a caller
# sends can escape its branch, name a page in another branch, or walk the path
# (no `/`, no `.`, hence no dot-segments). Names that reach the site are always
# `Rules_<area>.md` or `Brief_<area>.md`.
AREA_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")

# Names that mean "the branch's own top article" rather than one of its areas.
TOP_ALIASES = frozenset({"top", "rules", "brief", "index", "map"})


# `retrieve_docs` hands back chunk ids shaped `<slug>::<section>`, so a caller
# holding a chunk already holds the name of the article it came from. Reading
# that article is `retrieve_docs(article=...)`, which accepts the id verbatim;
# the separator lives here because this is where the guidance branches define
# their own naming, and both readers have to agree on it.
DOC_ID_SEP = "::"


# The MCP `instructions` field, returned at the `initialize` handshake.
#
# It carries only a POINTER, never the guidance itself. Clients truncate this
# field aggressively (Claude Code cuts it at ~2 KB), so a ~50 KB body would
# arrive mutilated with no way to recover the tail — and, worse, any claim that
# "the rules are already in context" would then be a lie the assistant acts on.
# Keep this text short enough to survive any client's cap intact.
#
# Two things this text must NOT do, both of which it used to do: claim the
# returned set is complete (the per-area rules articles are not in it), and
# flatten rule strength ("strictly follow every rule") — the guidance contains
# both MUST and SHOULD, and levelling them silently promotes every SHOULD.
SERVER_INSTRUCTIONS = (
    "The lsFusion guidance — a brief capability overview plus the core coding "
    "rules — is NOT included here. It is large (tens of kilobytes) and is "
    "served by the `lsfusion_get_guidance` tool.\n\n"
    "Before starting ANY lsFusion task — writing, modifying or reviewing "
    "lsFusion code (`.lsf`), designing forms, properties or actions, or "
    "answering questions about lsFusion syntax or semantics — call "
    "`lsfusion_get_guidance` with no arguments and apply every rule it returns "
    "according to that rule's stated strength (MUST / MUST NOT are binding; "
    "SHOULD / SHOULD NOT are recommendations). Once per session is enough. If "
    "your client saves the result to a file and shows only a preview, read "
    "that file in full before continuing.\n\n"
    "What that returns is the TOP article of each branch: the base material "
    "plus a complete map of the branch's other articles. It also carries the "
    "brief and rules articles of your access kind. An area's rules are a "
    "separate article, read WHOLE with `lsfusion_get_guidance(rules='<area>')` "
    "— never searched, never excerpted. The map states, per area, the point at "
    "which reading it stops being optional; an area you did not read is not an "
    "area without rules. Read an area's brief (`brief='<area>'`) when nothing "
    "in hand names a likely construct for the task; use `lsfusion_retrieve_docs` "
    "to assess candidates that are already named, and read the brief if none "
    "looks suitable.\n\n"
    "Other tools: `lsfusion_retrieve_docs` searches the reference "
    "documentation (`language`, `paradigm`, `how-to`); "
    "`lsfusion_report_feedback` submits a consented, depersonalized quality "
    "signal (the guidance says when).\n\n"
    # Said up front because a server that does not answer cannot say it then.
    "If `lsfusion_get_guidance` or `lsfusion_retrieve_docs` fails with a "
    "timeout or a connection error, retry once after a few seconds; if it fails "
    "again, read the articles straight from the documentation site as "
    f"`{GUIDANCE_BASE_URL}<name>.md` (the tops are `Brief.md` and `Rules.md`, "
    "an area's are `Rules_<area>.md` and `Brief_<area>.md`) and carry on."
)

# First lines of every `lsfusion_get_guidance` result. A client that persists an
# oversized tool result to a file still shows the assistant a preview of the
# head, so this notice is the one part guaranteed to be read — spend it telling
# the assistant how to recover the part it cannot see, and where the rules that
# are NOT in this response live.
#
# The whole answer is read whatever the task: an agent working in a running
# application writes no code, and a full read tied to code let a page's agent
# read one article of six. Where its tool's output is cut it reads in parts, so
# the order is given too: the access kind's own articles, the most specific
# first, then the tops - what is reached through the tools in hand, before the
# base material. `via_articles` is the kind's chain, ancestor first.
def guidance_notice(via_articles: tuple[str, ...]) -> str:
    kind_first = ""
    if via_articles:
        most_specific, *ancestors = reversed(via_articles)
        kind_first = (f": both `{most_specific}` articles first"
                      + "".join(f", then both `{name}` articles" for name in ancestors)
                      + ", then the two top articles")
    return (
        "> IMPORTANT — this message contains the TOP article of each guidance "
        "branch, each followed by that branch's articles for the access kind this "
        "call came by (what is reachable there, and how to work there). "
        "Each article is whole between its `=== BEGIN ... ===` and "
        "`=== END ... ===` lines. Before proceeding with any task, code or work "
        "in a running application, read every article of this message in full"
        + kind_first + ". Where your client cuts a tool's output or shows only a "
        "preview, read each article in parts, through its `END` line; where it "
        "kept no copy of this message, read an article you miss by the name in "
        "its `BEGIN` line, one per call: `lsfusion_get_guidance(brief='<name>')` "
        "or `lsfusion_get_guidance(rules='<name>')`, `top` for a top article. "
        "The top articles carry the base material and "
        "the complete maps of their branches; each top's table of access kinds "
        "names the other kinds' articles, read by name when needed. It is not every "
        "rule that applies. An area's rules are a "
        "separate article, read whole with `lsfusion_get_guidance(rules='<area>')` "
        "using a name from the map below; the map states when each one becomes "
        "mandatory. A summary line in the map is an index entry, not the rule — do "
        "not infer what an article says from it, and do not treat an area you did "
        "not read as an area without rules. Apply each rule at "
        "its stated strength: MUST / MUST NOT are binding, SHOULD / SHOULD NOT are "
        "recommendations."
    )


def _fetch(url: str, timeout: float) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 (https only, fixed hosts)
        return resp.read().decode("utf-8")


def fetch_guidance(urls: list[str] | None = None, timeout: float | None = None) -> str:
    """Fetch each URL and return the concatenated text. Exceptions propagate."""
    urls = [BRIEF_URL, RULES_URL] if urls is None else urls
    timeout = FETCH_TIMEOUT if timeout is None else timeout
    return "\n\n".join(_fetch(u, timeout) for u in urls)


def guidance_version(text: str) -> str:
    """Short, content-derived version stamp for a guidance body.

    A truncated SHA-256 of the exact text. Stable for identical content and
    cheap to compare, so a client (or a reviewer) can tell which revision of the
    published guidance a session actually received.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _version_marker(text: str) -> str:
    return f"<!-- lsfusion-guidance version: {guidance_version(text)} -->"


def stamped_guidance(urls: list[str] | None = None, timeout: float | None = None) -> str:
    """Each branch's top article, then its articles of the caller's access kind.

    Explicit URLs keep the test-facing fetch-only behaviour: no path articles
    are added to that supplied set.

    Fenced for the same reason a named article is, and this is the call that
    needs it most: it is the one an assistant is told to make on every task, it
    is the largest single result this server returns, and it carries the maps —
    so a silent truncation here costs the assistant not one article but its
    knowledge that the others exist.

    The version stamps the concatenated BODIES alone, so it equals an
    independent hash of all the published bodies and stays stable as the
    fences and the notice wording evolve.
    """
    via_articles = resolve_via().articles if urls is None else ()
    urls = [BRIEF_URL, RULES_URL] if urls is None else urls
    timeout = FETCH_TIMEOUT if timeout is None else timeout
    start = time.monotonic()
    try:
        # Each branch's top, then that branch's articles of the access kind: an
        # access kind has both - what is reachable on it (brief) and how to work
        # there (rules) - so each name is read from both branches.
        articles = []
        for u in urls:
            branch = _branch_of(u)
            articles.append((branch, "top", _fetch(u, timeout)))
            if branch in BRANCH_PREFIX:
                articles.extend((branch, name, _fetch_article(article_url(branch, name), timeout))
                                for name in via_articles)
    except Exception as exc:  # noqa: BLE001 — log, then let it propagate unchanged
        _log_guidance("top", None, "error", start, error=exc, via_articles=())
        raise
    blocks = [fenced(branch, name, body) for branch, name, body in articles]
    body = "\n\n".join(body for _, _, body in articles)
    _log_guidance("top", None, "ok", start, chars=len(body), rev=guidance_version(body),
                  via_articles=via_articles)
    return f"{_version_marker(body)}\n{guidance_notice(via_articles)}\n\n" + "\n\n".join(blocks)


def _branch_of(url: str) -> str:
    """Which branch a top-article URL belongs to, for its fence label."""
    tail = url.rsplit("/", 1)[-1].lower()
    for branch, prefix in BRANCH_PREFIX.items():
        if tail.startswith(prefix.lower()):
            return branch
    return "guidance"


# ---------------------------------------------------------------------------
# Reading ONE article by name
# ---------------------------------------------------------------------------
#
# The result is fenced, and the fence is load-bearing. A header field asserting
# `complete: yes` survives truncation and then lies — the assistant reads a
# claim of completeness sitting on top of a body that lost its tail, which is
# exactly the failure this delivery path exists to remove. A TERMINATOR cannot
# lie: truncation takes it with the tail. So completeness is proved by the END
# fence being present, and the char count is repeated in both fences so a loss
# in the middle is catchable too.
ARTICLE_BEGIN = "=== BEGIN lsfusion {branch}/{name} | rev {rev} | chars {n} ==="
ARTICLE_END = "=== END lsfusion {branch}/{name} | chars {n} ==="

ARTICLE_NOTICE = (
    "> This is ONE COMPLETE lsFusion guidance article, delivered whole — not a "
    "search result and not an excerpt. The `=== END lsfusion {branch}/{name} "
    "... ===` line at the very bottom is what shows it was not cut short: if "
    "it is missing, the copy was truncated in transit. Its `chars` is the "
    "article's length as sent, so if what you are holding is visibly shorter "
    "than that, you are holding a preview — and if your client saved this "
    "result to a file, read that file IN FULL before applying anything from "
    "it.{strength} Nothing else was read: the other articles of this branch "
    "are listed in the map inside its top article, which "
    "`lsfusion_get_guidance()` with no arguments returns."
)

# Only the `rules` branch has rule strengths; a brief article has none, and
# telling a reader to honour them there quietly reframes a capability map as a
# set of obligations.
STRENGTH_CLAUSE = (
    " Apply each rule at its stated strength: MUST / MUST NOT are binding,"
    " SHOULD / SHOULD NOT are recommendations."
)

# Answer to a name that does not resolve. Deliberately a tool SUCCESS carrying
# this text, never an MCP error: in these harnesses a failed tool call is about
# as likely to produce "the rules lookup did not work, I'll carry on" as a
# retry, whereas a success that hands over the recovery step makes the correct
# second call the path of least resistance. The one sentence that must survive
# any shortening of this text is the third: nothing was read, so nothing was
# ruled out.
NOT_FOUND_NOTICE = (
    "> NO SUCH GUIDANCE ARTICLE — you asked for {branch}='{name}'.\n"
    "> The `{branch}` branch has no article by that name{detail}.\n"
    "> NOTHING WAS READ. This is not a finding that no {branch} article covers "
    "your area, and it is not a finding that no rules apply to it: no article "
    "was fetched, so no conclusion about your area follows from this result.\n"
    "> Call `lsfusion_get_guidance()` with NO arguments — the top article of "
    "each branch carries the complete map of that branch's articles — then "
    "call `lsfusion_get_guidance({branch}='<name>')` with a name from the map. "
    "Names are the short area names in the map's first column: not slugs "
    "(`Rules_logic`), not titles (\"Rules: domain logic\"), not file names."
)




def _log_guidance(branch: str, area: str | None, outcome: str, start: float, *,
                  chars: int | None = None, rev: str | None = None,
                  error: BaseException | None = None,
                  via_articles: tuple[str, ...] | None = None) -> None:
    """One `get_guidance` event, never the article text. NEVER raises.

    This is what makes adoption measurable at all: `retrieve_docs` has been
    logged from the start, guidance never was, so whether an assistant reads the
    brief of an area — or reads the rules at all — has been a matter of
    anecdote. `outcome` separates a served article from a name that resolved
    to nothing, which the caller-facing text deliberately does not distinguish
    loudly.
    """
    try:
        fields: dict = {
            "branch": branch,            # rules | brief | top
            "area": area,                # None for the start-of-session call
            "outcome": outcome,          # ok | not_found | error
            "chars": chars,
            "rev": rev,
            "latency_ms": int((time.monotonic() - start) * 1000),
            **caller_fields(),
        }
        if via_articles is not None:
            fields["via_articles"] = list(via_articles)
        if error is not None:
            # Class and HTTP status only. `str(exc)` is not safe to log: a
            # refused redirect carries the full target URL, query string and
            # all, and a BadStatusLine carries the raw response line.
            fields["error"] = type(error).__name__
            code = getattr(error, "code", None)
            if isinstance(code, int):
                fields["http_status"] = code
        emit("get_guidance", fields, stream="retrieval", ok=(outcome == "ok"))
    except Exception:  # noqa: BLE001 — logging must never break the call
        pass


def article_slug(branch: str, name: str) -> str:
    """Published slug for one guidance article, or raise ValueError.

    `branch` is ours (a bug if wrong); `name` is the caller's, so a bad one is
    reported through the not-found path rather than raised — see `read_article`.
    """
    prefix = BRANCH_PREFIX.get(branch)
    if prefix is None:
        raise ValueError(f"unknown guidance branch: {branch!r}")
    key = name.strip().lower()
    if key in TOP_ALIASES:
        return prefix
    # A caller that sends the published slug rather than the area name means the
    # right thing when the branch agrees (`rules='rules_logic'`), so take it. When
    # it disagrees (`rules='Brief_forms'`) it is a branch confusion, and the
    # honest answer is the not-found notice — not a silent read of the OTHER
    # article of that name, and not a wasted round trip for a slug we can already
    # see is wrong.
    for other, other_prefix in BRANCH_PREFIX.items():
        if key.startswith(f"{other_prefix.lower()}_"):
            if other != branch:
                raise ValueError(f"{name!r} names the {other!r} branch, not {branch!r}")
            key = key[len(other_prefix) + 1 :]
            break
    if not AREA_RE.match(key):
        raise ValueError(f"not an area name: {name!r}")
    return f"{prefix}_{key}"


def article_url(branch: str, name: str) -> str:
    return f"{GUIDANCE_BASE_URL}{article_slug(branch, name)}.md"



def _not_found(branch: str, name: str, detail: str = "") -> str:
    return NOT_FOUND_NOTICE.format(branch=branch, name=name, detail=detail)




class _NotThisArticle(Exception):
    """The site answered, but not with the article that was asked for.

    Separated from every other failure on purpose: this one is an ANSWER the
    assistant can act on in the same turn, so it comes back as text. A timeout
    or a 5xx is not an answer and must never be dressed up as one.
    """

    def __init__(self, detail: str = ""):
        super().__init__(detail)
        self.detail = detail


def _fetch_article(url: str, timeout: float) -> str:
    """The raw markdown at `url`, or raise.

    Sanitizing a name secures the URL we ASK for, not the page we get back.
    `urlopen` follows redirects silently, so a moved or misconfigured slug could
    hand back a DIFFERENT article — another branch's, even — and it would be
    framed as the requested one, complete. And a soft 404 answers 200 with an
    HTML error page. Neither is the article asked for, and passing either off as
    one is worse than any failure, so both become `_NotThisArticle`.
    """
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 (https only, fixed host)
            body = resp.read().decode("utf-8")
            landed = resp.geturl()
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            # The site answers an unknown slug with a full HTML 404 page, so the
            # status is the only reliable signal here — never the body.
            raise _NotThisArticle() from exc
        raise
    if landed != url:
        raise _NotThisArticle(f" (the request for {url} was redirected to {landed})")
    if body.lstrip()[:1] == "<":
        raise _NotThisArticle(" (the site answered with a page, not the article)")
    return body


def read_article(branch: str, name: str, timeout: float | None = None) -> str:
    """One whole guidance article, fenced and stamped, ready to return as-is.

    Three outcomes, deliberately distinct. A name that cannot be an article, or
    a 404, comes back as TEXT saying so — those are answers, and the assistant
    can act on them in the same turn. Anything else (timeout, connection error,
    5xx) PROPAGATES: a fetch that failed for an unknown reason must not be
    dressed up as "this area has no article", and stale or partial guidance is
    worse than a loud failure.
    """
    timeout = FETCH_TIMEOUT if timeout is None else timeout
    start = time.monotonic()
    key = name.strip().lower()
    label = "top" if key in TOP_ALIASES else key
    try:
        url = article_url(branch, name)
    except ValueError:
        _log_guidance(branch, label, "not_found", start)
        return _not_found(branch, name)
    try:
        body = _fetch_article(url, timeout)
    except _NotThisArticle as exc:
        _log_guidance(branch, label, "not_found", start)
        return _not_found(branch, name, exc.detail)
    except Exception as exc:  # noqa: BLE001 — log, then let it propagate unchanged
        _log_guidance(branch, label, "error", start, error=exc)
        raise
    _log_guidance(branch, label, "ok", start, chars=len(body), rev=guidance_version(body))
    return "\n".join((ARTICLE_NOTICE.format(branch=branch, name=label,
                                          strength=STRENGTH_CLAUSE if branch == "rules" else ""), "",
                       fenced(branch, label, body)))



def fenced(branch: str, label: str, body: str) -> str:
    """One article between its BEGIN and END lines."""
    fields = {"branch": branch, "name": label, "n": len(body), "rev": guidance_version(body)}
    return "\n".join((ARTICLE_BEGIN.format(**fields), body, ARTICLE_END.format(**fields)))
