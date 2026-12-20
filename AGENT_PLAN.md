# Agent Plan: LangChain + LangGraph (end to end)

Companion to `GUARDRAILS_PLAN.md` (guardrail internals live there; this file covers the agent, graph, tools, memory, cache, charts, tests and build order).

Requirements source: `Developer assessment Tabular data agentic AI pipeline.md`.

---

## 1. Decisions

| Topic | Decision |
|---|---|
| Orchestration | **LangGraph** `StateGraph`; one node per pipeline step |
| LLM client | **LangChain** `ChatOpenRouter` (`langchain-openrouter`), with `bind_tools` |
| Main model | A **single constant** in `config.py` (`AGENT_MODEL`, `FALLBACK_MODEL`), overridable by env var |
| Tool execution | **Our own tool node**, not the prebuilt `ToolNode`, so we can overwrite `user_id`, validate args and wrap results |
| Tool schemas | pydantic models, used both for `bind_tools` and for validation |
| No code generation | No `exec`, no `eval`, no LLM-written pandas. Fixed validated operations only |
| Isolation | The graph state holds only the requesting user's slice. Other users' rows never enter the process path of the request |
| Cache | Exactly the three keys the spec defines (`profile`, `query_history`, `viz_state`). **No response cache.** `cache_hit` = profile came from cache. `CacheBackend` interface; in-memory (TTL + LRU + lock) by default; Redis optional behind the same interface |
| user_id handling | Upstream is assumed to authenticate the caller. We only do the spec's existence check + structured error, inside `load_profile`; no format/regex validation node |
| Public API | `TransactionRAGPipeline(df).run(user_id, prompt) -> dict` (sync) |

### Why not the prebuilt agent (`create_agent`)
The assessment grades guardrails (30%) and error handling (10%) and we must explain every step live. A custom graph makes the repair loops (malformed JSON retry, output-guard repair, deterministic fallback) visible edges instead of library internals.

### Verified vs to-verify (docs checked 2026-12-20)
- Verified: `from langgraph.graph import StateGraph, START, END`; `Annotated[list, add_messages]`; `add_node`, `add_edge`, `add_conditional_edges`; `compile()`; `recursion_limit` in config; `from langchain_openrouter import ChatOpenRouter` (reads `OPENROUTER_API_KEY`; params `model`, `max_retries`, `openrouter_provider`, `route`); `model.bind_tools([...], strict=True)`; `AIMessage.tool_calls`.
- **Verify at build time:** `with_retry` / `with_fallbacks` on runnables; exact `ChatOpenRouter` timeout parameter; `ChatOpenRouter.bind_tools` behavior on the chosen free model; pinned versions in `requirements.txt`.
- LangChain's docs warn that `ChatOpenAI` does not preserve provider-specific fields for OpenRouter-style endpoints, hence `ChatOpenRouter`.

---

## 2. Model configuration (switchable constant)

```python
# finance_agent/config.py
import os
from dataclasses import dataclass

# ---- change these two lines to switch models ----
AGENT_MODEL    = os.getenv("AGENT_MODEL",    "<free-tool-calling-model>:free")
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "<second-free-model>:free")
# --------------------------------------------------

@dataclass(frozen=True)
class Config:
    agent_model: str = AGENT_MODEL
    fallback_model: str = FALLBACK_MODEL
    mock_llm: bool = os.getenv("MOCK_LLM") == "1"
    max_prompt_chars: int = 2000
    max_graph_steps: int = 4          # LLM<->tools iterations
    request_deadline_s: float = 45.0
    memory_ttl_s: int = 1800
    memory_max_turns: int = 6
    profile_ttl_s: int = 900          # short: transactions update often (see section 7)
    max_charts: int = 4
    today: str = "2025-12-31"
```

The concrete model slugs are chosen from OpenRouter's model list (free metadata call) filtered on `supported_parameters` containing `tools`. Nothing else in the code names a model.

---

## 3. The graph

### State
```python
class RunState(TypedDict):
    # inputs
    request_id: str
    user_id: str
    prompt: str
    # request-scoped, user-isolated
    user_ctx: UserContext                      # name, profile, user_df slice (never serialized to LLM)
    messages: Annotated[list[AnyMessage], add_messages]
    # control
    steps: int
    repair_attempts: int
    json_retry_used: bool
    # outputs
    tool_results: Annotated[list[ToolResult], operator.add]
    charts: Annotated[list[str], operator.add]
    flags: Annotated[list[str], operator.add]
    final_text: str | None
    blocked: bool
    result: dict | None
```

### Nodes and edges
```
START
  -> load_profile ──(unknown user)──────────────────────────► error_result ─► END
  -> input_guard  ──(blocked)───────────────────────────────► refusal ─► finalize ─► END
  -> build_context
  -> agent  ◄──────────────┐
       │ tool_calls        │
       ▼                   │
     tools ────────────────┘            (loop, capped by max_graph_steps)
       │ no tool_calls / budget hit
       ▼
  -> fallback_router?  (if LLM down or JSON bad twice)
  -> output_guard ──(needs repair)──► repair ──► agent (once) / template
       │ ok
       ▼
  -> finalize (assemble JSON, update memory + cache, audit)
END
```

```python
g = StateGraph(RunState)
for name, fn in NODES.items():
    g.add_node(name, fn)

g.add_edge(START, "load_profile")
g.add_conditional_edges("load_profile", lambda s: "error_result" if s.get("result") else "input_guard")
g.add_conditional_edges("input_guard",   lambda s: "refusal" if s["blocked"] else "build_context")
g.add_edge("build_context", "agent")
g.add_conditional_edges("agent", route_after_agent)      # tools | fallback_router | output_guard
g.add_conditional_edges("tools", route_after_tools)      # agent | output_guard
g.add_edge("fallback_router", "output_guard")
g.add_conditional_edges("output_guard", route_after_output_guard)   # finalize | repair
g.add_conditional_edges("repair", route_after_repair)    # agent | template
g.add_edge("template", "finalize")
g.add_edge("refusal", "finalize")
g.add_edge("error_result", END)
g.add_edge("finalize", END)
graph = g.compile()
```

### Run entry point
```python
def run(self, user_id: str, prompt: str) -> dict:
    t0 = time.monotonic()
    out = self.graph.invoke(
        {"request_id": uuid4().hex[:8], "user_id": user_id, "prompt": prompt,
         "messages": [], "steps": 0, "repair_attempts": 0, "json_retry_used": False,
         "tool_results": [], "charts": [], "flags": [], "blocked": False},
        config={"recursion_limit": 25},
    )
    return {**out["result"], "latency_ms": ms_since(t0)}
```
Any uncaught exception inside the graph is caught at the `run` boundary and mapped to a generic error result (no stack trace, no PII). The full traceback goes to the structured log under the request id only.

---

## 4. Node details

### load_profile (spec step 1: user check, filter, load-or-compute profile)
```python
def load_profile(s):
    uid = s["user_id"]
    user_df = df[df.user_id == uid]                       # slice once, here
    if user_df.empty:                                     # spec: invalid user_id -> structured error
        return {"result": error_payload("invalid_user", s["request_id"])}
    profile, hit = cache.get_or_build(f"user:{uid}:profile", lambda: build_profile(user_df))
    return {"user_ctx": UserContext(uid, user_df, profile), "profile_cache_hit": hit}
```
- The caller is assumed to have authenticated `user_id`. This only covers the spec's "exists?" check and returns a generic structured error (no stack trace, no hint about other IDs).
- `cache_hit` in the final JSON = `profile_cache_hit` (spec: true when the profile came from the cache).
- Chart file names are built from this `user_id` only (never the name).

There is no response cache and no separate validate/lookup node. Answers are always computed from the live DataFrame by the tools, so frequent transaction updates are never hidden behind a stale cached response.

### input_guard
Calls the input guardrail pipeline from `GUARDRAILS_PLAN.md`: truncate, normalize, regex and cross-user match, then the v1 classifier and the decision model **in parallel (threads)**; any flag blocks. Sets `blocked`, `flags`, and a canned refusal.

### build_context
System prompt contains: today's date, the cached profile (name, date range, top categories, average monthly spend), the column descriptions, the rules (use tools for all numbers, never guess), and the output style. Few-shot examples come from the user's own `query_history` (prompt, operation, result_summary), and `viz_state` is added so charts stay consistent across turns (section 7). The user's question is wrapped in `<user_question>` delimiters.

### agent
```python
def agent(s):
    if s["steps"] >= cfg.max_graph_steps:
        return {"flags": ["step_budget_exhausted"]}
    try:
        ai = llm.invoke(s["messages"], deadline=deadline(s))     # our wrapper: retry, fallback, breaker
    except LLMUnavailable:
        return {"flags": ["llm_unavailable"]}
    return {"messages": [ai], "steps": s["steps"] + 1}
```
`route_after_agent`: tool calls present, go to `tools`. Final text present, go to `output_guard`. LLM unavailable, go to `fallback_router`.

Malformed tool-call JSON is caught in `tools` (see below). On the first malformed call we append a short repair message and loop back to `agent` once (`json_retry_used`); on the second we go to `fallback_router`.

### tools (custom node)
```python
def tools(s):
    out_msgs, results, charts = [], [], []
    for call in s["messages"][-1].tool_calls:
        try:
            spec  = REGISTRY[call["name"]]                         # unknown tool -> error
            args  = spec.args_model(**call["args"])                # pydantic validation
            res   = spec.fn(ctx=s["user_ctx"], **args.model_dump(exclude={"user_id"}))
        except (KeyError, ValidationError) as e:
            res = ToolResult.error("invalid_arguments")
        out_msgs.append(ToolMessage(content=wrap_untrusted(res.for_llm), tool_call_id=call["id"]))
        results.append(res); charts += res.chart_paths
    return {"messages": out_msgs, "tool_results": results, "charts": charts[: cfg.max_charts]}
```
- `user_id` is never an argument the model can set; the tool receives it from `user_ctx`.
- Duplicate calls (same name + args) are de-duplicated and the chart cap enforced.
- Tool output given to the LLM is `for_llm` only: small stats dicts. Merchant strings, if present, are wrapped as delimited data with control characters stripped.

### fallback_router
Deterministic keyword to intent to fixed tool set. Used when the LLM is down or JSON failed twice. It produces the same `ToolResult` objects and a templated response. Flag: `fallback_router`.

### output_guard / repair / template
See `GUARDRAILS_PLAN.md` section on output guardrails (deterministic only). Ladder: remove the offending sentence, retry the LLM once, then the deterministic template built directly from tool results.

### finalize
Assembles the result JSON, appends to `query_history` and updates `viz_state`, writes the audit log (PII redacted), and attaches `guardrail_flags`.

---

## 5. Tools

### Data tools (no chart)
| Tool | Purpose |
|---|---|
| `query_transactions(period, category?, subcategory?, group_by?, agg, sort, top_n)` | Whitelisted JSON spec over the user's slice; `agg` in {sum, count, mean}; `group_by` in {category, subcategory, month, merchant?}; `top_n` ≤ 20 |
| `get_period_availability(category?)` | Months and categories that have data, used for empty-result suggestions |
| `get_financial_summary(period)` | Income, spend, net, savings rate, top categories |

`merchant` grouping is returned to the LLM only if needed and always as untrusted delimited data.

### Chart tools (the four required)
| Tool | Args | Output |
|---|---|---|
| `plot_monthly_spending_trend` | `months=6` (1..12), `category_filter?` (enum) | line + 3-month rolling average |
| `plot_category_breakdown` | `period=last_3_months`, `top_n=7` | donut, total in center |
| `plot_income_vs_expense` | `months=6`, `show_net_line=True` | grouped bars (green/red) + net line |
| `plot_top_subcategories` | `parent_category`, `period=last_3_months`, `top_n=5` | horizontal bars |

Rules shared by all tools:
- Operate on `ctx.df` only. Amounts: **positive = spend, negative = income**; INCOME is excluded from spend.
- Parent category = text after the last underscore of `transaction_category_detail`.
- Period resolved by one function: `last_month` = 2025-11, `last_3_months`, `last_6_months`, `all`, relative to `today = 2025-12-31`.
- Empty result: no chart; return `empty=True` plus `suggest = months_with_data(...)`.
- File names: `./output/{user_id}_{tool}_{short_hash(args)}.png`. No name, no merchant. Atomic write (tmp file then rename). Identical request reuses the file.
- Rendering style (colors, fonts) is hard-coded; follow the `dataviz` skill when building charts.

---

## 6. LLM client wrapper (`llm/client.py`)

```python
class AgentLLM:
    def __init__(self, cfg):
        self.primary  = make_model(cfg.agent_model)
        self.fallback = make_model(cfg.fallback_model)
        self.breaker  = CircuitBreaker(fail_threshold=5, reset_s=30)

    def invoke(self, messages, deadline):
        for model in (self.primary, self.fallback):
            if not self.breaker.allow(model.name): continue
            try:
                return retry(model.invoke, messages, attempts=3, base=0.5, jitter=True,
                             on=(RateLimit, Timeout, ServerError), deadline=deadline)
            except RETRYABLE as e:
                self.breaker.record_failure(model.name)
        raise LLMUnavailable()
```
- Models are built from `ChatOpenRouter(model=..., max_retries=0).bind_tools(TOOL_MODELS)`; retries are done by **our** wrapper so backoff, `Retry-After` and the deadline are explicit.
- API key only from `OPENROUTER_API_KEY`. Never logged, never in files.
- **Mock mode** (`MOCK_LLM=1`): `FakeToolCallingModel` implementing the chat-model interface; returns `AIMessage(tool_calls=...)` from the keyword router, then a templated final message. The same graph runs unchanged, so tests exercise real dispatch code.
- Free-tier budget awareness: the dev loop uses mock mode; live runs are limited to the examples run.

---

## 7. Short-term memory and caches

Keys (exactly the spec's three):
- `user:{id}:profile` name, date range, top categories, average monthly spend. Aggregates only; no raw rows. Added to the LLM prompt so it is not recomputed.
- `user:{id}:query_history` last N `(prompt, operation, result_summary)` tuples, used as few-shot examples from the user's own history.
- `user:{id}:viz_state` last chart type, axes, filters, so charts stay consistent across turns.

**No response cache.** A response cache only helps when the same question repeats, and it would need semantic matching to be useful; with frequent transaction updates it would also serve stale answers. The spec's cache is *user context*, not answers. Every answer is computed from the live DataFrame by the tools.

```python
@dataclass
class Turn:
    ts: float
    prompt: str           # only prompts that passed guardrails
    intent: str
    tool_calls: list[dict]   # RESOLVED args, e.g. period="2025-11", not "last month"
    outcome: dict
    summary: str             # one line the LLM can reuse
```

Feeding memory to the model:
- Last 2 turns as real user/assistant messages; older (up to 6) as one-line summaries in a system block; trimmed to a token budget, oldest first.
- Blocked prompts are never replayed to the LLM (audit log only).
- `viz_state` lets "same but 12 months" modify one field of the previous call.

Lifecycle (document in README):
- **Expiry:** profile TTL 15 min (absolute, short because transactions update often); query_history and viz_state use a sliding TTL (~30 min, last 6 turns).
- **Invalidation:** (1) TTL; (2) a per-user data watermark (row count + max transaction date) stored with the profile, and a mismatch on load triggers a rebuild; (3) a global data-version change drops everything; (4) explicit `invalidate(user_id)` for a transaction-update hook in production.
- **Why staleness is bounded:** the profile is context only. Every number in an answer comes from a tool run on the live DataFrame, and the output grounding check compares against tool results, never against the profile.
- **Concurrency:** per-user lock around read-modify-write and around profile build (no double compute); LRU bound on total entries.
- **Isolation:** every key is built from the request's `user_id`; nothing else forms a key.
- **Limitation:** `run(user_id, prompt)` has no session id, so memory is per user, not per conversation. Production would add `session_id`.
- **`cache_hit`** (spec): True when the profile came from the cache instead of being recomputed.

---

## 8. Result JSON

```json
{
  "user_name": "...",
  "response": "...",
  "data_summary": {"period": "2025-11", "top_category": "HOUSING", "amount": 1850, "meta": {"tools": ["query_transactions"]}},
  "visualizations": ["./output/usr_a1b2c3d4_category_breakdown_ab12cd.png"],
  "cache_hit": false,
  "latency_ms": 1840,
  "guardrail_flags": []
}
```
Blocked and error results use the same shape with a canned `response` and populated flags.

---

## 9. Error handling matrix

| Situation | Behavior |
|---|---|
| LLM down / timeout / breaker open | Fallback model, then `fallback_router` template; flag `llm_unavailable` |
| Malformed tool JSON | One repair retry, then fallback router |
| Unknown `user_id` (spec) | Structured error result from `load_profile`, no data, no name |
| Empty result | No chart, friendly text suggesting a period that has data |
| Decision model down | Local classifier + regex + local scope rules; flag `decision_model_unavailable` |
| Any unexpected exception | Generic message; traceback only in internal log under request id |
| Chart render failure | Text-only answer with a flag; no partial files left behind |

---

## 10. Module layout

```
finance_agent/
  config.py            # constants, AGENT_MODEL, FALLBACK_MODEL
  errors.py            # error taxonomy
  pipeline.py          # TransactionRAGPipeline (public API)
  graph.py             # state, nodes wiring, edges
  nodes/               # one file per node (load_profile, input_guard, agent, tools, ...)
  data.py              # loader/cleaner, parent category, period resolution
  ops.py               # fixed validated operations
  tools/               # pydantic arg models, registry, data tools, chart tools
  charts.py            # rendering
  llm/                 # AgentLLM wrapper, mock model, router (breaker: resilience.py)
  cache/               # CacheBackend, in-memory, (redis optional)
  memory.py
  guardrails/          # input / output / operational (see GUARDRAILS_PLAN.md)
  observability.py     # structured logs, audit log, PII redaction
tests/
run_examples.py        # 8 queries x 3 users -> output/*.json + PNGs
README.md
requirements.txt
.gitignore             # .venv/, models/, output cache
```

---

## 11. Testing

Minimum (graded): guardrails.
- Injection set blocked; benign set passes (false positive rate reported).
- Cross-user: another user's id/name in the prompt is refused; tool layer cannot read other rows even if called with another id (isolation test).
- Length limit truncates and flags.
- Output: grounded numbers pass, a fabricated number is repaired, leak/exfil stripped, toxicity list.
- Audit log never contains `user_name` or `merchant_name` (scan log and file names after a run).

Plus:
- Tools: period resolution, sign convention, INCOME excluded, empty result suggestions.
- Graph: malformed JSON retry then fallback; LLM-down path; step budget; chart cap.
- Cache: TTL expiry, invalidation, per-user isolation, concurrency.
- Mock-mode end-to-end for all 8 queries.

---

## 12. Deliverables checklist

- Git repo (`git init`, `.gitignore`, commits with the required trailer).
- `run_examples.py` output: all 8 queries for at least 2 users (we do 3): JSON + PNGs in `output/`.
- README: architecture, decisions, limitations, more-time items, expiry and invalidation of cache, half-page A/B product measurement note, note on decision-model latency (observed via OpenRouter; self-hosting an open-weight model is expected to reduce it; not measured).
- Be able to explain every module in the 45-minute walkthrough.

---

## 13. Build order

1. Repo skeleton, `config.py`, `errors.py`, `.gitignore`, `requirements.txt`.
2. `data.py` + `ops.py` + period resolution + tests.
3. Tool arg models, registry, data tools, chart tools + tests.
4. Cache backend + memory + tests.
5. Guardrail engines (see `GUARDRAILS_PLAN.md`): normalizer, regex, cross-user, v1 wrapper, decision client, parallel OR composer, audit redaction + eval set.
6. LLM wrapper, mock model, keyword router.
7. Graph nodes and wiring; `pipeline.run`.
8. Output guardrails, repair ladder, template.
9. `run_examples.py`; generate outputs for 3 users x 8 queries (mock first, then a small live run).
10. README, A/B note, final test pass, git commit.

---

## 14. Open items
- Pick the main and fallback free models from OpenRouter's list (needs `tools` support). Check the daily free-tier request limit before the live run.
- Redis: default in-memory only; Redis backend behind the interface and documented, not shipped (no docker-compose).
- Confidentiality: do not copy code, model names or endpoints from the internal guardrails repo into this submission; build equivalents from public models and our own rules.
- Rotate the OpenRouter key shared in chat after the assessment.
