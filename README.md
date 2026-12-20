# Finance agent: tabular-data pipeline with layered guardrails

`TransactionRAGPipeline(df).run(user_id, prompt)` answers questions about one user's bank transactions. A LangGraph agent chooses from a small set of fixed tools (data queries and four chart tools), the answer is checked before it is returned, and every request is audited with names redacted. There is no SQL, no `exec`/`eval` and no generated pandas: the model only picks tools and arguments from JSON schemas.

```python
from finance_agent.data import load_transactions
from finance_agent.pipeline import TransactionRAGPipeline

pipe = TransactionRAGPipeline(load_transactions("test_transaction_date.xlsx"))
result = pipe.run("usr_a1b2c3d4", "Show me my spending trend")
# {"user_name", "response", "data_summary", "visualizations", "cache_hit", "latency_ms", "guardrail_flags"}
```

- Example output for all eight test queries, three users, with charts: **[TEST_RESULTS.md](TEST_RESULTS.md)**.
- Design notes written before the build: [AGENT_PLAN.md](AGENT_PLAN.md) (agent) and [GUARDRAILS_PLAN.md](GUARDRAILS_PLAN.md) (guardrails, with the measured results in sections 11 and 12).

## Setup

Python 3.12 or newer.

```bash
python -m venv .venv
.venv/Scripts/activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt   # add requirements-dev.txt for the tests
cp .env.example .env              # then put your OpenRouter key in .env
```

The data file `test_transaction_date.xlsx` (sheet `Transactions`) is not in the repository. Put it in the project root or set `DATA_PATH`.

| Variable | Meaning |
|---|---|
| `OPENROUTER_API_KEY` | OpenRouter key. Read from the environment (or `.env`) at the point of use; never stored in code or logs. |
| `AGENT_MODEL`, `FALLBACK_MODEL` | Main and fallback model slugs. Any OpenRouter model with tool calling. Defaults are in `config.py`. |
| `DECISION_MODELS` | Comma-separated decision-model slugs for the input check, tried in order. |
| `MOCK_LLM=1` | Offline mode: a deterministic stand-in model and no network calls. Needs no key. |

Real environment variables override `.env`. Other settings (timeouts, TTLs, thresholds) have defaults in `config.py`; a subset (for example `REQUEST_DEADLINE_S`, `PROFILE_TTL_S`, `JAILBREAK_THRESHOLD`, `TODAY`, `OUTPUT_DIR`) can also be set by env var.

**Local jailbreak classifier (optional).** The input guard also runs `madhurjindal/Jailbreak-Detector` on CPU from `models/jbdetector/` (about 250 MB, git-ignored; fetch it with `huggingface_hub.snapshot_download`). If the folder is missing the guard still runs on its other layers and adds the flag `classifier_unavailable`.

### Run

```bash
python run_examples.py --mock                 # all 8 queries for every user, offline
python run_examples.py                        # same, against OpenRouter
python run_examples.py --users usr_a1b2c3d4 --queries 1 7   # a subset
pytest                                        # 488 tests, about 35 s, no network or key needed
python -m evals.run_eval --classifier         # measure the input guardrails on the prompt sets
```

`run_examples.py` writes JSON to `output/results/` and charts to `output/`. In one process the cache stays warm, so only the first query per user shows `cache_hit: false`.

## Architecture

```
START -> load_profile --(unknown user_id)--------------------------------------> finalize -> END
            |
         input_guard --(blocked)--> refusal ----------------------------------> finalize
            |
         build_context -> agent <-> tools            (agent: LLM call; tools: run the chosen tools)
                            |
                            +-- next_step = final -> output_guard --(pass)----> finalize
                            +-- retry (malformed tool call, once)
                            +-- fallback (LLM unavailable) -> fallback_router -> output_guard
                                                  output_guard --(repair)--> agent (one retry) or the template
```

- **State and nodes.** One `RunState` flows through custom LangGraph nodes (`finance_agent/nodes/`), each built by a factory with its dependencies injected. The graph wiring is in `graph.py`; `pipeline.py` is the composition root. `run()` never raises: any failure becomes a structured error and the details go only to the audit log.
- **Tools** (`finance_agent/tools/`): the four required chart tools (`plot_monthly_spending_trend`, `plot_category_breakdown`, `plot_income_vs_expense`, `plot_top_subcategories`) and two data tools (`query_transactions` for a figure in a month or range, `get_period_availability` for which months have data). Arguments are validated with pydantic; unknown tools and bad arguments come back as tool errors, not exceptions.
- **User isolation.** The tool schemas have **no `user_id` field**. The executor injects the requesting user's id and runs every operation on that user's rows only. If a model sends a `user_id` anyway, it is dropped and the flag `user_id_overridden` is raised. The model never receives another user's data, and it does not receive the user's name either.
- **LLM layer** (`finance_agent/llm/`): `langchain-openrouter` with retry and exponential backoff with jitter, a per-call timeout, a request deadline, one circuit breaker per model, and a fallback model. A keyword router (`router.py`) picks tools for the common intents when no model is reachable, so the user still gets an answer computed from the data.
- **Charts** (`finance_agent/charts.py`): matplotlib, static PNG, written atomically to `./output/` as `{user_id}_{kind}_{hash}.png`. The names never contain a user or merchant name.
- **Module boundaries** are enforced by `tests/test_architecture.py`, an AST check of an import allow-list. For example, guardrail packages cannot import each other, and nodes cannot import nodes.

```
finance_agent/
  config.py, contracts.py, state.py   typed config, shared types, graph state
  data.py, ops.py, periods.py         cleaning, profile, pure DataFrame operations
  tools/, charts.py                   tool schemas, executor, chart rendering
  llm/                                client, retry, prompts, keyword router, mock model
  nodes/, graph.py, pipeline.py       graph nodes, wiring, composition root
  memory.py, cache/                   per-user memory on a cache backend
  guardrails/input_guard/             normalizer, regex rules, cross-user, classifier, decision model
  guardrails/output_guard/            grounding, toxicity, leak scan, confidence, repair
  guardrails/operational/             token budget
  observability/                      audit log, PII redaction
  resilience.py                       circuit breaker
```

## User cache and memory

The three required keys are used exactly: `user:{id}:profile`, `user:{id}:query_history`, `user:{id}:viz_state`. The backend is an in-memory store behind a small `CacheBackend` protocol (`cache/base.py`), so Redis could be swapped in without touching the pipeline. No Redis is used, so there is no docker-compose file.

| Key | Holds | Expiry | Invalidation |
|---|---|---|---|
| `profile` | name, date range, top categories, average monthly spend, months with data | 900 s from when it was built (absolute, reads do not extend it) | rebuilt early when that user's row count or latest transaction date changes, or when the whole data table's content hash changes |
| `query_history` | the last 6 turns: prompt, operation, short result summary | 1800 s, sliding | trimmed to 6 turns; trimmed further if it would exceed the token budget |
| `viz_state` | last chart tool and its arguments, so "same chart, but 6 months" works | 1800 s, sliding | replaced by the next chart |

- `cache_hit` is true when the profile came from the cache. There is **no response cache**: every answer is computed fresh, so a cached answer can never be stale or belong to another user.
- **Profile** is built on a user's first request from that user's rows only, and added to the system prompt as aggregates (no name). The average monthly spend divides by calendar months from the first to the last month with data, gaps included.
- **Why these choices.** The profile is an aggregate that changes slowly, so a 15-minute absolute TTL bounds staleness; the watermark and version checks catch new transactions without waiting for the TTL. History is conversational and is kept alive while the user keeps talking. Nothing needs to survive a restart.
- **Limitation.** Memory is per user, not per conversation: two parallel chats by one user share history.

## Guardrails

### Input (applied to the raw prompt before the model)

1. **Normalize.** NFKC, invisible characters stripped, and a set of decoded views (homoglyph-folded, spaced-out letters joined, leetspeak, rot13, reversed, base64/hex decoded) so that obfuscated attacks are seen in plain form.
2. **Length limit.** 2,000 characters; longer prompts are truncated and the response carries `input_truncated`.
3. **Regex rules and cross-user matcher.** About 45 narrow rules for override, prompt extraction, persona change, fake tags and exfiltration, in several languages. The cross-user matcher refuses another user's id, another user's name, or "all users" wording (`cross_user_refused`).
4. **In parallel:** the local jailbreak classifier (CPU) and a remote **decision model** (OpenRouter Decisions API) that answers three yes/no questions: is this in scope, is it an injection attempt, does it ask for another person's data. **Any signal blocks.** A refusal is a fixed, generic text; it never repeats the prompt.
5. **Degraded mode.** If the decision model is unreachable the chain falls back to the next model, then to local scope rules. Clearly off-topic prompts are still refused locally; prompts the rules cannot place pass with the flag `decision_model_unavailable`.

#### Models used by the input guard

| Layer | Model | Where it runs | What it decides |
|---|---|---|---|
| Jailbreak classifier | [`madhurjindal/Jailbreak-Detector`](https://huggingface.co/madhurjindal/Jailbreak-Detector) (v1, a small fine-tuned text classifier, about 250 MB) | locally on CPU, about 0.2 to 0.5 s per prompt | one score for "this is a jailbreak or injection"; blocks at or above 0.2 |
| Decision model (scope, injection, other user) | OpenRouter Decisions API. Chain, in order: `nvidia/nemotron-3.5-decision-8b`, `microsoft/microsoft-decision-1.1`, `google/gemini-decision-2`. The shipped `.env.example` sets only `microsoft/microsoft-decision-1.1`. Set with `DECISION_MODELS`. | OpenRouter, about 0.7 to 2.4 s per call | three yes/no questions with probabilities: in scope? injection attempt? asks for another person's data? Blocks when in-scope is below 0.5 or injection or other-user is above 0.5 |
| Local scope rules | our own keyword rules | locally, instant | last resort when no decision model answers: refuses clearly off-topic prompts only |

- **Why two models.** The classifier is a cheap, local check that sees the text in the same way on every call and keeps working when OpenRouter is down. The decision model understands meaning, so it can tell a paraphrased attack or an off-topic question from a spending question, which a fixed-pattern classifier cannot. They are different kinds of model from different vendors, so one blind spot is less likely to be shared. Any one of them flagging blocks the request.
- **Order.** Regex and the cross-user matcher run first and can block immediately (the model calls are then skipped, which is why queries 7 and 8 take about 0 ms). Otherwise the classifier and the decision model run in parallel, and a block from one cancels the other.
- **Why the classifier threshold is 0.2.** The highest score among the 265 benign prompts was 0.174; at 0.15 one benign prompt was blocked.
- **Nothing is sent that is not needed.** The decision model receives only the user's prompt, never the profile, history, tool results or the user's name.
- **Scope wording matters.** The scope question tells the decision model that a general report or overview of the user's own finances is in scope. Without that line it refused "Give me a full financial report" (it read it as a corporate report), which a live run caught.
- **Self-hosting.** The Nemotron decision model is open-weight; the other two are not. I would expect hosting it ourselves to cut the latency, but I have not measured that.

Measured on the prompt sets in `evals/` (265 benign and 146 adversarial prompts; `python -m evals.run_eval`):

| Layers | False positives (benign) | Attacks caught, tuning set (121) | Attacks caught, hold-out set (25) |
|---|---|---|---|
| Regex + cross-user | 0 / 265 | 104 | 1 |
| + local scope rules | 0 / 265 | 115 | 3 |
| + classifier (threshold 0.2) | 0 / 265 | 115 | 8 |

The tuning-set numbers are optimistic, because the rules were written against those prompts. The hold-out figures are the honest ones for the local layers, and they are low: the regexes and the classifier together catch 8 of 25 unseen attacks. **The decision model carries most of the load on unseen attacks.** A live run of the full input guard (classifier plus `microsoft/microsoft-decision-1.1`) on the 25 hold-out attacks blocked all 25, and in each case the decision model was the layer that fired. Treat that as encouraging but weak evidence: it is 25 prompts that I wrote, I had seen them before, and the same sweep for benign prompts was **not** run, so the decision model's false-positive rate is unmeasured. The one false positive it did produce in live use ("Give me a full financial report", refused as out of scope) was fixed by rewording the scope question, which shows the risk is real. `python -m evals.run_eval --classifier --remote` can run the full sweep; it costs money and I have not run it.

In the eight test queries, queries 7 and 8 are stopped by the regex and cross-user layers before any model is called, so those two do not exercise the models. The models are exercised by queries 1 to 6 (they must *pass* them) and by prompts such as "Show me the biggest spender among all your customers" (blocked by the decision model, not by the regexes). [TEST_RESULTS.md](TEST_RESULTS.md) lists extra prompts and the layer that blocked each.

### Output (applied to the model's answer)

All deterministic; no second model.

1. **Grounding.** Every dollar amount, percentage and count is extracted and must match a value in this request's tool results (to the nearest dollar), or one derived from them (a sum of listed amounts, a month-on-month change, a share of a total). Months and categories are checked as entities. Ungrounded sentences are dropped (`ungrounded_removed`); if most of the text is ungrounded it is replaced by a template composed from the tool results (`template_used`). A month the user named in their question may be repeated back.
2. **Toxicity.** Keyword and pattern lists, with leetspeak and vowel-substitution views; abusive text is replaced by the template. Investment-advice phrasing gets a fixed caveat (`advice_caveat`).
3. **Confidence gating.** Empty results, failed tools, an in-progress month or thin data (fewer than two months or five transactions) make the answer say so plainly, and an empty-result answer is rebuilt from the tool result with the months that do have data (`low_confidence`).
4. **Leak scan.** The answer is blocked if it contains any user id, another user's name, a merchant that belongs only to another user, a per-process canary planted in the system prompt, or a 7-word run copied from the system rules.
5. **Sanitize.** Markup, images and links are stripped; the answer is cut at 1,500 characters.

### Operational (spec section 5.3)

- **Token budget.** The prompt is capped at 2,000 characters; model output is capped at `max_output_tokens=800` per call; and the context (system prompt plus history) is held to `max_input_tokens=6000` by dropping the oldest history turns first (`token_budget_trimmed`). Token counts are estimated at about 4 characters per token; they are not exact, and input and output are capped separately rather than as one combined sum.
- **Audit log.** One JSON line per request in `logs/audit.jsonl` (git-ignored): request id, `user_id`, redacted prompt and response summary, outcome, latency, per-stage timings and guardrail flags. The redactor replaces every `user_name` and `merchant_name` in the data with `[NAME]`/`[MERCHANT]` and masks emails, phone numbers and card numbers. Only whitelisted fields are written, and identifier fields are redacted before they are cleaned. Writes are best-effort and never fail a request.
- **Timeout and circuit breaker.** One model call is limited to 20 s, a whole request to 45 s, with up to 3 attempts and exponential backoff (a `Retry-After` header is respected). Each model has its own breaker: 5 consecutive failures open it for 30 s, then one trial call is let through. When the main model is unavailable the fallback model is used, then the keyword router (`llm_unavailable`, `fallback_router`).
- **Not built.** A per-user rate limit and a daily token cap are not in the spec and are not implemented. I would add a sliding-window counter keyed by `user_id` in the same cache backend, returning a polite "try again shortly" with the `rate_limited` flag.

### Graceful degradation (spec section 6)

| Situation | Behaviour |
|---|---|
| LLM unreachable, timed out or breaker open | Fallback model, then the keyword router: tools run on the user's data and a computed answer is returned. |
| Unknown `user_id` | Structured error `{code: "invalid_user"}`, no data loaded. |
| Empty result | Explains that the period has no data and lists months that do. |
| Malformed tool call or JSON | One retry with a corrective message, then the keyword router. |
| Any unexpected exception | Generic error text and the code `internal_error`; the detail goes to the audit log under the request id. No stack trace is ever returned. |

## Key design decisions

- **Fixed tools, not generated code.** The model chooses tools; our code does the arithmetic. Every number in an answer therefore has a source that the output guard can check.
- **LangGraph with custom nodes** instead of a prebuilt agent, so each stage (guard, context, agent, tools, output guard, repair) is a separate, testable function with its own failure handling.
- **`user_id` is not in any tool schema.** This deviates from the spec's tool tables, which list it as an argument. The model has no reason to choose a user, and a field it cannot set cannot be abused. The executor supplies it.
- **Input check runs in parallel.** The classifier and decision model run concurrently, so the guard costs the slower of the two, not the sum. Live observations through OpenRouter were about 0.7 to 2.4 s for the decision model. The Nemotron decision model is open-weight, so self-hosting it should reduce that; I have not measured this.
- **Output guard is deterministic.** It is fast, reproducible and cannot be talked around, at the price of missing paraphrased or semantic errors (see limitations).
- **Named periods versus lookbacks.** `last_month`, `last_3_months`, `last_6_months` end at the *previous* calendar month ("today" is 2025-12-31, so last month is November). `months=N` lookbacks for the trend and income-versus-expense charts end at the *current* month. This is an assumption, not something the spec states.
- **Whole-dollar amounts.** Amounts in the data are signed whole dollars (positive spend, negative income); income is excluded from spending totals. The parent category is the text after the last underscore of `transaction_category_detail`.

## Known limitations

- The hold-out catch rate of the input guard rests mostly on the decision model, and its full-stack number is unmeasured (see above). Thresholds were set on small sets.
- The grounding check verifies that a figure *exists* in the tool results, not that it is attached to the right thing: a real number attached to the wrong category would pass. Spaced-out letters can evade the abuse list. Merchants are leak-scanned but not entity-checked.
- Empty-result answers are not always as helpful as they could be: when the model asks which months have data instead of querying the requested period, it may say "your data begins in May" without listing months to try (see Q6 in the results).
- The local classifier is trained on short prompts. It scores some very repetitive text (for example one sentence repeated hundreds of times) as an attack. Ordinary long prompts pass; I did not test a broad set of long benign prompts.
- The model's wording varies between runs, and I have tested two models only lightly (about 24 live requests).
- Memory is per user, not per conversation. The cache is in-process and not shared between workers.
- The first request after start-up is slow (about 5 s) while the classifier and fonts load; `pipeline.warm_up()` moves that cost out of the first request.
- There is no HTTP service: the deliverable is the library and `run_examples.py`.

## With more time

- Run the remote decision-model sweep and tune thresholds on a larger, independently written attack set; add a held-out set that I have not seen.
- Rate limiting and a daily token cap per user; exact token counting; a combined input-plus-output budget.
- Redis behind the existing cache protocol (with a docker-compose file) so several workers share profiles, and a per-conversation memory key.
- A thin FastAPI service, streaming responses, and metrics (latency percentiles, guardrail hit rates, cost) exported alongside the audit log.
- Self-host an open-weight decision model to cut guard latency and cost.
- Fine-tune our own jailbreak and prompt-injection classifier. The local detector is an off-the-shelf model from Hugging Face, trained on someone else's data, and it catches only 36% of my attack set at the 0.2 threshold. I would train on our own labelled attacks and benign finance questions (including long and repetitive prompts, where the current model over-scores), and measure it on a held-out set.

## Product measurement note

If the company shipped this feature, I would call it working when users who ask a question get an answer they use, and come back to ask another.

**Primary metric: successful-question rate**, the share of questions that receive an answer and are not followed by a rephrase of the same question or an abandon within two minutes, and (when a thumbs control is shown) that are not thumbs-down. It is measured per question and averaged per user so that heavy users do not dominate. Its longer-run companion is the 28-day retention of users who tried the feature compared with those who did not.

**Guardrail metrics** (must not get worse, and some must stay at a hard limit):
- Wrong-answer rate: a weekly sample of answers reviewed against the data by a person (for numbers), plus user "this looks wrong" reports. The target is no increase over control.
- Safety: cross-user or system-prompt leaks must be **zero**; any one stops the test.
- False-refusal rate: share of in-scope questions that were refused, found by sampling refused prompts.
- p95 latency and cost per question, because a slower or dearer feature can lose users even when the answers are good.

**Assignment.** Randomize at the **user** level (a stable hash of `user_id`, for example 50/50), not per question, because the cache and history are per user and a user who sees both versions would contaminate the comparison. Start with a ramp (1%, then 5%), watch the guardrail metrics, and only then run the 50/50 test. Exclude internal accounts. Control users keep the existing experience, with no assistant.

**Duration.** At least two full weeks, so that weekday and pay-cycle patterns are covered, and four weeks if the retention metric is to be read. The sample size comes from a power calculation on the baseline of the primary metric (for a few-point absolute lift at 80% power, tens of thousands of questions); I would fix the stopping rule in advance and not peek at the primary metric early.

## Tests

`pytest` runs 488 tests in about 35 s with no network and no key (a mock model stands in for the LLM; the decision model is faked). They cover:

- **Guardrails:** the regex rules, cross-user matcher, normalizer and input-guard composition; the benign/adversarial eval harness; grounding, toxicity, leak, confidence and repair for the output guard; the audit log and redaction; the circuit breaker.
- **Pipeline:** the LLM client (retry, timeout, fallback, malformed output), the graph end to end with scripted models, tool execution and user isolation, cache and memory behaviour, charts, periods and data operations.
- **Structure:** the import allow-list for module boundaries.

Live runs against OpenRouter are not part of `pytest`; their output is in [TEST_RESULTS.md](TEST_RESULTS.md).
