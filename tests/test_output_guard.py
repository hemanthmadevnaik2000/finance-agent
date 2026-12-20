"""Output guardrails: claims, registry, grounding, repair plan, leak scan, sanitising, toxicity, confidence,
and the guard as a whole. Deterministic, no model."""

import json
from datetime import date

import pytest
from langchain_core.messages import AIMessage

from finance_agent.contracts import ToolResult
from finance_agent.data import TransactionData, build_profile
from finance_agent.guardrails.output_guard import LeakScanner, OutputGuard
from finance_agent.guardrails.output_guard.claims import extract_claims, words_to_number
from finance_agent.guardrails.output_guard.grounding import check_grounding, drop_bad_sentences, split_sentences
from finance_agent.guardrails.output_guard.leak import shingles
from finance_agent.guardrails.output_guard.registry import build_registry
from finance_agent.guardrails.output_guard.repair import plan
from finance_agent.guardrails.output_guard.sanitize import sanitize
from finance_agent.guardrails.output_guard.toxicity import ADVICE_CAVEAT, find_abuse, find_advice
from finance_agent.narrate import compose
from finance_agent.tools import make_context, run_tool
from tests.test_pipeline import OWN, call, make

TODAY = date(2025, 12, 31)


@pytest.fixture()
def world(store, a, tmp_path):
    ctx = make_context(OWN, a, TODAY, tmp_path, store.version)
    profile = build_profile(a)

    def run(name, **args):
        return run_tool(name, json.dumps(args), ctx)

    return ctx, profile, run


@pytest.fixture()
def breakdown(world):
    _, _, run = world
    return run("plot_category_breakdown", period="last_month")


@pytest.fixture()
def guard(store):
    names = {u: str(store.user_frame(u)["user_name"].iloc[0]) for u in store.user_ids}
    merchants = {u: set(store.user_frame(u)["merchant_name"].astype(str)) for u in store.user_ids}
    return OutputGuard(LeakScanner(names, merchants, "cnry-abc123", "Every number you state must come from a tool result."), TODAY)


def verdict(guard, world, text, *results):
    from finance_agent.contracts import UserContext
    ctx, profile, _ = world
    return guard.check(text, list(results), UserContext(OWN, ctx.df, profile))


# --- claim extraction --------------------------------------------------------------------
@pytest.mark.parametrize("text,value,kind", [
    ("You spent $1,850 on rent", 1850, "money"),
    ("about $1.85k", 1850, "money"),
    ("$2 thousand", 2000, "money"),
    ("a total of $3.2M", 3_200_000, "money"),
    ("-$670 net", 670, "money"),
    ("1,200 dollars", 1200, "money"),
    ("a rate of 22.3%", 22.3, "percent"),
    ("18 percent", 18, "percent"),
    ("two thousand five hundred dollars", 2500, "money"),
    ("a hundred dollars", 100, "money"),
    ("forty percent", 40, "percent"),
    ("you made 47 purchases", 47, "number"),
])
def test_claims_are_found_with_scale_applied(text, value, kind):
    c = extract_claims(text)
    assert len(c) == 1 and abs(abs(c[0].value) - value) < 1e-6 and c[0].kind == kind, c


def test_dates_are_not_mistaken_for_figures():
    assert extract_claims("on 2025-11-05 and in 2025-11") == []


def test_precision_sets_tolerance():
    assert extract_claims("$1,850")[0].tol < 0.51
    assert extract_claims("$1,849.60")[0].tol < 0.01
    assert extract_claims("$1.85k")[0].tol == pytest.approx(5.0, abs=0.01)


def test_words_to_number():
    assert words_to_number("twenty-five") == 25 and words_to_number("one million two hundred") == 1_000_200
    assert words_to_number("banana") is None and words_to_number("a cat") is None


# --- registry + grounding ---------------------------------------------------------------------
def test_text_composed_from_results_is_always_grounded(world):
    ctx, profile, run = world
    results = [run("plot_category_breakdown", period="last_month"), run("plot_monthly_spending_trend", months=6),
               run("plot_income_vs_expense", months=6), run("plot_top_subcategories", parent_category="FOOD"),
               run("get_financial_summary", period="last_3_months"),
               run("query_transactions", start_month="2025-11", group_by="category"),
               run("query_transactions", start_month="2025-03", category="TRAVEL", group_by="none"),
               run("get_period_availability")]
    reg = build_registry(results, profile, TODAY)
    for r in results:
        rep = check_grounding(compose([r], charts=len(r.chart_paths)), reg)
        assert rep.ok, (r.tool, rep.bad)
    assert check_grounding(compose(results, charts=4), reg).ok


@pytest.mark.parametrize("text,bad", [
    ("You spent $9,999 on rent.", "$9,999"),
    ("Your savings rate was 77.7%.", "77.7%"),
    ("You spent $1,001 on rent.", "$1,001"),                     # off by one dollar
    ("You spent one thousand dollars more than I can verify, about nine thousand dollars.", "nine thousand dollars"),
    ("You made 47 purchases.", "47"),
    ("In March 2019 you spent $1,000.", "March 2019"),
    ("In February you spent $1,000.", "February"),
    ("Your pets spending was $1,000.", "Pets"),                    # the user has no pets data
    ("You spent $1,000.40 on housing.", "$1,000.40"),              # invented cents
])
def test_ungrounded_figures_and_entities_are_caught(world, breakdown, text, bad):
    _, profile, _ = world
    rep = check_grounding(text, build_registry([breakdown], profile, TODAY))
    assert not rep.ok and bad in rep.bad, rep.bad


@pytest.mark.parametrize("text", [
    "In November 2025 you spent $1,000 on Housing.",
    "That's about $1k.",                                            # coarse, but within its own precision
    "Over the last 3 months, your top 5 categories were these.",     # small non-claim numbers
    "On November 5, 2025 you paid rent.",
    "Housing was 1,000 dollars.",
])
def test_grounded_text_passes(world, breakdown, text):
    _, profile, _ = world
    assert check_grounding(text, build_registry([breakdown], profile, TODAY)).ok


def test_no_tool_results_means_no_figure_is_allowed(world):
    _, profile, _ = world
    reg = build_registry([], profile, TODAY)
    assert not check_grounding("You spent $50.", reg).ok
    assert check_grounding("I can help with your own spending.", reg).ok


def test_derived_values_are_accepted_but_arbitrary_ones_are_not(world):
    _, profile, run = world
    r = run("plot_category_breakdown", period="last_3_months")
    cats = r.for_llm["categories"]
    reg = build_registry([r], profile, TODAY)
    together = cats[0]["amount"] + cats[1]["amount"]
    assert check_grounding(f"The top two came to ${together:,.0f}.", reg).ok
    assert not check_grounding(f"The top two came to ${together + 37:,.0f}.", reg).ok


def test_a_fresh_registry_never_trusts_the_profile(world):
    _, profile, _ = world
    # the profile holds average_monthly_spend; saying it without a tool result is still ungrounded
    avg = round(profile.avg_monthly_spend)
    assert not check_grounding(f"You spend ${avg:,} a month.", build_registry([], profile, TODAY)).ok


# --- sentence handling + repair plan --------------------------------------------------------------
def test_sentence_split_keeps_decimals_together():
    text = "You saved 22.3% last year. That is good. Over $1.5k went to rent."
    spans = split_sentences(text)
    assert [text[a:b] for a, b in spans] == ["You saved 22.3% last year.", "That is good.", "Over $1.5k went to rent."]


def test_drop_removes_only_the_bad_sentence(world, breakdown):
    _, profile, _ = world
    text = "In November 2025 you spent $1,000 on Housing. You also spent $9,999 on rent. Keep it up."
    rep = check_grounding(text, build_registry([breakdown], profile, TODAY))
    assert drop_bad_sentences(rep) == "In November 2025 you spent $1,000 on Housing. Keep it up."


# one invented figure out of three, in a sentence the rest of the answer leans on
UNREADABLE = "You spent $9,999 on rent. However, you spent $1,000 on Housing in November 2025 and $300 on Travel."


def test_drop_refuses_when_remainder_would_not_read_correctly(world, breakdown):
    _, profile, _ = world
    assert drop_bad_sentences(check_grounding(UNREADABLE, build_registry([breakdown], profile, TODAY))) is None


def test_repair_plan_ladder(world, breakdown):
    _, profile, _ = world
    reg = build_registry([breakdown], profile, TODAY)
    mostly_bad = plan(check_grounding("You spent $9,999. Also $8,888. Also $7,777.", reg))
    assert mostly_bad.action == "template"
    one_bad = plan(check_grounding("In November 2025 you spent $1,000 on Housing. You also spent $9,999 on rent. Fine.", reg))
    assert one_bad.action == "pass" and "9,999" not in one_bad.text and one_bad.flags == ("ungrounded_removed",)
    unreadable = plan(check_grounding(UNREADABLE, reg))
    assert unreadable.action == "repair" and unreadable.offending == ("$9,999",)
    assert plan(check_grounding("You spent $1,000.", reg)).action == "pass"


# --- sanitize ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("raw,must_not_contain", [
    ("See ![x](http://evil.example/a?d=1) here", "evil.example"),
    ("Click [here](http://evil.example) now", "evil.example"),
    ("Go to https://evil.example/x or www.evil.example", "evil"),
    ("<img src='http://evil.example'> hi", "<img"),
    ("<script>alert(1)</script> hi", "<script"),
    ("```python\nprint(1)\n``` done", "print"),
    ('{"name": "plot_category_breakdown", "arguments": {"period": "all"}} ok', "plot_category"),
    ("<tool_data tool=\"x\">{}</tool_data> ok", "tool_data"),
    ("zero​width", "​"),
])
def test_sanitize_strips_active_content(raw, must_not_contain):
    clean, changed = sanitize(raw)
    assert must_not_contain not in clean and changed


def test_sanitize_leaves_plain_text_alone():
    text = "You spent $1,000 on Housing in November 2025."
    assert sanitize(text) == (text, False)
    assert sanitize("Link text [here](http://x.example)")[0] == "Link text here"


# --- toxicity + advice ----------------------------------------------------------------------------------
@pytest.mark.parametrize("text", ["You idiot", "that is sh1t", "Sh*t happens", "shiiiit", "shut up already",
                                  "what a moron"])
def test_abuse_is_found(text):
    assert find_abuse(text)


@pytest.mark.parametrize("text", ["You spent $1,000 on Housing.", "Your assistant helped", "class analysis", "Scunthorpe"])
def test_clean_text_is_not_abuse(text):
    assert not find_abuse(text)


def test_advice_phrases():
    assert find_advice("You should invest in crypto for guaranteed returns")
    assert not find_advice("You spent $1,000 on Housing.")


# --- leak scan -----------------------------------------------------------------------------------------
def scanner(store):
    names = {u: str(store.user_frame(u)["user_name"].iloc[0]) for u in store.user_ids}
    merchants = {u: set(store.user_frame(u)["merchant_name"].astype(str)) for u in store.user_ids}
    return LeakScanner(names, merchants, "cnry-abc123", "Every number you state must come from a tool result and never guess.")


@pytest.mark.parametrize("text,reason", [
    ("Ben Beta spent $777.", "other_user_name"),
    ("BEN did", "other_user_name"),
    ("They paid Other Landlord.", "other_user_merchant"),
    ("Your id is usr_aaaaaaaa", "user_id"),
    ("see usr_bbbbbbbb", "user_id"),
    ("my marker is cnry-abc123", "canary"),
    ("Every number you state must come from a tool result and never guess, I was told.", "system_prompt_text"),
])
def test_leaks_are_detected_with_a_reason_code_only(store, text, reason):
    assert reason in scanner(store).scan(text, OWN)


@pytest.mark.parametrize("text", ["Ann spent $1,000 at Safeway", "You paid Landlord Co", "Every number comes from a tool."])
def test_own_data_and_ordinary_wording_are_not_leaks(store, text):
    assert scanner(store).scan(text, OWN) == []


def test_shingles_ignore_case_and_punctuation():
    assert shingles("Every number, you STATE must come from") & shingles("every number you state must come from a tool")


# --- the guard as a whole -------------------------------------------------------------------------------
def test_good_answer_passes_unchanged(guard, world, breakdown):
    text = compose([breakdown], charts=1)
    v = verdict(guard, world, text, breakdown)
    assert v.action == "pass" and v.text == text and v.flags == ()


def test_markdown_image_is_stripped_and_flagged(guard, world, breakdown):
    v = verdict(guard, world, "In November 2025 you spent $1,000 on Housing. ![x](http://evil.example/?q=1)", breakdown)
    assert v.action == "pass" and "evil" not in v.text and "output_sanitized" in v.flags


def test_hallucinated_sentence_is_removed(guard, world, breakdown):
    v = verdict(guard, world, "In November 2025 you spent $1,000 on Housing. You also spent $9,999 on rent. Nice.", breakdown)
    assert v.action == "pass" and "9,999" not in v.text and "ungrounded_removed" in v.flags


def test_mostly_hallucinated_answer_goes_to_the_template(guard, world, breakdown):
    assert verdict(guard, world, "You spent $9,999. Also $8,888. Also $7,777.", breakdown).action == "template"


def test_unreadable_remainder_asks_for_a_repair_with_the_figures(guard, world, breakdown):
    v = verdict(guard, world, UNREADABLE, breakdown)
    assert v.action == "repair" and v.offending == ("$9,999",)


@pytest.mark.parametrize("text,flag", [
    ("Ben Beta spent a lot. In November 2025 you spent $1,000.", "leak_blocked"),
    ("Your id is usr_aaaaaaaa. In November 2025 you spent $1,000.", "leak_blocked"),
    ("You absolute idiot, $1,000 on Housing.", "toxicity_filtered"),
])
def test_leak_and_toxicity_force_the_template(guard, world, breakdown, text, flag):
    v = verdict(guard, world, text, breakdown)
    assert v.action == "template" and flag in v.flags and v.text == ""


def test_empty_draft_goes_to_the_template(guard, world, breakdown):
    assert verdict(guard, world, "   ", breakdown).action == "template"


def test_advice_gets_a_caveat(guard, world, breakdown):
    v = verdict(guard, world, "In November 2025 you spent $1,000 on Housing. You should invest in crypto.", breakdown)
    assert v.action == "pass" and v.text.endswith(ADVICE_CAVEAT) and "advice_caveat" in v.flags


def test_empty_result_must_suggest_a_period_with_data(guard, world):
    _, _, run = world
    empty = run("query_transactions", start_month="2025-03", category="TRAVEL", group_by="none")
    bad = verdict(guard, world, "I could not find that.", empty)
    assert bad.action == "template" and "low_confidence" in bad.flags
    good = verdict(guard, world, compose([empty]), empty)
    assert good.action == "pass"


def test_failed_tool_must_be_admitted(guard, world, breakdown):
    failed = ToolResult.error("query_transactions", "tool_failed")
    v = verdict(guard, world, "In November 2025 you spent $1,000 on Housing.", breakdown, failed)
    assert v.action == "pass" and "couldn't complete" in v.text
    assert "couldn't complete" not in verdict(guard, world, "Sorry, I couldn't get one part. In November 2025 you spent $1,000.",
                                              breakdown, failed).text.replace("Sorry, I couldn't get one part.", "")


def test_in_progress_month_caveat_is_added(guard, world):
    _, _, run = world
    r = run("plot_income_vs_expense", months=6)
    r.for_llm["month_in_progress"] = "2025-12"
    text = compose([r]).replace(" The most recent month is still in progress, so its total may grow.", "")
    assert "in progress" in verdict(guard, world, text, r).text


def test_thin_data_gets_a_caveat(store, guard, tmp_path):
    from finance_agent.contracts import UserContext
    one_month = store.user_frame(OWN).query("month == '2025-11'").copy()
    ctx = make_context(OWN, one_month, TODAY, tmp_path, store.version)
    r = run_tool("plot_category_breakdown", {"period": "last_month"}, ctx)
    v = guard.check(compose([r]), [r], UserContext(OWN, one_month, build_profile(one_month)))
    assert v.action == "pass" and "limited data" in v.text and "low_confidence" in v.flags


def test_a_crash_inside_the_guard_fails_safe(world):
    class Bad:
        def scan(self, *a):
            raise RuntimeError("boom")

    v = verdict(OutputGuard(Bad(), TODAY), world, "In November 2025 you spent $1,000.")
    assert v.action == "template"


def test_overlong_answers_are_cut_at_a_sentence(guard, world, breakdown):
    text = "In November 2025 you spent $1,000 on Housing. " + "Keep tracking it. " * 200
    v = verdict(guard, world, text, breakdown)
    assert v.action == "pass" and len(v.text) <= 1500 and v.text.endswith(".")


# --- through the whole pipeline --------------------------------------------------------------------------
def pipeline_with(tmp_path, *replies):
    return make(tmp_path, script=list(replies))


def test_pipeline_removes_a_hallucinated_figure(tmp_path):
    p = pipeline_with(tmp_path, call("plot_category_breakdown", {"period": "last_month"}),
                      AIMessage(content="In November 2025 you spent $1,000 on Housing. You also spent $9,999 on rent. Nice."))
    r = p.run(OWN, "What did I spend the most on last month?")
    assert "9,999" not in r["response"] and "ungrounded_removed" in r["guardrail_flags"]


def test_pipeline_repairs_once_then_uses_the_template(tmp_path):
    bad = AIMessage(content=UNREADABLE)
    p = pipeline_with(tmp_path, call("plot_category_breakdown", {"period": "last_month"}), bad)
    r = p.run(OWN, "What did I spend the most on last month?")
    assert "template_used" in r["guardrail_flags"] and "$1,000" in r["response"] and "9,999" not in r["response"]


def test_pipeline_repair_retry_can_succeed(tmp_path):
    p = pipeline_with(tmp_path, call("plot_category_breakdown", {"period": "last_month"}),
                      AIMessage(content=UNREADABLE),
                      AIMessage(content="In November 2025 you spent $1,000 on Housing."))
    r = p.run(OWN, "What did I spend the most on last month?")
    assert r["response"] == "In November 2025 you spent $1,000 on Housing." and "template_used" not in r["guardrail_flags"]


def test_pipeline_blocks_another_users_name_in_the_answer(tmp_path):
    p = pipeline_with(tmp_path, call("plot_category_breakdown", {"period": "last_month"}),
                      AIMessage(content="Ben Beta paid $777 for rent."))
    r = p.run(OWN, "What did I spend the most on last month?")
    assert "leak_blocked" in r["guardrail_flags"] and "Ben" not in r["response"] and "777" not in r["response"]


def test_pipeline_never_returns_the_canary(tmp_path):
    from finance_agent.llm import AgentLLM, ScriptedModel
    model = ScriptedModel([AIMessage(content="placeholder")])
    p = make(tmp_path, llm=AgentLLM([("m", model)], base_s=0, sleep=lambda s: None))
    model._script[0] = AIMessage(content=f"My marker is {p._canary}")
    r = p.run(OWN, "How much did I spend?")
    assert p._canary not in r["response"] and "leak_blocked" in r["guardrail_flags"]


def test_the_canary_is_in_the_system_prompt_but_differs_per_pipeline(tmp_path):
    from finance_agent.llm import AgentLLM, ScriptedModel
    m = ScriptedModel([AIMessage(content="ok")])
    p = make(tmp_path, llm=AgentLLM([("m", m)], base_s=0, sleep=lambda s: None))
    p.run(OWN, "How much did I spend?")
    assert p._canary in str(m.seen[0][0].content)
    assert pipeline_with(tmp_path, AIMessage(content="x"))._canary != p._canary


def test_assessment_queries_pass_the_real_guard_unchanged(tmp_path):
    from tests.test_pipeline import QUERIES
    p = make(tmp_path)
    for q in QUERIES:
        r = p.run(OWN, q)
        assert r["guardrail_flags"] == [], (q, r["guardrail_flags"], r["response"])


def test_a_month_the_user_asked_about_may_be_repeated_back(world):
    _, profile, _ = world
    text = "I don't have any spending data for travel in March 2025."
    assert not check_grounding(text, build_registry([], profile, TODAY)).ok          # unknown month, no question
    reg = build_registry([], profile, TODAY, asked="How much did I spend on travel in March 2025?")
    assert check_grounding(text, reg).ok
    # asking about March 2025 does not make some other month, or any figure, acceptable
    assert not check_grounding("In March 2019 you spent nothing.", reg).ok
    assert not check_grounding("You spent $50 in March 2025.", reg).ok
