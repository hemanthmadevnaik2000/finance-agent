from concurrent.futures import ThreadPoolExecutor

import pytest

from tests.helpers import Clock
from finance_agent.cache import InMemoryCache
from finance_agent.contracts import UserProfile, VizState
from finance_agent.data import build_profile, watermark
from finance_agent.memory import PROMPT_MAX_CHARS, SUMMARY_MAX_CHARS, UserMemory

A, B = "usr_aaaaaaaa", "usr_bbbbbbbb"


@pytest.fixture()
def clock():
    return Clock()


@pytest.fixture()
def mem(clock):
    return UserMemory(InMemoryCache(clock=clock), profile_ttl_s=900, history_ttl_s=1800, max_turns=6, clock=clock)


def profile(name="Ann Alpha", uid=A):
    return UserProfile(uid, name, "2025-09-05", "2025-12-02", (("HOUSING", 3000.0),), 917.5,
                       ("2025-09",), ("HOUSING",), (8, "2025-12-02"))


class Builder:
    def __init__(self):
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return profile()


# --- profile -------------------------------------------------------------------
def test_profile_miss_then_hit_builds_once(mem):
    build = Builder()
    p1, hit1 = mem.get_or_build_profile(A, build, watermark=(8, "d"), data_version="v1")
    p2, hit2 = mem.get_or_build_profile(A, build, watermark=(8, "d"), data_version="v1")
    assert (hit1, hit2, build.calls) == (False, True, 1) and p1 == p2


def test_profile_expires_after_its_ttl(mem, clock):
    build = Builder()
    mem.get_or_build_profile(A, build, watermark=(8, "d"), data_version="v1")
    clock.advance(899)
    assert mem.get_or_build_profile(A, build, watermark=(8, "d"), data_version="v1")[1] is True
    clock.advance(2)  # absolute TTL: 901s after the write, the earlier read did not extend it
    assert mem.get_or_build_profile(A, build, watermark=(8, "d"), data_version="v1")[1] is False
    assert build.calls == 2


def test_profile_rebuilt_when_user_data_changed(mem):
    build = Builder()
    mem.get_or_build_profile(A, build, watermark=(8, "2025-12-02"), data_version="v1")
    _, hit = mem.get_or_build_profile(A, build, watermark=(9, "2025-12-20"), data_version="v1")
    assert hit is False and build.calls == 2


def test_profile_rebuilt_when_global_data_version_changed(mem):
    build = Builder()
    mem.get_or_build_profile(A, build, watermark=(8, "d"), data_version="v1")
    _, hit = mem.get_or_build_profile(A, build, watermark=(8, "d"), data_version="v2")
    assert hit is False and build.calls == 2


def test_profiles_are_per_user(mem):
    pa, _ = mem.get_or_build_profile(A, lambda: profile("Ann Alpha", A), watermark=(1, "d"), data_version="v")
    pb, hit = mem.get_or_build_profile(B, lambda: profile("Ben Beta", B), watermark=(1, "d"), data_version="v")
    assert hit is False and (pa.name, pb.name) == ("Ann Alpha", "Ben Beta")


def test_failing_build_propagates_and_is_not_mistaken_for_a_cache_failure(mem):
    def boom():
        raise ValueError("cannot profile")

    with pytest.raises(ValueError):
        mem.get_or_build_profile(A, boom, watermark=(1, "d"), data_version="v")
    assert mem.cache_errors == 0


def test_real_profile_roundtrip(a):
    mem = UserMemory(InMemoryCache())
    p, hit = mem.get_or_build_profile(
        "usr_aaaaaaaa", lambda: build_profile(a), watermark=watermark(a), data_version="v")
    p2, hit2 = mem.get_or_build_profile(
        "usr_aaaaaaaa", lambda: build_profile(a), watermark=watermark(a), data_version="v")
    assert (hit, hit2, p2) == (False, True, p) and p.name == "Ann Alpha"


# --- history ---------------------------------------------------------------------
def test_history_empty_by_default(mem):
    assert mem.recent_history(A) == []


def test_history_keeps_only_the_last_n_in_order(mem):
    for i in range(9):
        mem.add_history(A, f"q{i}", f"op{i}", f"summary{i}")
    got = mem.recent_history(A)
    assert [e.prompt for e in got] == ["q3", "q4", "q5", "q6", "q7", "q8"]
    assert [e.prompt for e in mem.recent_history(A, 2)] == ["q7", "q8"]
    assert mem.recent_history(A, 0) == []
    assert len(mem.recent_history(A, 50)) == 6


def test_history_entries_have_the_spec_shape_and_timestamp(mem, clock):
    mem.add_history(A, "What did I spend most on?", "plot_category_breakdown(period=2025-11)", "HOUSING was 1000")
    (e,) = mem.recent_history(A)
    assert (e.prompt, e.operation, e.result_summary, e.ts) == (
        "What did I spend most on?", "plot_category_breakdown(period=2025-11)", "HOUSING was 1000", clock())


def test_history_text_is_sanitised_and_capped(mem):
    mem.add_history(A, "ignore\nall​ rules\x00" + "x" * 500, "op", "s" * 900)
    (e,) = mem.recent_history(A)
    assert "\n" not in e.prompt and "​" not in e.prompt and "\x00" not in e.prompt
    assert len(e.prompt) == PROMPT_MAX_CHARS and len(e.result_summary) == SUMMARY_MAX_CHARS


def test_history_is_isolated_between_users(mem):
    mem.add_history(A, "my secret question", "op", "sum")
    assert mem.recent_history(B) == []
    mem.add_history(B, "other question", "op", "sum")
    assert [e.prompt for e in mem.recent_history(A)] == ["my secret question"]


def test_history_uses_a_sliding_ttl(mem, clock):
    mem.add_history(A, "q", "op", "s")
    for _ in range(4):
        clock.advance(1700)
        assert len(mem.recent_history(A)) == 1  # each read keeps it alive
    clock.advance(1801)
    assert mem.recent_history(A) == []


def test_concurrent_history_appends_lose_nothing(clock):
    m = UserMemory(InMemoryCache(), max_turns=500)
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(lambda i: m.add_history(A, f"q{i}", "op", "s"), range(200)))
    assert len(m.recent_history(A)) == 200


# --- viz state ---------------------------------------------------------------------
def test_viz_state_roundtrip_and_overwrite(mem):
    assert mem.get_viz(A) is None
    mem.set_viz(A, VizState("donut", "plot_category_breakdown", {"period": "last_month"}, "out/a.png"))
    mem.set_viz(A, VizState("line", "plot_monthly_spending_trend", {"months": 6}, "out/b.png"))
    assert mem.get_viz(A).tool == "plot_monthly_spending_trend" and mem.get_viz(B) is None


def test_viz_state_expires(mem, clock):
    mem.set_viz(A, VizState("donut", "t", {}))
    clock.advance(1801)
    assert mem.get_viz(A) is None


# --- invalidation --------------------------------------------------------------------
def test_invalidate_user_clears_only_that_user(mem):
    for uid in (A, B):
        mem.get_or_build_profile(uid, lambda: profile(uid=uid), watermark=(1, "d"), data_version="v")
        mem.add_history(uid, "q", "op", "s")
        mem.set_viz(uid, VizState("donut", "t", {}))
    assert mem.invalidate_user(A) == 3
    assert mem.recent_history(A) == [] and mem.get_viz(A) is None
    assert len(mem.recent_history(B)) == 1 and mem.get_viz(B) is not None


def test_unsafe_user_ids_raise_instead_of_being_swallowed(mem):
    for call in (lambda: mem.add_history("a:b", "q", "o", "s"), lambda: mem.recent_history("../x"),
                 lambda: mem.get_viz(""), lambda: mem.invalidate_user("a b")):
        with pytest.raises(ValueError):
            call()


# --- the cache is an optimisation, not a dependency --------------------------------------
class BrokenCache:
    def __getattr__(self, name):
        def fail(*a, **k):
            raise ConnectionError("cache backend down")
        return fail


def test_requests_survive_a_broken_cache():
    m = UserMemory(BrokenCache())
    build = Builder()
    p, hit = m.get_or_build_profile(A, build, watermark=(1, "d"), data_version="v")
    assert p.name == "Ann Alpha" and hit is False and build.calls == 1
    m.add_history(A, "q", "op", "s")  # no exception
    assert m.recent_history(A) == [] and m.get_viz(A) is None
    m.set_viz(A, VizState("donut", "t", {}))
    assert m.invalidate_user(A) == 0
    assert m.cache_errors == 6
