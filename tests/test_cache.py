import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from tests.helpers import Clock
from finance_agent.cache import CacheBackend, InMemoryCache, history_key, profile_key, user_prefix, viz_key


@pytest.fixture()
def clock():
    return Clock()


@pytest.fixture()
def cache(clock):
    return InMemoryCache(max_entries=100, clock=clock)


def test_satisfies_the_backend_interface(cache):
    assert isinstance(cache, CacheBackend)


# --- basic and copy semantics -------------------------------------------------
def test_set_get_delete(cache):
    assert cache.get("k") is None
    cache.set("k", {"a": 1}, 60)
    assert cache.get("k") == {"a": 1}
    assert cache.delete("k") is True and cache.delete("k") is False and cache.get("k") is None


def test_values_are_copied_in_and_out(cache):
    original = {"items": [1, 2]}
    cache.set("k", original, 60)
    original["items"].append(99)  # mutating the caller's object must not change the cache
    got = cache.get("k")
    assert got == {"items": [1, 2]}
    got["items"].append(7)  # nor must mutating a returned copy
    assert cache.get("k") == {"items": [1, 2]}


@pytest.mark.parametrize("ttl", [0, -1, None])
def test_ttl_must_be_positive(cache, ttl):
    with pytest.raises(ValueError):
        cache.set("k", 1, ttl)


# --- expiry -------------------------------------------------------------------
def test_absolute_ttl_does_not_extend_on_read(cache, clock):
    cache.set("k", 1, 60)
    clock.advance(40)
    assert cache.get("k") == 1
    clock.advance(21)  # 61s after the write, despite the read at 40s
    assert cache.get("k") is None
    assert cache.stats()["expired"] == 1


def test_sliding_ttl_extends_on_read(cache, clock):
    cache.set("k", 1, 60, sliding=True)
    for _ in range(5):
        clock.advance(50)
        assert cache.get("k") == 1  # each read restarts the clock
    clock.advance(61)
    assert cache.get("k") is None


# --- LRU ----------------------------------------------------------------------
def test_lru_evicts_least_recently_used(clock):
    c = InMemoryCache(max_entries=3, clock=clock)
    for k in "abc":
        c.set(k, k, 60)
    c.get("a")  # a is now the most recent; b is the oldest
    c.set("d", "d", 60)
    assert c.get("b") is None and {c.get("a"), c.get("c"), c.get("d")} == {"a", "c", "d"}
    assert c.stats()["evicted"] == 1 and c.stats()["size"] == 3


# --- prefix delete and keys -----------------------------------------------------
def test_delete_prefix_is_exact_to_one_user(cache):
    for uid in ("usr_a", "usr_ab"):
        cache.set(profile_key(uid), 1, 60)
        cache.set(history_key(uid), 1, 60)
        cache.set(viz_key(uid), 1, 60)
    assert cache.delete_prefix(user_prefix("usr_a")) == 3  # not usr_ab (the colon matters)
    assert cache.get(profile_key("usr_ab")) == 1 and cache.get(profile_key("usr_a")) is None


def test_key_patterns_match_the_spec():
    assert profile_key("usr_x") == "user:usr_x:profile"
    assert history_key("usr_x") == "user:usr_x:query_history"
    assert viz_key("usr_x") == "user:usr_x:viz_state"


@pytest.mark.parametrize("bad", ["a:b", "../x", "", "x" * 65, "a b", None, "usr_x:profile"])
def test_keys_reject_ids_that_could_reach_another_namespace(bad):
    with pytest.raises(ValueError):
        profile_key(bad)


# --- get_or_build ---------------------------------------------------------------
def test_get_or_build_builds_once_then_hits(cache):
    calls = []

    def build():
        calls.append(1)
        return {"v": len(calls)}

    assert cache.get_or_build("k", build, 60) == ({"v": 1}, False)
    assert cache.get_or_build("k", build, 60) == ({"v": 1}, True)
    assert len(calls) == 1


def test_stale_value_is_rebuilt_and_reported_as_a_miss(cache):
    cache.set("k", {"version": 1}, 60)
    value, hit = cache.get_or_build("k", lambda: {"version": 2}, 60, is_fresh=lambda v: v["version"] == 2)
    assert (value, hit) == ({"version": 2}, False)
    assert cache.get_or_build("k", lambda: {"version": 3}, 60, is_fresh=lambda v: v["version"] == 2)[1] is True
    assert cache.stats()["stale_rejected"] == 1


def test_builder_error_propagates_and_caches_nothing(cache):
    def boom():
        raise RuntimeError("build failed")

    with pytest.raises(RuntimeError):
        cache.get_or_build("k", boom, 60)
    assert cache.get("k") is None


def test_concurrent_requests_share_one_build(cache):
    calls, lock = [], threading.Lock()

    def slow_build():
        time.sleep(0.05)
        with lock:
            calls.append(1)
        return "profile"

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda _: cache.get_or_build("k", slow_build, 60), range(8)))
    assert len(calls) == 1
    assert [r[0] for r in results] == ["profile"] * 8
    assert sum(1 for _, hit in results if not hit) == 1


# --- update ----------------------------------------------------------------------
def test_update_is_an_atomic_read_modify_write(cache):
    def add(_):
        cache.update("list", lambda cur: [*(cur or []), 1], 60)

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(add, range(200)))
    assert len(cache.get("list")) == 200  # a lost update would make this smaller


def test_update_starts_from_none_and_returns_new_value(cache):
    assert cache.update("k", lambda cur: (cur or 0) + 1, 60) == 1
    assert cache.update("k", lambda cur: (cur or 0) + 1, 60) == 2


def test_mixed_operations_from_many_threads_do_not_break(clock):
    c = InMemoryCache(max_entries=20)
    errors = []

    def work(i):
        try:
            for j in range(100):
                k = f"k{(i + j) % 30}"
                c.set(k, j, 60)
                c.get(k)
                c.get_or_build(k + "b", lambda: j, 60)
                c.update(k + "u", lambda cur: (cur or 0) + 1, 60)
                c.delete_prefix("k1")
        except Exception as e:  # pragma: no cover
            errors.append(e)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(work, range(8)))
    assert errors == [] and c.stats()["size"] <= 20
