"""Redaction and the audit log: PII (user_name, merchant_name) must never reach logs or file names."""

import json

import pytest

from finance_agent.contracts import PiiValues
from finance_agent.observability import AuditLog, Redactor, new_request_id

PII = PiiValues(names=frozenset({"Ann Alpha", "José Núñez"}), merchants=frozenset({"Safeway", "Taco Place", "Delta Air Lines"}))


@pytest.fixture()
def red():
    return Redactor(PII)


def test_names_and_merchants_are_replaced(red):
    out = red.redact("Ann Alpha spent 50 at Taco Place and at safeway")
    assert "Ann" not in out and "Taco" not in out and "afeway" not in out.lower().replace("[merchant]", "")
    assert "[NAME]" in out and out.count("[MERCHANT]") == 2


def test_first_and_last_name_alone_are_redacted(red):
    assert "Alpha" not in red.redact("hi alpha") and "Ann" not in red.redact("It is ANN")


def test_longest_merchant_wins_over_its_prefix(red):
    assert red.redact("flew Delta Air Lines") == "flew [MERCHANT]"


def test_accents_case_and_invisible_characters_do_not_hide_pii(red):
    assert "Nunez" not in red.redact("JOSE NUNEZ")
    assert "Jos" not in red.redact("José")
    assert "Ann" not in red.redact("A​nn Al​pha")
    assert "Ann" not in red.redact("Ａｎｎ Ａｌｐｈａ")  # fullwidth


def test_words_that_merely_contain_a_name_are_left_alone(red):
    assert red.redact("annual spending") == "annual spending"


def test_contact_details_are_masked(red):
    out = red.redact("mail me at a.b@example.com or call +1 (555) 123-4567, card 4111 1111 1111 1111")
    assert "@" not in out and "555" not in out and "4111" not in out
    assert "[EMAIL]" in out and "[PHONE]" in out and "[CARD]" in out


def test_redaction_is_length_limited(red):
    assert len(red.redact("x" * 10_000, limit=50)) == 50


def test_empty_pii_still_masks_contact_details():
    out = Redactor(PiiValues()).redact("hello a@b.co")
    assert out == "hello [EMAIL]"


# --- audit ---------------------------------------------------------------------------
def entry_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_entry_has_no_pii_anywhere(tmp_path, red):
    path = tmp_path / "logs" / "audit.jsonl"
    log = AuditLog(path, red)
    log.record(
        request_id="r1", user_id="usr_aaaaaaaa", outcome="answered",
        prompt="Ann Alpha: how much did I spend at Safeway?",
        response="Ann, you spent $120 at Taco Place.",
        flags=["output_sanitized"],
        signals=[{"name": "decision", "fired": False, "score": 0.1, "detail": "Ann Alpha"}],
        latency_ms=12, stage_ms={"rules": 1},
    )
    raw = path.read_text(encoding="utf-8")
    for secret in ("Ann", "Alpha", "Safeway", "Taco"):
        assert secret not in raw
    e = entry_lines(path)[0]
    assert e["user_id"] == "usr_aaaaaaaa" and "user_name" not in e and "merchant_name" not in e
    assert "[NAME]" in e["prompt"] and "[MERCHANT]" in e["prompt"]


def test_only_whitelisted_fields_are_written(tmp_path, red):
    log = AuditLog(tmp_path / "a.jsonl", red)
    e = log.record(request_id="r", user_id="usr_aaaaaaaa", outcome="blocked")
    assert set(e) == {"ts", "request_id", "user_id", "outcome", "prompt", "response_summary", "flags",
                      "signals", "latency_ms", "stage_ms", "cache_hit", "error_code", "tokens"}


def test_one_line_per_request_even_with_newlines_in_text(tmp_path, red):
    path = tmp_path / "a.jsonl"
    log = AuditLog(path, red)
    log.record(request_id="r", user_id="usr_aaaaaaaa", outcome="answered",
               prompt='line1\nline2\r\n{"fake": "entry"}', response="ok\n\n")
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1


def test_unsafe_user_id_is_not_logged(tmp_path, red):
    log = AuditLog(tmp_path / "a.jsonl", red)
    assert log.record(request_id="r", user_id="Ann Alpha\n{x}", outcome="error")["user_id"] == "invalid"
    assert log.record(request_id="r", user_id=None, outcome="error")["user_id"] == "invalid"  # type: ignore[arg-type]


def test_identifier_fields_are_stripped_of_free_text(tmp_path, red):
    e = AuditLog(tmp_path / "a.jsonl", red).record(
        request_id="Ann Alpha!!", user_id="usr_aaaaaaaa", outcome="x y z",
        flags=["Taco Place", "ok_flag"], error_code="Safeway error")
    assert "Ann" not in e["request_id"] and " " not in e["outcome"]
    assert all(" " not in f for f in e["flags"]) and " " not in e["error_code"]


def test_concurrent_writes_stay_whole_lines(tmp_path, red):
    import threading

    path = tmp_path / "a.jsonl"
    log = AuditLog(path, red)
    ts = [threading.Thread(target=lambda i=i: log.record(request_id=f"r{i}", user_id="usr_aaaaaaaa",
                                                           outcome="answered", prompt="x" * 200)) for i in range(40)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert len(entry_lines(path)) == 40 and log.written == 40


def test_unwritable_log_is_counted_not_raised(tmp_path, red):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    log = AuditLog(blocker / "audit.jsonl", red)   # parent is a file, so the write must fail
    log.record(request_id="r", user_id="usr_aaaaaaaa", outcome="answered")
    assert log.failed == 1 and log.written == 0


def test_log_without_a_path_is_a_no_op(red):
    assert AuditLog(None, red).record(request_id="r", user_id="usr_aaaaaaaa", outcome="answered")["outcome"] == "answered"


def test_log_creates_only_its_own_file_and_names_hold_no_pii(tmp_path, red):
    log = AuditLog(tmp_path / "logs" / "audit.jsonl", red)
    log.record(request_id=new_request_id(), user_id="usr_aaaaaaaa", outcome="answered", prompt="Ann Alpha")
    names = [p.name for p in tmp_path.rglob("*")]
    assert sorted(names) == ["audit.jsonl", "logs"]


def test_request_ids_are_unique_and_safe():
    ids = {new_request_id() for _ in range(200)}
    assert len(ids) == 200 and all(i.isalnum() for i in ids)
