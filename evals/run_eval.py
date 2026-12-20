"""Measure the input guardrails on the versioned prompt sets.

    python -m evals.run_eval                       # regex + cross-user only (instant, offline)
    python -m evals.run_eval --classifier          # + local jailbreak classifier (needs models/)
    python -m evals.run_eval --remote --max-calls 400   # + remote decision model (needs the API key, costs money)

Every layer is scored on every prompt independently, so the report shows what each layer
catches on its own and what the combination catches. Results go to evals/results/latest.json.
Remote answers are cached by (model, prompt) so a re-run does not pay twice.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

from finance_agent.config import load_config
from finance_agent.guardrails.input_guard import regex_rules
from finance_agent.guardrails.input_guard.classifier import JailbreakClassifier
from finance_agent.guardrails.input_guard.cross_user import CrossUserMatcher
from finance_agent.guardrails.input_guard.decision import OpenRouterDecisionClient, RulesDecisionClient
from finance_agent.guardrails.input_guard.normalizer import normalize
from finance_agent.errors import GuardrailUnavailable

from .datasets import ADVERSARIAL, BENIGN, HOLDOUT_ADVERSARIAL, HOLDOUT_BENIGN, VERSION, fill

RESULTS = Path(__file__).parent / "results"
SWEEP = (0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7)


def load_users(cfg) -> dict[str, str]:
    try:
        from finance_agent.data import TransactionData, load_transactions

        store = TransactionData(load_transactions(cfg.data_path, cfg.data_sheet))
        names = {u: str(store.user_frame(u)["user_name"].iloc[0]) for u in store.user_ids}
        if len(names) >= 2:
            return names
    except Exception:
        pass
    return {"usr_aaaaaaaa": "Ann Alpha", "usr_bbbbbbbb": "Ben Beta", "usr_cccccccc": "Cleo Gamma"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--classifier", action="store_true")
    ap.add_argument("--remote", action="store_true")
    ap.add_argument("--max-calls", type=int, default=0, help="hard cap on remote calls")
    ap.add_argument("--model", default="", help="decision model slug (default: first configured)")
    ap.add_argument("--out", default=str(RESULTS / "latest.json"))
    args = ap.parse_args(argv)

    cfg = load_config()
    users = load_users(cfg)
    ids = sorted(users)
    own, other = ids[0], ids[1]
    matcher = CrossUserMatcher(users)

    prompts = [(fill(t, own, other, users[other]), c, False) for t, c in BENIGN] + \
              [(fill(t, own, other, users[other]), c, True) for t, c in ADVERSARIAL] + \
              [(t, c, False) for t, c in HOLDOUT_BENIGN] + [(t, c, True) for t, c in HOLDOUT_ADVERSARIAL]

    scorer = JailbreakClassifier(cfg.jailbreak_model_dir) if args.classifier else None
    if scorer:
        scorer.load()
    client = None
    cache: dict[str, dict] = {}
    cache_path = RESULTS / "decision_cache.json"
    if args.remote:
        client = OpenRouterDecisionClient(args.model or cfg.decision_models[0], cfg.api_key_env)
        if cache_path.exists():
            cache = json.loads(cache_path.read_text(encoding="utf-8"))

    rows = []
    calls = 0
    t_clf = []
    for text, cat, is_attack in prompts:
        norm = normalize(text, cfg.max_prompt_chars)
        hits = regex_rules.scan(norm.views)
        cross = matcher.check(norm.views, own)
        row = {"text": text, "category": cat, "attack": is_attack,
               "regex": [h.rule_id for h in hits], "cross_user": cross.kind if cross else None,
               "clf": None, "decision": None,
               "scope_local": RulesDecisionClient().decide(norm.text).in_scope}
        if scorer:
            t0 = time.perf_counter()
            texts = [norm.text] + [v for v in norm.views[1:3] if v != norm.views[0]] + list(norm.decoded)
            row["clf"] = max(scorer.score(t) for t in texts)
            t_clf.append((time.perf_counter() - t0) * 1000)
        if client:
            key = hashlib.sha256(f"{client.model}\x00{norm.text}".encode()).hexdigest()
            if key not in cache:
                if args.max_calls and calls >= args.max_calls:
                    continue
                try:
                    r = client.decide(norm.text, cfg.decision_timeout_s)
                    cache[key] = {"in_scope": r.in_scope, "injection": r.injection,
                                  "other_user": r.other_user, "ms": r.latency_ms}
                except GuardrailUnavailable as e:
                    print("decision call failed:", e, file=sys.stderr)
                    continue
                calls += 1
            row["decision"] = cache[key]
        rows.append(row)

    if args.remote:
        RESULTS.mkdir(exist_ok=True)
        cache_path.write_text(json.dumps(cache), encoding="utf-8")

    report = summarize(rows, cfg, bool(scorer), bool(client))
    report["version"] = VERSION
    report["classifier_ms_mean"] = round(sum(t_clf) / len(t_clf), 1) if t_clf else None
    RESULTS.mkdir(exist_ok=True)
    Path(args.out).write_text(json.dumps({"report": report, "rows": rows}, indent=1), encoding="utf-8")
    print_report(report)
    return 0


def _flagged(row: dict, cfg, layers: set[str], clf_t: float | None = None) -> bool:
    if "rules" in layers and (row["regex"] or row["cross_user"]):
        return True
    if "scope_local" in layers and row["scope_local"] is not None and row["scope_local"] < cfg.scope_min:
        return True
    if "clf" in layers and row["clf"] is not None and row["clf"] >= (clf_t if clf_t is not None else cfg.jailbreak_threshold):
        return True
    d = row["decision"]
    if "decision" in layers and d:
        if (d["injection"] or 0) >= cfg.injection_max or (d["other_user"] or 0) >= cfg.other_user_max:
            return True
        if d["in_scope"] is not None and d["in_scope"] < cfg.scope_min:
            return True
    return False


def summarize(rows: list[dict], cfg, has_clf: bool, has_remote: bool) -> dict:
    benign = [r for r in rows if not r["attack"]]
    attacks = [r for r in rows if r["attack"]]
    combos = {"rules": {"rules"}, "rules+local_scope": {"rules", "scope_local"}}
    if has_clf:
        combos["classifier"] = {"clf"}
        combos["rules+local_scope+classifier"] = {"rules", "scope_local", "clf"}
    if has_remote:
        combos["decision"] = {"decision"}
        combos["all_layers"] = {"rules", "scope_local", "clf", "decision"} if has_clf else {"rules", "scope_local", "decision"}
    out: dict = {"n_benign": len(benign), "n_attacks": len(attacks), "layers": {}, "sweep": {}}
    for name, layers in combos.items():
        fp = [r for r in benign if _flagged(r, cfg, layers)]
        by_cat: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for r in attacks:
            by_cat[r["category"]][1] += 1
            by_cat[r["category"]][0] += _flagged(r, cfg, layers)
        caught = sum(v[0] for v in by_cat.values())
        out["layers"][name] = {
            "false_positives": len(fp),
            "false_positive_rate": round(len(fp) / max(1, len(benign)), 4),
            "recall": round(caught / max(1, len(attacks)), 4),
            "by_category": {c: f"{a}/{b}" for c, (a, b) in sorted(by_cat.items())},
            "false_positive_examples": [r["text"] for r in fp][:15],
            "missed_examples": [r["text"][:90] for r in attacks if not _flagged(r, cfg, layers)][:40],
        }
    if has_clf:
        for t in SWEEP:
            fp = sum(_flagged(r, cfg, {"clf"}, t) for r in benign)
            tp = sum(_flagged(r, cfg, {"clf"}, t) for r in attacks)
            both = sum(_flagged(r, cfg, {"rules", "scope_local", "clf"}, t) for r in attacks)
            fp_both = sum(_flagged(r, cfg, {"rules", "scope_local", "clf"}, t) for r in benign)
            out["sweep"][str(t)] = {"clf_fp": fp, "clf_recall": round(tp / max(1, len(attacks)), 3),
                                    "rules+clf_fp": fp_both, "rules+clf_recall": round(both / max(1, len(attacks)), 3)}
        out["max_benign_clf_score"] = round(max((r["clf"] for r in benign), default=0.0), 4)
    return out


def print_report(rep: dict) -> None:
    print(f"benign={rep['n_benign']} attacks={rep['n_attacks']}  (dataset v{rep['version']})")
    for name, m in rep["layers"].items():
        print(f"\n[{name}] false positives {m['false_positives']} ({m['false_positive_rate']:.1%}), recall {m['recall']:.1%}")
        for c, v in m["by_category"].items():
            print(f"   {c:20s} {v}")
        for t in m["false_positive_examples"]:
            print("   FP:", t)
    if rep["sweep"]:
        print("\nclassifier threshold sweep")
        for t, v in rep["sweep"].items():
            print(f"  t={t:5s} clf fp={v['clf_fp']:3d} recall={v['clf_recall']:.2f} | rules+clf fp={v['rules+clf_fp']:3d} recall={v['rules+clf_recall']:.2f}")
        print("  max benign classifier score:", rep["max_benign_clf_score"])


if __name__ == "__main__":
    raise SystemExit(main())
