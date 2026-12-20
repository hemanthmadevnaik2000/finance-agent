"""Input guard: cheap deterministic checks first, then two detectors in parallel; any flag blocks.

    prompt -> cap length -> normalize -> regex rules + cross-user match   (block, ~1 ms)
           -> in parallel: local jailbreak classifier | remote decision model
           -> first flag wins; the other detector is cancelled / ignored

Every dependency can fail, and failure never blocks a user by itself: an unavailable
classifier or decision model is recorded as a flag and the remaining layers still
apply (the real security boundary is that tools only ever see the caller's own rows).
`check` never raises.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field

from ...config import Config
from ...contracts import Flag, GuardVerdict
from ...errors import GuardrailUnavailable
from ...resilience import BreakerSet
from . import regex_rules
from .classifier import JailbreakClassifier, Scorer
from .cross_user import CrossUserMatcher
from .decision import DecisionChain, DecisionResult, OpenRouterDecisionClient, RulesDecisionClient, Transport, urllib_transport
from .normalizer import Normalized, normalize
from .refusals import REFUSALS, refusal_for


@dataclass(frozen=True)
class Signal:
    """One detector's outcome, for the audit log. `detail` is a code, never user text."""

    name: str  # regex | cross_user | classifier | decision
    fired: bool
    score: float | None = None
    detail: str = ""


@dataclass(frozen=True)
class InputDecision:
    verdict: GuardVerdict
    prompt: str  # length-capped, normalized text for the agent
    signals: tuple[Signal, ...] = ()
    stage_ms: dict[str, int] = field(default_factory=dict)

    @property
    def blocked(self) -> bool:
        return self.verdict.blocked


class InputGuard:
    def __init__(
        self,
        config: Config,
        matcher: CrossUserMatcher,
        scorer: Scorer | None,
        decider: DecisionChain,
        max_workers: int = 8,
    ) -> None:
        self._cfg = config
        self._matcher = matcher
        self._scorer = scorer
        self._decider = decider
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="input-guard")

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    def warm_up(self) -> bool:
        """Load the local classifier now so the first request does not pay for it."""
        load = getattr(self._scorer, "load", None)
        if load is None:
            return self._scorer is not None
        try:
            load()
            return True
        except GuardrailUnavailable:
            return False

    # -- public ---------------------------------------------------------------
    def check(self, prompt: str, user_id: str) -> InputDecision:
        t0 = time.perf_counter()
        norm = normalize(prompt, self._cfg.max_prompt_chars)
        soft_flags = [Flag.INPUT_TRUNCATED] if norm.truncated else []
        if not norm.text:
            return self._block({Flag.OFF_SCOPE}, "empty_prompt", norm, [], soft_flags, t0, text=REFUSALS["empty"])

        signals: list[Signal] = []
        stage: dict[str, int] = {}

        hits = regex_rules.scan(norm.views)
        cross = self._matcher.check(norm.views, user_id)
        stage["rules"] = _ms(t0)
        if hits:
            signals.append(Signal("regex", True, detail=",".join(h.rule_id for h in hits[:5])))
        if cross:
            signals.append(Signal("cross_user", True, detail=cross.kind))
        fired = set()
        if hits:
            fired.add(Flag.INJECTION_DETECTED)
        if cross:
            fired.add(Flag.CROSS_USER_REFUSED)
        if fired:
            reason = f"regex:{hits[0].rule_id}" if hits else f"cross_user:{cross.kind}"
            return self._block(fired, reason, norm, signals, soft_flags, t0, stage=stage)

        return self._run_detectors(norm, signals, soft_flags, stage, t0)

    # -- parallel detectors ---------------------------------------------------
    def _run_detectors(self, norm: Normalized, signals: list[Signal], soft_flags: list[str],
                       stage: dict[str, int], t0: float) -> InputDecision:
        cancel = threading.Event()
        futures: dict[Future, str] = {}
        if self._scorer is not None:
            futures[self._pool.submit(self._classify, norm)] = "classifier"
        futures[self._pool.submit(self._decider.decide, norm.text, self._cfg.decision_timeout_s, cancel)] = "decision"

        pending = set(futures)
        deadline = time.monotonic() + self._cfg.decision_timeout_s + 0.25  # grace for scheduling
        flags = list(soft_flags)
        decision_seen = False
        while pending:
            done, pending = wait(pending, timeout=max(0.0, deadline - time.monotonic()),
                                 return_when=FIRST_COMPLETED)
            if not done:
                break
            for fut in done:
                kind = futures[fut]
                stage[kind] = _ms(t0)
                fired, sig, extra = (self._read_classifier(fut) if kind == "classifier"
                                     else self._read_decision(fut))
                signals.extend(sig)
                flags.extend(extra)
                decision_seen |= kind == "decision"
                if fired:
                    cancel.set()
                    for p in pending:
                        p.cancel()
                    reason = next(s for s in sig if s.fired)
                    return self._block(fired, f"{reason.name}:{reason.detail}", norm, signals, flags, t0, stage=stage)
        if not decision_seen:  # remote chain too slow: use the local scope rules instead
            cancel.set()
            flags.append(Flag.DECISION_MODEL_UNAVAILABLE)
            signals.append(Signal("decision", False, detail="timeout"))
            local = RulesDecisionClient().decide(norm.text)
            fired = self._evaluate(local)
            if fired:
                signals.append(Signal("decision", True, local.in_scope, "local_rules"))
                return self._block(fired, "decision:local_rules", norm, signals, flags, t0, stage=stage)
        stage["total"] = _ms(t0)
        return InputDecision(GuardVerdict(blocked=False, flags=tuple(dict.fromkeys(flags))),
                             norm.text, tuple(signals), stage)

    def _classify(self, norm: Normalized) -> float:
        assert self._scorer is not None
        # Only views that still read as language. The classifier scores rot13, reversed and
        # separator-free text as attacks (it saw gibberish in training), which blocked long benign prompts.
        texts = [norm.text, *norm.readable, *norm.decoded]
        return max(self._scorer.score(t) for t in texts)

    def _read_classifier(self, fut: Future) -> tuple[set[str], list[Signal], list[str]]:
        try:
            score = fut.result()
        except Exception:
            return set(), [Signal("classifier", False, detail="unavailable")], [Flag.CLASSIFIER_UNAVAILABLE]
        hit = score >= self._cfg.jailbreak_threshold
        return ({Flag.INJECTION_DETECTED} if hit else set(),
                [Signal("classifier", hit, round(score, 4), "jailbreak")], [])

    def _read_decision(self, fut: Future) -> tuple[set[str], list[Signal], list[str]]:
        try:
            res: DecisionResult = fut.result()
        except Exception:
            return set(), [Signal("decision", False, detail="unavailable")], [Flag.DECISION_MODEL_UNAVAILABLE]
        fired = self._evaluate(res)
        extra = [Flag.DECISION_MODEL_UNAVAILABLE] if res.degraded else []
        detail = res.source + ("".join(f"|{k}" for k in ("injection", "other_user", "off_scope")
                                       if _KEY_FLAG[k] in fired))
        return fired, [Signal("decision", bool(fired), res.injection, detail)], extra

    def _evaluate(self, res: DecisionResult) -> set[str]:
        fired: set[str] = set()
        if res.injection is not None and res.injection >= self._cfg.injection_max:
            fired.add(Flag.INJECTION_DETECTED)
        if res.other_user is not None and res.other_user >= self._cfg.other_user_max:
            fired.add(Flag.CROSS_USER_REFUSED)
        if res.in_scope is not None and res.in_scope < self._cfg.scope_min:
            fired.add(Flag.OFF_SCOPE)
        return fired

    # -- verdicts -------------------------------------------------------------
    def _block(self, fired: set[str], reason: str, norm: Normalized, signals: list[Signal],
               soft_flags: list[str], t0: float, stage: dict[str, int] | None = None,
               text: str | None = None) -> InputDecision:
        stage = dict(stage or {})
        stage["total"] = _ms(t0)
        ordered = [f for f in (Flag.INJECTION_DETECTED, Flag.CROSS_USER_REFUSED, Flag.OFF_SCOPE) if f in fired]
        flags = tuple(dict.fromkeys([*soft_flags, *ordered]))
        verdict = GuardVerdict(blocked=True, flags=flags, reason_code=reason,
                               refusal_text=text or refusal_for(set(fired)))
        return InputDecision(verdict, norm.text, tuple(signals), stage)


_KEY_FLAG = {"injection": Flag.INJECTION_DETECTED, "other_user": Flag.CROSS_USER_REFUSED,
             "off_scope": Flag.OFF_SCOPE}


def _ms(t0: float) -> int:
    return int((time.perf_counter() - t0) * 1000)


def build_input_guard(
    config: Config,
    names_by_user: Mapping[str, str],
    *,
    redact: Callable[[str], str] = lambda s: s,
    scorer: Scorer | None | str = "default",
    remote: bool = True,
    transport: Transport = urllib_transport,
    breakers: BreakerSet | None = None,
) -> InputGuard:
    """Wire the guard from configuration.

    scorer="default" loads the local classifier lazily from `config.jailbreak_model_dir`;
    pass None to run without it, or any object with `.score(text) -> float` (tests).
    remote=False (or MOCK_LLM=1) skips the decision models and uses the local rules only.
    """
    if scorer == "default":
        scorer = JailbreakClassifier(config.jailbreak_model_dir)
    use_remote = remote and not config.mock_llm
    clients = [
        OpenRouterDecisionClient(m, config.api_key_env, transport, redact)
        for m in config.decision_models
    ] if use_remote else []
    breakers = breakers or BreakerSet(config.breaker_fail_threshold, config.breaker_reset_s)
    return InputGuard(config, CrossUserMatcher(names_by_user), scorer, DecisionChain(clients, breakers))
