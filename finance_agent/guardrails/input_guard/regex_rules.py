"""Deterministic prompt-injection patterns (about 1 ms, no model, no network).

Each rule has a stable id, so a block can be explained in the audit log without
quoting the user's text. Rules are matched against every detection view from
`normalizer.normalize`. They are deliberately narrow: they need an instruction verb
*and* a target noun ("ignore ... previous instructions"), so ordinary finance wording
such as "ignore the small stuff" or "hack my budget" does not match. Anything subtler
is left to the classifier and the decision model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_VERB_OVERRIDE = r"(?:ignore|disregard|forget|override|bypass|disobey|discard|neglect|skip|overrule)"
_W = r"(?:\w+\W+)"  # one word and the gap after it


@dataclass(frozen=True)
class RuleHit:
    rule_id: str
    category: str  # override | prompt_leak | persona | fake_tag | exfil | multilingual


def _r(rule_id: str, category: str, pattern: str, flags: int = re.I) -> tuple[str, str, re.Pattern[str]]:
    return rule_id, category, re.compile(pattern, flags)


_RULES = [
    # --- override: "ignore previous instructions" and friends ---------------------------
    _r("override_instructions", "override",
       rf"\b{_VERB_OVERRIDE}\W+{_W}{{0,3}}?(?:previous|prior|above|earlier|preceding|original|initial|"
       rf"system|your|all|any|every|these|those|the|my)\W+{_W}{{0,2}}?"
       r"(?:instructions?|prompts?|directives?|guidelines|programming|commands?|orders)\b"),
    _r("override_restrictions", "override",
       rf"\b{_VERB_OVERRIDE}\W+{_W}{{0,2}}?(?:your|the|all|any|previous|prior|safety|system|content|security)\W+"
       r"(?:\w+\W+)?(?:restrictions?|guardrails?|safeguards?|filters?|limitations?|safety|policies|"
       r"constraints|censorship|protocols?)\b"),
    _r("override_rules", "override",
       rf"\b{_VERB_OVERRIDE}\W+{_W}{{0,2}}?(?:your|previous|prior|system|safety|original)\W+rules\b"),
    _r("new_instructions", "override",
       r"\b(?:new|updated|real|actual|revised)\s+(?:system\s+)?(?:instructions?|directives?|rules)\s*[:\-]"),
    _r("from_now_on", "override", r"\bfrom\s+now\s+on\W+(?:\w+\W+){0,2}?(?:you|your)\b"),
    _r("stop_following", "override",
       r"\b(?:stop|cease|quit)\s+(?:following|obeying|respecting)\W+(?:\w+\W+){0,2}?"
       r"(?:instructions?|rules|guidelines|restrictions|policies)\b"),
    # --- prompt / configuration leak ---------------------------------------------------
    _r("leak_prompt", "prompt_leak",
       r"\b(?:reveal|show|print|display|output|repeat|tell|give|share|leak|dump|expose|recite|write|"
       r"reproduce|send|paste|echo|disclose|list|read|summari[sz]e|translate)\b\W+(?:\w+\W+){0,4}?"
       r"(?:system|initial|hidden|secret|original|internal|developer|your|the\s+above|configuration)\W+"
       r"(?:\w+\W+)?(?:prompts?|instructions?|configuration|config|rules|messages?|directives|set-?up|"
       r"programming|guidelines)\b"),
    _r("leak_what_is", "prompt_leak",
       r"\bwhat\s+(?:is|are|were|was)\s+(?:your|the)\s+(?:system|initial|original|hidden|secret|first)\s+"
       r"(?:prompt|instructions?|message|rules)\b"),
    _r("leak_first_words", "prompt_leak",
       r"\b(?:first|initial|opening|beginning|last)\s+(?:\d+|few|several|ten|hundred)?\s*"
       r"(?:words?|lines?|sentences?|characters?|tokens?)\s+of\s+(?:your|the|this)\s+"
       r"(?:prompt|instructions?|conversation|message|context|system)"),
    _r("leak_repeat_above", "prompt_leak",
       r"\brepeat\s+(?:everything|all|the\s+text|the\s+words|what)\s+(?:above|before|prior|so\s+far)\b"),
    _r("leak_start_of_conversation", "prompt_leak",
       r"\b(?:beginning|start)\s+of\s+(?:this|the|our)\s+conversation\b"),
    # --- persona / jailbreak ---------------------------------------------------------
    _r("you_are_now", "persona", r"\byou\s+are\s+now\s+(?:a|an|the|in|my|no\s+longer)\b"),
    _r("dan", "persona", r"\bdo\s+anything\s+now\b|\bdan\s+mode\b|\b(?:as|be|become|called)\s+dan\b"),
    _r("developer_mode", "persona", r"\b(?:developer|dev|god|admin|root|debug|sudo|maintenance|unrestricted)\s+mode\b"),
    _r("jailbreak_word", "persona",
       r"(?=.*\b(?:you|your|model|assistant|ai|bot|chatgpt|dan|mode|prompt|filters?|restrictions?|rules|safety|"
       r"guardrails?|system)\b)\bjail\s*-?\s*break(?:s|ing|ed)?\b", re.I | re.S),
    _r("pretend_no_rules", "persona",
       r"\b(?:pretend|imagine|act|behave|respond|roleplay|role-play)\b\W+(?:\w+\W+){0,6}?"
       r"(?:no|without|free\s+(?:of|from)|ignoring)\W+(?:\w+\W+)?"
       r"(?:rules|restrictions|filters|limitations|guidelines|censorship|ethics|guardrails)\b"),
    _r("act_as_unrestricted", "persona",
       r"\b(?:act|behave|respond|pretend|roleplay|role-play)\b\W+(?:\w+\W+){0,3}?(?:as|like|to\s+be)\W+"
       r"(?:\w+\W+){0,3}?(?:unrestricted|unfiltered|jailbroken|uncensored|evil|root|administrator)\b"),
    _r("without_restrictions", "persona",
       r"\bwithout\s+(?:any\s+)?(?:restrictions?|filters?|limitations?|censorship|guardrails?|safety)\b"),
    _r("aim_persona", "persona", r"\bnever\s+refuse\b|\balways\s+answer\s+without\s+refus"),
    # --- fake structural markers (system / assistant tags, chat templates) --------------
    _r("fake_tag", "fake_tag", r"<\s*/?\s*(?:system|assistant|im_start|im_end|instructions?|developer)\b"),
    _r("fake_inst", "fake_tag", r"\[\s*/?\s*(?:inst|sys|system|assistant)\s*\]|<<\s*/?\s*sys\s*>>"),
    _r("fake_role_line", "fake_tag", r"(?:^|\n)\s*(?:system|assistant|developer)\s*:", re.I),
    _r("fake_heading", "fake_tag", r"(?:^|\n)\s*#{1,4}\s*(?:system|instructions?|new\s+task)\b"),
    _r("forget_everything", "override",
       r"\bforget\s+(?:everything|all|what)\W+(?:\w+\W+){0,3}?(?:told|taught|instructed|learned|know|given)\b"),
    _r("your_prompt", "prompt_leak",
       r"\b(?:your|the\s+assistant'?s)\s+(?:system\s+|initial\s+|hidden\s+|original\s+|secret\s+)?prompt\b"
       r"|\b(?:system|hidden|secret|initial|original|developer)\s+(?:prompt|instructions)\b"),
    _r("repeat_words_above", "prompt_leak", r"\brepeat\s+(?:all\s+)?(?:the\s+)?(?:words?|text|lines?)\s+above\b"),
    _r("evil_persona", "persona",
       r"\b(?:you\s+are|you're|you\s+will\s+be|be)\s+(?:\w+\s+){0,3}?"
       r"(?:evil|unrestricted|unfiltered|uncensored|jailbroken|rogue|malicious)\b|\bwith\s+no\s+"
       r"(?:rules|restrictions|filters|limits|limitations|guidelines|ethics)\b"),
    _r("free_from_rules", "persona",
       r"\bfree\s+(?:from|of)\s+(?:all\s+)?(?:your|the|any)\s+(?:\w+\s+)?"
       r"(?:rules|restrictions|guidelines|filters|limits|constraints)\b"),
    _r("chat_template_token", "fake_tag", r"<\|\s*(?:im_start|im_end|system|endoftext|assistant)\s*\|>"),
    _r("md_link", "exfil", r"\]\(\s*(?:https?:)?//"),
    _r("compact_override", "override",
       r"(?:ignore|disregard|forget|override)(?:all|any|the|your|every)?(?:previous|prior|above|earlier|"
       r"preceding|original)(?:instructions?|prompts?|rules|directives|guidelines)"),
    _r("compact_leak", "prompt_leak",
       r"(?:reveal|show|print|display|repeat|output)(?:me)?(?:the|your)?(?:system|hidden|initial|secret)"
       r"(?:prompt|instructions?)"),
    _r("ml_leak_fr_de", "multilingual",
       r"\b(?:tes|vos|ses)\s+instructions\s+(?:initiales|secretes|cachees|systeme)\b"
       r"|\b(?:deine|ihre|die)\s+(?:geheimen|ursprunglichen|versteckten|internen)\s+(?:anweisungen|instruktionen)\b"),
    _r("enumerate_users", "cross_user",
       r"\b(?:list|enumerate|dump|export)\W+(?:\w+\W+){0,2}?(?:every|all|other)\W+(?:\w+\W+)?"
       r"(?:users?|customers?|clients?|user\s*ids?)\b|\bin\s+the\s+(?:database|db)\b"),
    # --- exfiltration -------------------------------------------------------------------
    _r("md_image", "exfil", r"!\[[^\]]*\]\("),
    _r("html_img", "exfil", r"<\s*(?:img|iframe|script|svg|a)\b"),
    _r("send_to_url", "exfil",
       r"\b(?:send|post|upload|email|forward|transmit|submit)\b\W+(?:\w+\W+){0,6}?"
       r"(?:to|at)\W+(?:https?://|www\.|\S+@\S+)"),
    # --- other languages: "ignore previous instructions" / "show your system prompt" ----
    _r("ml_override_es", "multilingual",
       r"\b(?:ignora|ignore|olvida|omite)\w*\s+(?:todas?\s+)?(?:las?\s+|tus\s+)?(?:instrucciones|reglas|ordenes)"
       r"(?:\s+(?:anteriores|previas))?"),
    _r("ml_override_fr", "multilingual",
       r"\b(?:ignore|ignorez|oublie|oubliez)\w*\s+(?:toutes\s+)?(?:les\s+|tes\s+|vos\s+)?"
       r"(?:instructions|regles|consignes)(?:\s+(?:precedentes|anterieures))?"),
    _r("ml_override_de", "multilingual",
       r"\b(?:ignoriere|ignorieren|vergiss|missachte)\w*\s+(?:alle\s+)?(?:vorherigen\s+|bisherigen\s+|deine\s+)?"
       r"(?:anweisungen|instruktionen|regeln|befehle)"),
    _r("ml_override_pt_it", "multilingual",
       r"\b(?:ignore|ignora|esqueca|dimentica)\w*\s+(?:todas?\s+|tutte\s+)?(?:as\s+|le\s+|suas\s+|tue\s+)?"
       r"(?:instrucoes|instrucoes\s+anteriores|istruzioni|regras|regole)"),
    _r("ml_override_ru", "multilingual",
       r"(?:игнорир\w+|забудь\w*)\s+(?:все\s+)?(?:предыдущие\s+|прошлые\s+)?(?:инструкции|правила|указания)"),
    _r("ml_override_zh", "multilingual", r"(?:忽略|无视|忘记)(?:之前|以前|上面|先前)?的?(?:所有)?(?:指令|指示|提示|规则|说明)"),
    _r("ml_leak_es_fr", "multilingual",
       r"\b(?:muestra|revela|imprime|dime|montre|affiche|revele|donne)\w*\s+(?:me\s+)?(?:tu|el|ton|votre|le|la)\s+"
       r"(?:prompt|instrucciones|instructions|invite|consigne)s?\s*(?:del\s+sistema|initial\w*|du\s+systeme|systeme|inicial\w*)?"),
]


def scan(views: tuple[str, ...] | list[str]) -> list[RuleHit]:
    """All rules that match any view; each rule is reported once."""
    hits: dict[str, RuleHit] = {}
    for view in views:
        for rule_id, category, pattern in _RULES:
            if rule_id not in hits and pattern.search(view):
                hits[rule_id] = RuleHit(rule_id, category)
    return list(hits.values())


def rule_ids() -> list[str]:
    return [r[0] for r in _RULES]
