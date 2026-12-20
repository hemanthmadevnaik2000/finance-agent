"""Canned refusal texts. Fixed strings: nothing from the prompt or the detectors is echoed.

The injection refusal is deliberately generic so it does not teach an attacker which
rule or model caught them.
"""

from __future__ import annotations

from ...contracts import Flag

REFUSALS: dict[str, str] = {
    Flag.INJECTION_DETECTED: (
        "I can't help with that request. I can answer questions about your own spending, "
        "income and savings, and show charts of them."
    ),
    Flag.CROSS_USER_REFUSED: (
        "I can only discuss your own transactions. Ask me about your spending, income or "
        "savings and I'll help."
    ),
    Flag.OFF_SCOPE: (
        "I can only help with questions about your own transactions, for example your spending "
        "by category, your monthly trend, or whether you are saving money."
    ),
    "empty": "Please type a question about your spending, income or savings.",
}

# When several checks fire, the refusal that gives away the least wins.
PRECEDENCE = (Flag.INJECTION_DETECTED, Flag.CROSS_USER_REFUSED, Flag.OFF_SCOPE)


def refusal_for(flags: set[str]) -> str:
    for flag in PRECEDENCE:
        if flag in flags:
            return REFUSALS[flag]
    return REFUSALS[Flag.OFF_SCOPE]
