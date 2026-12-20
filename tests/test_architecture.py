"""Architecture tests: keep components separate by enforcing who may import whom.

A component is the first path segment under `finance_agent` (a module or a
package). Dependencies point downward only; `nodes`, `graph` and `pipeline` are
the composition layer and may import anything. Add a new component here before
writing code in it, so a missing rule fails loudly.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "finance_agent"
PKG = "finance_agent"

BASE = {"config", "errors", "contracts"}

ALLOWED: dict[str, set[str]] = {
    # leaves
    "config": set(),
    "errors": set(),
    "contracts": set(),
    # pure helpers
    "state": BASE,  # LangGraph RunState; lets nodes share one type without importing each other
    "textutil": set(),  # sanitising untrusted text; shared by tools and memory
    "resilience": set(),  # circuit breaker; shared by llm and guardrails
    "narrate": BASE | {"periods"},  # deterministic answer text; shared by llm (mock) and nodes
    "periods": BASE,
    "observability": {"config", "contracts", "textutil"},
    # data layer
    "data": BASE | {"periods"},
    "ops": BASE | {"periods"},
    "cache": BASE,
    "charts": BASE,
    "memory": BASE | {"cache", "textutil"},
    "tools": BASE | {"periods", "ops", "charts", "textutil"},
    # external-facing, independent of each other
    "llm": BASE | {"observability", "resilience", "narrate"},
    "guardrails": BASE | {"observability", "resilience", "textutil"},
}
LOWER = set(ALLOWED)  # every non-composition component
# Composition layer, strictly layered: nodes < graph < pipeline (no cycles).
ALLOWED["nodes"] = set(LOWER)
ALLOWED["graph"] = LOWER | {"nodes"}
ALLOWED["pipeline"] = LOWER | {"nodes", "graph"}

# Packages whose direct subpackages/modules must not import each other.
SIBLING_ISOLATED = {"guardrails", "nodes"}


def _module_parts(path: Path) -> list[str]:
    rel = path.relative_to(ROOT.parent).with_suffix("")
    parts = list(rel.parts)
    return parts[:-1] if parts[-1] == "__init__" else parts


def _imports(path: Path) -> list[list[str]]:
    """Absolute dotted paths (as parts) of every import inside this package."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    is_init = path.name == "__init__.py"
    parts = _module_parts(path)
    package = parts if is_init else parts[:-1]
    out: list[list[str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                p = a.name.split(".")
                if p[0] == PKG:
                    out.append(p)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package[: len(package) - (node.level - 1)]
                p = base + (node.module.split(".") if node.module else [])
            else:
                p = node.module.split(".") if node.module else []
            if not p or p[0] != PKG:
                continue
            out.append(p)
            # `from pkg import name` may import a submodule, so count the names too
            out.extend(p + [a.name] for a in node.names if a.name != "*")
    return out


def _py_files() -> list[Path]:
    return [p for p in ROOT.rglob("*.py") if "__pycache__" not in p.parts]


def test_every_component_has_a_rule():
    components = {
        _module_parts(p)[1] for p in _py_files() if len(_module_parts(p)) > 1
    }
    missing = components - set(ALLOWED)
    assert not missing, f"Add dependency rules for new components: {sorted(missing)}"


def test_dependencies_follow_rules():
    violations = []
    for path in _py_files():
        parts = _module_parts(path)
        if len(parts) < 2:  # root __init__
            continue
        comp = parts[1]
        for imp in _imports(path):
            if len(imp) < 2:
                continue
            target = imp[1]
            if target != comp and target not in ALLOWED[comp]:
                violations.append(f"{'.'.join(parts)} -> {'.'.join(imp)}")
    assert not violations, "Forbidden imports:\n" + "\n".join(violations)


def test_sibling_isolation():
    violations = []
    for path in _py_files():
        parts = _module_parts(path)
        if len(parts) < 3 or parts[1] not in SIBLING_ISOLATED:
            continue
        if path.name == "__init__.py":  # registries/re-exports may wire siblings
            continue
        comp, me = parts[1], parts[2]
        for imp in _imports(path):
            if len(imp) >= 3 and imp[1] == comp and imp[2] != me:
                violations.append(f"{'.'.join(parts)} -> {'.'.join(imp)}")
    assert not violations, "Siblings must stay independent:\n" + "\n".join(violations)
