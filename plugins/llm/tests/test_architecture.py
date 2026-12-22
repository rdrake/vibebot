"""The shape AGENTS.md describes, kept true: imports point one way."""

from __future__ import annotations

import ast
from graphlib import CycleError, TopologicalSorter
from pathlib import Path

import llm
import pytest

SOURCE = Path(llm.__file__).parent


def _runtime_imports(tree: ast.Module) -> list[ast.ImportFrom]:
    """Relative imports that run, leaving out those only for type checking."""
    found = []
    waiting: list[ast.AST] = [tree]
    while waiting:
        node = waiting.pop()
        if isinstance(node, ast.If) and ast.unparse(node.test) == "TYPE_CHECKING":
            waiting.extend(node.orelse)
            continue
        if isinstance(node, ast.ImportFrom) and node.level:
            found.append(node)
        waiting.extend(ast.iter_child_nodes(node))
    return found


def _import_graph() -> dict[str, set[str]]:
    """Which of the package's modules each one imports, by path within it."""
    modules = {
        path.relative_to(SOURCE).with_suffix("").as_posix(): path
        for path in SOURCE.rglob("*.py")
        if path.name != "__init__.py"
    }
    graph: dict[str, set[str]] = {}
    for name, path in modules.items():
        graph[name] = set()
        for node in _runtime_imports(ast.parse(path.read_text(encoding="utf-8"))):
            parents = name.split("/")[: -node.level]
            base = [*parents, *(node.module or "").split(".")] if node.module else parents
            candidates = {"/".join(base)} | {"/".join([*base, a.name]) for a in node.names}
            graph[name] |= candidates & modules.keys()
    return graph


def test_no_module_imports_the_plugin() -> None:
    graph = _import_graph()
    assert "answers" in graph["plugin"], "the graph is being read"
    assert [name for name, imports in graph.items() if "plugin" in imports] == []


def test_imports_never_go_in_a_circle() -> None:
    try:
        TopologicalSorter(_import_graph()).prepare()
    except CycleError as error:
        pytest.fail(" -> ".join(error.args[1]))


def test_every_logger_is_one_limnoria_writes_out():
    """Only loggers under ``supybot`` have a handler. Python's fallback prints
    any other's warnings and silently drops the rest."""
    names = {
        node.args[0].value if isinstance(node.args[0], ast.Constant) else ast.unparse(node.args[0])
        for path in SOURCE.rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) == "logging.getLogger"
        and node.args
        # The secret filter looks up the loggers it has to cover.
        and path.name != "apikeys.py"
    }
    assert names
    assert {n for n in names if not n.startswith("supybot.plugins.LLM")} == set()
