"""The package root re-exports exactly the public names of its modules."""

from __future__ import annotations

import ast
from pathlib import Path

import kaleidocycle

SOURCE = Path(kaleidocycle.__file__).parent
RELEGATED = {"theta"}  # submodules whose names stay out of the root namespace


def _declared_names() -> dict[str, tuple[str, ...]]:
    declared = {}
    for path in sorted(SOURCE.glob("*.py")):
        if path.stem == "__init__" or path.stem in RELEGATED:
            continue
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "__all__"
                for target in node.targets
            ):
                declared[path.stem] = tuple(sorted(ast.literal_eval(node.value)))
    return declared


def test_export_table_matches_the_modules() -> None:
    table = {
        module: tuple(sorted(names)) for module, names in kaleidocycle._EXPORTS.items()
    }
    assert table == _declared_names()
    names = [name for group in table.values() for name in group]
    assert len(names) == len(set(names)), "a name is exported by two modules"


def test_every_exported_name_resolves() -> None:
    for name in kaleidocycle.__all__:
        assert getattr(kaleidocycle, name) is not None
    assert set(kaleidocycle.__all__) <= set(dir(kaleidocycle))
