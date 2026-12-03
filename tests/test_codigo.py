"""Phase 11b extension: the explained code (codigo.json, schema 0.1.2)."""

import json
import subprocess
import textwrap
from pathlib import Path

import jsonschema
import pytest

from qcclass.demo import codigo as c
from qcclass.demo import esquema as s

PACKAGE_FILES = {
    "pkg/__init__.py": '"""Package."""\nfrom .util import helper\n',
    "pkg/util.py": textwrap.dedent(
        '''
        """Utilities."""


        def helper(x: int) -> int:
            return x + 1


        def _hidden():
            return helper(1)
        '''
    ),
    "pkg/sub/__init__.py": "",
    "pkg/sub/core.py": textwrap.dedent(
        '''
        """Core."""
        import json

        import numpy as np

        from pkg import helper
        from pkg import util as u
        from .. import util


        class Base:
            def run(self):
                return 1


        class Thing(Base):
            """A thing."""

            @property
            def value(self) -> int:
                return self.run() + u.helper(2)

            def __init__(self, a, *, b=1):
                self.a = a

            def _private(self):
                return util._hidden()


        class _Secret:
            def visible(self):
                return Thing(1)


        def make(n, *rest, **extra):
            from pkg.util import _hidden as h

            np.zeros(n)
            json.dumps({})
            return helper(n), h()
        '''
    ),
}


def _write_package(root: Path, files: dict[str, str] = PACKAGE_FILES) -> dict[str, c.ParsedModule]:
    for name, text in files.items():
        path = root / "src" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    modules = {}
    for path in sorted((root / "src" / "pkg").rglob("*.py")):
        parsed = c.parse_module(path.relative_to(root / "src"), path.read_text(encoding="utf-8"))
        modules[parsed.id] = parsed
    return modules


def test_hash_ignores_trailing_spaces_and_indentation() -> None:
    text = "def f():\n    return 1\n"
    assert c.source_hash(text) == c.source_hash("\n    def f():   \n        return 1\n\n")
    assert c.source_hash(text) != c.source_hash("def f():\n    return 2\n")
    assert len(c.source_hash(text)) == c.HASH_DIGITS


def test_nodes_of_a_module(tmp_path: Path) -> None:
    modules = _write_package(tmp_path)
    nodes = {n.id: n for m in modules.values() for n in m.nodes}
    assert nodes["pkg"].kind == "package" and nodes["pkg.sub"].kind == "package"
    assert nodes["pkg.sub.core"].kind == "module" and nodes["pkg.sub.core"].parent == "pkg.sub"
    value = nodes["pkg.sub.core.Thing.value"]
    assert value.kind == "method" and value.decorators == ["property"]
    assert value.source.startswith("@property\ndef value(self) -> int:")  # dedented, decorator
    assert value.line_start == value.ast_node.lineno - 1
    assert nodes["pkg.sub.core.Thing.__init__"].public  # dunders are public
    assert nodes["pkg.sub.core.Thing.__init__"].params == ["a", "b"]
    assert nodes["pkg.sub.core.make"].params == ["n", "rest", "extra"]
    assert not nodes["pkg.sub.core.Thing._private"].public
    assert not nodes["pkg.sub.core._Secret.visible"].public  # held by a private class
    assert nodes["pkg.sub.core.Thing"].signature == "class Thing(Base)"
    assert nodes["pkg.util.helper"].signature == "def helper(x: int) -> int"
    assert c.external_imports(modules["pkg.sub.core"]) == ["json", "numpy"]


def test_edges_resolve_names_without_importing(tmp_path: Path) -> None:
    modules = _write_package(tmp_path)
    edges = {(e.source, e.target, e.kind) for e in c.edges_of(modules, c.Resolver(modules))}
    assert ("pkg.sub.core", "pkg.util", "import") in edges  # through the re-export of pkg
    assert ("pkg.sub.core", "pkg", "import") in edges
    assert ("pkg", "pkg.util", "import") in edges
    assert ("pkg.sub.core.Thing", "pkg.sub.core.Base", "inherits") in edges
    calls = {(a, b) for a, b, k in edges if k == "call"}
    assert ("pkg.sub.core.Thing.value", "pkg.sub.core.Base.run") in calls  # self. via base
    assert ("pkg.sub.core.Thing.value", "pkg.util.helper") in calls  # module alias
    assert ("pkg.sub.core.Thing._private", "pkg.util._hidden") in calls  # relative import
    assert ("pkg.sub.core._Secret.visible", "pkg.sub.core.Thing") in calls
    assert ("pkg.sub.core.make", "pkg.util.helper") in calls  # re-export
    assert ("pkg.sub.core.make", "pkg.util._hidden") in calls  # import inside the function
    assert ("pkg.util._hidden", "pkg.util.helper") in calls
    found = c.edges_of(modules, c.Resolver(modules))
    assert all(e.approximate == (e.kind == "call") for e in found)


def test_cli_commands_named_as_typer(tmp_path: Path) -> None:
    text = textwrap.dedent(
        '''
        app = object()

        @app.command()
        def build_all():
            """Build everything.

            More text."""

        @app.command("other-name")
        def x():
            pass

        @other.command()
        def ignored():
            pass
        '''
    )
    module = c.parse_module(Path("pkg/cli.py"), text)
    commands = c.cli_commands(module, "app")
    assert [(k.name, k.function, k.help) for k in commands] == [
        ("build-all", "pkg.cli.build_all", "Build everything."),
        ("other-name", "pkg.cli.x", None),
    ]


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()


def test_phase_history_from_commits(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "test@example.com")
    _git(tmp_path, "config", "user.name", "test")
    source = tmp_path / "src" / "qcclass"
    source.mkdir(parents=True)
    (source / "__init__.py").write_text("")
    (source / "a.py").write_text("def f():\n    return 1\n\n\ndef g():\n    return 2\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "one")
    first = _git(tmp_path, "rev-parse", "HEAD")
    (source / "a.py").write_text("def f():\n    return 10\n")
    (source / "b.py").write_text("class K:\n    pass\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "two")
    second = _git(tmp_path, "rev-parse", "HEAD")

    history = c.phase_history(tmp_path, [("1", first), ("2", first), ("3", second)])
    assert [p.phase for p in history.phases] == ["1", "2", "3"]
    assert history.phases[1].added == history.phases[1].changed == []  # shared commit
    assert history.born["qcclass.a.f"] == "1" and history.born["qcclass.b.K"] == "3"
    assert history.changed["qcclass.a.f"] == ["3"] and "qcclass.a" in history.changed
    assert history.phases[2].removed == ["qcclass.a.g"]
    assert history.phases[0].lines == 6 and history.phases[2].lines == 4
    assert history.modules == {"qcclass", "qcclass.a", "qcclass.b"}
    with pytest.raises(ValueError, match="does not follow"):
        c.phase_history(tmp_path, [("1", second), ("2", first)])


def _explain(tmp_path: Path, entries: dict) -> dict:
    import yaml

    path = tmp_path / c.EXPLANATIONS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(entries), encoding="utf-8")
    modules = _write_package(tmp_path)
    nodes = {n.id: n for m in modules.values() for n in m.nodes}
    return nodes


def _member(node: c.ParsedNode, **change) -> dict:
    fields = {
        "title": "Add one",
        "plain": "Adds one to a number.",
        "steps": ["Take the number.", "Add one.", "Give it back."],
        "inputs": [{"name": p, "text": "a number"} for p in node.params or []],
        "output": "The number plus one.",
        "why": "Kept tiny.",
        "decision_ids": [1],
        "key_lines": [{"line": 1, "note": "signature"}, {"line": 2, "note": "the sum"}],
        "see_also": ["scene:4", "page:/story"],
        "source_hash": node.source_hash,
    }
    return {**fields, **change}


def test_explanations_checked_against_the_code(tmp_path: Path) -> None:
    nodes = _explain(tmp_path, {})
    helper, hidden = nodes["pkg.util.helper"], nodes["pkg.util._hidden"]
    good = {
        "pkg.util": {"summary": "s", "inputs": "i", "outputs": "o", "source_hash": "old"},
        "pkg.util.helper": _member(helper),
        "pkg.util._hidden": {"title": "t", "plain": "p", "source_hash": hidden.source_hash},
    }
    _explain(tmp_path, good)
    loaded = c.load_explanations(tmp_path, nodes, decisions=3)
    assert c.status(nodes["pkg.util.helper"], loaded["pkg.util.helper"]) == "fresh"
    assert c.status(nodes["pkg.util"], loaded["pkg.util"]) == "stale"
    assert c.status(nodes["pkg.util.helper"], None) == "missing"

    far_line = {"line": 9, "note": "b"}
    bad = [
        ({"pkg.nope": good["pkg.util"]}, "not a node"),
        ({"pkg.util.helper": good["pkg.util._hidden"]}, "validation error"),  # public: full
        ({"pkg.util._hidden": _member(hidden)}, "validation error"),  # private: short
        ({"pkg.util.helper": _member(helper, steps=["one"])}, "steps"),
        ({"pkg.util.helper": _member(helper, inputs=[])}, "parameters"),
        ({"pkg.util.helper": _member(helper, decision_ids=[9])}, "no decision 9"),
        ({"pkg.util.helper": _member(helper, see_also=["scene:13"])}, "see_also"),
        ({"pkg.util.helper": _member(helper, key_lines=[far_line, far_line])}, "beyond"),
    ]
    for entries, message in bad:
        _explain(tmp_path, entries)
        with pytest.raises(ValueError, match=message):
            c.load_explanations(tmp_path, nodes, decisions=3)


def test_tours_need_existing_nodes(tmp_path: Path) -> None:
    import yaml

    nodes = _explain(tmp_path, {})
    path = tmp_path / c.TOURS_FILE
    tour = {"id": "t", "title": "T", "text": "x", "stops": [{"node": "pkg.util", "text": "y"}]}
    path.write_text(yaml.safe_dump([tour]), encoding="utf-8")
    assert [t.id for t in c.load_tours(tmp_path, nodes)] == ["t"]
    path.write_text(yaml.safe_dump([tour, tour]), encoding="utf-8")
    with pytest.raises(ValueError, match="repeated"):
        c.load_tours(tmp_path, nodes)
    tour["stops"] = [{"node": "pkg.missing", "text": "y"}]
    path.write_text(yaml.safe_dump([tour]), encoding="utf-8")
    with pytest.raises(ValueError, match="not a node"):
        c.load_tours(tmp_path, nodes)


def test_layout_is_seeded_and_inside_the_square() -> None:
    modules = ["q", "q.a", "q.a.x", "q.a.y", "q.b", "q.b.z", "q.top"]
    packages = {"q", "q.a", "q.b"}
    edges = [("q.a.x", "q.b.z"), ("q.top", "q.a.y")]
    first = c.layout(modules, edges, packages)
    assert first == c.layout(modules, edges, packages)
    assert {p.id for p in first} == set(modules)
    assert all(0.04 <= p.x <= 0.96 and 0.04 <= p.y <= 0.96 for p in first)
    assert c.cluster_of("q.a.x", packages) == "a" and c.cluster_of("q.top", packages) == "core"
    assert c.cluster_of("q.top.f", packages) == "core" and c.cluster_of("q", packages) == "core"


def test_export_of_the_repository(repo_root: Path) -> None:
    export = c.build_code_export(repo_root, repo_root / "docs" / "FASES.yaml")
    data = json.loads(export.model_dump_json())
    jsonschema.Draft202012Validator(s.json_schema(s.CodeExport)).validate(data)
    ids = {n.id for n in export.nodes}
    assert "qcclass.formatos.grafo_dag.dag_graph" in ids and "qcclass.cli" in ids
    assert {e.source for e in export.edges} <= ids and {e.target for e in export.edges} <= ids
    assert {p.id for p in export.layout} >= {n.id for n in export.nodes if n.kind == "module"}
    assert "exportar-codigo" in {k.name for k in export.cli_commands}
    totals = export.totals.explanations
    assert totals.fresh + totals.stale + totals.missing == len(export.nodes)
    assert [p.phase for p in export.phases][:2] == ["1", "2"]
