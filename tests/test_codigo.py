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


def _repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "test@example.com")
    _git(tmp_path, "config", "user.name", "test")
    return tmp_path / "src" / "qcclass"


def _commit(root: Path, message: str) -> str:
    _git(root, "add", ".")
    _git(root, "commit", "-qm", message)
    return _git(root, "rev-parse", "HEAD")


def test_phase_history_from_commits(tmp_path: Path) -> None:
    source = _repo(tmp_path)
    source.mkdir(parents=True)
    (source / "__init__.py").write_text("")
    (source / "a.py").write_text("def f():\n    return 1\n\n\ndef g():\n    return 2\n")
    (source / "b.py").write_text('"""Empty skeleton."""\n')
    first = _commit(tmp_path, "one")
    (source / "a.py").write_text("def f():\n    return 10\n")
    (source / "b.py").write_text("class K:\n    pass\n")
    second = _commit(tmp_path, "two")

    history = c.phase_history(tmp_path, [("1", first), ("2", first), ("3", second)])
    assert [p.phases for p in history.phases] == [["1", "2"], ["3"]]  # shared commit
    assert history.born["qcclass.a.f"] == "1" and history.born["qcclass.b.K"] == "3"
    assert history.born["qcclass.b"] == "3"  # born with its first class, not with the file
    assert history.born["qcclass"] == "1"
    assert "qcclass.b" in history.phases[1].added and "qcclass.b" not in history.phases[0].added
    assert history.changed["qcclass.a.f"] == ["3"]
    assert history.changed["qcclass.a"] == ["3"]  # g left the public part
    assert "qcclass.b" not in history.changed  # born in 3, not changed
    assert history.phases[1].removed == ["qcclass.a.g"]
    assert history.phases[0].lines == 7 and history.phases[1].lines == 4
    assert history.modules == {"qcclass", "qcclass.a", "qcclass.b"}
    with pytest.raises(ValueError, match="does not follow"):
        c.phase_history(tmp_path, [("1", second), ("2", first)])


def test_public_part_hashes_ignore_bodies(tmp_path: Path) -> None:
    before = (
        "X = 1\n_y = 2\n\n\nclass A(B):\n    n: int = 3\n\n    def m(self):\n        return 1\n"
    )
    body = before.replace("return 1", "return 2").replace("X = 1", "X = 5")
    private = before + "\n\ndef _h():\n    pass\n"
    public = before + "\n\ndef h(a):\n    pass\n"
    method = before.replace("def m(self)", "def m(self, z)")
    nodes = {
        name: {n.id: n for n in c.parse_module(Path("q/m.py"), text).nodes}
        for name, text in [
            ("before", before),
            ("body", body),
            ("private", private),
            ("public", public),
            ("method", method),
        ]
    }
    module, cls, fn = "q.m", "q.m.A", "q.m.A.m"
    assert nodes["body"][module].source_hash == nodes["before"][module].source_hash
    assert nodes["body"][cls].source_hash == nodes["before"][cls].source_hash
    assert nodes["body"][fn].source_hash != nodes["before"][fn].source_hash
    assert nodes["private"][module].source_hash == nodes["before"][module].source_hash
    assert nodes["public"][module].source_hash != nodes["before"][module].source_hash
    assert nodes["method"][cls].source_hash != nodes["before"][cls].source_hash
    assert nodes["method"][module].source_hash == nodes["before"][module].source_hash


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
        "decision_ids": ["D-1-01"],
        "key_lines": [{"line": 1, "note": "signature"}, {"line": 2, "note": "the sum"}],
        "see_also": ["scene:4", "page:/story"],
        "source_hash": node.source_hash,
    }
    return {**fields, **change}


DECISIONS = {"D-1-01", "D-1-02", "D-2-01"}


def test_explanations_checked_against_the_code(tmp_path: Path) -> None:
    nodes = _explain(tmp_path, {})
    helper, hidden = nodes["pkg.util.helper"], nodes["pkg.util._hidden"]
    good = {
        "pkg.util": {"summary": "s", "inputs": "i", "outputs": "o", "source_hash": "old"},
        "pkg.util.helper": _member(helper),
        "pkg.util._hidden": {"title": "t", "plain": "p", "source_hash": hidden.source_hash},
    }
    _explain(tmp_path, good)
    loaded = c.load_explanations(tmp_path, nodes, decisions=DECISIONS).by_node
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
        ({"pkg.util.helper": _member(helper, decision_ids=["D-1-09"])}, "no decision D-1-09"),
        ({"pkg.util.helper": _member(helper, see_also=["scene:13"])}, "see_also"),
        ({"pkg.util.helper": _member(helper, key_lines=[far_line, far_line])}, "beyond"),
        ({"pkg.util.helper": _member(helper, inputs=[], source_hash="other")}, None),  # stale
    ]
    for entries, message in bad:
        _explain(tmp_path, entries)
        if message is None:  # a stale explanation is only checked against the schema
            c.load_explanations(tmp_path, nodes, decisions=DECISIONS)
            continue
        with pytest.raises(ValueError, match=message):
            c.load_explanations(tmp_path, nodes, decisions=DECISIONS)


def test_explanations_of_a_pending_branch(tmp_path: Path) -> None:
    nodes = _explain(tmp_path, {})
    changed = {
        **PACKAGE_FILES,
        "pkg/util.py": PACKAGE_FILES["pkg/util.py"].replace(
            "def helper(x: int) -> int:", "def helper(x: int, y: int = 0) -> int:"
        )
        + "\n\ndef extra(z):\n    return z\n",
    }
    branch = tmp_path / "branch"
    other = {n.id: n for m in _write_package(branch, changed).values() for n in m.nodes}
    pending = c.CodeVersion("fase13", other, decisions={*DECISIONS, "D-13-01"})
    helper, extra = other["pkg.util.helper"], other["pkg.util.extra"]
    entries = {
        "pkg.util.helper": _member(helper, decision_ids=["D-13-01"]),
        "pkg.util.extra": _member(extra),
    }
    _explain(tmp_path, entries)
    loaded = c.load_explanations(tmp_path, nodes, decisions=DECISIONS, pending=pending)
    assert loaded.pending == ["pkg.util.extra"] and loaded.on_pending == ["pkg.util.helper"]
    assert c.status(nodes["pkg.util.helper"], loaded.by_node["pkg.util.helper"]) == "stale"
    assert "pkg.util.extra" not in loaded.by_node
    with pytest.raises(ValueError, match="nor of fase13"):
        _explain(tmp_path, {"pkg.nope": _member(extra)})
        c.load_explanations(tmp_path, nodes, decisions=DECISIONS, pending=pending)
    _explain(tmp_path, {"pkg.util.extra": _member(extra, inputs=[])})
    with pytest.raises(ValueError, match="on fase13"):
        c.load_explanations(tmp_path, nodes, decisions=DECISIONS, pending=pending)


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


def test_layout_is_seeded_and_stable(tmp_path: Path) -> None:
    modules = ["q", "q.a", "q.a.x", "q.a.y", "q.b", "q.b.z", "q.top"]
    packages = {"q", "q.a", "q.b"}
    edges = [("q.a.x", "q.b.z"), ("q.top", "q.a.y")]
    first, frames = c.layout(modules, edges, packages)
    assert (first, frames) == c.layout(modules, edges, packages)
    assert set(first) == set(modules) and set(frames) == {"a", "b", "core"}
    assert all(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 for x, y in first.values())
    assert c.cluster_of("q.a.x", packages) == "a" and c.cluster_of("q.top", packages) == "core"
    assert c.cluster_of("q.top.f", packages) == "core" and c.cluster_of("q", packages) == "core"
    for module, (x, y) in first.items():  # every node inside the frame of its cluster
        box = frames[c.cluster_of(module, packages)]
        assert box.x0 <= x <= box.x1 and box.y0 <= y <= box.y1, module
    names = sorted(frames)
    for i, one in enumerate(names):  # frames never overlap
        for other in names[i + 1 :]:
            a, b = frames[one], frames[other]
            assert a.x1 <= b.x0 or b.x1 <= a.x0 or a.y1 <= b.y0 or b.y1 <= a.y0, (one, other)
    box = frames["a"]  # a package at the top centre of its frame
    assert first["q.a"] == (round((box.x0 + box.x1) / 2, 4), round(box.y0 + c.PACKAGE_DROP, 4))

    path = tmp_path / "disposicion.json"
    path.write_text(json.dumps({"seed": 42, "positions": {"q.a.x": [0.0, 0.0]}}))  # version 1
    saved, saved_frames = c.stable_layout(path, modules, edges, packages, save=True)
    stored = json.loads(path.read_text())
    assert stored["version"] == c.LAYOUT_VERSION and saved["q.a.x"] != (0.0, 0.0)
    assert stored["positions"]["q.a.x"] == list(saved["q.a.x"])
    assert stored["frames"]["a"] == [box.x0, box.y0, box.x1, box.y1]
    grown, grown_frames = c.stable_layout(
        path, [*modules, "q.a.w"], [*edges, ("q.a.w", "q.a.x")], packages, save=False
    )
    assert all(grown[m] == saved[m] for m in modules)  # only the new module is placed
    assert grown_frames == saved_frames
    x, y = grown["q.a.w"]  # inside the frame of its cluster
    assert box.x0 <= x <= box.x1 and box.y0 <= y <= box.y1
    assert "q.a.w" not in json.loads(path.read_text())["positions"]
    c.stable_layout(path, [*modules, "q.a.w"], edges, packages, save=True)
    assert "q.a.w" in json.loads(path.read_text())["positions"]
    # a new cluster cannot fit the frames: the whole map is laid out again
    _, regrown = c.stable_layout(
        path, [*modules, "q.c", "q.c.v"], edges, packages | {"q.c"}, save=False
    )
    assert set(regrown) == {"a", "b", "c", "core"}


def test_removed_nodes_keep_their_file_and_phases() -> None:
    kinds = {"q": "package", "q.a": "module", "q.a.f": "function", "q.a.K": "class"}
    kinds["q.a.K.m"] = "method"
    history = c.PhaseHistory(
        phases=[],
        born={n: "1" for n in kinds},
        changed={},
        modules={"q", "q.a"},
        packages={"q"},
        kinds=kinds,
        last={"q": "5", "q.a": "5", "q.a.f": "3", "q.a.K": "5", "q.a.K.m": "5"},
        after={"q": None, "q.a": None, "q.a.f": "4", "q.a.K": None, "q.a.K.m": None},
    )
    removed = c.removed_nodes(history, {"q", "q.a", "q.a.K"}, {"q"})
    rows = {r.id: r for r in removed}
    assert set(rows) == {"q.a.f", "q.a.K.m"}
    assert rows["q.a.f"].path == "src/q/a.py" and rows["q.a.f"].removed_in_phase == "4"
    assert rows["q.a.K.m"].place == "q.a" and rows["q.a.K.m"].removed_in_phase == "actual"


def test_export_of_the_repository(repo_root: Path) -> None:
    # while a branch with written explanations is unmerged, the export needs it as pending ref;
    # once merged into HEAD (fase13 since the phase 13 close) its explanations are tree ids
    pending: str | None = "fase13"
    known = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", pending], cwd=repo_root, capture_output=True
    )
    merged = subprocess.run(
        ["git", "merge-base", "--is-ancestor", pending, "HEAD"], cwd=repo_root, capture_output=True
    )
    if known.returncode != 0 or merged.returncode == 0:
        pending = None
    result = c.build_code_export(repo_root, repo_root / "docs" / "FASES.yaml", pending)
    export = result.export
    # the saved map only grows at the final export (phase 18): until then, modules added after
    # it get a position here but are never written, and the saved ones never move
    saved = json.loads((repo_root / "docs" / "codigo" / "disposicion.json").read_text())
    if saved.get("version") == c.LAYOUT_VERSION:
        assert not set(result.new_positions) & set(saved["positions"])
        assert {p.id: [p.x, p.y] for p in export.layout if p.id in saved["positions"]} == {
            k: list(v) for k, v in saved["positions"].items() if k in {p.id for p in export.layout}
        }
    else:  # a map of schema 0.1 is not reused: it is written again at the final export
        assert set(result.new_positions) == {p.id for p in export.layout}
    frames = {f.cluster: f for f in export.layout_frames}
    packages = {n.id for n in export.nodes if n.kind == "package"}
    for point in export.layout:
        box = frames[c.cluster_of(point.id, packages)]
        assert box.x0 <= point.x <= box.x1 and box.y0 <= point.y <= box.y1, point.id
    current = {n.id for n in export.nodes}
    assert export.removed_nodes and all(r.id not in current for r in export.removed_nodes)
    # explanations of an unmerged branch wait (checked with --rama-pendiente), never tree ids
    assert not set(result.pending) & {n.id for n in result.export.nodes}
    data = json.loads(export.model_dump_json())
    jsonschema.Draft202012Validator(s.json_schema(s.CodeExport)).validate(data)
    ids = {n.id for n in export.nodes}
    assert "qcclass.formatos.grafo_dag.dag_graph" in ids and "qcclass.cli" in ids
    assert {e.source for e in export.edges} <= ids and {e.target for e in export.edges} <= ids
    assert {p.id for p in export.layout} >= {n.id for n in export.nodes if n.kind == "module"}
    assert "exportar-codigo" in {k.name for k in export.cli_commands}
    totals = export.totals.explanations
    assert totals.fresh + totals.stale + totals.missing == len(export.nodes)
    assert export.phases[0].phases == ["1", "2", "3", "4"]
