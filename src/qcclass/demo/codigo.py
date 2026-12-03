"""The explained code for QTaggerDemo (``codigo.json``, schema 0.1.2; ``qcclass exportar-codigo``).

The package ``src/qcclass/`` is read with :mod:`ast`; no module of it is imported, so the
export never runs the code it describes. What it writes:

* **nodes**: packages (``__init__.py``), modules, classes, module-level functions and methods
  (nested functions are part of the function that holds them). A node is private when its own
  name, or that of the class or module that holds it, starts with ``_`` (``__init__`` and other
  ``__dunder__`` names are public);
* **edges**: imports (module to module), calls and inheritance inside the package. A call is
  resolved by name: a name defined or imported in the module (or imported inside the
  function), an attribute of an imported module or class, or ``self.``/``cls.`` inside a
  method. Calls through variables, callbacks or other objects are not seen, so every call
  edge is marked ``approximate``;
* **CLI commands**: the functions decorated with ``app.command`` in the entry module of
  ``[project.scripts]``, named as Typer names them (the first argument, or the function name
  with ``_`` as ``-``);
* **phases**: the package at the closing commit of each closed phase of
  ``docs/FASES.yaml``, read with ``git ls-tree`` and ``git cat-file`` (no checkout). Phases
  that share a closing commit form one group. A class, function or method is born in the
  first group that has it; a module, with its first class or function (the skeleton of
  phase 1 created empty files); a later group whose hash differs changed it;
* **hashes**: the whole code of functions and methods; the public part (names, signatures
  and base classes, no bodies) of packages, modules and classes;
* **layout**: one position per package or module, kept in ``docs/codigo/disposicion.json``.
  Only the modules that are not there yet are placed (seeded spring layout of the imports
  plus a hub per cluster, around the fixed ones), so the map moves neither between phases
  nor between exports;
* **explanations** from ``docs/codigo/explicaciones.yaml`` (one per node id) and **tours**
  from ``docs/codigo/recorridos.yaml``, checked against the code they were written for (see
  :func:`load_explanations`). An explanation is ``fresh`` when its ``source_hash`` is the
  current one, ``stale`` when the code changed after it was written. Explanations of an
  unmerged branch (``pending_ref``) are checked against that branch and wait for the merge.
"""

import ast
import hashlib
import json
import subprocess
import textwrap
import tomllib
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from qcclass.demo import esquema as s
from qcclass.demo.decisiones import DECISIONS_FILE, parse_decisions, read_decisions
from qcclass.demo.fases import load_phases

PACKAGE = "qcclass"
SOURCE_DIR = Path("src") / PACKAGE
EXPLANATIONS_FILE = Path("docs") / "codigo" / "explicaciones.yaml"
TOURS_FILE = Path("docs") / "codigo" / "recorridos.yaml"
DEFAULT_OUTPUT = Path("exports") / "demo" / "codigo.json"
CORE_CLUSTER = "core"
LINES_KEY = ""  # in the per-blob cache of read_commit: number of lines of the file
LAYOUT_SEED = 42
LAYOUT_FILE = Path("docs") / "codigo" / "disposicion.json"
LAYOUT_RANGE = (0.04, 0.96)
CLUSTER_WEIGHT = 8.0  # pull of the cluster hub against 1.0 per import
HASH_DIGITS = 16
MEMBER_KINDS = ("class", "function", "method")
CALLABLE_KINDS = ("class", "function", "method")
STEPS_RANGE = (3, 6)


# --------------------------------------------------------------------------------------------
# Hashes and names
# --------------------------------------------------------------------------------------------


def normalise(text: str) -> str:
    """Text without trailing spaces, blank lines at either end nor common indentation."""
    lines = [line.rstrip() for line in text.splitlines()]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return textwrap.dedent("\n".join(lines))


def source_hash(text: str) -> str:
    """First 16 hex digits of the SHA-256 of the normalised text."""
    return hashlib.sha256(normalise(text).encode("utf-8")).hexdigest()[:HASH_DIGITS]


def module_id(relative: Path) -> str:
    """Dotted name of a file under ``src/`` (``qcclass/demo/__init__.py`` is ``qcclass.demo``)."""
    parts = list(relative.with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def is_private(name: str) -> bool:
    """A name starting with ``_`` that is not a ``__dunder__``."""
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def cluster_of(node_id: str, packages: set[str]) -> str:
    """Subpackage of a node (``core`` for the package itself and its top-level modules)."""
    parts = node_id.split(".")
    if len(parts) >= 2 and f"{parts[0]}.{parts[1]}" in packages:
        return parts[1]
    return CORE_CLUSTER


# --------------------------------------------------------------------------------------------
# Parsing one file
# --------------------------------------------------------------------------------------------


@dataclass
class ParsedNode:
    """A node read from a file, before edges, phases and explanations."""

    id: str
    kind: str
    name: str
    parent: str | None
    path: str
    line_start: int
    line_end: int
    public: bool
    signature: str | None
    decorators: list[str]
    source: str | None
    source_hash: str
    params: list[str] | None = None
    ast_node: Any = None


@dataclass
class ParsedModule:
    """A file with its nodes and the imports it makes (still unresolved)."""

    id: str
    path: str
    is_package: bool
    lines: int
    tree: ast.Module
    nodes: list[ParsedNode]
    external_imports: list[str] = field(default_factory=list)


def _signature(node: ast.AST) -> str:
    params = getattr(node, "type_params", [])
    generic = f"[{', '.join(ast.unparse(p) for p in params)}]" if params else ""
    if isinstance(node, ast.ClassDef):
        bases = [ast.unparse(b) for b in node.bases] + [ast.unparse(k) for k in node.keywords]
        name = f"class {node.name}{generic}"
        return f"{name}({', '.join(bases)})" if bases else name
    assert isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    text = f"{prefix} {node.name}{generic}({ast.unparse(node.args)})"
    return f"{text} -> {ast.unparse(node.returns)}" if node.returns else text


def _params(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    args = node.args
    names = [a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)]
    if args.vararg:
        names.append(args.vararg.arg)
    if args.kwarg:
        names.append(args.kwarg.arg)
    return [n for n in names if n not in ("self", "cls")]


def _header(node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    """Decorators and signature of a class or function, one per line."""
    return [f"@{ast.unparse(d)}" for d in node.decorator_list] + [_signature(node)]


def _public_names(stmt: ast.stmt) -> list[str]:
    """Public names (with annotation, never the value) assigned by a statement."""
    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
        name = stmt.target.id
        return [] if is_private(name) else [f"{name}: {ast.unparse(stmt.annotation)}"]
    if isinstance(stmt, ast.Assign):
        names = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
        return [n for n in names if not is_private(n)]
    return []


def public_part(node: ast.Module | ast.ClassDef) -> str:
    """The public part of a module or class: names, signatures and base classes, no bodies.

    Module: the public names it assigns, and the decorators and signature of its public
    classes and functions. Class: its decorators and signature, its public attributes (with
    their annotation) and the decorators and signature of its public methods.
    """
    lines = _header(node) if isinstance(node, ast.ClassDef) else []
    for stmt in node.body:
        if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            if not is_private(stmt.name):
                lines.extend(_header(stmt))
        else:
            lines.extend(_public_names(stmt))
    return "\n".join(lines)


def _member(
    node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef,
    kind: str,
    parent: str,
    parent_private: bool,
    path: str,
    lines: list[str],
) -> ParsedNode:
    start = min([node.lineno, *(d.lineno for d in node.decorator_list)])
    end = node.end_lineno or node.lineno
    source = textwrap.dedent("\n".join(line.rstrip() for line in lines[start - 1 : end]))
    return ParsedNode(
        id=f"{parent}.{node.name}",
        kind=kind,
        name=node.name,
        parent=parent,
        path=path,
        line_start=start,
        line_end=end,
        public=not (parent_private or is_private(node.name)),
        signature=_signature(node),
        decorators=[ast.unparse(d) for d in node.decorator_list],
        source=source,
        source_hash=source_hash(public_part(node) if kind == "class" else source),  # type: ignore[arg-type]
        params=None if kind == "class" else _params(node),  # type: ignore[arg-type]
        ast_node=node,
    )


def parse_module(relative: Path, text: str) -> ParsedModule:
    """Nodes of one file (``relative`` is its path under ``src/``)."""
    tree = ast.parse(text, filename=str(relative))
    lines = text.splitlines()
    mid = module_id(relative)
    path = str(Path("src") / relative)
    is_package = relative.name == "__init__.py"
    module_private = any(is_private(part) for part in mid.split("."))
    module = ParsedNode(
        id=mid,
        kind="package" if is_package else "module",
        name=mid.rsplit(".", 1)[-1],
        parent=mid.rsplit(".", 1)[0] if "." in mid else None,
        path=path,
        line_start=1,
        line_end=max(len(lines), 1),
        public=not module_private,
        signature=None,
        decorators=[],
        source=None,
        source_hash=source_hash(public_part(tree)),
    )
    nodes = [module]
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef):
            nodes.append(_member(stmt, "function", mid, module_private, path, lines))
        elif isinstance(stmt, ast.ClassDef):
            cls = _member(stmt, "class", mid, module_private, path, lines)
            nodes.append(cls)
            for item in stmt.body:
                if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef):
                    nodes.append(_member(item, "method", cls.id, not cls.public, path, lines))
    return ParsedModule(mid, path, is_package, len(lines), tree, nodes)


# --------------------------------------------------------------------------------------------
# Name resolution, edges and CLI commands
# --------------------------------------------------------------------------------------------


def _imports(statements: list[ast.stmt], into_functions: bool) -> list[ast.Import | ast.ImportFrom]:
    """Import statements of a scope (``into_functions``: also those in nested functions)."""
    found: list[ast.Import | ast.ImportFrom] = []
    stack: list[ast.AST] = list(statements)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Import | ast.ImportFrom):
            found.append(node)
            continue
        if not into_functions and isinstance(
            node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Lambda
        ):
            continue
        stack.extend(ast.iter_child_nodes(node))
    return found


class Resolver:
    """Resolves names of the package to node ids, without importing anything."""

    def __init__(self, modules: dict[str, ParsedModule]):
        self.modules = modules
        self.nodes = {n.id: n for m in modules.values() for n in m.nodes}
        self.scopes = {
            mid: self._scope(m, _imports(m.tree.body, False)) for mid, m in modules.items()
        }

    def _base(self, module: ParsedModule, level: int) -> str:
        parts = module.id.split(".")
        if not module.is_package:
            parts = parts[:-1]
        return ".".join(parts[: len(parts) - (level - 1)] if level > 1 else parts)

    def _absolute(self, module: ParsedModule, stmt: ast.ImportFrom) -> str:
        if not stmt.level:
            return stmt.module or ""
        base = self._base(module, stmt.level)
        return f"{base}.{stmt.module}" if stmt.module else base

    def _scope(
        self, module: ParsedModule, statements: list[ast.Import | ast.ImportFrom]
    ) -> dict[str, str]:
        """Local name to dotted target (a module, or ``module:name`` for a symbol)."""
        scope: dict[str, str] = {}
        for stmt in statements:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    if alias.asname:
                        scope[alias.asname] = alias.name
                    else:
                        top = alias.name.split(".")[0]
                        scope[top] = top
            else:
                source = self._absolute(module, stmt)
                for alias in stmt.names:
                    if alias.name != "*":
                        scope[alias.asname or alias.name] = f"{source}:{alias.name}"
        for node in module.nodes:
            if node.kind in ("class", "function") and node.parent == module.id:
                scope[node.name] = node.id
        return scope

    def symbol(self, module: str, name: str, depth: int = 0) -> str | None:
        """Node id of ``name`` as seen from ``module`` (following re-exports)."""
        direct = f"{module}.{name}"
        if direct in self.nodes:
            return direct
        if module in self.scopes and depth < 8:
            target = self.scopes[module].get(name)
            if target is not None:
                return self.target(target, depth + 1)
        return None

    def target(self, text: str, depth: int = 0) -> str | None:
        """Node id of a scope target (``a.b`` or ``a.b:name``)."""
        if ":" in text:
            module, name = text.split(":", 1)
            return self.symbol(module, name, depth)
        return text if text in self.nodes else None

    def expression(self, expr: ast.expr, scope: dict[str, str], cls: str | None) -> str | None:
        """Node id of a name or attribute chain, or ``None``."""
        if isinstance(expr, ast.Name):
            if expr.id in scope:
                return self.target(scope[expr.id])
            return None
        if isinstance(expr, ast.Attribute):
            if isinstance(expr.value, ast.Name) and expr.value.id in ("self", "cls") and cls:
                return self.method(cls, expr.attr)
            base = self.expression(expr.value, scope, cls)
            if base is None:
                return None
            kind = self.nodes[base].kind
            if kind in ("package", "module"):
                return self.symbol(base, expr.attr)
            if kind == "class":
                return self.method(base, expr.attr)
        return None

    def method(self, cls: str, name: str, depth: int = 0) -> str | None:
        """``cls.name`` or the same method of a base class of the package."""
        candidate = f"{cls}.{name}"
        if candidate in self.nodes:
            return candidate
        node = self.nodes.get(cls)
        if node is None or depth > 8 or not isinstance(node.ast_node, ast.ClassDef):
            return None
        module = cls.rsplit(".", 1)[0]
        for base in node.ast_node.bases:
            found = self.expression(base, self.scopes.get(module, {}), None)
            if found and self.nodes[found].kind == "class":
                if (hit := self.method(found, name, depth + 1)) is not None:
                    return hit
        return None

    def module_of(self, node_id: str) -> str:
        """The package or module that holds a node."""
        while self.nodes[node_id].kind not in ("package", "module"):
            node_id = self.nodes[node_id].parent  # type: ignore[assignment]
        return node_id


def _owner_spans(module: ParsedModule) -> list[tuple[int, int, str, str | None]]:
    """(first line, last line, node id, class id) of each class, function and method, the
    innermost first."""
    spans = []
    for node in module.nodes:
        if node.kind in MEMBER_KINDS:
            cls = {"method": node.parent, "class": node.id}.get(node.kind)
            spans.append((node.ast_node.lineno, node.line_end, node.id, cls))
    return sorted(spans, key=lambda span: span[1] - span[0])


def edges_of(modules: dict[str, ParsedModule], resolver: Resolver) -> list[s.CodeEdge]:
    """Import, call and inheritance edges inside the package."""
    found: set[tuple[str, str, str]] = set()
    for mid, module in modules.items():
        for stmt in _imports(module.tree.body, True):
            names: list[str] = []
            if isinstance(stmt, ast.Import):
                names = [alias.name for alias in stmt.names]
            else:
                source = resolver._absolute(module, stmt)
                names = [f"{source}:{alias.name}" for alias in stmt.names] or [source]
                names.append(source)
            for name in names:
                target = resolver.target(name) or _longest_module(name.split(":")[0], resolver)
                if target is not None:
                    target_module = resolver.module_of(target)
                    if target_module != mid:
                        found.add((mid, target_module, "import"))
        spans = _owner_spans(module)
        module_scope = resolver.scopes[mid]
        local_scopes: dict[str, dict[str, str]] = {}
        for node in module.nodes:
            if node.kind in ("function", "method"):
                local = resolver._scope(module, _imports(node.ast_node.body, True))
                local_scopes[node.id] = {**module_scope, **local}
        for call in ast.walk(module.tree):
            if not isinstance(call, ast.Call):
                continue
            owner, cls = mid, None
            for first, last, node_id, node_cls in spans:
                if first <= call.lineno <= last:
                    owner, cls = node_id, node_cls
                    break
            scope = local_scopes.get(_function_owner(owner, resolver), module_scope)
            target = resolver.expression(call.func, scope, cls)
            if target is not None and resolver.nodes[target].kind in CALLABLE_KINDS:
                if target != owner:
                    found.add((owner, target, "call"))
        for node in module.nodes:
            if node.kind == "class":
                for base in node.ast_node.bases:
                    target = resolver.expression(base, module_scope, None)
                    if target is not None and resolver.nodes[target].kind == "class":
                        found.add((node.id, target, "inherits"))
    order = {"import": 0, "call": 1, "inherits": 2}
    return [
        s.CodeEdge(source=a, target=b, kind=k, approximate=k == "call")  # type: ignore[arg-type]
        for a, b, k in sorted(found, key=lambda e: (order[e[2]], e[0], e[1]))
    ]


def _function_owner(owner: str, resolver: Resolver) -> str:
    """The function or method whose local imports apply to a call made by ``owner``."""
    node = resolver.nodes.get(owner)
    return owner if node is not None and node.kind in ("function", "method") else ""


def _longest_module(name: str, resolver: Resolver) -> str | None:
    """The longest prefix of a dotted name that is a package or module of the package."""
    parts = name.split(".")
    while parts:
        candidate = ".".join(parts)
        if candidate in resolver.nodes and resolver.nodes[candidate].kind in ("package", "module"):
            return candidate
        parts.pop()
    return None


def external_imports(module: ParsedModule) -> list[str]:
    """Top-level names of the libraries a module imports (absolute imports outside the package)."""
    names: set[str] = set()
    for stmt in _imports(module.tree.body, True):
        if isinstance(stmt, ast.Import):
            names.update(alias.name.split(".")[0] for alias in stmt.names)
        elif not stmt.level and stmt.module:
            names.add(stmt.module.split(".")[0])
    names.discard(module.id.split(".")[0])  # the package itself
    return sorted(names)


def entry_module(root: Path) -> tuple[str, str]:
    """Module and Typer object of the ``qcclass`` script of ``pyproject.toml``."""
    data = tomllib.loads((Path(root) / "pyproject.toml").read_text(encoding="utf-8"))
    module, obj = data["project"]["scripts"][PACKAGE].split(":")
    return module, obj


def cli_commands(module: ParsedModule, app: str) -> list[s.CliCommand]:
    """Functions decorated with ``<app>.command(...)``, with the name Typer gives them."""
    commands = []
    for node in module.nodes:
        if node.kind != "function":
            continue
        for decorator in node.ast_node.decorator_list:
            if not (
                isinstance(decorator, ast.Call)
                and isinstance(decorator.func, ast.Attribute)
                and decorator.func.attr == "command"
                and isinstance(decorator.func.value, ast.Name)
                and decorator.func.value.id == app
            ):
                continue
            name = node.name.lower().replace("_", "-")
            if decorator.args and isinstance(decorator.args[0], ast.Constant):
                name = str(decorator.args[0].value)
            for keyword in decorator.keywords:
                if keyword.arg == "name" and isinstance(keyword.value, ast.Constant):
                    name = str(keyword.value.value)
            doc = ast.get_docstring(node.ast_node)
            commands.append(
                s.CliCommand(
                    name=name,
                    function=node.id,
                    help=" ".join(doc.split("\n\n")[0].split()) if doc else None,
                )
            )
    return sorted(commands, key=lambda c: c.name)


# --------------------------------------------------------------------------------------------
# Reading the package: working tree and closing commits
# --------------------------------------------------------------------------------------------


def read_tree(root: Path) -> dict[str, ParsedModule]:
    """Every ``.py`` file of ``src/qcclass/`` in the working tree."""
    base = Path(root) / "src"
    modules = {}
    for path in sorted((Path(root) / SOURCE_DIR).rglob("*.py")):
        parsed = parse_module(path.relative_to(base), path.read_text(encoding="utf-8"))
        modules[parsed.id] = parsed
    return modules


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True, check=True
    ).stdout


def _blobs(root: Path, ref: str) -> list[tuple[str, str]]:
    """(blob sha, path) of the ``.py`` files of the package at ``ref``."""
    listing = _git(root, "ls-tree", "-r", ref, "--", f"{SOURCE_DIR.as_posix()}/")
    blobs = []
    for line in listing.splitlines():
        meta, path = line.split("\t", 1)
        if path.endswith(".py"):
            blobs.append((meta.split()[2], path))
    return blobs


def _contents(root: Path, shas: list[str]) -> dict[str, str]:
    """Text of each blob (one ``git cat-file --batch``)."""
    if not shas:
        return {}
    out = subprocess.run(
        ["git", "cat-file", "--batch"],
        cwd=root,
        input=("\n".join(shas) + "\n").encode(),
        capture_output=True,
        check=True,
    ).stdout
    position = 0
    contents: dict[str, str] = {}
    for _ in shas:
        header_end = out.index(b"\n", position)
        sha, _type, size = out[position:header_end].decode().split()
        start = header_end + 1
        contents[sha] = out[start : start + int(size)].decode("utf-8")
        position = start + int(size) + 1
    return contents


def read_ref(root: Path, ref: str) -> dict[str, ParsedModule]:
    """Every ``.py`` file of the package at a git ref (``git cat-file``, no checkout)."""
    blobs = _blobs(root, ref)
    contents = _contents(root, [sha for sha, _ in blobs])
    modules = {}
    for sha, path in blobs:
        parsed = parse_module(Path(path).relative_to("src"), contents[sha])
        modules[parsed.id] = parsed
    return modules


@dataclass(frozen=True)
class Snapshot:
    """The package at one commit: node id to (hash, kind), and its number of lines."""

    nodes: dict[str, tuple[str, str]]
    lines: int


def read_commit(root: Path, commit: str, cache: dict[str, Snapshot]) -> Snapshot:
    """The package at ``commit``. ``cache`` keeps one snapshot per blob, so a file that does
    not change between commits is parsed once."""
    blobs = _blobs(root, commit)
    missing = [sha for sha, _ in blobs if sha not in cache]
    paths = dict(blobs)
    for sha, text in _contents(root, missing).items():
        parsed = parse_module(Path(paths[sha]).relative_to("src"), text)
        cache[sha] = Snapshot({n.id: (n.source_hash, n.kind) for n in parsed.nodes}, parsed.lines)
    nodes: dict[str, tuple[str, str]] = {}
    for sha, _ in blobs:
        nodes.update(cache[sha].nodes)
    return Snapshot(nodes, sum(cache[sha].lines for sha, _ in blobs))


@dataclass
class PhaseHistory:
    """The code of every closed phase and, per node, its birth and changes."""

    phases: list[s.PhaseCode]
    born: dict[str, str]
    changed: dict[str, list[str]]
    modules: set[str]  # packages and modules of any closed phase
    packages: set[str]


def _file_of(node_id: str, kinds: dict[str, str]) -> str:
    """The package or module that holds a class, function or method."""
    while kinds.get(node_id) not in ("package", "module"):
        node_id = node_id.rsplit(".", 1)[0]
    return node_id


def phase_history(root: Path, phases: list[tuple[str, str]]) -> PhaseHistory:
    """The package at each closing commit (``phases``: (phase id, commit) of the closed
    phases, in order); every commit must descend from the previous one.

    Phases that share a closing commit form one group (one ``PhaseCode``),
    named by its first phase in ``born_phase`` and ``changed_in_phases``. A class, function or
    method is born in the first group that has it. A module is born in the first group that
    has one of its classes or functions (the skeleton of phase 1 created empty files), a
    package in the first group that has a class or function anywhere inside it, and a file
    that never had any, in the first group that has the file. A node changes in a later group
    whose hash differs from the previous group.
    """
    groups: list[tuple[list[str], str]] = []
    for phase, commit in phases:
        full = _git(root, "rev-parse", f"{commit}^{{commit}}").strip()
        if groups and groups[-1][1] == full:
            groups[-1][0].append(phase)
            continue
        if groups:
            ancestor = subprocess.run(
                ["git", "merge-base", "--is-ancestor", groups[-1][1], full], cwd=root
            ).returncode
            if ancestor != 0:
                raise ValueError(f"phase {phase}: {commit} does not follow the previous phase")
        groups.append(([phase], full))

    cache: dict[str, Snapshot] = {}
    snapshots = [read_commit(root, commit, cache) for _, commit in groups]
    names = [ids[0] for ids, _ in groups]
    kinds = {n: kind for snap in snapshots for n, (_, kind) in snap.nodes.items()}
    first = {}
    for index, snap in enumerate(snapshots):
        for node in snap.nodes:
            first.setdefault(node, index)
    born = {n: i for n, i in first.items() if kinds[n] in MEMBER_KINDS}
    for node, kind in kinds.items():
        if kind in ("package", "module"):
            inside = [
                i
                for member, i in born.items()
                if kinds[member] in ("class", "function")
                and (
                    member.startswith(node + ".")
                    if kind == "package"
                    else _file_of(member, kinds) == node
                )
            ]
            born[node] = min(inside) if inside else first[node]

    rows: list[s.PhaseCode] = []
    changed: dict[str, list[str]] = {}
    previous: dict[str, tuple[str, str]] = {}
    for index, ((ids, commit), snap) in enumerate(zip(groups, snapshots, strict=True)):
        present = {n for n in snap.nodes if born[n] <= index}
        diff = sorted(
            n
            for n in present
            if born[n] < index and n in previous and previous[n][0] != snap.nodes[n][0]
        )
        for node in diff:
            changed.setdefault(node, []).append(names[index])
        before = {n for n in previous if born[n] < index}
        rows.append(
            s.PhaseCode(
                phases=ids,
                commit=commit[:7],
                nodes=len(present),
                lines=snap.lines,
                added=sorted(n for n in present if born[n] == index),
                changed=diff,
                removed=sorted(before - set(snap.nodes)),
            )
        )
        previous = snap.nodes
    modules = {n for n, kind in kinds.items() if kind in ("package", "module")}
    packages = {n for n, kind in kinds.items() if kind == "package"}
    return PhaseHistory(rows, {n: names[i] for n, i in born.items()}, changed, modules, packages)


# --------------------------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------------------------


def _graph(modules: list[str], edges: list[tuple[str, str]], packages: set[str]) -> Any:
    """Modules (no packages) with their imports (weight 1) and a hub per cluster."""
    import networkx as nx

    files = sorted(m for m in modules if m not in packages)
    graph = nx.Graph()
    graph.add_nodes_from(files)
    for a, b in sorted(edges):
        if a in graph and b in graph and a != b:
            graph.add_edge(a, b, weight=1.0)
    for module in files:
        graph.add_edge(module, f"cluster:{cluster_of(module, packages)}", weight=CLUSTER_WEIGHT)
    return graph


def _centre(points: dict[str, Any], packages: set[str], package: str) -> Any:
    import numpy as np

    cluster = cluster_of(package, packages)
    members = [
        p for m, p in points.items() if m not in packages and cluster_of(m, packages) == cluster
    ]
    return np.mean(members, axis=0) if members else np.full(2, 0.5)


def _clip(value: float) -> float:
    return round(min(max(float(value), LAYOUT_RANGE[0]), LAYOUT_RANGE[1]), 4)


def layout(
    modules: list[str],
    edges: list[tuple[str, str]],
    packages: set[str],
    fixed: dict[str, tuple[float, float]] | None = None,
    seed: int = LAYOUT_SEED,
) -> dict[str, tuple[float, float]]:
    """Positions of the modules in ``[0.04, 0.96]``: a seeded spring layout of the imports
    plus a hub per cluster, so the modules of a subpackage stay together; each package sits
    at the centre of the modules of its cluster (``qcclass`` at that of ``core``).

    ``fixed``: positions already decided, kept as they are; only the other modules are placed
    (each new one starts at the centre of its cluster). Without any, the layout is scaled to
    fill the square.
    """
    import networkx as nx
    import numpy as np

    fixed = {m: p for m, p in (fixed or {}).items() if m in modules}
    graph = _graph(modules, edges, packages)
    files = [m for m in modules if m not in packages]
    if not fixed:
        positions = nx.spring_layout(graph, seed=seed, weight="weight", iterations=500)
        raw = {m: positions[m] for m in files}
        low = np.min(list(raw.values()), axis=0)
        high = np.max(list(raw.values()), axis=0)
        span = np.where(high - low > 0, high - low, 1.0)
        points = {m: LAYOUT_RANGE[0] + 0.92 * (p - low) / span for m, p in raw.items()}
    else:
        start = {m: np.asarray(p, dtype=float) for m, p in fixed.items()}
        for hub in (n for n in graph if str(n).startswith("cluster:")):
            members = [start[m] for m in graph.neighbors(hub) if m in start]
            start[hub] = np.mean(members, axis=0) if members else np.full(2, 0.5)
        for module in files:
            if module not in start:
                start[module] = start[f"cluster:{cluster_of(module, packages)}"]
        anchored = [m for m in files if m in fixed]
        positions = (
            nx.spring_layout(
                graph, pos=start, fixed=anchored, seed=seed, weight="weight", iterations=500
            )
            if anchored and len(anchored) < len(files)
            else start
        )
        points = {m: (fixed[m] if m in fixed else positions[m]) for m in files}
    for package in sorted(m for m in modules if m in packages):
        points[package] = fixed[package] if package in fixed else _centre(points, packages, package)
    return {m: (_clip(p[0]), _clip(p[1])) for m, p in sorted(points.items())}


def stable_layout(
    path: Path,
    modules: list[str],
    edges: list[tuple[str, str]],
    packages: set[str],
    save: bool,
) -> dict[str, tuple[float, float]]:
    """Positions kept in ``path`` (``docs/codigo/disposicion.json``) plus the new modules,
    placed around them; with ``save``, the new positions are added to the file."""
    data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    kept = {m: (float(x), float(y)) for m, (x, y) in data.get("positions", {}).items()}
    points = layout(modules, edges, packages, fixed=kept)
    if save and set(points) - set(kept):
        merged = {**kept, **points}
        text = json.dumps(
            {"seed": LAYOUT_SEED, "positions": {m: list(merged[m]) for m in sorted(merged)}},
            indent=1,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
    return points


# --------------------------------------------------------------------------------------------
# Explanations and tours
# --------------------------------------------------------------------------------------------


def _read_yaml(path: Path, empty: Any) -> Any:
    if not path.is_file():
        return empty
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return empty if data is None else data


@dataclass(frozen=True)
class CodeVersion:
    """The nodes of a version of the package and the number of decisions of its log."""

    name: str
    nodes: dict[str, ParsedNode]
    decisions: int


@dataclass
class Explanations:
    """Explanations read from the YAML file.

    ``by_node``: those of nodes of the working tree. ``pending``: those of nodes that only
    exist in the pending ref (they enter ``codigo.json`` when the ref is merged).
    ``on_pending``: ids of the working tree whose explanation matches the pending ref (stale
    here, fresh after the merge).
    """

    by_node: dict[str, Any]
    pending: list[str]
    on_pending: list[str]


def _model_for(node: ParsedNode | None, fields: dict[str, Any]) -> Any:
    if node is None:
        if "summary" in fields:
            return s.ModuleExplanation(**fields)
        return s.MemberExplanation(**fields) if "why" in fields else s.PrivateExplanation(**fields)
    if node.kind in ("package", "module"):
        return s.ModuleExplanation(**fields)
    return s.MemberExplanation(**fields) if node.public else s.PrivateExplanation(**fields)


def _check(node_id: str, node: ParsedNode, explanation: Any, decisions: int, where: str) -> None:
    """Checks of an explanation against the code it was written for."""
    import re

    if not isinstance(explanation, s.MemberExplanation):
        return
    source_lines = len((node.source or "").splitlines())
    for key in explanation.key_lines:
        if key.line > source_lines:
            raise ValueError(f"{node_id}: key line {key.line} beyond {source_lines} lines{where}")
    for decision in explanation.decision_ids:
        if not 1 <= decision <= decisions:
            raise ValueError(f"{node_id}: no decision {decision}{where}")
    for target in explanation.see_also:
        if not re.match(s.SEE_ALSO_PATTERN, target):
            raise ValueError(f"{node_id}: see_also '{target}' is not scene:N nor page:/…")
    if node.kind in ("function", "method"):
        low, high = STEPS_RANGE
        if not low <= len(explanation.steps) <= high:
            raise ValueError(f"{node_id}: {len(explanation.steps)} steps, not {low}-{high}")
        names = [i.name for i in explanation.inputs]
        if sorted(names) != sorted(node.params or []):
            raise ValueError(f"{node_id}: inputs {names}, parameters {node.params}{where}")


def load_explanations(
    root: Path,
    nodes: dict[str, ParsedNode],
    decisions: int,
    pending: CodeVersion | None = None,
) -> Explanations:
    """Explanations of ``docs/codigo/explicaciones.yaml``, checked against the code.

    An explanation is checked against the version of the code whose hash it carries: the
    working tree, or the ``pending`` ref (a branch not merged yet: its explanations are
    written for the code they will have after the merge). The kind of explanation must fit
    the node; for a public class, function or method, the key lines must exist, the decisions
    be in the log of that version and ``see_also`` name a scene or a page; for a function or
    method, there must be 3 to 6 steps and the inputs must be its parameters. A stale
    explanation is only checked against the schema.

    Raises:
        ValueError: if an explanation does not fit, or names a node that exists neither in
            the working tree nor in the pending ref.
    """
    raw = _read_yaml(Path(root) / EXPLANATIONS_FILE, {})
    result = Explanations({}, [], [])
    for node_id, fields in raw.items():
        node = nodes.get(node_id)
        other = pending.nodes.get(node_id) if pending else None
        if node is None and other is None:
            where = f" nor of {pending.name}" if pending else ""
            raise ValueError(f"{EXPLANATIONS_FILE}: {node_id} is not a node of the package{where}")
        explanation = _model_for(node if node is not None else other, fields)
        if node is not None and explanation.source_hash == node.source_hash:
            _check(node_id, node, explanation, decisions, "")
        elif other is not None and explanation.source_hash == other.source_hash:
            assert pending is not None
            _check(node_id, other, explanation, pending.decisions, f" (on {pending.name})")
            if node is not None:
                result.on_pending.append(node_id)
        if node is None:
            result.pending.append(node_id)
        else:
            result.by_node[node_id] = explanation
    return result


def load_tours(root: Path, nodes: dict[str, ParsedNode]) -> list[s.Tour]:
    """Tours of ``docs/codigo/recorridos.yaml``; every stop must be a node.

    Raises:
        ValueError: if a stop is not a node or two tours share an id.
    """
    tours = [s.Tour(**t) for t in _read_yaml(Path(root) / TOURS_FILE, [])]
    ids = [t.id for t in tours]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{TOURS_FILE}: repeated tour ids {ids}")
    for tour in tours:
        for stop in tour.stops:
            if stop.node not in nodes:
                raise ValueError(f"{TOURS_FILE}: tour {tour.id}, {stop.node} is not a node")
    return tours


def status(node: ParsedNode, explanation: Any) -> str:
    """``fresh``, ``stale`` or ``missing``."""
    if explanation is None:
        return "missing"
    return "fresh" if explanation.source_hash == node.source_hash else "stale"


# --------------------------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------------------------


def _totals(nodes: list[s.CodeNode], edges: list[s.CodeEdge], commands: int) -> s.CodeTotals:
    def count(items: list[s.CodeNode]) -> s.ExplanationTotals:
        states = [n.explanation_status for n in items]
        return s.ExplanationTotals(**{state: states.count(state) for state in s.EXPLANATION_STATES})

    kinds = [k for k in s.CODE_NODE_KINDS if any(n.kind == k for n in nodes)]
    return s.CodeTotals(
        nodes={k: sum(n.kind == k for n in nodes) for k in kinds},
        public=sum(n.public for n in nodes if n.kind in MEMBER_KINDS),
        private=sum(not n.public for n in nodes if n.kind in MEMBER_KINDS),
        lines=sum(n.lines for n in nodes if n.kind in ("package", "module")),
        edges={k: sum(e.kind == k for e in edges) for k in ("import", "call", "inherits")},
        cli_commands=commands,
        explanations=count(nodes),
        explanations_by_kind={k: count([n for n in nodes if n.kind == k]) for k in kinds},
    )


def _git_state(root: Path) -> tuple[str, bool]:
    try:
        commit = _git(root, "rev-parse", "HEAD").strip()
        dirty = bool(_git(root, "status", "--porcelain", "--untracked-files=no").strip())
    except (OSError, subprocess.CalledProcessError):
        return "", False
    return commit, dirty


@dataclass
class CodeExportResult:
    """``codigo.json`` and what the export found about pending explanations."""

    export: s.CodeExport
    pending: list[str]
    on_pending: list[str]
    new_positions: list[str]


def build_code_export(
    root: Path,
    phases_file: Path,
    pending_ref: str | None = None,
    save_layout: bool = False,
) -> CodeExportResult:
    """The whole ``codigo.json`` (see the module docstring).

    ``pending_ref``: a branch not merged yet whose explanations are already written (checked
    against that branch). ``save_layout``: add the positions of new modules to
    ``docs/codigo/disposicion.json``.
    """
    root = Path(root)
    modules = read_tree(root)
    resolver = Resolver(modules)
    edges = edges_of(modules, resolver)
    entry, app = entry_module(root)
    commands = cli_commands(modules[entry], app)

    closed = [
        (e.info.id, e.info.closing_commit)
        for e in load_phases(phases_file, root)
        if e.info.status == "closed" and e.info.closing_commit
    ]
    history = phase_history(root, closed)  # type: ignore[arg-type]

    pending = None
    if pending_ref:
        ref_modules = read_ref(root, pending_ref)
        log = _git(root, "show", f"{pending_ref}:{DECISIONS_FILE.as_posix()}")
        pending = CodeVersion(
            pending_ref,
            {n.id: n for m in ref_modules.values() for n in m.nodes},
            len(parse_decisions(log)),
        )
    explanations = load_explanations(root, resolver.nodes, len(read_decisions(root)), pending)
    tours = load_tours(root, resolver.nodes)

    packages = {mid for mid, m in modules.items() if m.is_package} | history.packages
    past_modules = history.modules - set(modules)
    import_pairs = [(e.source, e.target) for e in edges if e.kind == "import"]
    import_pairs += [(m, m.rsplit(".", 1)[0]) for m in past_modules]  # near their package
    layout_path = root / LAYOUT_FILE
    kept = (
        set(json.loads(layout_path.read_text(encoding="utf-8")).get("positions", {}))
        if layout_path.is_file()
        else set()
    )
    points = stable_layout(
        layout_path, sorted(set(modules) | past_modules), import_pairs, packages, save_layout
    )

    nodes = []
    for module in modules.values():
        externals = external_imports(module)
        for parsed in module.nodes:
            explanation = explanations.by_node.get(parsed.id)
            is_file = parsed.kind in ("package", "module")
            nodes.append(
                s.CodeNode(
                    id=parsed.id,
                    kind=parsed.kind,  # type: ignore[arg-type]
                    name=parsed.name,
                    parent=parsed.parent,
                    cluster=cluster_of(parsed.id, packages),
                    path=parsed.path,
                    line_start=parsed.line_start,
                    line_end=parsed.line_end,
                    lines=module.lines if is_file else parsed.line_end - parsed.line_start + 1,
                    public=parsed.public,
                    signature=parsed.signature,
                    decorators=parsed.decorators,
                    source=parsed.source,
                    source_hash=parsed.source_hash,
                    external_imports=externals if is_file else [],
                    born_phase=history.born.get(parsed.id),
                    changed_in_phases=history.changed.get(parsed.id, []),
                    explanation_status=status(parsed, explanation),  # type: ignore[arg-type]
                    explanation=explanation,
                )
            )
    commit, dirty = _git_state(root)
    export = s.CodeExport(
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        qcclass_commit=commit,
        code_dirty=dirty,
        package=PACKAGE,
        layout_seed=LAYOUT_SEED,
        totals=_totals(nodes, edges, len(commands)),
        nodes=nodes,
        edges=edges,
        cli_commands=commands,
        phases=history.phases,
        layout=[s.LayoutPoint(id=m, x=x, y=y) for m, (x, y) in points.items()],
        tours=tours,
    )
    return CodeExportResult(
        export, explanations.pending, explanations.on_pending, sorted(set(points) - kept)
    )


def write_code_export(export: s.CodeExport, output: Path) -> Path:
    """Write ``codigo.json`` (UTF-8, indented) and return its path."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(export.model_dump_json(indent=1) + "\n", encoding="utf-8")
    return output


__all__ = [
    "DEFAULT_OUTPUT",
    "EXPLANATIONS_FILE",
    "TOURS_FILE",
    "LAYOUT_FILE",
    "build_code_export",
    "read_ref",
    "stable_layout",
    "cli_commands",
    "edges_of",
    "layout",
    "load_explanations",
    "load_tours",
    "normalise",
    "parse_module",
    "phase_history",
    "read_tree",
    "source_hash",
    "write_code_export",
]
