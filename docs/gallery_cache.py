"""Rerun a gallery example only when code it actually ran has changed.

sphinx-gallery skips an example whose own source is unchanged, whatever happened to the
package it calls. This module fills that gap:

- while an example runs, ``trace`` records the package functions it executes and the data
  files it opens, and saves their hashes next to its plots, as ``plot_*.py.deps.json``;
- before the gallery is built, ``refresh`` compares those hashes with the current source
  and makes sphinx-gallery rerun the examples whose dependencies changed.

Hashes ignore comments, docstrings and formatting. Constants, classes, import-time code
and re-exports are not visible to the tracer, so they are followed statically from the
names that the executed functions and the example use. So are numba-compiled functions,
which run as machine code. numba's own disk cache misses edits to a function's callees in
other files, so a kit that uses it calls ``use_numba_cache`` in conf.py.

For a cached Sphinx environment to survive a fresh checkout, ``save_mtimes`` records the
modification time of every source it read, and ``python gallery_cache.py restore-mtimes
<doctrees>`` gives it back to the files whose content is still the same.

A kit whose pages draw figures with ``.. plot::`` also connects ``refresh_figures``, since
matplotlib redraws those only when the page itself changes.

Only PACKAGE is specific to this repository.
"""

from __future__ import annotations

import ast
import contextlib
import functools
import hashlib
import importlib
import itertools
import json
import os
import re
import shutil
import sys
import textwrap
from collections.abc import Callable, Iterable, Iterator
from importlib import metadata
from pathlib import Path

PACKAGE = "tbkit"
ROOT = Path(__file__).resolve().parents[1]
SIDECAR = ".deps.json"
MTIMES = "source-mtimes.json"

_FUNCTION = (ast.FunctionDef, ast.AsyncFunctionDef)
_COMPILERS = {"jit", "njit", "vectorize", "guvectorize", "cfunc", "stencil", "jitclass"}
_COMPOUND = (ast.If, ast.For, ast.While, ast.With, ast.Try)

# A piece of the package: (file, name). The name is a top-level binding, "Class.method",
# "import <name>" for a re-export, or "<module>" for statements that bind nothing.
Unit = tuple[str, str]


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


# --- Static view of the source -----------------------------------------------------------


def _is_docstring(node: ast.stmt) -> bool:
    return isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)


def _without_docstrings(tree: ast.AST) -> ast.AST:
    for node in ast.walk(tree):
        if isinstance(node, (*_FUNCTION, ast.ClassDef, ast.Module)):
            node.body = [n for n in node.body if not _is_docstring(n)]
    return tree


def _compiles(function: ast.expr) -> bool:
    """Whether a decorator or a called function is one of numba's compilers."""
    if isinstance(function, ast.Call):
        function = function.func
    return getattr(function, "id", getattr(function, "attr", None)) in _COMPILERS


def _is_compiled(nodes: Iterable[ast.stmt]) -> bool:
    return any(_compiles(d) for n in nodes for d in getattr(n, "decorator_list", []))


class _Names(ast.NodeVisitor):
    """Names a piece of code uses, those it calls, and its own local imports."""

    def __init__(self) -> None:
        self.used: set[str] = set()
        self.called: set[str] = set()
        self.compiled: set[str] = set()
        self.imports: list[ast.Import | ast.ImportFrom] = []

    def _call(self, node: ast.expr) -> None:
        for n in ast.walk(node):
            if isinstance(n, ast.Name):
                self.called.add(n.id)
            elif isinstance(n, ast.Attribute):
                self.called.add(n.attr)

    def visit_Name(self, node: ast.Name) -> None:
        self.used.add(node.id)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.used.add(node.attr)
        self.visit(node.value)

    def visit_Call(self, node: ast.Call) -> None:
        self._call(node.func)
        if _compiles(node.func):  # njit(f): f will run unseen
            self.compiled |= {
                n.id for a in node.args for n in ast.walk(a) if isinstance(n, ast.Name)
            }
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        self.imports.append(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self.imports.append(node)

    def _definition(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> None:
        for decorator in node.decorator_list:
            self._call(decorator)
        self.generic_visit(node)

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _definition

    # Annotations are never evaluated here, so they are not dependencies.
    def visit_arg(self, node: ast.arg) -> None:
        pass

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.visit(node.target)
        if node.value is not None:
            self.visit(node.value)


def _names(nodes: Iterable[ast.AST]) -> _Names:
    names = _Names()
    for node in nodes:
        if isinstance(node, _FUNCTION):
            node = ast.copy_location(
                type(node)(**{**dict(ast.iter_fields(node)), "returns": None}), node
            )
        names.visit(node)
    return names


class _Module:
    """The top-level bindings of one source file."""

    def __init__(self, source: str, name: str, is_package: bool) -> None:
        self.package = name if is_package else name.rpartition(".")[0]
        self.defs: dict[str, list[ast.stmt]] = {}
        self.methods: dict[str, dict[str, list[ast.stmt]]] = {}
        self.imports: dict[str, list[tuple[str, str | None]]] = {}
        self.stars: list[str] = []
        self.effects: list[ast.stmt] = []
        self.ranges: list[tuple[int, int, str]] = []
        for node in _without_docstrings(ast.parse(source)).body:  # type: ignore[attr-defined]
            self._bind(node)

    def _bind(self, node: ast.stmt) -> None:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            self.add_import(node, self.imports)
            return
        if isinstance(node, (*_FUNCTION, ast.ClassDef)):
            bound = {node.name}
        else:
            stored = (n for n in ast.walk(node) if isinstance(n, ast.Name))
            bound = {n.id for n in stored if isinstance(n.ctx, ast.Store)}
            if isinstance(node, _COMPOUND):
                for n in ast.walk(node):
                    if isinstance(n, (ast.Import, ast.ImportFrom)):
                        self.add_import(n, self.imports)
                    elif isinstance(n, (*_FUNCTION, ast.ClassDef)):
                        bound.add(n.name)
            if not bound or isinstance(node, _COMPOUND):
                self.effects.append(node)
        self._range(node, min(bound, default="<module>"))
        if isinstance(node, ast.ClassDef):
            methods = self.methods.setdefault(node.name, {})
            for n in node.body:
                if isinstance(n, _FUNCTION):
                    methods.setdefault(n.name, []).append(n)
                    self._range(n, f"{node.name}.{n.name}")
        for name in bound:
            self.defs.setdefault(name, []).append(node)

    def _range(self, node: ast.stmt, name: str) -> None:
        first = min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", []))])
        self.ranges.append((first, node.end_lineno or first, name))

    def add_import(
        self,
        node: ast.Import | ast.ImportFrom,
        into: dict[str, list[tuple[str, str | None]]],
    ) -> None:
        if isinstance(node, ast.Import):
            for a in node.names:
                target = a.name if a.asname else a.name.partition(".")[0]
                into.setdefault(a.asname or target, []).append((target, None))
            return
        base = node.module or ""
        if node.level:
            parent = self.package.split(".")
            parent = parent[: len(parent) - node.level + 1]
            base = ".".join([*parent, *([base] if base else [])])
        for a in node.names:
            if a.name == "*":
                self.stars.append(base)
            else:
                into.setdefault(a.asname or a.name, []).append((base, a.name))

    def unit_at(self, line: int) -> str | None:
        """The innermost unit that contains ``line``."""
        inside = [r for r in self.ranges if r[0] <= line <= r[1]]
        return min(inside, key=lambda r: r[1] - r[0])[2] if inside else None


class Source:
    """The package as it is on disk now: what each unit hashes to and depends on."""

    def __init__(self, root: Path = ROOT, package: str = PACKAGE) -> None:
        self.root = root
        self.package = package
        self.modules: dict[str, _Module] = {}
        self.files: dict[str, str] = {}
        for path in sorted((root / package).rglob("*.py")):
            rel = path.relative_to(root)
            if "tests" in rel.parts:
                continue
            is_package = path.name == "__init__.py"
            name = ".".join(rel.parent.parts if is_package else rel.with_suffix("").parts)
            self.modules[name] = _Module(path.read_text(encoding="utf-8"), name, is_package)
            self.files[name] = rel.as_posix()
        self._by_file = {file: name for name, file in self.files.items()}
        self._hashes: dict[Unit, str] = {}
        self._edges: dict[tuple[Unit, bool], frozenset[tuple[Unit, bool]]] = {}

    def unit_at(self, file: str, line: int) -> Unit | None:
        module = self._by_file.get(file)
        name = self.modules[module].unit_at(line) if module else None
        return (file, name) if name else None

    def _nodes(self, unit: Unit) -> list[ast.stmt]:
        module = self.modules.get(self._by_file.get(unit[0], ""))
        if module is None:
            return []
        if unit[1] == "<module>":
            return module.effects
        owner, _, method = unit[1].rpartition(".")
        if owner:
            return module.methods.get(owner, {}).get(method, [])
        # A class without its method bodies: those count only when they run.
        return [_skeleton(n) for n in module.defs.get(unit[1], [])]

    def hash(self, unit: Unit) -> str:
        if unit not in self._hashes:
            file, name = unit
            if name.startswith("import "):
                module = self.modules.get(self._by_file.get(file, ""))
                text = str(module.imports.get(name[7:])) if module else ""
            else:
                text = "\n".join(ast.dump(n) for n in self._nodes(unit))
            self._hashes[unit] = _digest(text.encode())
        return self._hashes[unit]

    def _follow(
        self, module: str, name: str, names: _Names, run: bool, seen: set[tuple[str, str]]
    ) -> Iterator[tuple[Unit, bool]]:
        """Units that ``name`` stands for in ``module``.

        ``run`` says that the code using it ran unseen by the tracer, at import time or
        compiled, so the functions it calls are dependencies too. Compiled functions
        always are.
        """
        if (module, name) in seen:
            return
        seen.add((module, name))
        source, file = self.modules[module], self.files[module]
        if name in source.defs:
            if not all(isinstance(n, _FUNCTION) for n in source.defs[name]):
                yield (file, name), True
                everything = run or _is_compiled(source.defs[name])  # a jitclass
                for method, nodes in source.methods.get(name, {}).items():
                    if everything or _is_compiled(nodes):
                        yield (file, f"{name}.{method}"), True
            elif run or _is_compiled(source.defs[name]):
                yield (file, name), True
        if name in source.imports:
            yield (file, f"import {name}"), True
            for target in source.imports[name]:
                yield from self._import(target, names, run, seen)
        if name not in source.defs and name not in source.imports:
            if f"{module}.{name}" in self.modules:
                yield from self._import((f"{module}.{name}", None), names, run, seen)
            for star in source.stars:
                if star in self.modules:
                    yield from self._follow(star, name, names, run, seen)

    def _import(
        self,
        target: tuple[str, str | None],
        names: _Names,
        run: bool,
        seen: set[tuple[str, str]],
    ) -> Iterator[tuple[Unit, bool]]:
        module, name = target
        if name is not None and f"{module}.{name}" in self.modules:
            module, name = f"{module}.{name}", None
        if module not in self.modules:
            return
        if name is not None:
            yield from self._follow(module, name, names, run, seen)
            return
        for attribute in names.used:
            yield from self._follow(
                module,
                attribute,
                names,
                attribute in names.compiled or (run and attribute in names.called),
                seen,
            )

    def _references(
        self, module: str | None, nodes: Iterable[ast.AST], run: bool
    ) -> set[tuple[Unit, bool]]:
        names = _names(nodes)
        found: set[tuple[Unit, bool]] = set()
        local: dict[str, list[tuple[str, str | None]]] = {}
        scope = self.modules[module] if module else _Module("", "", True)
        for node in names.imports:
            scope.add_import(node, local)
        for name in names.used:
            called = name in names.compiled or (run and name in names.called)
            for target in local.get(name, []):
                found.update(self._import(target, names, called, set()))
            if module and name not in local:
                found.update(self._follow(module, name, names, called, set()))
        for star in scope.stars if module is None else []:
            for name in names.used:
                found.update(self._import((star, name), names, False, set()))
        return found

    def _depends(self, unit: Unit, run: bool) -> frozenset[tuple[Unit, bool]]:
        if (unit, run) not in self._edges:
            found: set[tuple[Unit, bool]] = set()
            module = self._by_file.get(unit[0])
            if module:
                nodes = self._nodes(unit)
                found.add(((unit[0], "<module>"), True))
                if "." in unit[1]:
                    found.add(((unit[0], unit[1].partition(".")[0]), True))
                found |= self._references(module, nodes, run)
                # Decorators and defaults ran at import time.
                for n in nodes:
                    if isinstance(n, _FUNCTION) and not run:
                        early = [*n.decorator_list, *n.args.defaults]
                        early += [d for d in n.args.kw_defaults if d is not None]
                        found |= self._references(module, early, True)
                        for d in n.decorator_list:
                            for name in _names([d]).used:
                                found.update(self._follow(module, name, _names([d]), True, set()))
            self._edges[unit, run] = frozenset(found)
        return self._edges[unit, run]

    def closure(self, example: str, executed: Iterable[Unit], run: bool = False) -> dict[str, str]:
        """Hash of every unit that an example depends on, given the functions it ran.

        Without that list, ``run`` counts every function that the example could run.
        """
        todo = [(unit, False) for unit in executed]
        todo += self._references(None, [ast.parse(example)], run)
        done: set[tuple[Unit, bool]] = set()
        while todo:
            item = todo.pop()
            if item not in done:
                done.add(item)
                todo += self._depends(*item)
        return {"::".join(unit): self.hash(unit) for unit in sorted({u for u, _ in done})}


def _skeleton(node: ast.stmt) -> ast.stmt:
    if not isinstance(node, ast.ClassDef):
        return node
    body: list[ast.stmt] = []
    for n in node.body:
        if isinstance(n, _FUNCTION):
            n = type(n)(**{**dict(ast.iter_fields(n)), "body": [], "returns": None})
        body.append(n)
    return ast.ClassDef(**{**dict(ast.iter_fields(node)), "body": body})


@functools.lru_cache
def environment(package: str = PACKAGE) -> dict[str, str]:
    """Versions that can change a plot: Python's, and the package's dependencies'."""
    versions = {"python": "{}.{}".format(*sys.version_info)}
    try:
        required = metadata.requires(package) or []
    except metadata.PackageNotFoundError:
        required = []
    names = {re.split(r"[^\w.-]", r, maxsplit=1)[0] for r in required if "extra ==" not in r}
    names |= {"numba" for r in required if re.match(r"numba\b", r)}  # even if optional
    for name in sorted(names | {"matplotlib", "sphinx-gallery"}):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = ""
    return versions


def _file_hash(path: Path) -> str:
    return _digest(path.read_bytes()) if path.is_file() else ""


def fingerprint(
    source: Source, example: Path, executed: Iterable[Unit], files: Iterable[str]
) -> dict[str, dict[str, str]]:
    return {
        "environment": environment(source.package),
        "code": source.closure(example.read_text(encoding="utf-8"), executed),
        "files": {f: _file_hash(source.root / f) for f in sorted(files)},
    }


# --- Recording, in the process that runs the example -------------------------------------


def caches(package: str) -> list[Callable[[], None]]:
    """Functions that empty the caches of the package's loaded modules."""
    found: list[Callable[[], None]] = []
    for name, module in list(sys.modules.items()):
        if name.partition(".")[0] == package:
            for key, value in list(vars(module).items()):
                if isinstance(value, functools._lru_cache_wrapper):
                    found.append(value.cache_clear)
                elif isinstance(value, dict) and key.strip("_").upper().endswith("CACHE"):
                    found.append(value.clear)
    return found


class _Recorder:
    """Package functions entered and package files opened since ``start``."""

    TOOL = 4  # an id sys.monitoring leaves free for tools like this one

    def __init__(self, source: Source) -> None:
        # Parsed before the first example imports the package, so that an edit made while
        # the examples run cannot be mistaken for the code that ran.
        self.source = source
        self.prefix = str(source.root / source.package) + os.sep
        self.calls: set[tuple[str, int]] = set()
        self.files: set[str] = set()
        self.compiled: set[str] = set()
        self.active = False
        # Import everything now, or the first example would seem to use all that runs then.
        for name in source.modules:
            if not name.endswith("__main__"):
                with contextlib.suppress(ImportError):  # an optional dependency
                    importlib.import_module(name)
        sys.addaudithook(self._on_audit)
        if sys.version_info >= (3, 12):
            sys.monitoring.use_tool_id(self.TOOL, "gallery_cache")
            sys.monitoring.register_callback(
                self.TOOL, sys.monitoring.events.PY_START, self._on_call
            )

    def _on_call(self, code, offset):
        if code.co_filename.startswith(self.prefix):
            self.calls.add((code.co_filename, code.co_firstlineno))
        return sys.monitoring.DISABLE  # once per function is enough, and costs nothing after

    def _on_audit(self, event, args):
        if not self.active:
            return
        if event == "compile" and isinstance(args[1], str):
            self.compiled.add(args[1])
        elif event == "open" and isinstance(args[0], (str, os.PathLike)):
            path = os.path.abspath(os.fspath(args[0]))
            if isinstance(path, str) and path.startswith(self.prefix):
                self.files.add(path)

    def start(self) -> None:
        for clear in caches(self.source.package):  # or a value cached by an earlier example
            clear()  # would hide the functions behind it
        self.calls.clear()
        self.files.clear()
        self.compiled.clear()
        self.active = True
        if sys.version_info >= (3, 12):
            sys.monitoring.set_events(self.TOOL, sys.monitoring.events.PY_START)
            sys.monitoring.restart_events()

    def stop(self) -> tuple[set[Unit], set[str]]:
        self.active = False
        root = self.source.root
        files = {
            Path(f).relative_to(root).as_posix()
            for f in self.files
            if not f.endswith((".py", ".pyc"))
        }
        files = {f for f in files if "__pycache__" not in f}
        if sys.version_info < (3, 12):  # no cheap tracer: depend on every function
            return {
                (self.source.files[name], unit)
                for name, module in self.source.modules.items()
                for _, _, unit in module.ranges
            }, files
        sys.monitoring.set_events(self.TOOL, 0)
        units = {
            self.source.unit_at(Path(file).relative_to(root).as_posix(), line)
            for file, line in self.calls
        }
        return {u for u in units if u is not None}, files


_recorder: _Recorder | None = None


def trace(gallery_conf, fname, when):
    """sphinx-gallery ``reset_modules`` hook; needs ``reset_modules_order: "both"``."""
    global _recorder
    if when == "before":
        if _recorder is None:
            _recorder = _Recorder(Source())
        _recorder.start()
    elif _recorder is not None:
        executed, files = _recorder.stop()
        src_dir = Path(gallery_conf["src_dir"])
        # fname is a bare file name; the full path is the one the example was compiled with.
        paths = {Path(src_dir, p).resolve() for p in _recorder.compiled if p.endswith(".py")}
        for examples, gallery in _folders(gallery_conf, src_dir):
            for example in paths:
                if example.name == Path(fname).name and example.is_relative_to(examples):
                    record = fingerprint(_recorder.source, example, executed, files)
                    record["executed"] = sorted("::".join(u) for u in executed)
                    sidecar = gallery / f"{example.relative_to(examples)}{SIDECAR}"
                    sidecar.write_text(json.dumps(record, indent=0), encoding="utf-8")
                    return
        raise RuntimeError(f"gallery_cache did not see {fname} run")


def use_numba_cache(source: Source | None = None, parent: Path | None = None) -> Path:
    """Keep numba's compiled code in a folder of its own for each state of the source.

    Call it in conf.py, before anything imports numba or the package.
    """
    source = source or Source()
    parent = parent or Path(
        os.environ.get("NUMBA_CACHE_DIR") or source.root / "docs" / "build" / "numba"
    )
    compiled = [
        (source.files[name], unit)
        for name, module in source.modules.items()
        for unit in (*module.defs, *(f"{c}.{m}" for c, ms in module.methods.items() for m in ms))
        if _is_compiled(source._nodes((source.files[name], unit)))
    ]
    state = _digest(json.dumps(source.closure("", compiled)).encode())
    folder = parent / f"{source.package}-{state}"
    for old in parent.glob(f"{source.package}-*"):
        if old != folder:
            shutil.rmtree(old, ignore_errors=True)
    os.environ["NUMBA_CACHE_DIR"] = str(folder)
    return folder


# --- Before the gallery is built ---------------------------------------------------------


def _folders(conf, src_dir: Path) -> list[tuple[Path, Path]]:
    examples, galleries = (
        [conf[key]] if isinstance(conf[key], (str, os.PathLike)) else conf[key]
        for key in ("examples_dirs", "gallery_dirs")
    )
    pairs = zip(examples, galleries, strict=True)
    return [((src_dir / e).resolve(), (src_dir / g).resolve()) for e, g in pairs]


def changes(source: Source, example: Path, sidecar: Path) -> list[str]:
    """What an example ran that is different now; empty when its plots are current."""
    try:
        old = json.loads(sidecar.read_text(encoding="utf-8"))
        executed = [tuple(u.split("::")) for u in old["executed"]]
        new = fingerprint(source, example, executed, old["files"])
        return [
            key
            for part, now in new.items()
            for key in sorted(old[part].keys() | now.keys())
            if old[part].get(key) != now.get(key)
        ]
    except (OSError, ValueError, KeyError):
        return ["no record of what it ran"]


def stale_examples(source: Source, folders, pattern: str) -> dict[Path, list[str]]:
    """Saved results that are out of date, as {md5 file: reasons}."""
    stale = {}
    for examples, gallery in folders:
        for md5 in sorted(gallery.rglob("plot_*.py.md5")):
            page = md5.with_suffix("")
            example = examples / page.relative_to(gallery)
            if example.is_file() and re.search(pattern, str(example)):
                reasons = changes(source, example, page.with_name(page.name + SIDECAR))
                if reasons:
                    stale[md5] = reasons
    return stale


def drop_removed(folders) -> None:
    """Delete the pages of deleted or renamed examples, which sphinx-gallery leaves behind."""
    for examples, gallery in folders:
        for folder in sorted(p for p in gallery.rglob("*") if p.is_dir()):
            rel = folder.relative_to(gallery)
            if "images" not in rel.parts and folder.is_dir() and not (examples / rel).is_dir():
                shutil.rmtree(folder)
        for page in sorted(gallery.rglob("plot_*.py")):
            if not (examples / page.relative_to(gallery)).is_file():
                images = re.compile(rf"sphx_glr_{re.escape(page.stem)}_(\d{{3}}|thumb)\.")
                for path in page.parent.glob(f"{page.stem}.*"):
                    path.unlink()
                for path in (page.parent / "images").rglob("sphx_glr_*"):
                    if images.match(path.name):
                        path.unlink()


def refresh(app) -> None:
    """``builder-inited`` hook that must run before sphinx-gallery's own."""
    from sphinx.util import logging

    conf = app.config.sphinx_gallery_conf
    folders = _folders(conf, Path(app.srcdir))
    drop_removed(folders)
    # A build that does not run an example keeps its saved plots.
    if str(app.config.plot_gallery) in ("0", "False"):
        return
    stale = stale_examples(Source(), folders, conf["filename_pattern"])
    for md5, reasons in stale.items():
        md5.unlink()
        more = f" and {len(reasons) - 3} more" if len(reasons) > 3 else ""
        logging.getLogger(__name__).info(
            "rerunning %s: %s%s changed", md5.name[:-4], ", ".join(reasons[:3]), more
        )


# --- Figures that pages draw themselves --------------------------------------------------


def _figure_code(page: str) -> str:
    """The code of a page's ``.. plot::`` blocks."""
    lines, code = page.splitlines(), []
    for i, line in enumerate(lines):
        if line.strip() == ".. plot::":
            indent = len(line) - len(line.lstrip())
            inside = itertools.takewhile(
                lambda x, indent=indent: not x.strip() or len(x) - len(x.lstrip()) > indent,
                lines[i + 1 :],
            )
            block = textwrap.dedent("\n".join(inside)).splitlines()
            code += [x for x in block if not re.match(r":[\w-]+:", x)]
    return "\n".join(code)


def figure_state(source: Source, page: str, helpers: Path) -> str:
    """Hash of what a page's own figures depend on; empty when it draws none.

    The modules in the folder ``helpers`` that the figures import count as their code.
    """
    code = _figure_code(page)
    if not code:
        return ""
    for name in sorted(set(re.findall(r"^\s*(?:from|import) (\w+)", code, re.M))):
        module = helpers / f"{name}.py"
        if module.is_file():
            text = module.read_text(encoding="utf-8")
            code += "\n" + re.sub(r"^from __future__ .*$", "", text, flags=re.M)
    try:
        units = source.closure(code, [], run=True)
    except SyntaxError:
        units = {}
    # These blocks are not traced, so any data file of the package may be one they read.
    data = {
        p.relative_to(source.root).as_posix(): _file_hash(p)
        for p in sorted((source.root / source.package).rglob("*"))
        if p.is_file() and p.suffix not in (".py", ".pyc") and "tests" not in p.parts
    }
    return _digest(json.dumps([environment(source.package), code, units, data]).encode())


def refresh_figures(app, env, added, changed, removed) -> list[str]:
    """``env-get-outdated`` hook: the pages to read again because their figures changed."""
    source = Source()
    old = getattr(env, "gallery_cache_figures", {})
    new = {}
    for doc in sorted(env.found_docs):
        page = Path(env.doc2path(doc))
        if page.suffix == ".rst":
            state = figure_state(source, page.read_text(encoding="utf-8"), Path(app.srcdir))
            if state:
                new[doc] = state
    env.gallery_cache_figures = new
    outdated = [doc for doc, state in new.items() if old.get(doc) != state]
    for doc in outdated:
        # matplotlib redraws an existing figure only if the page itself is newer.
        for image in (Path(app.doctreedir).parent / "plot_directive").glob(f"{doc}-[0-9]*"):
            image.unlink()
    return outdated


# --- Reusing Sphinx's environment after a fresh checkout ---------------------------------


def save_mtimes(app, exception) -> None:
    """``build-finished`` hook: record the time and content of every file Sphinx read."""
    if exception is None:
        paths = {Path(app.env.doc2path(doc)) for doc in app.env.all_docs}
        for found in app.env.dependencies.values():
            paths |= {Path(app.srcdir, p) for p in found}
        record = {
            os.path.normpath(p): [_file_hash(p), p.stat().st_mtime_ns]
            for p in sorted(paths)
            if p.is_file()
        }
        Path(app.doctreedir, MTIMES).write_text(json.dumps(record, indent=0), encoding="utf-8")


def restore_mtimes(doctrees: Path) -> int:
    """Give the unchanged files back the times they had; changed files stay newer."""
    record = doctrees / MTIMES
    if not record.is_file():
        return 0
    restored = 0
    for name, (digest, mtime) in json.loads(record.read_text(encoding="utf-8")).items():
        if _file_hash(Path(name)) == digest:
            # The interpreter's own files may be read-only, and are rarely newer.
            if os.stat(name).st_mtime_ns > mtime:
                with contextlib.suppress(PermissionError):
                    os.utime(name, ns=(mtime, mtime))
            restored += 1
    return restored


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "restore-mtimes":
        sys.exit("usage: python gallery_cache.py restore-mtimes <doctrees folder>")
    print(f"{restore_mtimes(Path(sys.argv[2]))} files unchanged since the cached build")
