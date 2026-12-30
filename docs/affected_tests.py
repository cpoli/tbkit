"""Pytest plugin: run only the tests whose code changed since they last passed.

    python -m pytest -p docs.affected_tests --affected=RECORD.json

(With a space instead of ``=``, pytest would take an existing record for a test path.)
The first run runs everything and writes the record: for each test that passed, the
package code and data files it used, found the way ``gallery_cache.py`` finds them for
the documentation's examples, with a hash of each. The next run with the same record
skips the tests for which all of these are the same, and updates the record. A test runs
if it is new or failed last time, or if its own file, a ``conftest.py``, a helper module
it uses, or its docstring changed. It always runs if it started another process, listed a
folder of the repository or read a file outside the package, which are not tracked.
Everything runs if the Python version, a dependency's version or one of ``INPUTS`` changed.

What this cannot see is a change outside the package that these do not cover, such as a
new pytest release, or a global that one test sets for the next. The full run that CI
does every night and before a release is there for that.
"""

from __future__ import annotations

import ast
import contextlib
import cProfile
import importlib
import json
import os
import sys
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import gallery_cache  # noqa: E402

INPUTS = (
    "pyproject.toml",
    ".github/workflows/ci.yml",
    "docs/affected_tests.py",
    "docs/gallery_cache.py",
)
# Their tests run them on packages made for the purpose, so only the file itself matters.
OWN_TESTS = ("test_affected_tests.py", "test_gallery_cache.py")
STDLIB = os.path.dirname(os.__file__)
# These read the repository's files for their own purposes, not for the test's.
TOOLS = ("_pytest", "coverage", "hypothesis", "numba")


def reader(frame) -> tuple[str, bool]:
    """The file of the code that called the standard library, and if that was to import or quote code."""
    source = False
    while frame:
        file = frame.f_code.co_filename
        if not file.startswith("<frozen ") and (not file.startswith(STDLIB) or "site-packages" in file):
            return file, source
        source |= file.startswith("<frozen importlib") or os.path.basename(file) == "linecache.py"
        frame = frame.f_back
    return "", source


class Seen:
    """What ran while it was recording."""

    def __init__(self) -> None:
        self.calls: set[tuple[str, int]] = set()
        self.files: set[str] = set()
        self.untracked = False

    def add(self, other: Seen) -> None:
        self.calls |= other.calls
        self.files |= other.files
        self.untracked |= other.untracked


class Recorder(gallery_cache._Recorder):
    """The gallery's recorder, for spans of code that can be nested."""

    TOOL = 3  # not the gallery's own, whose tests run under this plugin

    def __init__(self, source: gallery_cache.Source) -> None:
        self.seen = Seen()
        super().__init__(source)
        self.root = str(source.root) + os.sep
        found = importlib.import_module(source.package).__file__ or ""
        if not os.path.abspath(found).startswith(self.prefix):  # nothing would be seen to run
            raise pytest.UsageError(f"--affected needs {source.package} from {self.prefix}, not {found}")
        self._profile = cProfile.Profile(subcalls=False, builtins=False)
        self._modules = 0
        self._caches: list = []

    def _on_audit(self, event, args):
        if not self.active:
            return
        if event in ("subprocess.Popen", "os.fork", "os.posix_spawn"):
            self.seen.untracked = True
        elif event in ("open", "os.listdir", "os.scandir"):
            listing = event != "open"
            if isinstance(args[0], int) or (not listing and isinstance(args[1], str) and set(args[1]) & set("wax")):
                return
            path = os.path.abspath(os.fsdecode(args[0] or "."))
            environment = path.startswith(sys.prefix + os.sep) and sys.prefix.startswith(self.root)
            if not (path + os.sep).startswith(self.root) or environment:
                return
            by, source = reader(sys._getframe(1))
            if any(f"{os.sep}{tool}{os.sep}" in by for tool in TOOLS) or ("__pycache__" in path and not source):
                return
            if listing:
                self.seen.untracked |= not source
            elif path.startswith(self.prefix):
                if not source:
                    self.seen.files.add(path)
            elif not source or not self.imported(path):
                self.seen.untracked = True

    def imported(self, path: str) -> bool:
        """If a file outside the package is a test's helper module, which ``Affected._code`` covers."""
        return "tests" in Path(path).relative_to(self.root).parts

    def _on_profile(self, frame, event, arg):
        if event == "call":
            self._on_call(frame.f_code, 0)

    def _on_call(self, code, offset):
        if code.co_filename.startswith(self.prefix):
            self.seen.calls.add((code.co_filename, code.co_firstlineno))
        return sys.monitoring.DISABLE if sys.version_info >= (3, 12) else None

    def _watch(self, on: bool) -> None:
        self.active = on
        if sys.version_info >= (3, 12):
            sys.monitoring.set_events(self.TOOL, sys.monitoring.events.PY_START if on else 0)
            if on:
                sys.monitoring.restart_events()
        else:  # in C: a Python callback on every call makes the tests several times slower
            self._profile.disable()
            for entry in self._profile.getstats():
                if not isinstance(entry.code, str):
                    self._on_call(entry.code, 0)
            self._profile.clear()
            threading.setprofile(self._on_profile if on else None)
            if on:
                self._profile.enable()

    @contextlib.contextmanager
    def recording(self) -> Iterator[Seen]:
        outer, was_active = self.seen, self.active
        self._watch(False)  # what ran until now belongs to the outer span
        self.seen = Seen()
        self.files = self.seen.files  # where the gallery's audit hook puts them
        self._watch(True)
        try:
            yield self.seen
        finally:
            self._watch(False)
            outer.add(self.seen)
            self.seen, self.files = outer, outer.files
            self._watch(was_active)

    def clear_caches(self) -> None:
        """Empty the package's caches: a cached value hides the functions behind it."""
        if len(sys.modules) != self._modules:
            self._modules = len(sys.modules)
            self._caches = gallery_cache.caches(self.source.package)
        for clear in self._caches:
            clear()


class Affected:
    """The plugin, in the process or pytest-xdist worker that runs the tests."""

    def __init__(self, record: Path, source: gallery_cache.Source) -> None:
        self.path = record
        self.source = source
        self.recorder = Recorder(source)
        self.environment = {
            **gallery_cache.environment(source.package),
            **{f: gallery_cache._file_hash(source.root / f) for f in INPUTS},
        }
        self.collected: dict[Path, Seen] = {}
        self.fixtures: dict[object, Seen] = {}
        self.static: dict[object, set[str]] = {}
        self.own: dict[str, str] = {}
        self.files: dict[Path, set[Path]] = {}
        self.imports: dict[Path, set[Path]] = {}
        self.failed: set[str] = set()
        self.tests: dict[str, list] = {}
        self.selected: list[str] = []
        self.total = 0

    # --- What a test depends on ---

    def hash(self, key: str) -> str:
        """Hash of a unit of the package, ``file::name``, or of a data file."""
        file, _, name = key.partition("::")
        return self.source.hash((file, name)) if name else gallery_cache._file_hash(self.source.root / file)

    def _code(self, item: pytest.Item) -> tuple[object, str]:
        """The test's own code, and a key for the tests that share it."""
        if isinstance(item, pytest.DoctestItem):
            examples = "".join(e.source for e in item.dtest.examples)
            module = ".".join(item.path.relative_to(self.source.root).with_suffix("").parts)
            return item.nodeid, f"from {module.removesuffix('.__init__')} import *\n{examples}"
        return item.path, "\n".join(p.read_text(encoding="utf-8") for p in sorted(self._files(item.path)))

    def _files(self, test: Path) -> set[Path]:
        """A test file, the helpers and ``conftest.py`` files it can use, and all that these import."""
        if test not in self.files:
            folders = [d for d in test.parents if d.is_relative_to(self.source.root)]
            helpers = [p for p in test.parent.glob("*.py") if not p.name.startswith("test_")]
            self.files[test] = self._with_imports([test, *helpers, *(d / "conftest.py" for d in folders)])
        return self.files[test]

    def _with_imports(self, todo: list[Path]) -> set[Path]:
        found: set[Path] = set()
        while todo:
            path = todo.pop()
            if path not in found and path.is_file():
                found.add(path)
                todo += self._imports(path)
        return found

    def _imports(self, path: Path) -> Iterator[Path]:
        """The files a test file imports that are not the package's code, which is tracked."""
        root = self.source.root
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names, folders = [a.name for a in node.names], [root, path.parent]
            elif isinstance(node, ast.ImportFrom):
                module = f"{node.module}." if node.module else ""
                names = [module.rstrip("."), *(module + a.name for a in node.names)]
                folders = [path.parents[node.level - 1]] if node.level else [root, path.parent]
            else:
                continue
            for folder in folders:
                for name in filter(None, names):
                    file = folder.joinpath(*name.split(".")).with_suffix(".py")
                    if file.is_file() and file.is_relative_to(root):
                        parts = file.relative_to(root).parts
                        if parts[0] != self.source.package or "tests" in parts:
                            yield file

    def _own_hash(self, item: pytest.Item) -> str:
        key, code = self._code(item)
        if isinstance(item, pytest.DoctestItem):
            code += repr([(e.want, sorted(e.options.items())) for e in item.dtest.examples])
        if key not in self.own:
            self.own[key] = gallery_cache._digest(code.encode())
        return self.own[key]

    def _needs(self, item: pytest.Item, seen: Seen) -> set[str]:
        for definitions in getattr(getattr(item, "_fixtureinfo", None), "name2fixturedefs", {}).values():
            for definition in definitions:
                seen.add(self.fixtures.get(definition, Seen()))
        seen.add(self.collected.get(item.path, Seen()))
        if not isinstance(item, pytest.DoctestItem):
            # A file imported by several test files runs only for the first of them.
            for path in self.collected:
                if path not in self.imports:
                    self.imports[path] = self._with_imports([path])
            files = self.imports[item.path]
            for path, imported in self.collected.items():
                if not files.isdisjoint(self.imports[path]):
                    seen.calls |= imported.calls
        root = self.source.root
        units = {self.source.unit_at(Path(file).relative_to(root).as_posix(), line) for file, line in seen.calls}
        key, code = self._code(item)
        if key not in self.static:
            self.static[key] = set(self.source.closure(code, []))
        data = {Path(f).relative_to(root).as_posix() for f in seen.files}
        return self.static[key] | set(self.source.closure("", {u for u in units if u})) | data

    # --- Choosing the tests ---

    def unchanged(self) -> dict[str, str]:
        """The recorded tests for which nothing in the package changed, with their own hash."""
        record = load(self.path)
        if record.get("environment") != self.environment:
            return {}
        stale = {i for i, (key, old) in enumerate(record["hashes"]) if self.hash(key) != old}
        return {test: own for test, (own, needs) in record["tests"].items() if stale.isdisjoint(needs)}

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, config, items):
        unchanged = self.unchanged()
        skip = [i for i in items if i.nodeid in unchanged and unchanged[i.nodeid] == self._own_hash(i)]
        self.total = len(items)
        if skip:
            config.hook.pytest_deselected(items=skip)
            skipped = {i.nodeid for i in skip}
            items[:] = [i for i in items if i.nodeid not in skipped]
        self.selected = [i.nodeid for i in items]

    # --- Recording what they use ---

    @pytest.hookimpl(hookwrapper=True)
    def pytest_make_collect_report(self, collector):
        if not isinstance(collector, pytest.Module):
            yield
            return
        with self.recorder.recording() as seen:  # code that runs when the file is imported
            yield
        self.collected[collector.path] = seen

    @pytest.hookimpl(hookwrapper=True)
    def pytest_fixture_setup(self, fixturedef):
        if fixturedef.scope == "function":
            yield
            return
        with self.recorder.recording() as seen:  # it runs once, for all the tests that use it
            yield
        self.fixtures.setdefault(fixturedef, Seen()).add(seen)

    @pytest.hookimpl(hookwrapper=True, tryfirst=True)
    def pytest_runtest_protocol(self, item):
        self.recorder.clear_caches()
        with self.recorder.recording() as seen:
            yield
        if item.nodeid not in self.failed:
            needs = self._needs(item, seen)
            if not seen.untracked or item.path.name in OWN_TESTS:
                self.tests[item.nodeid] = [self._own_hash(item), sorted(needs)]

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_makereport(self, item):
        report = (yield).get_result()
        if report.failed:
            self.failed.add(item.nodeid)

    def result(self) -> dict:
        keys = sorted({key for _, needs in self.tests.values() for key in needs})
        return {
            "environment": self.environment,
            "hashes": [[key, self.hash(key)] for key in keys],
            "tests": pack(self.tests, keys),
            "selected": self.selected,
            "total": self.total,
        }

    @pytest.hookimpl(tryfirst=True)
    def pytest_sessionfinish(self, session):
        if hasattr(session.config, "workeroutput"):
            session.config.workeroutput["affected"] = json.dumps(self.result())


class Writer:
    """The plugin, in the main process: updates the record when the tests are done."""

    def __init__(self, record: Path, local: Affected | None) -> None:
        self.path = record
        self.local = local
        self.results: list[dict] = []

    @pytest.hookimpl(optionalhook=True)
    def pytest_testnodedown(self, node):
        result = getattr(node, "workeroutput", {}).get("affected")
        if result:
            self.results.append(json.loads(result))

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self, session, exitstatus):
        if self.local:
            self.results.append(self.local.result())
        # Interrupted or broken runs leave the record as it was.
        if not self.results or exitstatus not in (0, 1, 5) or session.config.option.collectonly:
            return
        if exitstatus == 5 and self.results[0]["total"]:
            session.exitstatus = 0  # no test was affected
        update(self.path, self.results)

    def pytest_terminal_summary(self, terminalreporter):
        if self.results:
            first = self.results[0]
            terminalreporter.write_line(f"affected tests: {len(first['selected'])} of {first['total']}")


def pack(tests: dict[str, list], keys: list[str]) -> dict[str, list]:
    index = {key: i for i, key in enumerate(keys)}
    return {test: [own, [index[k] for k in needs]] for test, (own, needs) in tests.items()}


def load(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def update(path: Path, results: list[dict]) -> None:
    """Merge the new results with the old ones of the tests that did not need to run."""
    environment = results[0]["environment"]
    ran = {test for result in results for test in result["selected"]}
    old = load(path)
    if old.get("environment") != environment:
        old = {"hashes": [], "tests": {}}
    old["tests"] = {test: v for test, v in old["tests"].items() if test not in ran}
    hashes: dict[str, str] = {}
    tests: dict[str, list] = {}
    for part in (old, *results):
        keys = [key for key, _ in part["hashes"]]
        for test, (own, needs) in part["tests"].items():
            tests[test] = [own, [keys[i] for i in needs]]
            hashes.update(part["hashes"][i] for i in needs)
    keys = sorted(hashes)
    record = {"environment": environment, "hashes": [[k, hashes[k]] for k in keys], "tests": pack(tests, keys)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, separators=(",", ":")), encoding="utf-8")


def pytest_addoption(parser):
    parser.addoption("--affected", metavar="RECORD", help="run only the tests affected since this record was written")


@pytest.hookimpl(trylast=True)  # the recorder imports the package, which coverage must see
def pytest_sessionstart(session):
    config = session.config
    if not config.getoption("affected"):
        return
    record = Path(config.getoption("affected"))
    record = record if record.is_absolute() else config.rootpath / record
    worker = hasattr(config, "workerinput")
    distributed = not worker and bool(getattr(config.option, "tx", None))
    local = None if distributed else Affected(record, gallery_cache.Source())
    if local:
        config.pluginmanager.register(local, "affected-tests")
    if not worker:
        config.pluginmanager.register(Writer(record, local), "affected-tests-writer")
