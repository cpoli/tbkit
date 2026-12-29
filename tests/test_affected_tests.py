"""docs/affected_tests.py: a test is skipped only while everything it uses is unchanged."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs"
if not (DOCS / "affected_tests.py").is_file():  # pragma: no cover - not in a wheel
    pytest.skip("needs the source tree", allow_module_level=True)

FILES = {
    "pyproject.toml": '[project]\nname = "toykit"\ndependencies = []\n',
    "toykit/__init__.py": "",
    "toykit/const.py": "RATE = 2\nOTHER = 3\n",
    "toykit/ops.py": '''"""Operations."""
import functools
from toykit.const import RATE

def used(x):
    """Doc."""
    return x * RATE

def direct(x):
    """Doc.

    >>> direct(1)
    1
    """
    return x

@functools.lru_cache
def cached():
    return used(1)

def shared():
    return 7
''',
    "toykit/tests/conftest.py": """import pytest
from toykit import ops

@pytest.fixture(scope="module")
def seven():
    return ops.shared()
""",
    "toykit/tests/test_a.py": """from toykit import ops

def test_used():
    assert ops.used(1) == 2

def test_cached():
    assert ops.cached() == 2

def test_direct():
    assert ops.direct(1) == 1
""",
    "toykit/tests/test_b.py": """import subprocess, sys

def test_fixture_first(seven):
    assert seven == 7

def test_fixture_again(seven):
    assert seven == 7

def test_spawns():
    subprocess.run([sys.executable, "-c", ""], check=True)
""",
}
ALWAYS = {"test_spawns"}  # what another process runs is not seen
# More files, for the tests that reach outside their own folder.
REACHING = {
    "conftest.py": "",
    "notes.txt": "1",
    "toykit/data.txt": "1",
    "toykit/plain.py": "X = 1\n",
    "toykit/tests/__init__.py": "",
    "toykit/tests/test_c.py": """from pathlib import Path
from toykit import ops

SEVEN = getattr(ops, "sha" + "red")()  # not visible in the code, and run by the first import
ROOT = Path(__file__).parents[2]

def test_c():
    assert SEVEN == 7

def test_outside():
    assert (ROOT / "notes.txt").read_text()

def test_listing():
    assert list((ROOT / "toykit").glob("*.py"))

def test_data():
    assert (ROOT / "toykit/data.txt").read_text()

def test_source():
    assert (ROOT / "toykit/plain.py").read_text()
""",
    "toykit/tests/test_d.py": """from toykit.tests.test_c import SEVEN

def test_d():
    assert SEVEN == 7
""",
}
C = {"test_c", "test_outside", "test_listing", "test_data", "test_source"}
UNTRACKED = {"test_outside", "test_listing"} | ALWAYS
FIXTURE = {"test_fixture_first", "test_fixture_again"}
A = {"test_used", "test_cached", "test_direct"}


@pytest.fixture
def tree(tmp_path):
    for name, text in FILES.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    (tmp_path / "docs").mkdir()
    for name in ("affected_tests.py", "gallery_cache.py"):
        text = (DOCS / name).read_text(encoding="utf-8").replace('PACKAGE = "tbkit"', 'PACKAGE = "toykit"')
        (tmp_path / "docs" / name).write_text(text, encoding="utf-8")
    return tmp_path


def run(tree, *args):
    """Exit code, and the names of the tests that ran."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "COV_"))}
    command = [sys.executable, "-m", "pytest", "-p", "docs.affected_tests", "--affected=record.json", "-v", *args]
    env["PYTHONDONTWRITEBYTECODE"] = "1"  # edits within a second would reuse the old bytecode
    done = subprocess.run(command, cwd=tree, env=env, capture_output=True, text=True)
    return done.returncode, set(re.findall(r"::([\w.]+) (?:PASSED|FAILED)", done.stdout))


def edit(tree, name, old, new):
    path = tree / name
    assert old in path.read_text()
    path.write_text(path.read_text().replace(old, new))


def test_nothing_changed_runs_nothing(tree):
    (tree / "toykit/tests/test_b.py").unlink()
    assert run(tree) == (0, A)
    assert run(tree) == (0, set())


def test_the_plugins_own_tests_run_only_when_changed(tree):
    own = tree / "toykit/tests/test_gallery_cache.py"
    (tree / "toykit/tests/test_b.py").rename(own)
    assert run(tree) == (0, A | FIXTURE | ALWAYS)
    assert run(tree) == (0, set())
    edit(tree, "toykit/tests/test_gallery_cache.py", '"-c", ""', '"-c", "1"')
    assert run(tree) == (0, FIXTURE | ALWAYS)


@pytest.mark.parametrize(
    ("name", "old", "new", "affected"),
    [
        ("toykit/ops.py", "x * RATE", "RATE * x", {"test_used", "test_cached"}),
        ("toykit/const.py", "RATE = 2", "RATE = 1 + 1", {"test_used", "test_cached"}),
        ("toykit/const.py", "OTHER = 3", "OTHER = 4", set()),
        ("toykit/ops.py", "    return x\n", "    return +x\n", {"test_direct"}),
        ("toykit/ops.py", '"""Doc."""', '"""Other."""', set()),
        ("toykit/ops.py", "return 7", "return 3 + 4", FIXTURE),
        ("toykit/tests/test_a.py", "ops.used(1) == 2", "ops.used(2) == 4", A),
        ("toykit/tests/conftest.py", "import pytest\n", "import pytest\nX = 1\n", A | FIXTURE),
        ("pyproject.toml", '"toykit"', '"toykit"\nversion = "1"', A | FIXTURE),
    ],
)
def test_an_edit_runs_the_tests_that_use_it(tree, name, old, new, affected):
    assert run(tree) == (0, A | FIXTURE | ALWAYS)
    edit(tree, name, old, new)
    assert run(tree) == (0, affected | ALWAYS)
    assert run(tree) == (0, ALWAYS)


@pytest.mark.parametrize(
    ("name", "old", "new", "affected"),
    [
        ("conftest.py", "", "X = 1\n", A | FIXTURE | C | {"test_d"}),
        ("toykit/tests/test_c.py", "== 7", "== 3 + 4", C | {"test_d"}),
        ("toykit/ops.py", "return 7", "return 3 + 4", FIXTURE | C | {"test_d"}),
        ("toykit/data.txt", "1", "2", {"test_data"}),
        ("toykit/plain.py", "X = 1", "X = 2", {"test_source"}),
    ],
)
def test_an_edit_is_seen_from_another_folder(tree, name, old, new, affected):
    for file, text in REACHING.items():
        (tree / file).write_text(text)
    assert run(tree) == (0, A | FIXTURE | C | {"test_d"} | ALWAYS)
    assert run(tree) == (0, UNTRACKED)
    edit(tree, name, old, new)
    assert run(tree) == (0, affected | UNTRACKED)


def test_an_installed_copy_is_refused(tree):
    (tree / "elsewhere").mkdir()
    (tree / "toykit").rename(tree / "elsewhere/toykit")
    (tree / "toykit").mkdir()
    (tree / "conftest.py").write_text("import sys\nsys.path.insert(0, 'elsewhere')\n")
    assert run(tree)[0] == 4


def test_a_failure_is_rerun_until_it_passes(tree):
    run(tree)
    edit(tree, "toykit/ops.py", "x * RATE", "x * RATE + 1")
    failing = {"test_used", "test_cached"} | ALWAYS
    assert run(tree) == (1, failing)
    assert run(tree) == (1, failing)
    edit(tree, "toykit/ops.py", "x * RATE + 1", "x * RATE")
    assert run(tree) == (0, failing)
    assert run(tree) == (0, ALWAYS)


def test_workers_share_one_record(tree):
    pytest.importorskip("xdist")
    assert run(tree, "-n", "2")[0] == 0
    assert run(tree) == (0, ALWAYS)


@pytest.mark.parametrize("workers", ["0", "2"])
def test_coverage_sees_the_package_being_imported(tree, workers):
    pytest.importorskip("xdist")
    pytest.importorskip("pytest_cov")
    assert run(tree, "-n", workers, "--cov=toykit", "--cov-report=json")[0] == 0
    files = json.loads((tree / "coverage.json").read_text())["files"]
    assert 2 in files["toykit/ops.py"]["executed_lines"]


def test_doctests(tree):
    args = ("--doctest-modules", "toykit", "--ignore-glob=*/tests/*")
    assert run(tree, *args) == (0, {"toykit.ops.direct"})
    assert run(tree, *args) == (0, set())
    edit(tree, "toykit/ops.py", "x * RATE", "RATE * x")
    assert run(tree, *args) == (0, set())
    edit(tree, "toykit/ops.py", ">>> direct(1)\n    1", ">>> direct(2)\n    2")
    assert run(tree, *args) == (0, {"toykit.ops.direct"})
