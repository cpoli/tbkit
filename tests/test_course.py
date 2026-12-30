'''
The course modules (docs/source/course/): the solutions pass the checks of
the notebooks, and an exercise left undone does not.
'''
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'docs' / 'source'))
import course_notebooks  # noqa: E402

MODULES = [pytest.param(path, id=path.stem) for path in course_notebooks.sources()]


def code_cells(path, solutions):
    '''The code of the generated notebook, without the install cell.'''
    nb = course_notebooks.notebook(path.read_text(encoding='utf-8'), solutions)
    json.dumps(nb)
    cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    assert cells[0] == course_notebooks.INSTALL
    assert not any('SOLUTION' in cell for cell in cells)
    return cells[1:]


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    '''No display (plt.show() would warn), and no trace of the seeds the notebooks set.'''
    monkeypatch.setattr(plt, 'show', lambda: None)
    state = np.random.get_state()
    yield
    np.random.set_state(state)


def is_check(cell):
    return cell.startswith('# Check of exercise')


@pytest.mark.parametrize('path', MODULES)
def test_solutions_pass(path, capsys):
    cells = code_cells(path, solutions=True)
    space = {}
    try:
        for cell in cells:
            exec(cell, space)
    finally:
        plt.close('all')
    n_checks = sum(map(is_check, cells))
    assert n_checks > 0
    assert capsys.readouterr().out.count(': correct.') == n_checks


@pytest.mark.parametrize('path', MODULES)
def test_exercises_left_undone(path):
    # every check fails, and every other cell runs without the answers
    cells = code_cells(path, solutions=False)
    space = {}
    try:
        for cell in cells:
            if is_check(cell):
                with pytest.raises(NotImplementedError, match='exercise to do'):
                    exec(cell, space)
            else:
                exec(cell, space)
    finally:
        plt.close('all')
