"""
Build the course notebooks from their sources, ``course/<module>.py``.

A source is a Python script in the "percent" format: ``# %%`` starts a code
cell and ``# %% [markdown]`` a text cell. The solution of an exercise sits
between two marker lines, ``### BEGIN SOLUTION`` and ``### END SOLUTION``.
Each source gives two notebooks in ``course/notebooks/`` (not committed):

* ``<module>.ipynb``, for students, where each solution is replaced by a
  line that raises ``NotImplementedError``;
* ``<module>_solutions.ipynb``, with the solutions.

``conf.py`` calls *build* before Sphinx reads the pages, and
``tests/test_course.py`` runs both versions. These are documentation
helpers, not part of the public **tbkit** API.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

COURSE = Path(__file__).parent / 'course'

#: First cell of every notebook: the browser starts without tbkit.
INSTALL = '%pip install -q tbkit'

_SOLUTION = re.compile(
    r'^([ \t]*)### BEGIN SOLUTION\n.*?^[ \t]*### END SOLUTION\n?', re.M | re.S)


def sources() -> list[Path]:
    '''The module sources, sorted by name.'''
    return sorted(COURSE.glob('*.py'))


def split_cells(text: str) -> list[tuple[str, str]]:
    '''The cells of a source: ('markdown' or 'code', content) pairs.'''
    parts = re.split(r'^# %%(.*)\n', text, flags=re.M)
    cells = []
    for header, body in zip(parts[1::2], parts[2::2]):
        body = body.strip('\n')
        if header.strip() == '[markdown]':
            cells.append(('markdown', re.sub(r'^# ?', '', body, flags=re.M)))
        else:
            cells.append(('code', body))
    return cells


def student(code: str) -> str:
    '''A code cell with its solution, if any, left to write.'''
    return _SOLUTION.sub(
        r"\1# Your code here (replace the next line).\n\1raise NotImplementedError('exercise to do')\n",
        code).rstrip('\n')


def with_solution(code: str) -> str:
    '''A code cell with its solution, if any, and without the marker lines.'''
    return re.sub(r'^[ \t]*### (BEGIN|END) SOLUTION\n?', '', code, flags=re.M).rstrip('\n')


def notebook(text: str, solutions: bool) -> dict:
    '''The notebook (nbformat 4.5) of a source, with or without the solutions.'''
    cells = [('code', INSTALL)]
    for kind, body in split_cells(text):
        if kind == 'code':
            body = with_solution(body) if solutions else student(body)
        cells.append((kind, body))
    out = []
    for n, (kind, body) in enumerate(cells):
        cell = {'cell_type': kind, 'id': f'cell-{n}', 'metadata': {},
                'source': body.splitlines(keepends=True)}
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
        out.append(cell)
    return {
        'cells': out,
        'metadata': {
            'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python'},
        },
        'nbformat': 4,
        'nbformat_minor': 5,
    }


def build() -> None:
    '''Write the notebooks of every module to ``course/notebooks/``.'''
    out = COURSE / 'notebooks'
    out.mkdir(exist_ok=True)
    for path in sources():
        text = path.read_text(encoding='utf-8')
        for suffix, solutions in (('', False), ('_solutions', True)):
            content = json.dumps(notebook(text, solutions), indent=1, ensure_ascii=False) + '\n'
            target = out / f'{path.stem}{suffix}.ipynb'
            # an unchanged file keeps its date, so that Sphinx does not reread the page
            if not target.exists() or target.read_text(encoding='utf-8') != content:
                target.write_text(content, encoding='utf-8')
