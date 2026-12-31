'''
The code blocks of the documentation pages run as a reader would run them: in
order, in one session per page. A ``print(...)  # value`` line must print that
value.
'''
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

DOCS = Path(__file__).resolve().parents[1] / 'docs' / 'source'
PAGES = ('index', 'getting_started/installation', 'getting_started/quickstart',
         'getting_started/conventions', 'getting_started/troubleshooting',
         'tutorial', 'tbkit')
PRINT = re.compile(r'^(\s*)print\((.*)\)\s+# (.*)$')


def python_blocks(text):
    '''The Python of a page: code-block, literal blocks and shown plots.'''
    lines, blocks, i = text.split('\n'), [], 0
    while i < len(lines):
        line = lines[i]
        i += 1
        shown = line.strip() == '.. code-block:: python'
        plot = line.strip() == '.. plot::'
        literal = line.endswith('::') and not line.lstrip().startswith('..')
        if not (shown or plot or literal):
            continue
        indent = len(line) - len(line.lstrip())
        body = []
        while i < len(lines) and (not lines[i].strip()
                                  or len(lines[i]) - len(lines[i].lstrip()) > indent):
            body.append(lines[i])
            i += 1
        options = [b for b in body if re.match(r'\s+:[\w-]+:', b)]
        if plot and not any(':include-source:' in b for b in options):
            continue
        body = [b for b in body if b not in options]
        margin = min(len(b) - len(b.lstrip()) for b in body if b.strip())
        blocks.append('\n'.join(b[margin:] for b in body))
    return blocks


@pytest.mark.parametrize('page', PAGES)
def test_page(page, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    checks = []
    code = []
    for line in '\n'.join(python_blocks((DOCS / f'{page}.rst').read_text())).split('\n'):
        found = PRINT.match(line)
        if found:
            margin, value, expected = found.groups()
            line = f'{margin}_check(({value}), {expected.strip()!r})'
        code.append(line)
    assert any(line.strip() for line in code)

    def check(value, expected):
        checks.append((str(value), expected))

    exec(compile('\n'.join(code), page, 'exec'), {'_check': check, '__name__': page})
    plt.close('all')
    assert [value for value, _ in checks] == [expected for _, expected in checks]
