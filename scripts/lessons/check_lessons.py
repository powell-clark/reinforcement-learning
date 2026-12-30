#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["nbclient==0.10.4", "nbconvert==7.18.0", "nbformat>=5.10", "pillow>=11"]
# ///
"""Give each lesson notebook a PASS or a FAIL, with no window, browser tab or sign-in.

    uv run scripts/lessons/check_lessons.py 9              both notebooks of Lesson 9
    uv run scripts/lessons/check_lessons.py 9b X1          named notebooks
    uv run scripts/lessons/check_lessons.py all
    uv run scripts/lessons/check_lessons.py 2a --rev REV   the notebooks as they were at a git revision
    uv run scripts/lessons/check_lessons.py 9b --prove     plant each known fault; the tests must catch it

A notebook passes only when all three checks pass:

  runs      Every cell runs, top to bottom, in a new environment holding only packages that Colab ships, at
            Colab's versions. Whatever else the notebook needs it must install itself.
  answers   Every test in tests/lessons/check_<notebook>.py passes against the finished notebook.
            A notebook with no such file fails: nothing has shown that it is right.
  reads     Every formula typesets in headless Chrome, no figure is blank, and every cell that produces a
            result has a saved one for readers to see.

A pass does not show that the prose is true. That needs a reviewer who re-derives it.

Exit status: 0 all passed, 1 a notebook failed, 2 the checker itself could not do its job.
Reports, page pictures and executed copies go to --out. Needs uv and Chrome or Chromium.
"""
import argparse
import ast
import base64
import hashlib
import html
import io
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError, CellTimeoutError, DeadKernelError
from nbconvert import HTMLExporter
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
TESTS = REPO / 'tests' / 'lessons'
CACHE = pathlib.Path(os.environ.get('XDG_CACHE_HOME') or pathlib.Path.home() / '.cache') / 'lesson-checker'

MATHJAX_URL = 'https://registry.npmjs.org/mathjax/-/mathjax-3.2.2.tgz'
MATHJAX_SHA512 = 'Bt+SSVU8eBG27zChVewOicYs7Xsdt40qm4+UpHyX7k0/O9NliPc+x77k1/FEsPsjKPZGJvtRZM1vO+geW0OhGw=='

# Import names that differ from the package name, for the packages Colab ships
IMPORT_TO_PACKAGE = {'cv2': 'opencv-python', 'pil': 'pillow', 'sklearn': 'scikit-learn', 'skimage': 'scikit-image',
                     'yaml': 'pyyaml', 'bs4': 'beautifulsoup4'}
# PyPI's torch wheel brings GPU libraries that Colab's CPU wheel does not. They add no importable lesson package.
TORCH_GPU_LIBS = re.compile(r'^(nvidia-.*|cuda-.*|triton)$')
# Everything else in the shell stays out of the lesson's environment, secrets included
KEEP_ENV = re.compile(r'^(LANG|LC_\w+|TZ|TMPDIR|(HTTPS?|NO|ALL)_PROXY|SSL_CERT_\w+|REQUESTS_CA_BUNDLE|'
                      r'CURL_CA_BUNDLE|PIP_CERT|PIP_CONFIG_FILE|PIP_INDEX_URL)$', re.I)


warnings.filterwarnings('ignore', message='IPython3 lexer unavailable')


class CheckerError(Exception):
    """The checker could not do its job, so it has no verdict on the lesson."""


def canonical(name):
    return re.sub(r'[-_.]+', '-', name).lower()


def run(cmd, **kw):
    done = subprocess.run([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **kw)
    if done.returncode:
        raise CheckerError(f'{" ".join(str(c) for c in cmd[:4])} ... failed:\n{done.stderr.strip()[-2000:]}')
    return done.stdout


# ---------------------------------------------------------------- choosing notebooks

def pick(names, rev):
    """Map what was asked for to notebook paths, at the given revision or in the working tree."""
    if rev:
        listing = run(['git', '-C', REPO, 'ls-tree', '--name-only', f'{rev}:notebooks']).split()
    else:
        listing = [p.name for p in (REPO / 'notebooks').iterdir()]
    by_key = {f.split('_')[0].lower(): f for f in listing if f.endswith('.ipynb')}
    order = sorted(by_key, key=lambda k: (int(re.match(r'\d+', k).group()) if k[0].isdigit() else 999, k))
    chosen = []
    for name in names:
        name = name.lower()
        hits = [k for k in order if name in ('all', k) or re.fullmatch(re.escape(name) + '[ab]', k)]
        if not hits:
            raise CheckerError(f'no notebook called {name!r}; there are {", ".join(order)}')
        chosen += [k for k in hits if k not in chosen]
    return [(k, by_key[k]) for k in chosen]


def load(filename, rev):
    if rev:
        text = run(['git', '-C', REPO, 'show', f'{rev}:notebooks/{filename}'])
    else:
        text = (REPO / 'notebooks' / filename).read_text(encoding='utf-8')
    return nbformat.reads(text, as_version=4)


# ---------------------------------------------------------------- the Colab-like environment

def colab_packages():
    """Colab's published package list: {name: requirement}, and the Python version in its header."""
    text = (HERE / 'colab-pip-freeze.txt').read_text()
    python = re.search(r'^# python (\S+)', text, re.M).group(1)
    pins = {}
    for line in text.splitlines():
        if line and not line.startswith('#'):
            pins[canonical(re.split(r' @ |==', line)[0])] = line
    return python, pins


def reachable(url):
    try:
        urllib.request.urlopen(urllib.request.Request(url, method='HEAD'), timeout=15).close()
        return True
    except OSError:
        return False


def build_environment(where):
    """A new virtual environment with the packages in colab-base.txt at Colab's versions, and nothing Colab lacks."""
    python, pins = colab_packages()
    base = [canonical(x) for x in (HERE / 'colab-base.txt').read_text().split('\n') if x and x[0] != '#']
    unknown = [b for b in base if b not in pins]
    if unknown:
        raise CheckerError(f'colab-base.txt names packages that Colab does not ship: {", ".join(unknown)}')

    # torch and its family are listed as links to PyTorch's own server; PyPI holds the same version
    links = {n: r.split(' @ ')[1] for n, r in pins.items() if 'download.pytorch.org' in r}
    from_pytorch = reachable(links['torch'])
    wanted = {}
    for name, req in pins.items():
        if name in links:
            version = re.search(r'/[a-z]+-([\d.]+)', links[name]).group(1)
            wanted[name] = req if from_pytorch else f'{name}=={version}'
        elif ' @ ' not in req:
            wanted[name] = req

    venv = where / 'venv'
    run(['uv', 'venv', '-q', '--python', python, venv])
    (where / 'versions.txt').write_text('\n'.join(wanted.values()))
    (where / 'base.txt').write_text('\n'.join(wanted[b] for b in base))
    # Overrides, not constraints: Colab ships versions together that their own metadata does not allow
    run(['uv', 'pip', 'install', '-q', '--python', venv, '-r', where / 'base.txt',
         '--override', where / 'versions.txt'])

    # What a dependency pulled in but Colab lacks would hide a missing install, so it goes
    extra = [n for n in installed(venv) if n not in pins and not TORCH_GPU_LIBS.match(n)]
    if extra:
        run(['uv', 'pip', 'uninstall', '-q', '--python', venv, *extra])
    return venv


def installed(venv):
    rows = json.loads(run(['uv', 'pip', 'list', '--python', venv, '--format', 'json']))
    return {canonical(r['name']): r['version'] for r in rows}


def kernel_environment(where, venv):
    env = {k: v for k, v in os.environ.items() if KEEP_ENV.match(k)}
    home = where / 'home'
    home.mkdir(exist_ok=True)
    # Colab's free machine has two processors. Matching it also keeps trained numbers the same from one computer
    # to the next, and stops notebooks checked side by side from fighting over the processor.
    # The certificate settings may point at the real home directory, so they are kept as they are
    env.update(HOME=str(home), PATH=f'{venv}/bin:/usr/local/bin:/usr/bin:/bin', VIRTUAL_ENV=str(venv),
               PYTHONNOUSERSITE='1', PIP_DISABLE_PIP_VERSION_CHECK='1', PIP_ROOT_USER_ACTION='ignore',
               PYDEVD_DISABLE_FILE_VALIDATION='1', OMP_NUM_THREADS='2',
               PIP_CACHE_DIR=str(CACHE / 'pip'))
    return env


# ---------------------------------------------------------------- running a notebook

RUN_TESTS = '''
def _check(path, out):
    import importlib.util, json, sys, traceback, types
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location('lesson_check', path)
    module = importlib.util.module_from_spec(spec)
    results = {}
    lesson = types.SimpleNamespace(**{k: v for k, v in globals().items() if not k.startswith('_')})
    spec.loader.exec_module(module)
    for name, test in list(vars(module).items()):
        if name.startswith('test_') and callable(test):
            try:
                test(lesson)
                results[name] = None
            except Exception as e:
                # Only a failed assertion is a wrong answer. Anything else means the test does not fit this code.
                line = traceback.extract_tb(e.__traceback__)[-1].line
                kind = 'wrong answer' if isinstance(e, AssertionError) else f'could not be asked, {type(e).__name__}'
                results[name] = f"{kind}: {' '.join(str(e).split()) or line}"[:400]
    with open(out, 'w') as fh:
        json.dump(results, fh)
_check(%r, %r)
'''


def execute(nb, where, venv, tests, budget):
    """Run every cell, then the known-answer tests in the same kernel. Returns (error, tests results or None)."""
    spec = where / 'jupyter' / 'kernels' / 'lesson'
    spec.mkdir(parents=True, exist_ok=True)
    (spec / 'kernel.json').write_text(json.dumps({
        'argv': [str(venv / 'bin' / 'python'), '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
        'display_name': 'lesson', 'language': 'python'}))
    os.environ['JUPYTER_PATH'] = str(where / 'jupyter')
    work = pathlib.Path(tempfile.mkdtemp(dir=where, prefix='work-'))

    for cell in nb.cells:
        if cell.cell_type == 'code':
            cell.outputs, cell.execution_count = [], None
    client = NotebookClient(nb, kernel_name='lesson', resources={'metadata': {'path': str(work)}})
    deadline = time.monotonic() + budget
    # What a lesson's libraries print outside the notebook goes to a file, not to this terminal
    with open(work / 'kernel.log', 'w') as log, \
            client.setup_kernel(env=kernel_environment(where, venv), stdout=log, stderr=log):
        for i, cell in enumerate(nb.cells):
            client.timeout = max(1, int(deadline - time.monotonic()))
            try:
                client.execute_cell(cell, i)
            except CellExecutionError as e:
                return {'cell': i, 'type': e.ename, 'message': str(e.evalue)[:600]}, None
            except CellTimeoutError:
                return {'cell': i, 'type': 'Timeout', 'message': f'the notebook did not finish in {budget} s'}, None
            except DeadKernelError:
                return {'cell': i, 'type': 'DeadKernel', 'message': 'the kernel died, often from lack of memory'}, None
        if tests is None:
            return None, None
        results = work / 'lesson-check-results.json'
        client.timeout = 600
        nb.cells.append(nbformat.v4.new_code_cell(RUN_TESTS % (str(tests), str(results))))
        try:
            client.execute_cell(nb.cells[-1], len(nb.cells) - 1, store_history=False)
        except (CellExecutionError, CellTimeoutError, DeadKernelError) as e:
            raise CheckerError(f'{tests.name} could not be run: {str(e)[-1500:]}') from e
        finally:
            nb.cells.pop()
    return None, json.loads(results.read_text())


def blame_checker(error, venv):
    """A missing package that Colab does ship is a gap in colab-base.txt, not a fault in the lesson."""
    missing = re.search(r"No module named '([^'.]+)", error['message'])
    if not missing:
        return
    module = missing.group(1).lower()
    package = canonical(IMPORT_TO_PACKAGE.get(module, module))
    if package in colab_packages()[1] and package not in installed(venv):
        raise CheckerError(f'Colab ships {package} but colab-base.txt does not list it. Add it and run again.')


# ---------------------------------------------------------------- how it reads

def pictures(cell):
    return [o['data']['image/png'] for o in cell.get('outputs', []) if 'image/png' in o.get('data', {})]


def is_blank(png):
    image = Image.open(io.BytesIO(base64.b64decode(png))).convert('RGB')
    return all(low == high for low, high in image.getextrema())


def shows_something(cell):
    return any(o.output_type in ('display_data', 'execute_result') or
               (o.output_type == 'stream' and o.name == 'stdout' and ''.join(o.text).strip())
               for o in cell.get('outputs', []))


def compare_outputs(saved, executed, stopped_at):
    """Problems a reader of the saved notebook would meet, judged against what the cells really produce."""
    problems, unsaved = [], []
    for i, (old, new) in enumerate(zip(saved.cells, executed.cells)):
        if old.cell_type != 'code':
            continue
        if any(o.output_type == 'error' for o in old.outputs):
            problems.append(f'cell {i}: the saved output is an error')
        if any(is_blank(p) for p in pictures(old)):
            problems.append(f'cell {i}: a saved figure is blank')
        if stopped_at is not None and i >= stopped_at:
            continue
        if any(is_blank(p) for p in pictures(new)):
            problems.append(f'cell {i}: the cell draws a blank figure')
        if shows_something(new) and not shows_something(old):
            unsaved.append(str(i))
        elif len(pictures(new)) > len(pictures(old)):
            problems.append(f'cell {i}: draws {len(pictures(new))} figure(s) but {len(pictures(old))} saved')
    if unsaved:
        problems.append(f'no saved result for {len(unsaved)} cell(s) that produce one: {", ".join(unsaved)}')
    return problems


def mathjax():
    """MathJax as one local script, fetched once and checked against its published hash."""
    script = CACHE / 'mathjax-3.2.2-tex-svg.js'
    if not script.exists():
        with urllib.request.urlopen(MATHJAX_URL, timeout=60) as r:
            data = r.read()
        if base64.b64encode(hashlib.sha512(data).digest()).decode() != MATHJAX_SHA512:
            raise CheckerError('the MathJax download does not match its published hash')
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            body = tar.extractfile('package/es5/tex-svg.js').read()
        CACHE.mkdir(parents=True, exist_ok=True)
        script.write_bytes(body)
    return script


# Undefined commands are made real errors, where MathJax would otherwise print them in red and carry on
PAGE_SCRIPT = r'''
<script>
window.MathJax = {
  tex: {inlineMath: [['$', '$'], ['\\(', '\\)']], processEscapes: true, packages: {'[-]': ['noundefined']}},
  startup: {pageReady: () => MathJax.startup.defaultPageReady().then(() => {
    const r = {formulas: 0, errors: [], raw: [], height: 0};
    r.formulas = document.querySelectorAll('mjx-container').length;
    document.querySelectorAll('[data-mjx-error]').forEach(e => r.errors.push(e.getAttribute('data-mjx-error')));
    const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    while (walk.nextNode()) {
      const n = walk.currentNode;
      if (n.parentElement.closest('mjx-container, pre, code, script, style')) continue;
      const m = n.textContent.match(/.{0,40}(\$\$|\\[a-zA-Z]{2,}|\\\(|\\\[).{0,60}/);
      if (m) r.raw.push(m[0]);
    }
    r.height = document.documentElement.scrollHeight;
    const out = document.createElement('div');
    out.id = 'lesson-check'; out.hidden = true; out.textContent = JSON.stringify(r);
    document.body.appendChild(out);
  })}
};
</script>
<script src="%s"></script>
'''


def chrome():
    for name in (os.environ.get('CHROME_PATH'), 'google-chrome', 'google-chrome-stable', 'chromium',
                 'chromium-browser'):
        if name and shutil.which(name):
            return shutil.which(name)
    raise CheckerError('no Chrome or Chromium found; set CHROME_PATH')


def render(nb, out, where):
    """Typeset the saved notebook in headless Chrome. Returns problems and the number of formulas; saves page.png."""
    exporter = HTMLExporter(template_name='lab')
    body, _ = exporter.from_notebook_node(nb)
    body = re.sub(r'<script[^>]*\bsrc="https?://[^>]*>\s*</script>', '', body)          # nothing from the network
    body = re.sub(r'<script[^>]*>(?:(?!</script>).)*MathJax(?:(?!</script>).)*</script>', '', body, flags=re.S)
    script = PAGE_SCRIPT.replace('%s', mathjax().as_uri())
    page = out / 'page.html'
    page.write_text(body.replace('</body>', script + '</body>'), encoding='utf-8')

    cmd = [chrome(), '--headless=new', '--disable-gpu', '--hide-scrollbars', '--no-first-run',
           '--disable-background-networking', '--disable-component-update',
           '--allow-file-access-from-files', f'--user-data-dir={where / "chrome"}', '--virtual-time-budget=60000']
    if hasattr(os, 'geteuid') and os.geteuid() == 0:
        cmd.append('--no-sandbox')
    dom = run(cmd + ['--window-size=1000,1400', '--dump-dom', page.as_uri()], timeout=300)
    found = re.search(r'<div id="lesson-check"[^>]*>(.*?)</div>', dom, re.S)
    if not found:
        raise CheckerError('Chrome opened the page but the formula check did not finish')
    result = json.loads(html.unescape(found.group(1)))
    height = min(result['height'] + 20, 16000)      # Chrome cannot draw a taller picture
    run(cmd + [f'--window-size=1000,{height}', f'--screenshot={out / "page.png"}', page.as_uri()], timeout=300)
    problems = [f'formula does not typeset: {e}' for e in result['errors']]
    problems += [f'raw formula code shows on the page: {r.strip()!r}' for r in result['raw']]
    return problems, result['formulas']


# ---------------------------------------------------------------- verdicts

def check(key, filename, args):
    out = args.out / (f'{args.rev.replace("/", "_")}-{key}' if args.rev else key)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    started = time.monotonic()
    saved = load(filename, args.rev)
    executed = nbformat.from_dict(json.loads(json.dumps(saved)))
    tests = TESTS / f'check_{key}.py'
    with tempfile.TemporaryDirectory(prefix='lesson-check-', ignore_cleanup_errors=True) as tmp:
        where = pathlib.Path(tmp)
        venv = build_environment(where)
        before = installed(venv)
        error, answers = execute(executed, where, venv, tests if tests.exists() else None, args.timeout)
        if error:
            blame_checker(error, venv)
        after = installed(venv)
        reads, formulas = render(saved, out, where)
    nbformat.write(executed, out / 'executed.ipynb')
    reads = compare_outputs(saved, executed, error['cell'] if error else None) + reads

    report = {'notebook': filename, 'revision': args.rev or 'working tree', 'checks': {}, 'notes': []}
    report['checks']['runs'] = [f'cell {error["cell"]} stops: {error["type"]}: {error["message"]}'] if error else []
    if not tests.exists():
        report['checks']['answers'] = [f'there is no {tests.relative_to(REPO)}, so nothing shows it is right']
    elif error:
        report['checks']['answers'] = ['not tested, because the notebook did not finish']
    elif not answers:
        report['checks']['answers'] = [f'{tests.name} holds no tests']
    else:
        report['checks']['answers'] = [f'{n}: {e}' for n, e in answers.items() if e]
        report['tests'] = answers
    report['checks']['reads'] = reads
    report['formulas'] = formulas

    pins = colab_packages()[1]
    for name, version in after.items():
        if before.get(name) == version or TORCH_GPU_LIBS.match(name):
            continue
        if name in before:
            report['notes'].append(f'the notebook changes {name} from {before[name]} to {version}')
        elif name in pins and pins[name] != f'{name}=={version}' and '==' in pins[name] \
                and pins[name].split('==')[1] != version:
            report['notes'].append(f'the notebook installs {name} {version}, but Colab already ships '
                                   f'{pins[name].split("==")[1]}; add it to colab-base.txt')
    report['passed'] = not any(report['checks'].values())
    report['seconds'] = round(time.monotonic() - started)
    (out / 'report.json').write_text(json.dumps(report, indent=1))
    show(report, out)
    return report['passed']


def show(report, out):
    where = '' if report['revision'] == 'working tree' else f' at {report["revision"]}'
    print(f'{"PASS" if report["passed"] else "FAIL"}  {report["notebook"]}{where}  ({report["seconds"]} s)')
    detail = {'answers': f'{len(report.get("tests", {}))} tests', 'reads': f'{report["formulas"]} formulas', 'runs': ''}
    for name, problems in report['checks'].items():
        extra = f'  ({detail[name]})' if detail[name] and not problems else ''
        print(f'      {"ok  " if not problems else "FAIL"}  {name}{extra}')
        for p in problems:
            print(f'              - {p}')
    for n in report['notes']:
        print(f'      note  {n}')
    print(f'      see   {out}', flush=True)


def prove(key, filename, args):
    """Plant each fault listed in the test file. Every one must be caught by the test that names it."""
    path = TESTS / f'check_{key}.py'
    if not path.exists():
        raise CheckerError(f'there is no {path.relative_to(REPO)} to prove')
    faults = next((ast.literal_eval(n.value) for n in ast.parse(path.read_text()).body
                   if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == 'FAULTS'), [])
    if not faults:
        raise CheckerError(f'{path.name} lists no FAULTS, so its tests are unproven')
    saved = load(filename, args.rev)
    tests = {n.name for n in ast.parse(path.read_text()).body
             if isinstance(n, ast.FunctionDef) and n.name.startswith('test_')}
    ok = True
    with tempfile.TemporaryDirectory(prefix='lesson-check-', ignore_cleanup_errors=True) as tmp:
        where = pathlib.Path(tmp)
        venv = build_environment(where)
        error, clean = execute(nbformat.from_dict(json.loads(json.dumps(saved))), where, venv, path, args.timeout)
        if error or any(clean.values()):
            print(f'FAIL  {filename}: the tests do not pass before any fault is planted: {error or clean}')
            return False

        def plant(fault):
            nb = nbformat.from_dict(json.loads(json.dumps(saved)))
            hits = [c for c in nb.cells if c.cell_type == 'code' and fault['find'] in c.source]
            if len(hits) != 1 or hits[0].source.count(fault['find']) != 1:
                raise CheckerError(f'the text for fault {fault["name"]!r} must appear exactly once in the code')
            hits[0].source = hits[0].source.replace(fault['find'], fault['replace'])
            return execute(nb, where, venv, path, args.timeout)

        with ThreadPoolExecutor(args.jobs) as pool:
            for fault, (error, results) in zip(faults, pool.map(plant, faults)):
                caught = bool(results and (results.get(fault['caught_by']) or '').startswith('wrong answer'))
                ok &= caught
                why = results and results.get(fault['caught_by']) or error or 'that test still passes'
                print(f'{"caught" if caught else "MISSED"}  {key}: {fault["name"]}\n'
                      f'          {fault["caught_by"]}: {str(why)[:200]}', flush=True)
    idle = tests - {f['caught_by'] for f in faults}
    if idle:
        ok = False
        print(f'MISSED  {key}: no planted fault shows that these tests can fail: {", ".join(sorted(idle))}')
    print(f'{"PASS" if ok else "FAIL"}  {filename}: {len(faults)} faults planted, {len(tests)} tests')
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('lessons', nargs='+', help='9, 9b, X1 or all')
    p.add_argument('--rev', help='check the notebooks as they were at this git revision')
    p.add_argument('--prove', action='store_true', help='plant the known faults instead of checking')
    p.add_argument('--jobs', type=int, default=1, help='faults to plant at once with --prove (default 1)')
    p.add_argument('--timeout', type=int, default=3600, help='seconds allowed for each notebook (default 3600)')
    p.add_argument('--out', type=pathlib.Path, default=pathlib.Path(tempfile.gettempdir()) / 'lesson-checks')
    args = p.parse_args()
    args.out = args.out.resolve()
    os.nice(10)         # stay out of the way of other work on this computer
    CACHE.mkdir(parents=True, exist_ok=True)
    status = 0
    try:
        chosen = pick(args.lessons, args.rev)
    except CheckerError as e:
        print(f'ERROR {e}', file=sys.stderr)
        return 2
    for key, filename in chosen:
        try:
            passed = (prove if args.prove else check)(key, filename, args)
            status = max(status, 0 if passed else 1)
        except (CheckerError, OSError, subprocess.TimeoutExpired) as e:
            print(f'ERROR {filename}: no verdict: {e}', flush=True)
            status = 2
    return status


if __name__ == '__main__':
    sys.exit(main())
