#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["nbclient==0.10.4", "nbconvert==7.18.0", "nbformat>=5.10", "pillow>=11"]
# ///
"""Does the checker itself work? Small notebooks with one fault each; every fault must be reported, and a sound one passed.

    uv run tests/lessons/test_checker.py
"""
import pathlib
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'scripts' / 'lessons'))
import check_lessons as c  # noqa: E402
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook, new_output  # noqa: E402

FIGURE = 'import matplotlib.pyplot as plt\nplt.plot([1, 3, 2])\nplt.show()'
BLANK = 'import matplotlib.pyplot as plt\nplt.figure()\nplt.axis("off")\nplt.gca().plot([], [])\nplt.show()'


class Checker(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.where = pathlib.Path(cls.tmp.name)
        c.CACHE.mkdir(parents=True, exist_ok=True)
        cls.venv = c.build_environment(cls.where)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def execute(self, *cells, tests=None, budget=120):
        nb = new_notebook(cells=[new_code_cell(s) for s in cells])
        path = None
        if tests:
            path = self.where / 'check_x.py'
            path.write_text(tests)
        error, answers = c.execute(nb, self.where, self.venv, path, budget)
        return nb, error, answers

    def rendered(self, *markdown):
        nb = new_notebook(cells=[new_markdown_cell(m) for m in markdown])
        return c.render(nb, self.where, self.where)

    # runs
    def test_sound_notebook_runs(self):
        _, error, answers = self.execute('x = 2', 'print(x)', tests='def test_x(lesson):\n    assert lesson.x == 2\n')
        self.assertIsNone(error)
        self.assertEqual(answers, {'test_x': None})

    def test_failing_cell_is_reported(self):
        _, error, _ = self.execute('x = 1', '1 / 0', 'x = 2')
        self.assertEqual((error['cell'], error['type']), (1, 'ZeroDivisionError'))

    def test_endless_cell_is_stopped(self):
        _, error, _ = self.execute('while True: pass', budget=5)
        self.assertEqual(error['type'], 'Timeout')

    def test_package_colab_lacks_is_missing(self):
        _, error, _ = self.execute('import stable_baselines3')
        self.assertEqual(error['type'], 'ModuleNotFoundError')
        c.blame_checker(error, self.venv)       # the lesson's own fault, so this must not raise

    def test_package_colab_has_is_not_blamed_on_the_lesson(self):
        _, error, _ = self.execute('import statsmodels')
        with self.assertRaises(c.CheckerError):
            c.blame_checker(error, self.venv)

    def test_versions_match_colab(self):
        python, pins = c.colab_packages()
        nb, error, _ = self.execute('import platform, numpy, gymnasium\nprint(platform.python_version(), '
                                    'numpy.__version__, gymnasium.__version__)')
        self.assertIsNone(error)
        want = [python] + [pins[p].split('==')[1] for p in ('numpy', 'gymnasium')]
        self.assertEqual(nb.cells[0].outputs[0].text.split(), want)

    # answers
    def test_wrong_answer_and_missing_name_are_reported(self):
        _, _, answers = self.execute('x = 3', tests='def test_a(lesson):\n    assert lesson.x == 2\n'
                                                    'def test_b(lesson):\n    lesson.gone\n')
        self.assertTrue(answers['test_a'].startswith('wrong answer'))
        self.assertTrue(answers['test_b'].startswith('could not be asked'))

    # reads
    def test_sound_formulas_pass(self):
        problems, count = self.rendered(r'Inline $\pi(a \mid s)$ and a price of \$5.', '$$\\mathbb{E}\\left[\\frac{1}{2}\\right]$$')
        self.assertEqual((problems, count), ([], 2))

    def test_broken_formulas_are_reported(self):
        for bad in (r'$\frac{1}{2$', r'$\nosuchcommand{x}$', r'$$\left( x$$', r'Raw \frac{1}{2} here', '$$x = 1'):
            with self.subTest(bad):
                self.assertTrue(self.rendered(bad)[0])

    def compare(self, source, saved):
        executed, error, _ = self.execute(source)
        self.assertIsNone(error)
        old = new_notebook(cells=[new_code_cell(source, outputs=saved(executed.cells[0].outputs))])
        return c.compare_outputs(old, executed, None)

    def test_saved_outputs(self):
        def same(outputs):
            return outputs

        def none(outputs):
            return []

        text = [new_output('stream', name='stdout', text='hi')]
        self.assertEqual(self.compare(FIGURE, same), [])
        self.assertEqual(self.compare('x = 1', none), [])
        self.assertTrue(self.compare(FIGURE, none), 'a missing figure')
        self.assertTrue(self.compare('print(1)', none), 'missing text')
        self.assertTrue(self.compare(FIGURE, lambda o: text), 'text saved where a figure belongs')
        self.assertTrue(self.compare(BLANK, same), 'a blank figure')
        self.assertTrue(self.compare('x = 1', lambda o: [new_output('error', ename='E', evalue='', traceback=[])]))


if __name__ == '__main__':
    unittest.main()
