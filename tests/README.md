# Local regression tests

From the repository root, run `.venv/bin/python -m unittest discover -s tests`.
With pytest installed, `.venv/bin/python -m pytest` runs the same tests.

Keep a test when it catches a concrete failure in the result. Examples include
a lost transparent pixel, a foot that moves during scaling, an animation that
drifts, or a file that would be overwritten. Use small local fixtures and
check the resulting pixels, times or file contents.

Keep model renders, CLI checks and interactive editor sessions separate from
this suite. The workflow tests use AIGen's silent progress reporter so they
never poll the graphics driver.
