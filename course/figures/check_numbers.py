"""List the \\cnum keys that the course and the Essentials use but no
numbers-chNN.tex defines (-v: also the numbers that are not used).

    python3 course/figures/check_numbers.py
"""
import pathlib
import re
import sys

COURSE = pathlib.Path(__file__).resolve().parents[1]
used = set()
for tex in [*(COURSE / "chapters").glob("*.tex"),
            *(COURSE / "essentials").glob("*.tex")]:
    used |= set(re.findall(r"\\cnum\{([^}]*)\}", tex.read_text()))
values = set()
for path in (COURSE / "figures").glob("numbers-ch*.tex"):
    values |= set(re.findall(r"cnum@([^\\]*)\\endcsname", path.read_text()))
for key in sorted(used - values):
    print("missing:", key)
if "-v" in sys.argv:
    for key in sorted(values - used):
        print("unused:", key)
sys.exit(1 if used - values else 0)
