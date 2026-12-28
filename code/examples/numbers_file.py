"""Numbers quoted in the course: written by the practicals, never typed.

    from numbers_file import Numbers
    num = Numbers("07", outdir)          # course/figures/numbers-ch07.tex
    num.put("voate", ate, "{:.2f}")      # printed in the text by \\cnum{ch07voate}
    num.save()

A key holds letters and digits only. A script that computes only a part of
the numbers (an option such as --drift-only) keeps the others.
"""
import re
from pathlib import Path

LINE = re.compile(r"\\csname cnum@([^\\]*)\\endcsname\{(.*)\}$", re.M)


class Numbers:
    def __init__(self, chapter: str, outdir) -> None:
        self.chapter = chapter
        self.path = Path(outdir) / f"numbers-ch{chapter}.tex"
        self.values = (dict(LINE.findall(self.path.read_text()))
                       if self.path.exists() else {})

    def put(self, key: str, value, fmt: str = "{}") -> None:
        if not key.isalnum():
            raise ValueError(f"letters and digits only: {key}")
        self.values[f"ch{self.chapter}{key}"] = fmt.format(value)

    def save(self) -> None:
        self.path.write_text("".join(
            f"\\expandafter\\def\\csname cnum@{k}\\endcsname{{{v}}}\n"
            for k, v in sorted(self.values.items())))
