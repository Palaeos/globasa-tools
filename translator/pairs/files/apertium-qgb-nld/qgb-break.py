"""Parse boundaries for rtx-proc, shared by the Globasa pairs (bug-356, bug-357).

rtx-proc keeps every way of parsing a stretch of input until no rule can take the next token,
and only then chooses (it filters branches early only with -F, which changes translations).
A long stretch with no such token grows exponentially: two unpunctuated Japanese lines took
2.1 GB, a Spanish line of clauses joined by " | " overflowed the stack. A token that no rule
takes ends the parse there, so this step puts one at the text's own boundaries before rtx-proc
and removes it again right after:

    python3 qgb-break.py mark [lines]   before rtx-proc
    python3 qgb-break.py unmark         after rtx-proc

mark inserts ^⁋<qgbbreak>/⁋<qgbbreak>$ (with as many fields as the stream's units, so after
apertium-anaphora too) right after the unit before
  - a paragraph break (a blank with two line breaks),
  - a separator the analyser left in a blank: | ¦ •
  - with "lines": every line break (Japanese, where a line is a unit; elsewhere a single line
    break may be a hard wrap inside a sentence, as in Project Gutenberg texts).
Nothing is inserted after the last unit. A boundary changes a translation only where the
grammar would otherwise have joined the two sides into one parse.
"""
import re
import sys

TAG = "qgbbreak"
LU_RE = re.compile(r"\^(?:\\.|[^$\\])*\$")
SUPERBLANK_RE = re.compile(r"\[(?:\\.|[^\]\\])*\]")
FIELD_SEP_RE = re.compile(r"(?<!\\)/")
BREAK_RE = re.compile(r"\^⁋<" + TAG + r">[^$]*\$")
SEPARATORS = set("|¦•")


def boundary(blank, lines):
    """Whether the blank between two units is a parse boundary."""
    newlines = blank.count("\n")
    if newlines >= 2 or (lines and newlines):
        return True
    plain = SUPERBLANK_RE.sub("", blank)
    return any(c in SEPARATORS for c in plain)


def break_unit(prev_unit):
    fields = len(FIELD_SEP_RE.split(prev_unit[1:-1]))
    parts = ["⁋<" + TAG + ">"] * min(fields, 2) + [""] * max(0, fields - 2)
    return "^" + "/".join(parts) + "$"


def mark(text, lines):
    units = list(LU_RE.finditer(text))
    out, pos = [], 0
    for k, m in enumerate(units):
        out.append(text[pos:m.end()])
        pos = m.end()
        if k + 1 < len(units) and boundary(text[pos:units[k + 1].start()], lines):
            out.append(break_unit(m.group(0)))
    out.append(text[pos:])
    return "".join(out)


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("mark", "unmark"):
        sys.exit("usage: qgb-break.py mark [lines] | unmark")
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    text = sys.stdin.read()
    if sys.argv[1] == "mark":
        sys.stdout.write(mark(text, "lines" in sys.argv[2:]))
    else:
        sys.stdout.write(BREAK_RE.sub("", text))


main()
