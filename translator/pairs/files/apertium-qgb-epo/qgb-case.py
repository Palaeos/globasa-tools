"""Sentence case, shared by the Globasa pairs (both directions).

A capital at the start of a sentence belongs to the sentence, not to its first word, but
Apertium copies it with the word: lt-proc -b gives "Get" -> "Taslum", and when the transfer
drops, adds or moves words the capital ends up in the wrong place (Get ready -> am Taslum;
Le concours -> konkurexey). The pairs therefore take it off the word before transfer and put
it back on whatever starts the sentence after generation:

    python3 qgb-case.py nocap            right after the analyser (lt-proc -w), where the
                                         surface form is still there
    python3 qgb-case.py mark BIDIX.bin   right after lt-proc -b
    python3 qgb-case.py capitalise       the last step of the mode
(pairs with a *-sentcase.py step of their own lower the first lemma there instead of mark)

mark: for the first word of every sentence (the text start, a line break, after . ! ?), a
capital the bidix only copied is undone: the lower-cased word is looked up in BIDIX, and when
the bidix knows it, its translation replaces the copied one (German nouns, English Monday or
proper nouns keep the capital their own entry has; <np> and all-capital words are left alone).

nocap: a sentence whose first letter is lower case in the source text (a fragment, a dialogue
tag after "Hey!") gets a [NOCAP] superblank in front, so capitalise leaves it as it is. It reads
the surface form: lemmas are in dictionary case (Guten Morgen -> guten Morgen<ij>).

capitalise: upper-cases the first letter of every sentence: the text start, every line break
(also inside a superblank, [\\n]), and after . ! ? with blanks (not inside an ellipsis: "A...
perfeto!"), skipping blanks, superblanks, opening quotes and the unknown-word marks # * @;
also over a tag the generator left (#<imp> *Jumbicu); except where a [NOCAP] stands before it.
A [CAP] (nocap: a capital after an ellipsis) upper-cases the next letter. [NOCAP] and [CAP] are
removed. A separator (| ¦ •) starts a new sentence, as a line break does, and so does a numbered
item ((1) moy ixu -> (1) Moy ixu).
"""
import re
import subprocess
import sys

NOCAP = "[NOCAP]"
CAP = "[CAP]"
SEPARATORS = "|¦•"          # alternatives or list items: each starts like a line (qgb-break.py too)


def starts_line(blank):
    """A blank that starts a new line or item: a line break (also in a superblank) or a separator."""
    return "\n" in blank.replace("\\n", "") or any(c in blank for c in SEPARATORS)
LU_RE = re.compile(r"\^((?:\\.|[^$\\])*)\$")
FIELD_RE = re.compile(r"(?<!\\)/")
LETTER_RE = re.compile(r"[^\W\d_]")


def lemma(field):
    """Lemma of an analysis field, unescaped, without the tags."""
    out, i = [], 0
    while i < len(field):
        c = field[i]
        if c == "\\" and i + 1 < len(field):
            out.append(field[i + 1])
            i += 2
            continue
        if c == "<":
            break
        out.append(c)
        i += 1
    return "".join(out)


def ellipsis_dots(text, units, first_field=True):
    """Indices of units in a run of three or more adjacent "." units: the analysers split an
    ellipsis into single dots (^./.<sent>$^./.<sent>$^./.<sent>$). Two adjacent dots are a
    sentence end and apertium-destxt's extra dot."""
    dots, out = [], set()
    def flush():
        if len(dots) >= 3:
            out.update(dots)
        dots.clear()
    for k, m in enumerate(units):
        f = FIELD_RE.split(m[1], 1)[0 if first_field else -1]
        if lemma(f) == "." and (not dots or units[dots[-1]].end() == m.start()):
            dots.append(k)
        else:
            flush()
            if lemma(f) == ".":
                dots.append(k)
    flush()
    return out


def ends_sentence(lem):
    """A sentence end, as capitalise sees one: ! or ? in it, or one full stop (an ellipsis
    alone does not end a sentence: "A... perfeto!")."""
    return "!" in lem or "?" in lem or lem == "."


def mark(text, bidix):
    units = list(LU_RE.finditer(text))
    first = []                              # (index, source) of each sentence's first word
    start, pos = True, 0
    dots = ellipsis_dots(text, units)
    for k, m in enumerate(units):
        if starts_line(text[pos:m.start()]):
            start = True
        pos = m.end()
        src = FIELD_RE.split(m[1], 1)[0]
        lem = lemma(src)
        if "<sent>" in src:
            start = start or (ends_sentence(lem) and k not in dots)
            continue
        if not start or src.startswith("*") or not LETTER_RE.search(lem):
            continue                        # unknown words and punctuation do not start one
        start = False
        if "<np>" not in src and not (len(lem) > 1 and lem.isupper()) and lem[:1].isupper():
            first.append((k, src))
    looked = {}
    if first:
        queries = sorted({"^" + s[:1].lower() + s[1:] + "$" for _, s in first})
        res = subprocess.run(["lt-proc", "-b", bidix], input="\n".join(queries) + "\n",
                             capture_output=True, text=True, check=True).stdout.split("\n")
        for q, r in zip(queries, res):
            r = r.strip()
            if r.startswith("^") and r.endswith("$") and "/@" not in r and "/" in r:
                looked[q] = r[1:-1]
    out, pos = [], 0
    replace = {k: looked.get("^" + s[:1].lower() + s[1:] + "$") for k, s in first}
    for k, m in enumerate(units):
        out.append(text[pos:m.start()])
        new = replace.get(k)
        if new:
            src = FIELD_RE.split(m[1], 1)[0]           # keep the source side as it was
            out.append("^" + src + "/" + FIELD_RE.split(new, 1)[1] + "$")
        else:
            out.append(m.group(0))
        pos = m.end()
    out.append(text[pos:])
    return "".join(out)


def nocap(text):
    """[NOCAP] before each sentence's first word whose surface form starts in lower case, and
    [CAP] before a word after an ellipsis whose surface starts in upper case though its lemma
    does not (Ich... Ich wusste -> Mi... Mi; a German noun keeps the case its lemma has)
    (stream of the analyser: ^surface/analysis/...$)."""
    out, pos, start, after_dots = [], 0, True, False
    units = list(LU_RE.finditer(text))
    dots = ellipsis_dots(text, units)
    for k, m in enumerate(units):
        blank = text[pos:m.start()]
        if starts_line(blank):
            start = True
        elif "…" in blank or "..." in blank:     # an ellipsis the analyser left in the blank (nld)
            after_dots = after_dots or not start
        out.append(blank)
        pos = m.end()
        fields = FIELD_RE.split(m[1])
        surface, analyses = lemma(fields[0]), fields[1:]
        if any("<sent>" in a for a in analyses):
            start = start or (ends_sentence(surface) and k not in dots)
            after_dots = not start and surface.strip(".…") == ""
        elif LETTER_RE.search(surface) and not surface.startswith("*"):
            first = LETTER_RE.search(surface).group(0)
            if start and first.islower():
                out.append(NOCAP)
            elif after_dots and not start and first.isupper() and analyses:
                lem = LETTER_RE.search(lemma(analyses[0]) or "x").group(0)
                if lem.islower():
                    out.append(CAP)
            start = after_dots = False
        out.append(m.group(0))
    out.append(text[pos:])
    return "".join(out)


LIST_ITEM_RE = re.compile(r"\d+[.)][ \t]+")    # a numbered item: its first word starts the sentence
OPENERS = set(" \t\r\"“«„‘'(¿¡#*@\\—–-")
CLOSERS = set("\"”»’')]")


def capitalise(text):
    out = []
    await_, skip, force = True, False, False
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "[" and (i == 0 or text[i - 1] != "\\"):         # a superblank: copy as it is
            j = i + 1
            while j < n and text[j] != "]":
                j += 2 if text[j] == "\\" else 1
            block = text[i:j + 1]
            if block == NOCAP:
                if await_:
                    skip = True
            elif block == CAP:
                force = True
            else:
                out.append(block)
                if "\n" in block:
                    await_, skip = True, skip and False
            i = j + 1
            continue
        if c == "\n" or c in SEPARATORS:
            await_, skip = True, False
            out.append(c)
            i += 1
            continue
        if force and LETTER_RE.match(c):
            out.append(c.upper())
            force = await_ = skip = False
            i += 1
            continue
        if c in ".!?…":
            j = i
            while j < n and text[j] in ".!?…":
                j += 1
            run = text[i:j]
            k = j
            while k < n and text[k] in CLOSERS:
                k += 1
            # a sentence end: ! or ? anywhere in the run, or one full stop; then a blank
            ends = ("!" in run or "?" in run or run == ".")
            if ends and (k >= n or text[k] in " \t\n["):
                await_, skip = True, False
            out.append(text[i:k])
            i = k
            continue
        if await_ and c == "<" and i > 0 and (text[i - 1] in "#*@"
                                               or text[i - 2:i] in ("#\\", "*\\", "@\\")):
            j = text.find(">", i)                         # #<imp>: a tag the generator left
            if j > 0:
                out.append(text[i:j + 1])
                i = j + 1
                while i < n and text[i] == "<":           # #<vbmod><pres>
                    j = text.find(">", i)
                    if j < 0:
                        break
                    out.append(text[i:j + 1])
                    i = j + 1
                continue
        if await_:
            if LETTER_RE.match(c):
                out.append(c if skip else c.upper())
                await_, skip = False, False
                i += 1
                continue
            if c.isdigit():
                item = LIST_ITEM_RE.match(text, i)        # (1) Moy ixu ... / 2. Gamicu ...
                if item:
                    out.append(item.group(0))
                    i = item.end()
                    continue
                await_, skip = False, False
            elif c not in OPENERS:
                await_, skip = False, False
        out.append(c)
        i += 1
    return "".join(out)


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("nocap", "mark", "capitalise"):
        sys.exit("usage: qgb-case.py nocap | mark BIDIX.bin | capitalise")
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    text = sys.stdin.read()
    if sys.argv[1] == "nocap":
        sys.stdout.write("\0".join(nocap(t) for t in text.split("\0")))
    elif sys.argv[1] == "mark":
        sys.stdout.write("\0".join(mark(t, sys.argv[2]) for t in text.split("\0")))
    else:
        sys.stdout.write(capitalise(text))


main()
