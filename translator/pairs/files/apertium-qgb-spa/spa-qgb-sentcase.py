"""Lowercase the first lemma of each sentence (unless it is a proper noun), so that a
sentence-initial capital does not travel with a word the transfer moves (clitics,
pro-drop, wh-in-situ, OVS → SVO). qgb-case.py capitalise (the last step) capitalises sentence starts
again; qgb-case.py nocap marks a sentence that starts in lower case in the
source text ([NOCAP]), from the surface form (lemmas are in dictionary case).
Also joins split multiword prepositions (al lado de) and splits por la noche-type adverbs.
Reads and writes the Apertium stream after apertium-pretransfer."""
import re
import sys

LU = re.compile(r"(\^)((?:\\.|[^$\\])*)(\$)")


# Multiword prepositions the analyser splits (al lado<adv> + de<pr>) become one preposition,
# so the bidix gives the Xwexi phrasal preposition (al lado de -> fe comen de). Time adverbs the
# analyser joins (por la noche<adv>) are split, so por + part of the day gives fe (fe noce).
JOIN = re.compile(r"\^(al lado)<adv>\$(\s*)\^de<pr>\$")
SPLIT = re.compile(r"\^por la (mañana|tarde|noche|madrugada)<adv>\$")
GENDER = {"mañana": "f", "tarde": "f", "noche": "f", "madrugada": "f"}


def process(text):
    text = JOIN.sub(r"^\1 de<pr>$", text)
    text = SPLIT.sub(lambda m: "^por<pr>$ ^" + m[1] + "<n><" + GENDER[m[1]] + "><sg>$", text)
    out, pos, start, line_start = [], 0, True, True
    units = list(LU.finditer(text))
    # an ellipsis comes as single dots (^.<sent>$^.<sent>$^.<sent>$): three or more adjacent
    # dots do not end a sentence (as qgb-case.py)
    dots, run = set(), []
    for k, u in enumerate(units):
        if u[2].startswith(".<sent>") and (not run or units[run[-1]].end() == u.start()):
            run.append(k)
            continue
        if len(run) >= 3:
            dots.update(run)
        run = [k] if u[2].startswith(".<sent>") else []
    if len(run) >= 3:
        dots.update(run)
    for k, m in enumerate(units):
        blank = text[pos:m.start()]
        if "\n" in blank.replace("\\n", "") or any(c in blank for c in "|¦•"):   # a line or a | item
            start = line_start = True
        out.append(blank)
        body = m[2]
        if start and not body.startswith(("<", "*")) and "<sent>" not in body \
                and "<cm>" not in body:
            if "<np>" not in body:
                body = body[:1].lower() + body[1:]
            start = line_start = False
        if "<sent>" in body:
            # ! ? or one full stop end a sentence, an ellipsis does not (as qgb-case.py capitalise)
            lem = body.split("<", 1)[0]
            start = start or "!" in lem or "?" in lem or (lem == "." and k not in dots)
        out.append("^" + body + "$")
        pos = m.end()
    out.append(text[pos:])
    return "".join(out)


data = sys.stdin.read()
sys.stdout.write("\0".join(process(chunk) for chunk in data.split("\0")))
