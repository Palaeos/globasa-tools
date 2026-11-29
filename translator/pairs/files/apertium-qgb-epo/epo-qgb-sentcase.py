"""Lowercase the first lemma of each sentence (unless it is a proper noun), so that a
sentence-initial capital does not travel with a word the transfer moves (clitics,
pro-drop, wh-in-situ, OVS → SVO). qgb-case.py capitalise (the last step) capitalises sentence starts
again; qgb-case.py nocap marks a sentence that starts in lower case in the
source text ([NOCAP]), from the surface form (lemmas are in dictionary case).
Reads and writes the Apertium stream after apertium-pretransfer."""
import re
import sys

LU = re.compile(r"(\^)((?:\\.|[^$\\])*)(\$)")


def process(text):
    out, pos, start, line_start = [], 0, True, True
    eat_space = False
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
        if eat_space:                      # the blank after a dropped article
            blank = blank.replace(" ", "", 1)
            eat_space = False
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
        if re.match(r"[Ll]a<det><def>", body):
            # Esperanto la: no Globasa article (xwexi 01); dropped here, since an article
            # before a word the analyser does not know matches no transfer rule
            pos = m.end()
            eat_space = True
            continue
        out.append("^" + body + "$")
        pos = m.end()
    out.append(text[pos:])
    return "".join(out)


data = sys.stdin.read()
sys.stdout.write("\0".join(process(chunk) for chunk in data.split("\0")))
