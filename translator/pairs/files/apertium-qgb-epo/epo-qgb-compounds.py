"""epo->qgb, after the bidix: join the parts of an Esperanto compound into one Globasa word.

lt-proc -e analyses a word the dictionary lacks as compound parts (dev/epo_word_formation.py
gives roots, affixes and prefixes compound forms): vulparo -> vulpo<n>+-aro<n><sg><nom>, which
apertium-pretransfer splits into LUs. A left part carries only its class tag (^vulpo<n>/...$,
a prefix ^ek-<pref>/...$); real words always have number/case or tense. Each run of left parts
is joined with the word after it into one LU: the head's source and tags, the Globasa parts
joined with "·" (qgb-pregen.py composes the word):
    ^vulpo<n>/rubahe<n><ut>$ ^-aro<n><sg><nom>/·lari<n><nt><sg><nom>$  ->  ^-aro<n><sg><nom>/rubahe·lari<n><nt><sg><nom>$
    ^ek-<pref>/xor·<pfx>$ ^fuĝi<vblex><pres>/firaru<vblex><pres>$       ->  ^fuĝi<vblex><pres>/xor·firaru<vblex><pres>$
Globasa affix glue: ·lari (a suffix) follows the word so far; lil· from a suffix (-et-) goes
before it; xor· from a prefix goes before what follows. A part with no translation (@) leaves
the run as it is.
"""
import re
import sys

TOKEN = re.compile(r"\^((?:[^$\\]|\\.)*)\$")
LEFT = re.compile(r"^[^<]+(<(n|adj|vblex|vbtr|vbntr|pref)>)$")


def split(lu):
    src, _, tgt = lu.partition("/")
    tgt = tgt.split("/")[0]
    return src, tgt


def lem(x):
    return x.split("<", 1)[0]


def join(parts):
    """[(source, target)] of a compound -> the Globasa word with · joins, or None."""
    word, pending = "", ""
    for src, tgt in parts:
        g = lem(tgt)
        if not g or g.startswith(("@", "*", "#")):
            return None
        if g.startswith("·"):                              # suffix: rubahe + ·lari
            word = word + g if word else g.lstrip("·")
        elif g.endswith("·") and lem(src).startswith("-"):  # Globasa prefix for an Esperanto suffix
            word = g + word if word else g.rstrip("·")
        elif g.endswith("·"):                              # prefix: xor· + what follows
            pending += g
        else:
            word = (word + "·" if word else "") + pending + g
            pending = ""
    return word if word and not pending else None


def main():
    stream = sys.stdin.read()
    lus = list(TOKEN.finditer(stream))
    out, last, k = [], 0, 0
    while k < len(lus):
        run = k
        while run < len(lus) and LEFT.match(split(lus[run].group(1))[0]) \
                and stream[lus[run].end():lus[run + 1].start() if run + 1 < len(lus) else None].strip() == "" \
                and run + 1 < len(lus):
            run += 1
        if run == k:
            k += 1
            continue
        parts = [split(lus[j].group(1)) for j in range(k, run + 1)]
        word = join(parts)
        if word is None or "/" not in lus[run].group(1):
            k = run + 1
            continue
        head_src, head_tgt = parts[-1]
        out.append(stream[last:lus[k].start()])
        out.append(f"^{head_src}/{word}{head_tgt[len(lem(head_tgt)):]}$")
        last = lus[run].end()
        k = run + 1
    out.append(stream[last:])
    sys.stdout.write("".join(out))


main()
