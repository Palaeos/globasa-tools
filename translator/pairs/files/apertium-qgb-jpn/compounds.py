"""Re-join Japanese compounds that apertium-jpn splits, when the bidix knows the whole word.

    python3 compounds.py BIDIX.dix      pipeline step in jpn-qgb, after the front end and
                                        before apertium-pretransfer

MeCab and apertium-jpn segment many compounds into parts:

  inside one unit    ^加入<n>+者<suff><sg>+が<nom>$       (noun + suffix, joined with +)
                     ^ドイツ<pn><top>…+語<suff><sg>+を<acc>$
  across units       ^勉強<n><sg><abs>$ ^する<v><vs_i><ifml><npst>$
                     ^抗生<n><sg><abs>$ ^物質<n><sg><abs>$

pretransfer would then send each part to the bidix on its own, so an entry for 加入者 or
勉強する never matches. build_bidix.py keeps such entries (target split with + by the
analyser), and this step merges the parts back whenever the concatenated lemma is a Japanese
lemma of the bidix: 加入者<n><sg>+が<nom>, ドイツ語<n><sg>+を<acc>, 勉強する<v><vs_i>….

The merged lemma takes the bidix entry's part of speech and the tags of its last part (number,
tense …); particles after it stay joined. The longest match wins; units are merged only when
nothing but a plain blank stands between them, and only noun-like parts (n, pn, pref, suff)
may precede the last one, so a merge never swallows a particle or a verb in the middle.
"""

import re
import sys
import unicodedata

UNIT_RE = re.compile(r"\^((?:\\.|[^$\\])*)\$")
PART_RE = re.compile(r"^((?:\\.|[^<\\])*)((?:<[^>]+>)*)$")
NOUNLIKE = {"n", "pn", "pref", "suff"}
CONTENT = NOUNLIKE | {"v", "adj"}
MAX_PARTS = 4


def load_targets(dix_path):
    """{japanese lemma: part of speech} from the right-hand side of the bidix."""
    text = open(dix_path, encoding="utf-8").read()
    targets = {}
    for lemma, pos in re.findall(r'<r>([^<]+)<s n="([^"]+)"/>', text):
        lemma = unicodedata.normalize("NFC", lemma)
        targets.setdefault(lemma, pos)
    return targets


def parse_part(p):
    m = PART_RE.match(p)
    if not m:
        return p, []
    return m.group(1), re.findall(r"<([^>]+)>", m.group(2))


def fmt(lemma, tags):
    return lemma + "".join(f"<{t}>" for t in tags)


def first_tag(tags):
    return tags[0] if tags else ""


def compatible(tpos, last_tags):
    """May a merge ending in this part become a word of part of speech tpos?"""
    lpos = first_tag(last_tags)
    return tpos == lpos or lpos == "suff" or (tpos == "n" and lpos in ("n", "pn"))


def merge(parts, targets):
    """parts: [(lemma, tags)] of consecutive content parts. Longest prefix whose concatenated
    lemma is a bidix target → (merged part, number of parts used), else None."""
    for k in range(min(len(parts), MAX_PARTS), 1, -1):
        lemma = "".join(l for l, _ in parts[:k])
        tpos = targets.get(lemma)
        if not tpos:
            continue
        if any(first_tag(t) not in NOUNLIKE for _, t in parts[:k - 1]):
            continue
        last = parts[k - 1][1]
        if not compatible(tpos, last):
            continue
        return (lemma, [tpos] + last[1:]), k
    return None


def process_line(line, targets):
    # Split into units and the blanks between them
    pieces, pos = [], 0
    for m in UNIT_RE.finditer(line):
        pieces.append(("blank", line[pos:m.start()]))
        pieces.append(("unit", [parse_part(p) for p in re.split(r"(?<!\\)\+", m.group(1))]))
        pos = m.end()
    pieces.append(("blank", line[pos:]))

    # 1. inside a unit: leading content parts (before the first particle)
    for i, (kind, parts) in enumerate(pieces):
        if kind != "unit":
            continue
        out, j = [], 0
        while j < len(parts):
            run = []
            while j + len(run) < len(parts) and first_tag(parts[j + len(run)][1]) in CONTENT:
                run.append(parts[j + len(run)])
            m = merge(run, targets) if len(run) > 1 else None
            if m:
                out.append(m[0])
                j += m[1]
            else:
                out.append(parts[j])
                j += 1
        pieces[i] = ("unit", out)

    # 2. across units: a unit that is a single noun-like part, plain blank, next unit …
    result, i = [], 0
    while i < len(pieces):
        kind, val = pieces[i]
        if kind == "unit" and len(val) == 1 and first_tag(val[0][1]) in NOUNLIKE:
            # collect following units separated by plain spaces
            chain, idx = [i], i
            while (len(chain) < MAX_PARTS and idx + 2 < len(pieces)
                   and pieces[idx + 1][1].strip() == "" and "\n" not in pieces[idx + 1][1]
                   and pieces[idx + 2][0] == "unit"):
                idx += 2
                chain.append(idx)
                if len(pieces[idx][1]) != 1 or first_tag(pieces[idx][1][0][1]) not in NOUNLIKE:
                    break
            for n in range(len(chain), 1, -1):
                firsts = [pieces[c][1][0] for c in chain[:n]]
                m = merge(firsts, targets)
                if m and m[1] == n:
                    last_unit = pieces[chain[n - 1]][1]
                    result.append(("unit", [m[0]] + last_unit[1:]))
                    i = chain[n - 1] + 1
                    break
            else:
                result.append(pieces[i])
                i += 1
            continue
        result.append(pieces[i])
        i += 1

    return "".join(val if kind == "blank" else "^" + "+".join(fmt(l, t) for l, t in val) + "$"
                   for kind, val in result)


def main():
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    targets = load_targets(sys.argv[1])
    for line in sys.stdin:
        sys.stdout.write(process_line(line, targets))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
