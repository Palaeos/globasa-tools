"""Right before generation, shared by every X->qgb pair:

1. -mo only on adverbs that modify an adjective or adverb.

Globasa adds -mo to an adjective/adverb (t-word) that modifies another adjective or adverb
(Xwexi, Adverb Suffix -mo: perfetomo blue oko, daymo velosi); one that modifies a verb or
anything else stays bare (... na funsyon total in yusu brawsetul). The bidixes often give
only the -mo form (entirely -> totalmo), so after transfer, when word order is final, an
adverb ending in -mo whose next word is not an adjective or adverb gets its bare stem.

The other way round, a bare t-word adverb right before an adjective gets -mo (add_mo).

Conservative: the adverb becomes bare only when the next word is known and of another class
(verb, noun, pronoun, preposition, conjunction ...) or the sentence ends; an unknown next word,
a participle (-do/-ne forms work as adjectives) or a comma keeps -mo.

Only t-words: the bare stem must generate as an adverb with the pair's own generator (the
file argument, the same .autogen.bin the next step uses). Correlatives and table words
(denmo, hinmo, kemo, nilmo, daydenmo ...) are words in their own right; their stems do not
generate and they are left alone.

2. Names as written. The generator passes a name through its regex entry ([A-Z][A-Za-z...]*),
which lt-proc matches twice for a name with an inner capital, as written and case-normalised
(^WebAssembly<np>$ -> WebAssembly/Webassembly). A name that reaches generation bare
(^Name<np>$) is written out as plain text instead; the generator copies text unchanged.

3. Doubled recipients. Spanish doubles a recipient with a clitic (le dio su pan al hombre,
se lo doy a él); transfer writes the clitic's tas with a <dbl> tag. When the same clause also
has a plain tas phrase, the doubled one (tas + its pronoun) is dropped: gibe tas te sesu roti
tas manixu → gibe sesu roti tas manixu. Otherwise only the tag goes. A clause ends at
sentence punctuation, a comma or a conjunction, so a recipient in the next clause never
removes this one.

4. Multiword targets. A bidix target joined with <j/> (^denwatu<adv>+hu<cnjsub>$) or a lemma
with a space (^fe fini<adv>$) is a fixed Globasa phrase the generator has no entry for. When the
LU does not generate as it is, a joined one is split into its words (^denwatu<adv>$ ^hu<cnjsub>$)
and a spaced lemma is written out as text, as names are.

5. Particle prefixes. eng->qgb joins a verb particle to the verb as a Globasa prefix (out ->
ex-, over -> per-, away -> aw-). A prefix the generator cannot write on its own (ex<pfx>) is
joined to the verb as text when the joined word is not in the dictionary: a regular derivation
(^ex<pfx>$^sokutu<vblex>$ -> exsokutu).

6. Composed words. A bidix may compose a Globasa word from a root and an affix (epo->qgb word
formation: rubahe·lari, oko·ible, ex·hijera·yen); "·" marks the joins. A suffix LU glued to
the word before it (^namegi<vblex>$^·do<adj>$) joins that word first. The parts are joined;
when the generator has no such word, it is written out as text: a regular derivation the
dictionary does not list.

Runs right before generation:  python3 -I qgb-pregen.py <pair>.autogen.bin
"""
import re
import subprocess
import sys

TOKEN = re.compile(r"\^((?:[^$\\]|\\.)*)\$")
MODIFIED = ("adj", "adv", "preadv")       # what an -mo adverb may stand before


def keeps_mo(nxt):
    """The next word may be what the adverb modifies, or we cannot tell: keep -mo.
    Only a known word of another class, or the end of the sentence, makes the adverb bare."""
    if not nxt:
        return False                       # end of the text
    if "<" not in nxt or nxt.startswith(("*", "@", "#")):
        return True                        # unknown word (daymo *talentiert): cannot tell
    tag = first_tag(nxt)
    if tag in MODIFIED or "<pp>" in nxt or "<pprs>" in nxt:
        return True                        # adjective, adverb, participle (maxmo yolyudo)
    if tag in ("cm", "lquot", "rquot", "lpar", "rpar", "guio", "lquest", "punct", "cnjcoo"):
        return True                        # daymo, daymo hanman / maxmo ji maxmo gao: later
    return False


def first_tag(lu):
    m = re.search(r"<([^>]+)>", lu)
    return m.group(1) if m else ""


def lemma(lu):
    return lu.split("<", 1)[0]


NAME = re.compile(r"\^([A-Z][A-Za-z\-' ]*)<np>\$")


def names_as_written(stream):
    return NAME.sub(lambda m: m.group(1), stream)


CLAUSE_END = ("sent", "cm", "cnjcoo", "cnjsub", "cnjadv", "lquot", "rquot", "lpar", "rpar", "guio")
DBL = "<pr><dbl>"


def doubled_recipients(stream):
    if DBL not in stream:
        return stream
    lus = list(TOKEN.finditer(stream))
    drop = []
    for k, m in enumerate(lus):
        if not m.group(1).endswith(DBL) or k + 1 >= len(lus):
            continue
        lo = k
        while lo > 0 and first_tag(lus[lo - 1].group(1)) not in CLAUSE_END:
            lo -= 1
        hi = k + 2
        while hi < len(lus) and first_tag(lus[hi].group(1)) not in CLAUSE_END:
            hi += 1
        span = [lus[j].group(1) for j in range(lo, hi) if j not in (k, k + 1)]
        if any(lu.startswith("tas<pr>") and not lu.endswith(DBL) for lu in span):
            drop.append(k)
    pieces, last = [], 0
    for k in drop:
        start, end = lus[k].start(), lus[k + 1].end()
        if stream[last:start].endswith(" "):
            start -= 1                     # the blank before tas goes with it
        pieces.append(stream[last:start])
        last = end
    pieces.append(stream[last:])
    return "".join(pieces).replace(DBL, "<pr>")


def generates(gen, lus):
    """LU text (no ^$) -> the generator makes a word of it (no #, @ or * mark)."""
    lus = sorted(set(lus))
    if not lus or not gen:
        return {}
    out = subprocess.run(["lt-proc", "-g", gen], input="".join(f"^{lu}$\n" for lu in lus),
                         capture_output=True, text=True).stdout.split("\n")
    return {lu: bool(o.strip()) and not re.search(r"(^|\s)[#@*]", o) for lu, o in zip(lus, out)}


def multiword_targets(stream, gen):
    lus = [m.group(1) for m in TOKEN.finditer(stream)]
    cands = [lu for lu in lus if "/" not in lu and not lu.startswith(("*", "@", "#"))
             and (re.search(r">\+[^<>]", lu) or " " in lemma(lu))]
    ok = generates(gen, cands)
    if all(ok.values()):
        return stream

    def fix(m):
        lu = m.group(1)
        if ok.get(lu, True):
            return m.group(0)
        if re.search(r">\+[^<>]", lu):
            return " ".join("^" + part + "$" for part in re.split(r"(?<=>)\+", lu))
        return lemma(lu)
    return TOKEN.sub(fix, stream)


PREFIXED = re.compile(r"\^((?:aw|ex|per)<pfx>)\$\^([^$^/]*?<vblex>[^$]*)\$", re.I)


def unknown_prefixed_verbs(stream, gen):
    pairs = {(m.group(1), m.group(2)) for m in PREFIXED.finditer(stream)}
    if not pairs:
        return stream
    # the generator writes a prefix it knows (aw<pfx>) and the verb side by side (awpasa); a prefix
    # it cannot generate (ex<pfx> -> #exsokutu) is joined to the verb as text: a regular Globasa
    # derivation (exsokutu, gold) the dictionary does not list
    joined = {(p, v): lemma(p) + lemma(v) + v[len(lemma(v)):] for p, v in pairs}
    ok = generates(gen, list(joined.values()) + [p for p, _ in pairs] + [v for _, v in pairs])
    out = {}
    for pv in pairs:
        if ok.get(pv[0], True):
            continue                                   # aw<pfx> generates: side by side is fine
        if ok.get(joined[pv], False):
            out[pv] = "^" + joined[pv] + "$"           # a dictionary word (exidi)
        elif ok.get(pv[1], False):
            out[pv] = lemma(joined[pv])                # a regular derivation as text (exsokutu)
    return PREFIXED.sub(lambda m: out.get((m.group(1), m.group(2)), m.group(0)), stream)


GLUED_SUFFIX = re.compile(r"\^([^$^/<]+)<[^$]*?\$\^·([^$^/<]+)(<[^$]*?)\$")


def composed_words(stream, gen):
    if "·" not in stream:
        return stream
    # a suffix LU glued to the word before it (^namegi<vblex>$^·do<adj>$, a participle as an
    # adjective) becomes one composed LU with the suffix's tags (^namegi·do<adj>$)
    stream = GLUED_SUFFIX.sub(lambda m: f"^{m.group(1)}·{m.group(2)}{m.group(3)}$", stream)
    lus = {m.group(1) for m in TOKEN.finditer(stream) if "·" in lemma(m.group(1))}
    joined = {lu: lu.replace("·", "") for lu in lus}
    ok = generates(gen, [j for j in joined.values() if " " not in lemma(j)])

    def fix(m):
        lu = m.group(1)
        if lu not in joined:
            return m.group(0)
        j = joined[lu]
        return "^" + j + "$" if ok.get(j) else lemma(j)
    return TOKEN.sub(fix, stream)


def add_mo(stream, gen):
    """A bare t-word adverb right before an adjective takes -mo (pahna bukado ->
    pahnamo bukado). Only t-words: the bare form must also generate as an adjective (so sol,
    hata, no ... stay as they are); a -mo form the dictionary lacks is written as text."""
    lus = list(TOKEN.finditer(stream))
    cands = {}
    for k, m in enumerate(lus[:-1]):
        lu, nxt = m.group(1), lus[k + 1].group(1)
        if first_tag(lu) != "adv" or "/" in lu or "+" in lu or lemma(lu).endswith("mo") or " " in lemma(lu):
            continue
        if stream[m.end():lus[k + 1].start()].strip() or first_tag(nxt) != "adj":
            continue
        cands[k] = lemma(lu)
    if not cands:
        return stream
    ok = generates(gen, [f"{s}<adj>" for s in cands.values()] + [f"{s}mo<adv>" for s in cands.values()])
    good = {s for s in cands.values() if ok.get(f"{s}<adj>")}
    pieces, last = [], 0
    for k, m in enumerate(lus):
        s = cands.get(k)
        if s in good:
            pieces.append(stream[last:m.start()])
            # the dictionary lists few -mo forms; a regular one it lacks is written as text
            pieces.append("^" + s + "mo" + m.group(1)[len(s):] + "$" if ok.get(f"{s}mo<adv>") else s + "mo")
            last = m.end()
    pieces.append(stream[last:])
    return "".join(pieces)


def main():
    gen = sys.argv[1] if len(sys.argv) > 1 else ""
    stream = doubled_recipients(names_as_written(sys.stdin.read()))
    stream = composed_words(stream, gen)
    stream = multiword_targets(stream, gen)
    stream = unknown_prefixed_verbs(stream, gen)
    stream = add_mo(stream, gen)
    lus = list(TOKEN.finditer(stream))
    cands = {}
    for k, m in enumerate(lus):
        lu = m.group(1)
        lem = lemma(lu)
        if first_tag(lu) != "adv" or "/" in lu or "+" in lu or not lem.endswith("mo") or len(lem) < 4:
            continue
        nxt = lus[k + 1].group(1) if k + 1 < len(lus) else ""
        if keeps_mo(nxt):
            continue
        cands[k] = lem[:-2]
    if not cands or not gen:
        sys.stdout.write(stream)
        return
    stems = sorted(set(cands.values()))
    out = subprocess.run(["lt-proc", "-g", gen], input="".join(f"^{s}<adv>$\n" for s in stems),
                         capture_output=True, text=True).stdout.split("\n")
    ok = {s for s, o in zip(stems, out) if o.strip() and not o.strip().startswith(("#", "@", "*"))}
    pieces, last = [], 0
    for k, m in enumerate(lus):
        stem = cands.get(k)
        if stem in ok:
            pieces.append(stream[last:m.start()])
            pieces.append("^" + stem + m.group(1)[len(stem) + 2:] + "$")
            last = m.end()
    pieces.append(stream[last:])
    sys.stdout.write("".join(pieces))


main()
