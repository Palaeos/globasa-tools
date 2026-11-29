"""After the tagger: multiword handling the bidix and transfer cannot do.

1. Existential "there" + be (^there<adv>$ ^be<vbser><past>...$) becomes one unit
   ^there be<vblex><past>...$, which the bidix translates as hay (there is -> hay, there was -> le hay).
   The rtx cannot do this reliably: once be reduces to BE, "there" has already become an AVP.

2. Split English multiword verbs (^be# happy<vblex><past>$, ^look# at<vblex><pres>$)
into the verb and its particles (^be<vblex><past>$ ^happy<adj>$, ^look<vblex><pres>$ ^at<pr>$).

The bidix has no entries for the analyser's "#" multiwords (none of the 97 in the eng->qgb dev
corpora translated), and the Globasa generator cannot carry a "#" queue, so the parts are
translated one by one and the transfer rules see an ordinary verb + preposition/adverb/adjective.
Multiwords listed in KEEP have their own bidix entry and pass through unchanged.

Particle readings come from the pair's English analyser, preferring pr > adv > adj > past participle
(adv first for verb particles: up, down, out...);
a word it cannot analyse is left unknown (*word).

3. Split lexicalised multiwords with spaces (^One day<adv>$, ^human right<n><pl>$, ^in front of<pr>$)
   that the bidix has no entry for: each word is re-analysed (det > num > n > adj > prn > pr > adv > ...);
   a hyphenated word with no reading of its own is split at the hyphens as the analyser splits it
   (Rule-based machine translation -> ^rule<n><sg>$^-<guio>$^based<adj>$ ^machine...)
   a non-final word prefers adj over n,
   and the last word keeps the original inflection tags when its category matches. Multiwords the
   bidix knows (every day -> moydinli, once upon a time -> banwatu) stay whole.

4. "have the right to/of" (^have<vblex|vbmod|vbhaver>$ ^the<det>$ ^right<adj|n>$ ^to<pr>$) becomes one
   verb ^have the right<vblex><tense>$ (bidix: haki, transitive in the UDHR gold: Moyte haki jiwa).
   "to"/"of" goes before a noun phrase and stays before an infinitive (haki na V). The rtx cannot
   take this: a rule opening with have@vblex the@det made every verb + determiner clause
   (I saw the dog) lose its tense particle.

5. Em and en dashes (— –, and runs like ———) arrive as blank characters between units, so the
   transfer sees "in this way—marking" as adjacent words and can build one chunk across the dash
   (hinpulmarkane—). Each run becomes a unit ^—<punct>$ that no rule consumes; the bidix and the
   Globasa generator pass punct through. Not <guio>: the rtx's hyphen-compound rule (n -@guio n)
   would shift it after a noun and lose the phrase before an interruption ("All real things———").
   Spacing around it is kept as it was."""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSER = os.path.join(HERE, "eng.automorf.bin")

KEEP = {"have# to"}      # -> musi<vbmod> in the bidix
OUT_OF = re.compile(r"(\^([^/^$<>#\\]+)# (out|off|away)(?:<[^>]+>)+\$\s+)\^of<pr>\$")
BIDIX = os.path.join(HERE, "eng-qgb.autobil.bin")


def translated(units):
    """verb# particle units ("take# out") the bidix translates as a whole (phrasal_verbs.tsv)."""
    units = sorted(set(units))
    if not units:
        return set()
    out = subprocess.run(["lt-proc", "-b", BIDIX], input="".join(f"^{u}<vblex>$\n" for u in units),
                         capture_output=True, text=True).stdout.split("\n")
    return {u for u, o in zip(units, out) if "/" in o and "/@" not in o}

THERE_BE = re.compile(r"\^([Tt]here)((?:<adv>))\$(\s+)\^be<vb(?:lex|ser)>((?:<[^>]+>)*)\$")
HAVE_RIGHT = re.compile(r"\^([Hh]ave)<(?:vblex|vbmod|vbhaver)>((?:<[^>]+>)*)\$\s+\^[Tt]he<det>(?:<[^>]+>)*\$"
                        r"\s+\^right<(?:adj|n)>(?:<[^>]+>)*\$(\s+)\^(?:to|of)<pr>\$(?=(\s+\^[^$]*\$)?)")
# A stream line as units, superblanks and other blank text; dashes are only rewritten in the last.
STREAM_PART = re.compile(r"(\^(?:\\.|[^$\\])*\$|\[(?:\\.|[^\]\\])*\])")
DASH_RUN = re.compile(r"[—–―]+")


def dash_units(data):
    parts = STREAM_PART.split(data)
    for i in range(0, len(parts), 2):          # even indices: blank text between units
        parts[i] = DASH_RUN.sub(lambda m: f"^{m[0]}<punct>$", parts[i])
    return "".join(parts)


MWE = re.compile(r"\^([^/^$<>#\\]+)# ([^/^$<>\\]+?)((?:<[^>]+>)+)\$")
PREFERENCE = ["<pr>", "<adv>", "<adj>", "<vblex><pp>", "<n>"]
# Verb particles: the adverb reading (wake up, sit down), which the transfer may turn into a prefix.
PARTICLES = {"up", "down", "out", "off", "away", "back", "forward", "around", "along", "over"}


def readings(words):
    """{word: best tag string} from one run of the analyser."""
    if not words:
        return {}
    text = "\n".join(words) + "\n"
    out = subprocess.run(["lt-proc", ANALYSER], input=text, capture_output=True, text=True).stdout
    best = {}
    for token in re.findall(r"\^([^$]*)\$", out):
        surface, *analyses = token.split("/")
        if not analyses or analyses[0].startswith("*"):
            continue
        order = ["<adv>"] + PREFERENCE if surface.lower() in PARTICLES else PREFERENCE
        for pref in order:
            hit = next((a for a in analyses if pref in a), None)
            if hit:
                lemma, tags = hit.split("<", 1)
                best[surface] = (lemma, "<" + tags)
                break
    return best


SPACED = re.compile(r"\^([^/^$<>#\\]+ [^/^$<>#\\]+?)((?:<[^>]+>)+)\$")
WORD_ORDER = ["<det>", "<num>", "<n>", "<adj>", "<prn>", "<pr>", "<adv>", "<cnjcoo>", "<cnjsub>",
              "<cnjadv>", "<vblex>"]
DIX = os.path.join(HERE, "apertium-qgb-eng.qgb-eng.dix")


def bidix_english():
    """Lower-cased English multiword lemmas (with spaces) the bidix can translate into Globasa."""
    text = open(DIX, encoding="utf-8").read()
    known = set()
    for e in re.finditer(r'<e(?: r="RL")?>.*?<r>(.*?)</r>', text):
        lemma = re.sub(r"<s [^>]*/>", "", e[1]).replace("<b/>", " ")
        if " " in lemma and "<" not in lemma:
            known.add(lemma.lower())
    return known


HYPHENATED = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)+")


def word_readings(words, order=WORD_ORDER):
    """{word: (lemma, tags)} by order from one run of the analyser."""
    if not words:
        return {}
    out = subprocess.run(["lt-proc", ANALYSER], input="\n".join(words) + "\n",
                         capture_output=True, text=True).stdout
    best = {}
    for token in re.findall(r"\^([^$]*)\$", out):
        surface, *analyses = token.split("/")
        if not analyses or analyses[0].startswith("*"):
            continue
        for pref in order:
            hit = next((a for a in analyses if a.split("<", 1)[1].startswith(pref[1:])), None)
            if hit:
                lemma, tags = hit.split("<", 1)
                best[surface] = (lemma, "<" + tags)
                break
    return best


def split_spaced(data):
    spaced = list(SPACED.finditer(data))
    if not spaced:
        return data
    known = bidix_english()
    todo = [m for m in spaced if m[1].lower() not in known]
    # a non-final word modifies the last one: adjective before noun (human right -> insanli haki)
    # hyphenated words are looked up by their parts too: the analyser splits them itself
    # (Rule-based -> ^Rule$^-<guio>$^based$), so the word has no reading of its own
    def with_parts(ws):
        return sorted(set(ws) | {p for w in ws if HYPHENATED.fullmatch(w) for p in w.split("-")})
    best = word_readings(with_parts({w for m in todo for w in m[1].split()}))
    best_mod = word_readings(with_parts({w for m in todo for w in m[1].split()}),
                             [t for t in WORD_ORDER if t != "<n>"][:3] + ["<n>"] + WORD_ORDER[4:])

    def split(m):
        if m[1].lower() in known:
            return m[0]
        words, tags = m[1].split(), m[2]
        out = []
        for k, w in enumerate(words):
            lemma, wtags = (best_mod if k < len(words) - 1 else best).get(w, (None, None))
            if not lemma and HYPHENATED.fullmatch(w):
                # Rule-based -> ^rule<n><sg>$^-<guio>$^based<adj>$ (no blanks: one word); every
                # part but the head of the final word is a modifier (adjective before noun)
                parts = w.split("-")
                units = []
                for j, p in enumerate(parts):
                    head = k == len(words) - 1 and j == len(parts) - 1
                    pl, pt = (best if head else best_mod).get(p, (None, None))
                    units.append(f"^{pl}{pt}$" if pl else f"^*{p}$")
                out.append("^-<guio>$".join(units))
                continue
            if not lemma:
                out.append(f"^*{w}$")
                continue
            if k == len(words) - 1 and wtags.split(">")[0] == tags.split(">")[0]:
                wtags = tags                       # human right<n><pl>: keep the plural
            out.append(f"^{lemma}{wtags}$")
        return " ".join(out)

    return SPACED.sub(split, data)


def main():
    data = sys.stdin.read()
    data = THERE_BE.sub(lambda m: f"^{m[1]} be<vblex>{m[4]}$", data)
    data = split_spaced(data)
    keep = KEEP | translated(f"{m[1]}# {m[2]}".lower() for m in MWE.finditer(data) if m[3].startswith("<vblex>"))
    parts = {w for m in MWE.finditer(data) if f"{m[1]}# {m[2]}".lower() not in keep
             for w in m[2].split()}
    best = readings(sorted(parts))

    def split(m):
        verb, rest, tags = m[1], m[2], m[3]
        if f"{verb}# {rest}".lower() in keep:
            return m[0]
        out = [f"^{verb}{tags}$"]
        for w in rest.split():
            lemma, wtags = best.get(w, (None, None))
            out.append(f"^{lemma}{wtags}$" if lemma else f"^*{w}$")
        return " ".join(out)

    data = MWE.sub(split, data)
    # a kept phrasal verb in out/off/away + of: the of is the source (came out of the crevice ->
    # exata of daraki), i.e. from, not the genitive de
    data = OUT_OF.sub(lambda m: m[1] + "^from<pr>$" if f"{m[2]}# {m[3]}".lower() in keep else m[0], data)
    def have_right(m):
        verb = f"^{m[1]} the right<vblex>{m[2]}$"
        nxt = m[4] or ""
        if "<vblex><inf>" in nxt or "<vbser><inf>" in nxt:
            return f"{verb}{m[3]}^to<pr>$"     # haki na V
        return verb                             # haki NP
    data = HAVE_RIGHT.sub(have_right, data)
    data = dash_units(data)
    sys.stdout.write(data)
    sys.stdout.flush()


main()
