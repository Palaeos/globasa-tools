"""Neural annotation of the English stream for eng->qgb (stage given as argument).

  pos    after lt-proc -w, before the CG. Removes analyses that contradict the part of speech
         two independently trained taggers agree on (stanza combined + GUM electra-large).
         It only removes readings, never the last one, and only open-class confusions
         (noun/verb/adjective/adverb, verb form); the CG and the HMM tagger still decide the rest.
         Names: a capitalised NNP (both taggers) that Apertium reads as a common noun/verb
         (Pepper opened her book -> Am @Pepper bukado ...) keeps the analyser's np reading, or
         becomes a speaking name carrying its Globasa noun (Pilpil<np>: Pilpil le buka ...), as
         the gold has Pilpil, Karote, Senyor Huhu; not with an article (titles: The Turtle and
         the Bird; institutions: the Charter). See stage_names.
         that/which/who: the parse decides conjunction (mark -> that<cnjsub>: ki) and relative
         pronoun (PronType=Rel -> <prn><rel>: hu ... da) before the CG. See stage_that.
  coref  after cg-proc -w, before the tagger. Resolves it/its and they/them/their with a
         coreference model and retags them by the antecedent's Globasa pronoun class:
            it  (nt sg) -> ut sg  = te / tesu   when every noun antecedent is a life form
            they (mf pl) -> nt pl = oto / otosu when every noun antecedent is a thing
         The class of an English noun comes from its Globasa translations in the bidix and
         qgb-anaphor.tsv (anaphor_to_apertium.py: menalariPronouns_edited.tsv + per-sense
         menalariAnaphorSenses.tsv). Nouns with no recorded pronoun fall back to WordNet
         lexnames (all senses non-living -> to; all person/animal -> te), labelled as a fallback
         in the trace. A name (PROPN) counts as te when the chain also calls it he/she (no NER:
         stanza's English NER is OntoNotes-trained). Anything else (other names, coordination,
         conflicting senses) is left alone: it stays to, they stays ete.
         Third-person possessives coreferent with the subject of their own clause become
         reflexive (<ref> -> sesu): "He lost his keys" -> Te sonxi sesu klavi (tesu would be
         someone else's). First/second person keep misu/yusu, as the gold does.
         With a trace file, "the" NPs whose referent was mentioned before but not in the
         previous sentence get a "hin? (post-edit)" line (reactivation). The output keeps the
         bare noun; see definiteness/REPORT.md.

The models run in eng-nlp-service.py (see there). When it is not reachable, or ENG_QGB_NEURAL=0,
the stream passes through unchanged; the first case writes a fallback note to stderr.
ENG_QGB_NEURAL_TRACE=<file> appends one TSV line per decision (stage, word, action, why).

Reads the whole input: coreference needs the context of the preceding lines."""
import json
import os
import re
import subprocess
import sys
import urllib.request

STAGE = sys.argv[1] if len(sys.argv) > 1 else ""
HERE = os.path.dirname(os.path.abspath(__file__))
URL = os.environ.get("ENG_NLP_URL", "http://127.0.0.1:8597") + "/analyze"
TRACE = os.environ.get("ENG_QGB_NEURAL_TRACE")

TOKEN = re.compile(r"\^((?:[^$\\]|\\.)*)\$")
SUPERBLANK = re.compile(r"\[(?:[^\]\\]|\\.)*\]")
SLASH = re.compile(r"(?<!\\)/")
TAG = re.compile(r"<([^>]+)>")

VERB = {"vblex", "vbser", "vbhaver", "vbdo", "vbmod", "vaux"}
FORMS = {"inf", "pres", "past", "pp", "pprs", "ger", "imp", "subs"}
NOMINAL = {"ger", "pprs", "subs"}          # -ing forms: the rtx often wants these as n/adj
FINITE = {"inf", "pres", "past", "imp", "pp"}
TARGET = {"NN": "N", "VB": "V", "MD": "V", "JJ": "ADJ", "RB": "ADV"}   # Penn prefix -> class
VERB_FORMS = {"VB": {"inf", "imp"}, "VBP": {"pres"}, "VBZ": {"pres"}, "VBD": {"past"},
              "VBN": {"pp"}, "VBG": {"ger", "pprs"}}
INANIMATE = {"noun.artifact", "noun.object", "noun.substance", "noun.food", "noun.cognition",
             "noun.communication", "noun.location", "noun.attribute", "noun.act",
             "noun.event", "noun.quantity", "noun.shape", "noun.state", "noun.time",
             "noun.process", "noun.phenomenon", "noun.possession", "noun.relation",
             "noun.body", "noun.feeling", "noun.motive"}
ANIMATE = {"noun.person", "noun.animal"}


def trace(*fields):
    if TRACE:
        with open(TRACE, "a", encoding="utf-8") as f:
            f.write("\t".join([STAGE, *map(str, fields)]) + "\n")


def unescape(s):
    return re.sub(r"\\(.)", r"\1", s)


def reading_info(reading):
    """(lemma, tags, compound) of one analysis, from its first part."""
    first = re.split(r"(?<!\\)\+", reading, 1)
    lemma = first[0].split("<", 1)[0]
    return lemma, TAG.findall(first[0]), len(first) > 1


def rclass(tags):
    if not tags:
        return "?"
    t = tags[0]
    if t in VERB:
        return "V"
    return {"n": "N", "np": "NP", "adj": "ADJ", "adv": "ADV"}.get(t, "O")


def form(tags):
    return next((t for t in tags[1:] if t in FORMS), "")


# ── stream <-> text ───────────────────────────────────────────────────────

def parse(stream):
    parts = TOKEN.split(stream)
    return parts[0::2], parts[1::2]              # blanks (len n+1), LUs (len n)


def destxt_dot(blanks, lus):
    """Index of apertium-destxt's extra final "." glued to the final punctuation ("keys..": one
    token for the tagger and parser), or None. It stays in the stream but is left out of the
    text sent to the service, as in qgb-neural.py destxt_dot."""
    n = len(lus)
    if n < 2 or blanks[n - 1] != "" or SLASH.split(lus[-1], 1)[0] != ".":
        return None
    if not any("<sent>" in r or "<punct>" in r for r in SLASH.split(lus[-2])[1:]):
        return None
    return n - 1


def to_text(blanks, lus):
    """The text the service analyses, with each LU's span in it. A newline anywhere in a blank,
    also inside a superblank ([\\n\\n], where apertium-destxt puts line breaks), is a paragraph
    break "\\n\\n", as in qgb-neural.py to_text: the coref stage reads paragraphs and chapter
    headings from it (browser LitBank mode), and both scripts send the same text, so they share
    one analysis."""
    text, spans = [], []
    pos = 0
    skip = destxt_dot(blanks, lus)
    for k, (blank, lu) in enumerate(zip(blanks, lus)):
        if k == skip:
            spans.append((pos, pos))       # empty span: no service word maps to it
            continue
        plain = SUPERBLANK.sub("", blank)
        sep = "\n\n" if "\n" in blank else (" " if plain else "")
        if pos == 0:
            sep = ""
        surface = unescape(SLASH.split(lu, 1)[0])
        text.append(sep + surface)
        pos += len(sep)
        spans.append((pos, pos + len(surface)))
        pos += len(surface)
    return "".join(text), spans


def analyze(text):
    req = urllib.request.Request(URL, data=json.dumps({"text": text}).encode(),
                                 headers={"Content-Type": "application/json"})
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never proxy localhost
    with direct.open(req, timeout=600) as r:
        return json.loads(r.read())


def align(spans, words):
    """LU index -> Stanza word, for LUs that are exactly one (non-MWT) word."""
    by_span = {}
    for w in words:
        by_span.setdefault((w["start"], w["end"]), []).append(w)
    out = {}
    for k, span in enumerate(spans):
        ws = by_span.get(span, [])
        if len(ws) == 1 and not ws[0]["mwt"]:
            out[k] = ws[0]
    return out


# ── pos ───────────────────────────────────────────────────────────────────

def prune(readings, xpos, upos="", next_xpos=""):
    """Readings to keep for an agreed Penn tag, or None when nothing should change.

    next_xpos is the next word's Penn tag (combined tagger), "" at the end of a sentence.
    A word before a hyphen (HYPH) is left alone: in a compound like Secret-Telling the tagger's
    JJ would remove the noun reading the English CG selects (noun before a hyphen + participle).
    Only contradictions the downstream rules cannot settle as well are removed:
      NN(S)  finite verb readings and proper-noun readings; with UPOS PRON (Penn tags the
             indefinite pronouns nothing/something/everyone as NN) everything but prn
      VBG    finite verb readings; noun/adjective -ing readings stay before a noun or
             adjective (running water: the rtx needs them) and go elsewhere (a participle
             or gerund: running entirely in ..., stopped running)
      VB*/MD noun, adjective (not for VBN) and proper-noun readings; among lexical verbs
             (vblex) only the agreed form -- auxiliary analyses (have/be/do/modals) are
             Apertium's own convention and left alone
      JJ*    noun, proper-noun and finite verb readings
      RB*    noun, verb and adjective readings; preadv (an adverb only before an adjective or
             adverb: so big) when the next word is neither"""
    info = [reading_info(r) for r in readings]
    if any(c for _, _, c in info) or any(not t for _, t, _ in info):
        return None
    cls = [rclass(t) for _, t, _ in info]
    tags = [t for _, t, _ in info]
    if next_xpos == "HYPH":
        return None       # first part of a hyphenated compound: the CG picks it (noun before a participle)
    prenominal = next_xpos.startswith(("NN", "JJ", "CD"))
    if xpos in ("NN", "NNS") and upos == "PRON" and any(t[0] == "prn" for t in tags):
        keep = [t[0] == "prn" for t in tags]
    elif xpos in ("NN", "NNS"):
        if "N" not in cls:
            return None
        keep = [not (c == "NP" or c == "V" and form(t) not in NOMINAL) for c, t in zip(cls, tags)]
    elif xpos == "VBG":
        if "V" not in cls:
            return None
        keep = [not (c == "V" and form(t) in FINITE or not prenominal and c in ("N", "ADJ"))
                for c, t in zip(cls, tags)]
    elif xpos in VERB_FORMS or xpos == "MD":
        if "V" not in cls:
            return None
        drop = {"N", "NP"} | ({"ADJ"} if xpos != "VBN" else set())
        keep = [c not in drop for c in cls]
        if xpos == "MD":
            wanted = [k and t[0] == "vbmod" for k, t in zip(keep, tags)]
            if any(wanted):
                keep = [k and (c != "V" or w) for k, c, w in zip(keep, cls, wanted)]
        else:
            lex = [c == "V" and t[0] == "vblex" for c, t in zip(cls, tags)]
            good = [l and form(t) in VERB_FORMS[xpos] for l, t in zip(lex, tags)]
            if any(good):
                keep = [k and (not l or g) for k, l, g in zip(keep, lex, good)]
    elif xpos in ("JJ", "JJR", "JJS"):
        if "ADJ" not in cls:
            return None
        keep = [not (c in ("N", "NP") or c == "V" and form(t) in FINITE - {"pp"})
                for c, t in zip(cls, tags)]
    elif xpos in ("PRP$", "PRP"):
        # her: det pos vs object pronoun (find her home -> tesu ogar, not te ogar)
        want = "det" if xpos == "PRP$" else "prn"
        if not any(t[0] == want for t in tags):
            return None
        keep = [t[0] == want for t in tags]
    elif xpos in ("RB", "RBR", "RBS"):
        if "ADV" not in cls:
            return None
        before_mod = next_xpos.startswith(("JJ", "RB"))
        keep = [c not in ("N", "V", "ADJ") and (before_mod or t[0] != "preadv") for c, t in zip(cls, tags)]
    else:
        return None
    if all(keep) or not any(keep):
        return None
    return [r for r, k in zip(readings, keep) if k]


def translatable(readings):
    """reading -> has a bidix translation (lt-proc -b on the bare analysis)."""
    readings = sorted(set(readings))
    if not readings:
        return {}
    out = subprocess.run(["lt-proc", "-b", os.path.join(HERE, "eng-qgb.autobil.bin")],
                         input="".join(f"^{r}$\n" for r in readings),
                         capture_output=True, text=True).stdout
    return {r: any(not t.startswith("@") for t in SLASH.split(lu)[1:])
            for r, lu in zip(readings, TOKEN.findall(out))}


def tagger_crashes(stream):
    p = subprocess.run(f"cg-proc -w '{HERE}/eng-qgb.rlx.bin' | apertium-tagger -g '{HERE}/eng-qgb.prob'",
                       shell=True, input=stream, capture_output=True, text=True)
    return p.returncode != 0


def render(blanks, lus):
    return "".join(b + "^" + l + "$" for b, l in zip(blanks, lus)) + blanks[-1]


def stage_pos(blanks, lus, words, aligned):
    proposals = {}
    for k, w in aligned.items():
        if w["xpos"] != w.get("xpos2") or w["upos"] == "AUX":
            continue                    # auxiliaries: Apertium's own analyses (vbdo, vaux ...)
        fields = SLASH.split(lus[k])
        if len(fields) < 3 or " " in fields[0]:
            continue
        nxt = words[w["i"] + 1] if w["i"] + 1 < len(words) and words[w["i"] + 1]["sent"] == w["sent"] else None
        kept = prune(fields[1:], w["xpos"], w.get("upos", ""), nxt["xpos"] if nxt else "")
        if kept:
            proposals[k] = (fields, kept, w["xpos"])
    can = translatable([r for fields, _, _ in proposals.values() for r in fields[1:]])
    original = list(lus)
    for k, (fields, kept, xpos) in proposals.items():
        dropped = [r for r in fields[1:] if r not in kept]
        # the readings of the predicted class must translate (outside RB: outside<pr> does,
        # but the tagger then picks outside<adv>, which has no bidix entry)
        target = [r for r in kept if rclass(reading_info(r)[1]) == TARGET.get(xpos[:2])]
        if not any(can.get(r) for r in target or kept) and any(can.get(r) for r in dropped):
            trace(fields[0], "keep", f"{xpos}: kept readings have no bidix translation")
            continue
        # duplicates without a bidix entry (fun<adj> next to fun<adj><sint>: same lemma, same
        # PoS tag): the tagger may otherwise pick the untranslatable one
        sig = lambda r: (reading_info(r)[0], reading_info(r)[1][0])
        good = {sig(r) for r in kept if can.get(r)}
        dup = [r for r in kept if not can.get(r) and sig(r) in good]
        if dup:
            kept = [r for r in kept if r not in dup]
            dropped += dup
        trace(fields[0], "remove " + " ".join(dropped), xpos + " (both taggers)")
        lus[k] = "/".join([fields[0]] + kept)
    # apertium-tagger segfaults on some ambiguity-class sequences: revert the lines it rejects
    if lus != original and tagger_crashes(render(blanks, lus)):
        line, lines = 0, {}
        for k, blank in enumerate(blanks[:-1]):
            line += SUPERBLANK.sub("", blank).count("\n")
            lines.setdefault(line, []).append(k)
        for ks in lines.values():
            if any(lus[k] != original[k] for k in ks):
                seg = [lus[k] for k in ks]
                test = "".join("^" + l + "$ " for l in seg) + "\n"
                if tagger_crashes(test):
                    for k in ks:
                        lus[k] = original[k]
                    trace(SLASH.split(original[ks[0]])[0], "revert line",
                          "(fallback: apertium-tagger crashes on the pruned line)")


# ── pos: that / which / who ───────────────────────────────────────────────

def stage_that(lus, aligned):
    """The parse decides what that/which/who/whom is before the CG (which read "learns that
    sometimes ..." as the demonstrative dento and "the fears that bothered me" as ki):
      that  SCONJ mark            -> that<cnjsub> only    (ki: Te xwexi ki ...)
      that/which/who/whom PronType=Rel (relative pronoun of acl:relcl)
                                  -> the <prn><rel> reading only (hu ... da, eng-qgb-relative.py)
    Interrogatives (PronType=Int) and demonstratives are left to the CG. Both taggers must
    agree on the Penn tag (IN for the conjunction, W* for the relative)."""
    for k, w in aligned.items():
        low = w["text"].lower()
        if low not in ("that", "which", "who", "whom"):
            continue
        fields = SLASH.split(lus[k])
        if len(fields) < 3:
            continue
        f = w["feats"]
        if low == "that" and w["upos"] == "SCONJ" and w["deprel"] == "mark" \
                and w["xpos"] == "IN" and w.get("xpos2") == "IN":
            keep = [r for r in fields[1:] if reading_info(r)[1][:1] == ["cnjsub"]]
            why = "SCONJ mark (both taggers IN)"
        elif "PronType=Rel" in f and w["xpos"].startswith("W") and (w.get("xpos2") or "").startswith("W"):
            keep = [r for r in fields[1:] if reading_info(r)[1][:2] == ["prn", "rel"]]
            why = f"relative pronoun ({w['deprel']}, both taggers {w['xpos']})"
        else:
            continue
        if keep and len(keep) < len(fields) - 1:
            lus[k] = "/".join([fields[0]] + keep)
            trace(fields[0], "keep " + " ".join(keep), why)


# ── pos: names ────────────────────────────────────────────────────────────

def qgb_noun(readings):
    """First Globasa noun translation of the English noun readings (lt-proc -b), or None."""
    nouns = [r for r in readings if reading_info(r)[1][:1] == ["n"]]
    if not nouns:
        return None
    out = subprocess.run(["lt-proc", "-b", os.path.join(HERE, "eng-qgb.autobil.bin")],
                         input="".join(f"^{r}$\n" for r in nouns), capture_output=True, text=True).stdout
    for lu in TOKEN.findall(out):
        for t in SLASH.split(lu)[1:]:
            if t and t[0] not in "@*#" and reading_info(t)[1][:1] == ["n"]:
                return unescape(reading_info(t)[0])
    return None


def stage_names(lus, words, aligned):
    """A capitalised word both taggers call a proper noun (NNP/NNPS) whose Apertium readings are
    common nouns, verbs or adjectives ("Pepper opened her book": pepper<n>/pepper<vblex>, read as
    the verb: Am @Pepper bukado ...) becomes a name:
      the analyser's own np reading, when it has one besides the others, is kept alone;
      otherwise, with a noun reading, a speaking name: the Globasa noun as a name,
        Pilpil<np><ant><sg> (the gold translates them: Pepper -> Pilpil, Carrot -> Karote,
        Mr. Owl -> Senyor Huhu), so the rtx treats it as a name (no verb, no article):
        Pilpil le buka tesu kitabu;
      a noun without a Globasa translation keeps its form: Pepper<np><ant><sg> (fallback).
    Words without a noun or np reading (title adjectives: The Wise Old Owl) are left alone.
    A capitalised word the analyser does not know (^Globasa/*Globasa$) becomes the name
    Globasa<np><al><sg>, so it is translated as a name instead of being marked unknown."""
    for k, w in aligned.items():
        if w["upos"] != "PROPN" or not w["xpos"].startswith("NNP") \
                or not (w.get("xpos2") or "").startswith("NNP"):
            continue
        fields = SLASH.split(lus[k])
        surface = fields[0]
        if len(fields) == 2 and fields[1] == "*" + surface and surface[:1].isupper():
            number = "pl" if w["xpos"] == "NNPS" else "sg"
            esc = re.sub(r"([\^$/<>@*\\\[\]{}])", r"\\\1", surface)
            lus[k] = f"{surface}/{esc}<np><al><{number}>"
            trace(surface, "name (unknown word)", f"{w['xpos']} (both taggers)")
            continue
        if len(fields) < 2 or not surface[:1].isupper() or not surface.isalpha():
            continue
        info = [reading_info(r) for r in fields[1:]]
        if any(c or not t for _, t, c in info):
            continue
        cls = [rclass(t) for _, t, _ in info]
        if any(c not in ("N", "NP", "V", "ADJ") for c in cls):
            continue
        # an article on the name's phrase makes it a capitalised common noun of a title or an
        # institution (The Turtle and the Bird, the Charter, the Phoenix valley, The General
        # Assembly): the rtx needs the noun there, and a name reading left "the" untranslated
        phrase = ({w["i"]} | {x["i"] for x in words if x["head"] == w["i"] and x["upos"] in ("NOUN", "PROPN")}
                  | ({w["head"]} if w["head"] >= 0 and words[w["head"]]["upos"] in ("NOUN", "PROPN") else set()))
        if any(x["head"] in phrase and x["deprel"] == "det" for x in words):
            trace(surface, "keep", f"{w['xpos']} with an article: title or institution, not a name")
            continue
        nps =[r for r, c in zip(fields[1:], cls) if c == "NP"]
        if nps:
            if len(nps) < len(cls):
                lus[k] = "/".join([surface] + nps)
                trace(surface, "name (np reading)", f"{w['xpos']} (both taggers); dropped "
                      + " ".join(r for r, c in zip(fields[1:], cls) if c != "NP"))
            continue
        if "N" not in cls:
            continue
        qgb = qgb_noun(fields[1:])
        if qgb:
            name = qgb[:1].upper() + qgb[1:]
            why = f"{w['xpos']} (both taggers): speaking name, Globasa noun {qgb}"
        else:
            name = surface
            why = f"{w['xpos']} (both taggers) (fallback: no Globasa noun; the name stays as written)"
        number = "pl" if w["xpos"] == "NNPS" else "sg"
        esc = re.sub(r"([\^$/<>@*\\\[\]{}])", r"\\\1", name)
        lus[k] = f"{surface}/{esc}<np><ant><{number}>"
        trace(surface, f"name {name}", why)


# ── coref ─────────────────────────────────────────────────────────────────

def pronoun_kind(readings):
    for r in readings:
        lemma, tags, comp = reading_info(r)
        if comp or lemma.lower() != "prpers" or "p3" not in tags:
            continue
        if not (tags[0] == "prn" and ("subj" in tags or "obj" in tags)
                or tags[:2] == ["det", "pos"]):
            continue
        if "nt" in tags and "sg" in tags:
            return "it"
        if "mf" in tags and "pl" in tags:
            return "they"
    return None


def retag(readings, kind):
    old, new = ("<nt>", "<ut>") if kind == "it" else ("<mf>", "<nt>")
    out = []
    for r in readings:
        lemma, tags, _ = reading_info(r)
        if lemma.lower() == "prpers" and "p3" in tags and tags[0] in ("prn", "det"):
            r = r.replace(old, new)
        out.append(r)
    return out


def load_classes():
    classes = {}
    with open(os.path.join(HERE, "qgb-anaphor.tsv"), encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                continue
            word, cls = line.rstrip("\n").split("\t")
            classes[word] = set(cls.split(","))
    return classes


def bidix_targets(lemmas):
    """English noun lemma -> Globasa lemmas from the pair's own bidix."""
    lemmas = sorted(lemmas)
    if not lemmas:
        return {}
    esc = lambda s: re.sub(r"([\^$/<>@*\\\[\]{}])", r"\\\1", s)
    inp = "".join(f"^{esc(l)}<n><sg>$\n" for l in lemmas)
    out = subprocess.run(["lt-proc", "-b", os.path.join(HERE, "eng-qgb.autobil.bin")],
                         input=inp, capture_output=True, text=True).stdout
    result = {}
    for lemma, lu in zip(lemmas, TOKEN.findall(out)):
        targets = SLASH.split(lu)[1:]
        result[lemma] = [unescape(t.split("<", 1)[0]) for t in targets
                         if t and not t.startswith("@")]
    return result


def noun_class(word, targets, classes):
    """('te'|'to'|None, why) for an antecedent head noun."""
    lemma = word["lemma"].lower()
    qgb = targets.get(lemma, [])
    labels = set().union(*(classes.get(g, set()) for g in qgb)) if qgb else set()
    lex = set(word.get("lexfiles") or [])
    wn = "to" if lex and lex <= INANIMATE else "te" if lex and lex <= ANIMATE else None
    unlabelled = [g for g in qgb if not classes.get(g)]
    if len(labels) == 1:
        cls = next(iter(labels))
        if wn and wn != cls:
            return None, f"{lemma}: Globasa {'/'.join(qgb)} {cls} but WordNet {wn}"
        if unlabelled and wn != cls:    # ray -> radya (?) / hongyo (te): a minority sense decides
            return None, (f"{lemma}: {'/'.join(unlabelled)} without pronoun and WordNet "
                          f"{'mixed' if not wn else wn}")
        if unlabelled:
            return cls, (f"{lemma} -> {'/'.join(qgb)} ({cls}; fallback: WordNet {wn} for "
                         f"{'/'.join(unlabelled)})")
        return cls, f"{lemma} -> {'/'.join(qgb)} ({cls})"
    if labels:
        return None, f"{lemma} -> {'/'.join(qgb)} has te and to senses"
    if wn:
        return wn, (f"{lemma} (fallback: no Globasa pronoun for {'/'.join(qgb) or 'no bidix entry'};"
                    f" WordNet {','.join(sorted(lex))})")
    return None, f"{lemma}: no Globasa pronoun, WordNet mixed"


def controls(w, words):
    """The pronoun is the subject or object of a verb with an xcomp/ccomp (control: an agent)."""
    if any(x["head"] == w["i"] and x["deprel"] in ("xcomp", "ccomp") for x in words):
        return True
    if w["deprel"] in ("nsubj", "obj", "iobj") and w["head"] >= 0:
        return any(x["head"] == w["head"] and x["deprel"] == "xcomp" for x in words)
    return False


def clause_subject(w, words):
    """(subject word, how) of the clause a possessive sits in, or (None, why).

    Climbs from the possessive through its heads to the first predicate. A possessive inside the
    subject itself ("His mother called") has no reflexive reading. Subjectless predicates take
    their controller: xcomp/conj/advcl -> the parent's subject ("decided to sell his car",
    "stood up and took his hat", "pointing his wing"), acl -> the modified noun. Object control
    ("helps her add ... to her map") and appositions abstain, as the gold does."""
    node = w
    while node["head"] >= 0:
        if node["deprel"].startswith("nsubj"):
            return None, "possessive inside the subject"
        if node["deprel"] in ("csubj",):
            return None, "possessive inside a clausal subject"
        if node["deprel"] == "appos":
            return None, "possessive in an apposition"   # gold: "the bats, her new family" -> tesu
        node = words[node["head"]]
        if node["upos"] in ("VERB", "AUX", "ADJ") or node["head"] < 0 or any(
                x["head"] == node["i"] and x["deprel"].startswith("nsubj") for x in words):
            break
    seen = set()
    while node["i"] not in seen:
        seen.add(node["i"])
        subj = [x for x in words if x["head"] == node["i"] and x["deprel"].startswith("nsubj")]
        if subj and "PronType=Rel" in subj[0]["feats"] and node["deprel"] == "acl:relcl" \
                and node["head"] >= 0:
            # "his wife who had been before her marriage Lady Laura Keene": who = wife
            return words[node["head"]], "relative-clause subject's antecedent"
        if subj:
            return subj[0], "subject"
        parent = words[node["head"]] if node["head"] >= 0 else None
        if parent is None:
            return None, "no subject"
        if node["deprel"] == "xcomp":
            if any(x["head"] == parent["i"] and x["deprel"] in ("obj", "iobj") for x in words):
                return None, "object control"   # gold: "helps her add ... to her map" -> tesu
            node = parent
        elif node["deprel"] in ("conj", "advcl"):
            node = parent               # "pointing his wing", "planning her next stops"
        elif node["deprel"] == "acl" and parent["upos"] in ("NOUN", "PROPN"):
            return parent, "modified noun"  # "a home ... waiting to share its secrets"
        elif node["deprel"] == "acl":
            node = parent               # "know how to find her home": acl of how
        elif node["deprel"] in ("obj", "ccomp") and node["upos"] in ("ADV", "PRON", "SCONJ"):
            node = parent               # wh-infinitive (how/what/where to ...): main subject
        else:
            return None, f"subjectless {node['deprel']} clause"
    return None, "no subject"


def chain_of(w, chains):
    return next((k for k, c in enumerate(chains) if w["i"] in {m["head"] for m in c}), None)


AGREE = {"he": "his", "she": "her", "it": "its", "they": "their"}


def ancestors(w, words):
    out, node = set(), w
    while node["head"] >= 0 and node["i"] not in out:
        out.add(node["i"])
        node = words[node["head"]]
    return out | {node["i"]}


def other_candidates(subj, poss, words):
    """Nouns/pronouns other than the subject on the subject's predicate, outside the
    possessive's own phrase ("thanked Oliver for his hospitality": Oliver)."""
    pred = subj["head"]
    mine = ancestors(poss, words)
    return [x for x in words if x["head"] == pred and x["i"] not in mine and x["i"] != subj["i"]
            and x["upos"] in ("NOUN", "PROPN", "PRON") and x["deprel"] in ("obj", "iobj", "obl")]


def coreferent(subj, poss, chains, words):
    """(True/False, how): same chain; or, when coref did not put them in different chains, a
    subject pronoun agreeing with the possessive (he/his, she/her, it/its, they/their)."""
    a, b = chain_of(subj, chains), chain_of(poss, chains)
    if a is not None and a == b:
        return True, ""
    if a is not None and b is not None:
        return False, "different coreference chains"
    if AGREE.get(subj["text"].lower()) == poss["text"].lower():
        rivals = other_candidates(subj, poss, words)
        if rivals:
            return False, f"not linked by coref; {rivals[0]['text']} could also be the owner"
        return True, " (fallback: coref did not link them; subject pronoun agrees, no other candidate)"
    return False, "not linked by coref"


def possessive_p3(readings):
    return any(reading_info(r)[0].lower() == "prpers" and reading_info(r)[1][:2] == ["det", "pos"]
               and "p3" in reading_info(r)[1] for r in readings)


def make_reflexive(readings):
    """prpers<det><pos><p3>... -> prpers<det><pos><ref><p3>... (bidix: se<det><pos> = sesu);
    other analyses (its<det><pos><sp>) are dropped so the tagger cannot fall back to them."""
    out = [r.replace("<det><pos>", "<det><pos><ref>", 1) for r in readings
           if reading_info(r)[0].lower() == "prpers" and reading_info(r)[1][:2] == ["det", "pos"]]
    return out or readings


def flag_reactivation(words, chains):
    """Trace-only post-edit flags for "the" NPs that may want hin: the referent was mentioned
    before, but not in the previous sentence (reactivation). The output keeps the bare noun
    (Globasa ∅). On the Vanege gold this caught 4 of 4 hin, with 53 false alarms in 163, so it
    flags for a human and never inserts (definiteness/REPORT.md)."""
    for w in words:
        if w["lemma"].lower() != "the" or w["deprel"] != "det" or w["head"] < 0:
            continue
        head = words[w["head"]]
        if head["upos"] not in ("NOUN", "PROPN", "ADJ"):
            continue
        k = chain_of(head, chains)
        if k is None:
            continue
        before = [words[m["head"]] for m in chains[k]
                  if m["start"] < w["i"] and m["head"] != head["i"]]
        if not before or any(b["sent"] == head["sent"] - 1 for b in before):
            continue
        last = max(before, key=lambda b: b["i"])
        np_text = " ".join(x["text"] for x in words[w["i"]:head["i"] + 1])
        sentence = " ".join(x["text"] for x in words if x["sent"] == head["sent"])
        trace(np_text, "hin? (post-edit)",
              f"reactivation: last mentioned {head['sent'] - last['sent']} sentence(s) back"
              f" as '{last['text']}'; output keeps ∅; sentence {head['sent'] + 1}: {sentence}")


PERSONAL = {"he", "him", "his", "himself", "she", "her", "hers", "herself"}


def person_chain(chain, words):
    """Does the chain call its referent he/she (a person)?"""
    return any(words[m["head"]]["text"].lower() in PERSONAL and words[m["head"]]["upos"] == "PRON"
               for m in chain)


def stage_coref(blanks, lus, words, aligned, chains):
    if TRACE:
        flag_reactivation(words, chains)
    todo = []
    for k, w in aligned.items():
        fields = SLASH.split(lus[k])
        if possessive_p3(fields[1:]):
            subj, how = clause_subject(w, words)
            same, note = coreferent(subj, w, chains, words) if subj is not None else (False, how)
            if same:
                lus[k] = "/".join([fields[0]] + make_reflexive(fields[1:]))
                trace(fields[0], "sesu", f"coreferent with {how} {subj['text']}{note}")
                continue                # sesu does not inflect: no animacy retag needed
            trace(fields[0], "not sesu", how if subj is None else f"{how} {subj['text']}: {note}")
        kind = pronoun_kind(fields[1:])
        if kind:
            todo.append((k, w, kind))
    if not todo:
        return
    classes = load_classes()
    nouns = {}
    for chain in chains:
        for m in chain:
            h = words[m["head"]]
            if h["upos"] == "NOUN":
                nouns[h["lemma"].lower()] = h
    targets = bidix_targets(nouns)
    for k, w, kind in todo:
        surface = SLASH.split(lus[k])[0]
        chain = next((c for c in chains
                      if any(m["start"] == w["i"] and m["end"] == w["i"] + 1 for m in c)), None)
        if chain is None:
            trace(surface, "keep", "no coreference chain")
            continue
        verdicts, why, ok = [], [], True
        for m in chain:
            h = words[m["head"]]
            if h["i"] == w["i"] or h["upos"] == "PRON":
                continue
            if h["upos"] == "PROPN" and person_chain(chain, words):
                # a name the chain also calls he/she is a person: te (no NER: OntoNotes-trained)
                verdicts.append("te")
                why.append(f"{h['text']}: name of a person (he/she in the chain)")
                continue
            if h["upos"] != "NOUN":
                ok = False
                why.append(f"{h['text']} is {h['upos']}")
                break
            if any(words[j]["deprel"] == "conj" and words[j]["head"] == h["i"]
                   for j in range(m["start"], m["end"])):
                ok = False
                why.append(f"{h['text']}: coordinated antecedent")
                break
            if kind == "it" and "Number=Plur" in h["feats"]:
                ok = False
                why.append(f"{h['text']}: plural antecedent for it")
                break
            cls, reason = noun_class(h, targets, classes)
            verdicts.append(cls)
            why.append(reason)
        want = "te" if kind == "it" else "to"
        if kind == "they" and ok and controls(w, words):
            ok = False                  # "offered them to sit", "they wanted to go": agents
            why.append(f"{surface} controls a clause (agent)")
        if ok and verdicts and all(v == want for v in verdicts):
            fields = SLASH.split(lus[k])
            lus[k] = "/".join([fields[0]] + retag(fields[1:], kind))
            trace(surface, "te" if kind == "it" else "oto", "; ".join(why))
        else:
            trace(surface, "keep", "; ".join(why) or "no noun antecedent")


# ── title case ────────────────────────────────────────────────────────────

ANALYSER = os.path.join(HERE, "eng.automorf.bin")
TITLE_SMALL = {"a", "an", "the", "of", "and", "or", "in", "on", "at", "to", "for", "with", "from", "by"}


def title_case(stream):
    """A heading in Title Case (The Wise Old Owl, The House of Many Rooms): every content word
    is capitalised, so the analyser reads Wise, House as names (np) or keeps the capital in the
    lemma (Little<adj>), and the bidix has neither. In such a line a capitalised word after the
    first that has a lower-case analysis without a name reading gets that analysis (wise<adj>,
    little<adj>); a word that is a name in
    lower case too, or only a name (Tim, Flafi), keeps its readings. A line is a heading when it
    has 2+ words, every word is capitalised except TITLE_SMALL words, and no sentence ends in it."""
    lines = stream.split("\n")
    todo = {}
    for li, line in enumerate(lines):
        units = list(TOKEN.finditer(line))
        surf = [SLASH.split(m.group(1), 1)[0] for m in units]
        words = [s for s in surf if s[:1].isalpha()]
        if len(words) < 2 or any(s in (".", "!", "?") or s.endswith((".", "!", "?")) for s in surf[:-1]):
            continue
        if not all(w[0].isupper() or w.lower() in TITLE_SMALL for w in words):
            continue
        for k, (m, s) in enumerate(zip(units, surf)):
            if k > 0 and s[:1].isupper() and s[1:].islower():
                todo[(li, k)] = s.lower()
    if not todo:
        return stream
    low = sorted(set(todo.values()))
    out = subprocess.run(["lt-proc", "-w", ANALYSER], input="\n".join(low) + "\n",
                         capture_output=True, text=True).stdout.split("\n")
    readings = {}
    for w, o in zip(low, out):
        m = TOKEN.search(o)
        if m:
            rs = SLASH.split(m.group(1))[1:]
            if rs and not any(r.startswith("*") or "<np>" in r for r in rs):
                readings[w] = rs
    orig = {}
    for (li, k) in todo:
        m = list(TOKEN.finditer(lines[li]))[k]
        orig[(li, k)] = [r for r in SLASH.split(m.group(1))[1:] if "<np>" not in r]   # a name always passes
    can = translatable([r for rs in readings.values() for r in rs] + [r for rs in orig.values() for r in rs])
    for (li, k), w in todo.items():
        # only where a lower-case reading translates (Dutch stays: dutch has no bidix entry)
        if w in readings and any(can.get(r) for r in readings[w]):
            units = list(TOKEN.finditer(lines[li]))
            m = units[k]
            surface = SLASH.split(m.group(1), 1)[0]
            new = "^" + "/".join([surface] + readings[w]) + "$"
            lines[li] = lines[li][:m.start()] + new + lines[li][m.end():]
            trace(surface, "title case", f"lower-case readings of a heading word: {'/'.join(readings[w])}")
    return "\n".join(lines)


# ── main ──────────────────────────────────────────────────────────────────

stream = sys.stdin.read()
if STAGE not in ("pos", "coref"):
    sys.exit("usage: eng-qgb-neural.py pos|coref")
if STAGE == "pos" and "^" in stream:
    stream = title_case(stream)
if os.environ.get("ENG_QGB_NEURAL", "1") == "0" or "^" not in stream:
    sys.stdout.write(stream)
    sys.exit(0)
blanks, lus = parse(stream)
text, spans = to_text(blanks, lus)
try:
    result = analyze(text)
except Exception as e:                   # service down: rule-based behaviour, labelled
    print(f"eng-qgb-neural {STAGE}: (fallback: NLP service unavailable at {URL}: {e};"
          f" rule-based {'PoS' if STAGE == 'pos' else 'anaphora'} only)", file=sys.stderr)
    sys.stdout.write(stream)
    sys.exit(0)
words = result["words"]
aligned = align(spans, words)
if STAGE == "pos":
    stage_pos(blanks, lus, words, aligned)
    stage_names(lus, words, aligned)
    stage_that(lus, aligned)
else:
    stage_coref(blanks, lus, words, aligned, result["coref"])
sys.stdout.write(render(blanks, lus))
