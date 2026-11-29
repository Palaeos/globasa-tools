"""Shared neural annotation step for the X->qgb pairs (copied into each pair at build, like
qgb-story.py):  qgb-neural.py LANG STAGE   (LANG = eng spa fra deu nld)

  parse   after cg-proc -w, before the tagger. Uses the dependency parse of the per-language
          NLP service (qgb-nlp-service.py; eng-nlp-service.py; fra-nlp-service.py):
            questions  a yes/no question (finite main clause ending in "?", no interrogative
                       word in the main clause) gets a [KAM] superblank before its first word;
                       qgb-kam.py turns it into kam after generation [xwexi 09: kam + statement].
                       Fragments and wh-questions get [NOKAM], so that rule-based kam (the
                       Spanish postformat's ¿…? rule) does not fire either.
            se (spa)   passive se (present tense, postverbal subject that is a thing: Se venden
                       casas) and impersonal se (a clause as subject: Se dice que ...) become the
                       impersonal subject uno<prn><tn><impers> -> ren (word list: ren = uno, se):
                       Ren maydo baytu, Ren loga ki ... Reflexive and pronominal se are left to
                       the rtx (Juan se lava -> Yohan woxa se; María se fue -> Maria le idi).
  coref   after the parse stage, before the tagger. A coreference chain decides the referent of
          third-person pronouns and possessives (spa: él/lo/le, suyo):
             <crfnt> / <crfut>  every noun antecedent is to / te (Globasa class of its bidix
                                translations, qgb-anaphor.tsv first); the rtx reads it before
                                apertium-anaphora's heuristic antecedent; a noun referent also
                                drops the neuter clitic reading (lo<prn><pro><p3><nt>)
             <ref>              a possessive coreferent with its clause subject -> sesu
          and dropped subjects (spa): a zero mention (empty subject node, predicted by the coref
          model) whose chain has only to nouns gets an inserted él<prn><tn><p3><m><n><crfnt>
          before its verb, so the rtx's pro-drop pronoun is to/oto instead of te/ete
          (Compré una mesa. Es muy bonita. -> ... To sen daymo meli).
  focus   after every coref/parse step, before the tagger (all five pairs). den-/hin- reference
          focus tracking from the coreference chains (rules at stage_focus): <den> -> dente /
          denete / dento / denoto / densu, <hin> -> hinte / hinete / hinto / hinoto, a third
          competing character -> its latest name/noun. Separate state per te/ete/to/oto and for
          narration vs dialogue (quotation marks). AP_SETVAR=nofocus switches it off.

Pair-specific items live in an optional plugin, qgb-neural-LANG.py in the pair directory (see
the end of this file). The step only adds markers or removes/retags readings, never the last reading. When the service
is not reachable, or QGB_NEURAL=0, the stream passes through unchanged (the first case with a
fallback note on stderr). QGB_NEURAL_TRACE=<file> appends one TSV line per decision.
Reads the whole input: the parse and coreference need the context."""
import json
from collections import Counter
import os
import re
import sys
import urllib.request

LANG = sys.argv[1] if len(sys.argv) > 1 else ""
STAGE = sys.argv[2] if len(sys.argv) > 2 else ""
PORTS = {"eng": 8597, "fra": 8598, "spa": 8599, "deu": 8600, "nld": 8601,
         "jpn": None}   # jpn: no service; qgb-neural-jpn.py builds the analysis from the stream
URL = os.environ.get("QGB_NLP_URL", f"http://127.0.0.1:{PORTS.get(LANG, 0)}") + "/analyze"
TRACE = os.environ.get("QGB_NEURAL_TRACE")

TOKEN = re.compile(r"\^((?:[^$\\]|\\.)*)\$")
SUPERBLANK = re.compile(r"\[(?:[^\]\\]|\\.)*\]")
SLASH = re.compile(r"(?<!\\)/")
TAG = re.compile(r"<([^>]+)>")

# interrogative words, for parsers that leave PronType off adverbs (lower-cased forms)
WH = {
    "eng": {"what", "who", "whom", "whose", "which", "where", "when", "why", "how"},
    "spa": {"qué", "quién", "quiénes", "cuál", "cuáles", "dónde", "adónde", "cuándo", "cómo",
            "cuánto", "cuánta", "cuántos", "cuántas"},
    "fra": {"que", "qu'", "quoi", "qui", "quel", "quelle", "quels", "quelles", "où", "quand",
            "comment", "combien", "pourquoi", "lequel", "laquelle", "lesquels", "lesquelles"},
    "deu": {"was", "wer", "wen", "wem", "wessen", "welche", "welcher", "welches", "welchem",
            "welchen", "wo", "wann", "wie", "warum", "weshalb", "wieso", "woher", "wohin",
            "womit", "wofür", "worüber", "wozu"},
    "nld": {"wat", "wie", "wiens", "welke", "welk", "waar", "wanneer", "hoe", "waarom",
            "hoeveel", "waarmee", "waarover", "waarvoor"},
}
SUBORDINATE = {"ccomp", "advcl", "acl", "acl:relcl", "xcomp", "csubj", "parataxis"}

HERE = os.path.dirname(os.path.abspath(__file__))
# per language: third-person pronoun and possessive lemmas the rtx resolves (its p3_anaphors)
PRONOUNS = {"spa": {"él", "lo", "le"}}
POSSESSIVES = {"spa": {"suyo"}}
PRODROP = {"spa"}
# possessive lemmas that cover all persons in the analyser (deu prpers<det><pos>...): require <p3>
POSS_NEEDS_P3 = set()
QGB_CLASS = {"nt": "nt", "ut": "ut", "m": "ut", "f": "ut"}   # GD: no recorded pronoun
TE_TO = {"te": "ut", "to": "nt"}


def trace(*fields):
    if TRACE:
        with open(TRACE, "a", encoding="utf-8") as f:
            f.write("\t".join([LANG, STAGE, *map(str, fields)]) + "\n")


def unescape(s):
    return re.sub(r"\\(.)", r"\1", s)


# ── stream <-> text ───────────────────────────────────────────────────────

def parse(stream):
    parts = TOKEN.split(stream)
    return parts[0::2], parts[1::2]              # blanks (len n+1), LUs (len n)


def destxt_dot(blanks, lus):
    """Index of apertium-destxt's extra final "." glued to the final punctuation ("va..": one
    token for the parser, which spoils the last sentence's parse), or None. It stays in the
    stream but is left out of the text sent to the service (found by the French agent)."""
    n = len(lus)
    if n < 2 or blanks[n - 1] != "" or SLASH.split(lus[-1], 1)[0] != ".":
        return None
    if not any("<sent>" in r or "<punct>" in r for r in SLASH.split(lus[-2])[1:]):
        return None
    return n - 1


def to_text(blanks, lus):
    text, spans = [], []
    pos = 0
    skip = destxt_dot(blanks, lus)
    for k, (blank, lu) in enumerate(zip(blanks, lus)):
        if k == skip:
            spans.append((pos, pos))       # empty span: no service word maps to it
            continue
        plain = SUPERBLANK.sub("", blank)
        # a newline travels inside a superblank ([\n]): it is a sentence break; visible
        # characters the analyser left in a blank stay (celui-ci: *Celui, "-", *ci; an opening ‘)
        visible = unescape(plain).strip()
        sep = "\n\n" if "\n" in blank else (
            (" " if plain[:1].isspace() else "") + visible + (" " if plain[-1:].isspace() else "")
            if visible else (" " if plain else ""))
        if pos == 0:
            sep = ""
        surface = unescape(SLASH.split(lu, 1)[0])
        text.append(sep + surface)
        pos += len(sep)
        spans.append((pos, pos + len(surface)))
        pos += len(surface)
    return "".join(text), spans


def render(blanks, lus):
    return "".join(b + "^" + l + "$" for b, l in zip(blanks, lus)) + blanks[-1]


def analyze(text):
    req = urllib.request.Request(URL, data=json.dumps({"text": text}).encode(),
                                 headers={"Content-Type": "application/json"})
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never proxy localhost
    with direct.open(req, timeout=1200) as r:
        return json.loads(r.read())


def lu_of_words(spans, words):
    """word index -> LU index covering the word's first character."""
    starts = sorted((s, e, k) for k, (s, e) in enumerate(spans))
    out, j = {}, 0
    for w in words:
        while j < len(starts) and starts[j][1] <= w["start"]:
            j += 1
        if j < len(starts) and starts[j][0] <= w["start"] < starts[j][1]:
            out[w["i"]] = starts[j][2]
    return out


# ── shared helpers ────────────────────────────────────────────────────────

def reading_info(reading):
    """(lemma, tags, compound) of one analysis, from its first part."""
    first = re.split(r"(?<!\\)\+", reading, 1)
    lemma = first[0].split("<", 1)[0]
    return lemma, TAG.findall(first[0]), len(first) > 1


def bidix(readings):
    """reading -> Globasa target analyses (lt-proc -b on the bare analysis)."""
    import subprocess
    readings = sorted(set(readings))
    if not readings:
        return {}
    # jpn: look the word up without its particle and the anaphora tags (<coref:...>)
    query = [re.sub(r"<coref:[^>]*>", "", re.split(r"(?<!\\)\+", r, 1)[0]) if COMPOUND_OK else r
             for r in readings]
    out = subprocess.run(["lt-proc", "-b", os.path.join(HERE, f"{LANG}-qgb.autobil.bin")],
                         input="".join(f"^{q}$\n" for q in query),
                         capture_output=True, text=True).stdout
    return {r: [t for t in SLASH.split(lu)[1:] if t and t[0] not in "@*#"]
            for r, lu in zip(readings, TOKEN.findall(out))}


def load_anaphor():
    """Globasa word -> {'ut','nt'} from qgb-anaphor.tsv (anaphor_to_apertium.py)."""
    out = {}
    try:
        with open(os.path.join(HERE, "qgb-anaphor.tsv"), encoding="utf-8") as f:
            for line in f:
                if not line.startswith("#"):
                    word, cls = line.rstrip("\n").split("\t")
                    out[word] = {TE_TO[c] for c in cls.split(",")}
    except FileNotFoundError:
        print("qgb-neural: (fallback: no qgb-anaphor.tsv; bidix gender tags only)", file=sys.stderr)
    return out


def noun_class(lu, targets, anaphor):
    """('nt'|'ut'|None, why) for a noun LU: the Globasa class of its translations."""
    for r in SLASH.split(lu)[1:]:
        tc = term_class(reading_info(r)[0])
        if tc:
            return tc, f"{reading_info(r)[0]}: the work's supplement"
    qgb = []
    for r in SLASH.split(lu)[1:]:
        if reading_info(r)[1][:1] != ["n"]:
            continue
        for t in targets.get(r, []):
            lemma, tags, _ = reading_info(t)
            labels = anaphor.get(lemma)
            if labels is None:
                g = next((x for x in tags if x in QGB_CLASS), None)
                labels = {QGB_CLASS[g]} if g else None
            if (lemma, labels) not in qgb:
                qgb.append((lemma, labels))
    names = "/".join(l for l, _ in qgb) or "no bidix entry"
    if not qgb or qgb[0][1] is None:
        return None, f"{names}: no Globasa pronoun for the default translation"
    known = set().union(*(c for _, c in qgb if c))
    if len(known) != 1:
        return None, f"{names}: te and to senses"
    cls = next(iter(known))
    unlabelled = [l for l, c in qgb if c is None]
    note = f"; fallback: no pronoun recorded for {'/'.join(unlabelled)}" if unlabelled else ""
    return cls, f"{names} ({'to' if cls == 'nt' else 'te'}{note})"


# ── parse: yes/no questions ───────────────────────────────────────────────

def feats(w):
    return dict(kv.split("=", 1) for kv in w["feats"].split("|") if "=" in kv)


def main_clause(w, words):
    """Does w sit in the main clause (no subordinate relation on the way to the root)?"""
    seen = set()
    while w["head"] >= 0 and w["i"] not in seen:
        seen.add(w["i"])
        if w["deprel"] in SUBORDINATE:
            return False
        w = words[w["head"]]
    return True


def finite(w, words):
    if w["upos"] in ("VERB", "AUX") and feats(w).get("VerbForm", "Fin") == "Fin":
        return True
    return any(x["head"] == w["i"] and x["upos"] == "AUX" and feats(x).get("VerbForm", "Fin") == "Fin"
               for x in words)


def stage_questions(blanks, lus, words, lu_at):
    by_sent = {}
    for w in words:
        by_sent.setdefault(w["sent"], []).append(w)
    for sent in by_sent.values():
        # Spanish "Si ..., ¿te enfadarás?": the question is the clause after a mid-sentence ¿
        inv = [j for j, w in enumerate(sent) if w["text"] == "¿"]
        if inv and inv[-1] > 0 and inv[-1] + 1 < len(sent):
            sent = sent[inv[-1] + 1:]
        last = next((w for w in reversed(sent) if w["upos"] != "PUNCT" or "?" in w["text"]), None)
        tail = [w["text"] for w in sent[-3:] if w["upos"] == "PUNCT"]
        if not any("?" in t for t in tail):
            continue
        ids = {w["i"] for w in sent}
        root = next((w for w in sent if w["head"] < 0 or w["head"] not in ids), None)
        first = sent[0]
        surface = " ".join(w["text"] for w in sent)[:80]
        k0 = lu_at.get(first["i"])
        if root is None or not finite(root, words):
            if k0 is not None:
                blanks[k0] = blanks[k0] + "[NOKAM]"
            trace(surface, "no kam", "no finite main clause (fragment)")
            continue
        wh = [w for w in sent if ("Int" in feats(w).get("PronType", "") or w["text"].lower() in WH.get(LANG, ()))
              and main_clause(w, words)]
        if wh:
            if k0 is not None:
                blanks[k0] = blanks[k0] + "[NOKAM]"
            trace(surface, "no kam", f"wh-question: {wh[0]['text']}")
            continue
        # kam goes before the main clause: "Si ..., ¿te enfadarás?" -> eger ..., kam yu xa ...
        start = next((w for w in sent if w["upos"] != "PUNCT" and main_clause(w, words)), first)
        k = lu_at.get(start["i"])
        if k is None or last is None:
            continue
        blanks[k] = blanks[k] + "[KAM]"
        trace(surface, "kam", "yes/no question (finite main clause, no interrogative)")


# ── parse: Spanish se ─────────────────────────────────────────────────────

def stage_se(lus, words, lu_at):
    if LANG != "spa":
        return
    anaphor = load_anaphor()
    todo = []
    for w in words:
        if w["text"].lower() != "se" or w["upos"] != "PRON" or w["head"] < 0:   # stanza lemma: él
            continue
        v = words[w["head"]]
        if v["upos"] != "VERB" or w["i"] not in lu_at:
            continue
        kids = [x for x in words if x["head"] == v["i"]]
        if any(x["upos"] == "PRON" and x["lemma"].lower() in ("lo", "él") and x["i"] > w["i"] for x in kids):
            continue                    # se lo dije: se = dative le
        csubj = [x for x in kids if x["deprel"].startswith("csubj")]
        subj = [x for x in kids if x["deprel"].startswith("nsubj")]
        f = feats(v)
        why = None
        if csubj and not subj:
            why = f"impersonal: clausal subject ({csubj[0]['text']})"
        elif (len(subj) == 1 and subj[0]["i"] > v["i"] and subj[0]["upos"] == "NOUN"
              and f.get("Tense") == "Pres" and f.get("Mood", "Ind") == "Ind" and subj[0]["i"] in lu_at):
            todo.append((w, v, subj[0]))
            continue
        if why:
            k = lu_at[w["i"]]
            lus[k] = SLASH.split(lus[k])[0] + "/uno<prn><tn><impers><p3><mf><sg>"
            trace(w["text"], "ren", why)
    if not todo:
        return
    targets = bidix([r for _, _, n in todo for r in SLASH.split(lus[lu_at[n["i"]]])[1:]])
    for w, v, n in todo:
        cls, reason = noun_class(lus[lu_at[n["i"]]], targets, anaphor)
        if cls != "nt":
            trace(w["text"], "keep", f"postverbal subject {n['text']}: {reason}")
            continue
        k = lu_at[w["i"]]
        lus[k] = SLASH.split(lus[k])[0] + "/uno<prn><tn><impers><p3><mf><sg>"
        trace(w["text"], "ren", f"passive se: {v['text']} (present) + thing {n['text']} -> {reason}")


# ── coref ─────────────────────────────────────────────────────────────────

def chain_of(w, chains):
    return next((k for k, c in enumerate(chains)
                 if any("zero" not in m and (m["head"] == w["i"] or (m["start"] == w["i"] and m["end"] == w["i"] + 1))
                        for m in c)), None)


def clause_subject(w, words):
    """Subject of the clause a possessive sits in (UD), or (None, why)."""
    node = w
    while node["head"] >= 0:
        if node["deprel"].startswith("nsubj") or node["deprel"].startswith("csubj"):
            return None, "possessive inside the subject"
        if node["deprel"] == "appos":
            return None, "possessive in an apposition"
        node = words[node["head"]]
        if node["upos"] in ("VERB", "AUX", "ADJ") or node["head"] < 0:
            break
    subj = [x for x in words if x["head"] == node["i"] and x["deprel"].startswith("nsubj")]
    return (subj[0], "subject") if subj else (None, "no overt subject")


def anaphor_kind(readings, w=None):
    """'prn' / 'poss' when the LU is a third-person pronoun or possessive the rtx resolves.
    When both kinds are among the readings (Dutch haar, zijn: possessive, pronoun, verb), the
    parse word decides: DET or Poss=Yes -> poss, PRON -> prn."""
    kinds = []
    for r in readings:
        lemma, tags, comp = reading_info(r)
        if comp or not tags:
            continue
        if lemma.lower() in PRONOUNS.get(LANG, ()) and tags[0] == "prn" and "p3" in tags:
            kinds.append("prn")
        if lemma.lower() in POSSESSIVES.get(LANG, ()) and tags[:2] == ["det", "pos"] \
                and (LANG not in POSS_NEEDS_P3 or "p3" in tags):
            kinds.append("poss")
    if len(set(kinds)) > 1 and w is not None:
        if w["upos"] == "DET" or "Poss=Yes" in w["feats"]:
            return "poss"
        if w["upos"] == "PRON":
            return "prn"
    return kinds[0] if kinds else None


def add_tag(readings, kind, tag):
    """Append the referent tag to the pronoun readings; a noun referent drops the neuter
    clitic reading (lo<prn><pro><p3><nt>), which the tagger may otherwise prefer."""
    lemmas = PRONOUNS.get(LANG, ()) if kind == "prn" else POSSESSIVES.get(LANG, ())
    out = []
    for r in readings:
        lemma, tags, comp = reading_info(r)
        if not comp and lemma.lower() in lemmas and tags and tags[0] in ("prn", "det"):
            if kind == "prn" and "nt" in tags and any("nt" not in reading_info(x)[1] for x in readings):
                continue
            r = r + f"<{tag}>"
        out.append(r)
    return out or readings


def person_name(h, lus, lu_word, entities):
    """A PROPN counts as a person (te) when NER tags its span PER (no other type for the same
    text) or the analyser gives the name <ant>."""
    if h["i"] in lu_word and any("<ant>" in r for r in SLASH.split(lus[lu_word[h["i"]]])[1:]):
        return "analyser <ant>"
    types = {e["type"] for e in entities if e["text"] == h["text"]}
    hit = any(e["start"] <= h["start"] < e["end"] and e["type"] == "PER" for e in entities)
    if hit and types <= {"PER"}:
        return "NER PER"
    if h["i"] in lu_word and any(r.startswith("*") or "<np>" not in r
                                 for r in SLASH.split(lus[lu_word[h["i"]]])[:2]) and not types:
        if given_name(h["text"]):
            return "fallback: English given-name list"
    return None


_GIVEN = {}
_GIVEN_SEX = {}


def given_name_sex(text):
    """m/f of a given name in the English analyser (Peter<np><ant><m>), if unambiguous."""
    if text not in _GIVEN_SEX:
        _GIVEN_SEX[text] = None
        if given_name(text):
            import subprocess
            out = subprocess.run(["lt-proc", os.path.join(HERE, "..", "apertium-qgb-eng", "eng.automorf.bin")],
                                 input=text + "\n", capture_output=True, text=True).stdout
            gs = {("m" if "<m>" in r else "f") for r in SLASH.split(TOKEN.findall(out)[0])[1:]
                  if "<np><ant>" in r and ("<m>" in r) != ("<f>" in r)} if TOKEN.findall(out) else set()
            _GIVEN_SEX[text] = gs.pop() if len(gs) == 1 else None
    return _GIVEN_SEX[text]


def given_name(text):
    """Is the word a given name only (np ant, no place reading) in the English analyser?"""
    if text not in _GIVEN:
        import subprocess
        path = os.path.join(HERE, "..", "apertium-qgb-eng", "eng.automorf.bin")
        if not os.path.exists(path):
            _GIVEN[text] = False
        else:
            out = subprocess.run(["lt-proc", path], input=text + "\n", capture_output=True,
                                 text=True).stdout
            readings = SLASH.split(TOKEN.findall(out)[0])[1:] if TOKEN.findall(out) else []
            # a person's name (given name or surname), never a place/organisation; other parts
            # of speech are capitalisation noise (Peter<vblex>: to peter out)
            names = [r for r in readings if "<np>" in r]
            _GIVEN[text] = (any("<ant>" in r for r in names)
                            and all("<ant>" in r or "<cog>" in r for r in names))
    return _GIVEN[text]


def chain_verdict(chain, skip, words, lus, lu_word, targets, anaphor, entities=()):
    cast = {m["cast_cls"] for m in chain if m.get("cast_cls")}
    if len(cast) == 1:
        return cast.pop(), "cast list"
    verdicts, why = [], []
    for m in chain:
        if "zero" in m:
            continue
        h = words[m["head"]]
        if h["i"] in skip or h["upos"] in ("PRON", "DET", "ADJ", "VERB", "AUX"):
            continue                    # anaphors (er, der, Letzterer, spa dropped subjects) do not decide
        if h["upos"] == "PROPN":
            how = person_name(h, lus, lu_word, entities)
            verdicts.append("ut" if how else None)
            why.append(f"{h['text']}: person name ({how})" if how else f"{h['text']}: name, not known as a person")
            continue
        if h["upos"] != "NOUN":
            verdicts.append(None)
            why.append(f"{h['text']} is {h['upos']}")
            continue
        if h["i"] not in lu_word:
            verdicts.append(None)
            why.append(f"{h['text']}: no Apertium unit")
            continue
        cls, reason = noun_class(lus[lu_word[h["i"]]], targets, anaphor)
        verdicts.append(cls)
        why.append(f"{h['lemma']} -> {reason}")
    ok = verdicts and None not in verdicts and len(set(verdicts)) == 1
    return (verdicts[0] if ok else None), "; ".join(why) or "no noun in the chain"


def stage_coref(blanks, lus, words, chains, lu_at, entities=()):
    anaphor = load_anaphor()
    heads = {m["head"] for c in chains for m in c if "zero" not in m}
    targets = bidix([r for i in heads if i in lu_at for r in SLASH.split(lus[lu_at[i]])[1:]])
    # pronouns and possessives
    for w in words:
        k = lu_at.get(w["i"])
        if k is None:
            continue
        fields = SLASH.split(lus[k])
        kind = anaphor_kind(fields[1:], w)
        if not kind:
            continue
        c = chain_of(w, chains)
        if kind == "poss" and c is not None:
            subj, how = clause_subject(w, words)
            if subj is not None and chain_of(subj, chains) == c:
                lus[k] = "/".join([fields[0]] + [r.replace("<det><pos>", "<det><pos><ref>", 1)
                                                 for r in fields[1:] if reading_info(r)[1][:2] == ["det", "pos"]])
                trace(fields[0], "sesu", f"coreferent with {how} {subj['text']}")
                continue
        if c is None:
            trace(fields[0], "keep", "no coreference chain (apertium-anaphora decides)")
            continue
        cls, why = chain_verdict(chains[c], {w["i"]}, words, lus, lu_at, targets, anaphor, entities)
        if cls:
            lus[k] = "/".join([fields[0]] + add_tag(fields[1:], kind, "crf" + cls))
            trace(fields[0], "to" if cls == "nt" else "te", why)
        else:
            trace(fields[0], "keep", why + " (apertium-anaphora decides)")
    # dropped subjects: zero mentions
    if LANG not in PRODROP:
        return
    start_of = {}
    for x in words:
        start_of.setdefault(x["sent"], x["i"])
    inserts = []
    for chain in chains:
        for m in chain:
            if "zero" not in m:
                continue
            sent, after = m["zero"][0], m["zero"][1]
            first = start_of.get(sent, 0) + after          # word right after the empty node
            sent_words = [x for x in words if x["sent"] == sent and x["i"] >= first]
            verb = next((x for x in sent_words if x["upos"] in ("VERB", "AUX")
                         and feats(x).get("VerbForm", "Fin") == "Fin" and feats(x).get("Person") == "3"
                         and not any(y["head"] == x["i"] and y["deprel"].startswith("nsubj") for y in words)), None)
            if verb is None or verb["i"] not in lu_at:
                continue
            # the Apertium unit must agree that this is a finite 3rd-person verb
            # (stanza read "trabajo" as a verb where the analyser has trabajo<n>)
            if not any(reading_info(r)[1][:1] and reading_info(r)[1][0] in ("vblex", "vbser", "vbmod", "vbhaver")
                       and "p3" in reading_info(r)[1] for r in SLASH.split(lus[lu_at[verb["i"]]])[1:]):
                trace(verb["text"], "keep", "dropped subject: Apertium has no finite 3rd-person verb reading")
                continue
            cls, why = chain_verdict(chain, set(), words, lus, lu_at, targets, anaphor, entities)
            if cls != "nt":
                trace(verb["text"], "keep", f"dropped subject: {why}")
                continue
            number = "pl" if feats(verb).get("Number") == "Plur" else "sg"
            inserts.append((lu_at[verb["i"]], number, why, verb["text"]))
    for k, number, why, vtext in sorted(set(inserts), reverse=True):
        # a sentence-initial verb hands its capital to the inserted pronoun
        fields = SLASH.split(lus[k])
        cap = fields[0][:1].isupper() and all(reading_info(r)[0][:1].isupper() for r in fields[1:])
        if cap:
            lus[k] = "/".join([fields[0][:1].lower() + fields[0][1:]]
                              + [r[:1].lower() + r[1:] for r in fields[1:]])
        pron = "Él" if cap else "él"
        lus.insert(k, f"{pron}/{pron}<prn><tn><p3><m><{number}><crfnt>")
        blanks.insert(k + 1, " ")
        trace(vtext, "to (dropped subject)", why)


# ── focus: den-/hin- reference tracking ───────────────────────────────────
#
# The user's guidelines (2026-11-23, illustrated by "Preata de Mansenyor Quin fal Agatha
# Christie"): focus is tracked separately per category (te, ete, to, oto) and per register
# (narration, dialogue).
#   new focus  a noun/name that is the subject of a clause (or a verbless sentence), when the
#              current focus has not been referred to earlier in the sentence; the mention that
#              established a focus does not count, so one sentence can switch several times
#              ("Hay Tom ...; hay Sir Richard ..., ji juniyen hu Senyor Satterthwaite ...")
#   te         the focus
#   dente      the secondary referent (the only other competitor of the category in this or the
#              previous sentence), focus kept; reduced to te when the focus was referred to
#              earlier in the same clause (or the clause has no overt subject); possessive densu
#   hinte      the secondary referent as subject of the main clause: it becomes the focus
#   noun       a third competitor of the same category: the pronoun is replaced by the chain's
#              latest noun or name (possessives: trace only, "noun? (post-edit)"); also the
#              first pronoun of a register with no focus yet, when the referent has a noun
#              mention before it (dialogue after narration: 'He adores her' -> Portal daylubi te)
# AP_SETVAR=nofocus switches the stage off.

QUOTE_PAIRS = {"deu": [("„", "“"), ("‚", "‘"), ("»", "«")],
               "jpn": [("「", "」"), ("『", "』"), ("“", "”"), ("‘", "’")],
               "default": [("“", "”"), ("‘", "’"), ("«", "»"), ("„", "”"), ("‹", "›")]}
TOGGLE_QUOTES = {'"', "'"}
DASHES = {"—", "–", "―"}
QUANTIFIER = {"Neg", "Tot", "Ind"}
# third-person pronoun lemmas per language (the coref steps' own lists, lower-cased)
FOCUS_PRONOUNS = {"eng": {"prpers"}, "deu": {"prpers"}, "nld": {"prpers"},
                  "spa": {"él", "lo", "le"}, "fra": {"il", "le", "lui", "leur", "eux"}}
FOCUS_POSSESSIVES = {"spa": {"suyo"}, "fra": {"son", "leur"}, "nld": {"zijn", "haar", "hun"}}
# Japanese case particles are part of the word's reading (彼女<prn>...+は<tpc>): readings with
# a particle count, and tags go on the word, before the first "+"
COMPOUND_OK = LANG == "jpn"


def put_tag(r, tag):
    if COMPOUND_OK:
        m = re.search(r"(?<!\\)\+", r)
        if m:
            return r[:m.start()] + f"<{tag}>" + r[m.start():]
    return r + f"<{tag}>"


def setvars():
    out = {}
    for part in os.environ.get("AP_SETVAR", "").split(","):
        if part.strip():
            k, _, v = part.strip().partition("=")
            out[k] = v
    return out


def focus_kind(readings):
    """'prn' / 'poss' when the LU has a third-person pronoun or possessive reading the focus
    stage may retag (reflexives and sesu <ref> excluded), else None."""
    for r in readings:
        lemma, tags, comp = reading_info(r)
        if (comp and not COMPOUND_OK) or not tags or "ref" in tags or "dxs" in tags:
            continue
        low = lemma.lower()
        if tags[0] == "prn" and "p3" in tags and low in FOCUS_PRONOUNS.get(LANG, ()):
            return "prn"
        if tags[:2] == ["det", "pos"] and ("p3" in tags or low in FOCUS_POSSESSIVES.get(LANG, ())):
            return "poss"
    return None


def focus_class(readings):
    """('ut'|'nt'|None, 'sg'|'pl'|None) of a pronoun LU: the coref step's crf tag; English
    pronouns carry the Globasa class in their gender (he/she/they -> te/ete, it -> to; the
    English coref step retags it/they from the chain)."""
    cls = num = None
    for r in readings:
        _, tags, comp = reading_info(r)
        if (comp and not COMPOUND_OK) or not tags or tags[0] not in ("prn", "det"):
            continue
        if "crfut" in tags:
            cls = "ut"
        elif "crfnt" in tags:
            cls = "nt"
        elif LANG == "jpn" and cls is None:      # 彼/彼女/あいつ <pers> -> te, それ <nt> -> to
            cls = "ut" if "pers" in tags else "nt" if "nt" in tags else None
        elif LANG == "eng" and cls is None:
            cls = "nt" if "nt" in tags else "ut" if {"m", "f", "mf", "ut"} & set(tags) else None
        if tags[0] == "prn" and num is None:
            num = "pl" if "pl" in tags else "sg" if "sg" in tags else None
    return cls, num


def add_focus_tag(readings, tag):
    out = []
    for r in readings:
        lemma, tags, comp = reading_info(r)
        if (not comp or COMPOUND_OK) and tags and "ref" not in tags and (
                (tags[0] == "prn" and "p3" in tags and lemma.lower() in FOCUS_PRONOUNS.get(LANG, ()))
                or (tags[:2] == ["det", "pos"]
                    and ("p3" in tags or lemma.lower() in FOCUS_POSSESSIVES.get(LANG, ())))):
            r = put_tag(r, tag)
        out.append(r)
    return out


def registers(blanks, lus):
    """LU index -> 'narr' | 'dial', read from the stream itself: an opening quotation mark is
    often left in a blank by the analyser (‘He adores her ...), so the service text lacks it.
    Quotation marks in blanks or as whole LU surfaces open/close (a blank line closes them all);
    in spa/fra a line opened by a dash is dialogue up to the line's end."""
    pairs = QUOTE_PAIRS.get(LANG, QUOTE_PAIRS["default"])
    opens = {o: c for o, c in pairs}
    stack, out, dash = [], [], False

    def feed(ch):
        if stack and ch == stack[-1]:
            stack.pop()
        elif ch in opens:
            if opens[ch] not in stack:      # a speech running on reopens each paragraph with ‘
                stack.append(opens[ch])
        elif ch == '"':
            stack.append('"')

    for blank, lu in zip(blanks, lus):
        plain = SUPERBLANK.sub("", blank)
        if "\n" in blank or not out:          # new line: a dash turn ends
            dash = False
        if re.search(r"\n\s*\n", blank):        # blank line (new paragraph): open quotes end
            stack.clear()
        for ch in unescape(plain):
            feed(ch)
        surface = unescape(SLASH.split(lu, 1)[0])
        if LANG in ("spa", "fra") and surface in DASHES and ("\n" in blank or not out):
            dash = True
        quote = len(surface) == 1 and (surface in opens or surface == '"' or (stack and surface == stack[-1]))
        before = bool(stack) or dash
        if quote:
            feed(surface)
        out.append("dial" if before or stack or dash else "narr")
    return out


def flat_head(w, words):
    """Climb from a mention head through nominal modifiers to the phrase head
    ("The masculine side of Mr Satterthwaite": Satterthwaite -> side)."""
    seen = set()
    while w["deprel"] in ("nmod", "nmod:poss", "flat", "flat:name", "appos", "conj") \
            and w["head"] >= 0 and w["i"] not in seen:
        seen.add(w["i"])
        w = words[w["head"]]
    return w


def appositive(w, words):
    """Is the noun an apposition (or a conjunct inside one) of another mention?"""
    seen = set()
    while w["deprel"] in ("conj", "appos") and w["head"] >= 0 and w["i"] not in seen:
        if w["deprel"] == "appos":
            return True
        seen.add(w["i"])
        w = words[w["head"]]
    return False


def is_subject(w, words):
    h = flat_head(w, words)
    if h["deprel"].startswith("nsubj"):
        return True
    # verbless sentence ("Interesting woman - very."): a nominal root without a subject
    return (h["head"] < 0 and h["upos"] in ("NOUN", "PROPN")
            and not any(x["head"] == h["i"] and x["deprel"].startswith("nsubj") for x in words))


def quantified(w, words):
    return any(x["head"] == w["i"] and x["deprel"] == "det"
               and feats(x).get("PronType") in QUANTIFIER for x in words)


def clause_pred(w, words):
    """The predicate of the clause a word sits in (first verb/adjective/head with a subject)."""
    node, seen = w, set()
    while node["head"] >= 0 and node["i"] not in seen:
        seen.add(node["i"])
        node = words[node["head"]]
        if node["upos"] in ("VERB", "AUX", "ADJ") or any(
                x["head"] == node["i"] and x["deprel"].startswith("nsubj") for x in words):
            break
    return node


def clause_subj(pred, words):
    """Overt subject of a clause, inherited through conj/xcomp ("had met her ... and married
    her": Portal); None for a subjectless clause."""
    node, seen = pred, set()
    while node["i"] not in seen:
        seen.add(node["i"])
        subj = [x for x in words if x["head"] == node["i"] and x["deprel"].startswith("nsubj")]
        if subj:
            return subj[0]
        if node["deprel"] in ("conj", "xcomp") and node["head"] >= 0:
            node = words[node["head"]]
        else:
            return None
    return None


def stage_focus(blanks, lus, words, chains, lu_at, entities=()):
    anaphor = load_anaphor()
    reg_lu = registers(blanks, lus)
    reg_of = {i: reg_lu[k] for i, k in lu_at.items()}
    # mention words -> entity (chain index; a subject noun outside every chain is its own entity)
    ent_of, nouns = {}, set()
    pron = {}
    for c, chain in enumerate(chains):
        for m in chain:
            if "zero" in m:
                # spa dropped subject: an empty node whose head is its verb
                h = m.get("head", -1)
                if 0 <= h < len(words) and words[h]["upos"] in ("VERB", "AUX"):
                    ent_of.setdefault(h, c)
                continue
            h = m["head"]
            ent_of.setdefault(h, c)
            if words[h]["upos"] in ("NOUN", "PROPN"):
                nouns.add(h)
            if m["end"] - m["start"] == 1:
                ent_of.setdefault(m["start"], c)
    for w in words:
        k = lu_at.get(w["i"])
        if k is not None and (w["upos"] in ("PRON", "DET") or w["i"] in DPRON) and w["i"] in ent_of:
            kind = focus_kind(SLASH.split(lus[k])[1:])
            if kind:
                pron[w["i"]] = kind
        if w["upos"] in ("NOUN", "PROPN") and w["i"] not in ent_of and w["deprel"].startswith("nsubj"):
            ent_of[w["i"]] = ("s", w["i"])
            nouns.add(w["i"])
    # spa dropped subjects: the coref model puts the finite verb itself in the chain
    # (Vio a su hermano: "Vio" is a mention of Juan); a 3rd-person verb without overt subject
    zeros = set()
    if LANG in PRODROP:
        for i, c in ent_of.items():
            v = words[i]
            k = lu_at.get(i)
            if (isinstance(c, int) and v["upos"] in ("VERB", "AUX") and k is not None
                    and feats(v).get("Person", "3") == "3"
                    and not any(x["head"] == i and x["deprel"].startswith("nsubj") for x in words)
                    and any(reading_info(r)[1][:1] and reading_info(r)[1][0] in
                            ("vblex", "vbser", "vbmod", "vbhaver") and "p3" in reading_info(r)[1]
                            for r in SLASH.split(lus[k])[1:])):
                zeros.add(i)
    if not pron and not zeros:
        return
    noun_heads = [i for i in nouns if i in lu_at]
    targets = bidix([r for i in noun_heads for r in SLASH.split(lus[lu_at[i]])[1:]])

    cat_cache = {}

    def cast_of(e, field):
        vals = {m.get(field) for m in (chains[e] if isinstance(e, int) else []) if m.get(field)}
        return vals.pop() if len(vals) == 1 else None

    def entity_cat(e):
        if e in cat_cache:
            return cat_cache[e]
        members = [i for i, x in ent_of.items() if x == e]
        classes, nums = [], []
        for i in members:
            if i in pron:
                cls, num = focus_class(SLASH.split(lus[lu_at[i]])[1:])
                if cls:
                    classes.append(cls)
                if num and pron[i] == "prn":
                    nums.append(num)
        noun_cls = []
        for i in members:
            if i not in nouns:
                continue
            h = words[i]
            nums.append("pl" if feats(h).get("Number") == "Plur" else "sg")
            if h["upos"] == "PROPN":
                if person_name(h, lus, lu_at, entities):
                    noun_cls.append("ut")
            elif i in lu_at:
                cls, _ = noun_class(lus[lu_at[i]], targets, anaphor)
                if cls:
                    noun_cls.append(cls)
        pool = [cast_of(e, "cast_cls")] if cast_of(e, "cast_cls") else (classes or noun_cls)
        cls = pool[0] if pool and len(set(pool)) == 1 else None
        num = max(set(nums), key=nums.count) if nums else None
        cat_cache[e] = (cls, num) if cls and num else None
        return cat_cache[e]

    focus = {"narr": {}, "dial": {}}                    # register -> category -> entity
    second = {"narr": {}, "dial": {}}                   # register -> category -> entity
    referred = {"narr": set(), "dial": set()}          # entities referred to in this sentence
    seen_in = {"narr": {}, "dial": {}}                  # entity -> last sentence mentioned
    last_sent = {"narr": None, "dial": None}            # previous sentence with mentions
    cur_sent = None
    edits = []                                          # (LU index, new LU list, surface)
    insert = {}                                         # LU index -> LUs inserted before it (spa)
    dem_topic = set()                                   # entities a d-pronoun promoted to focus
    has_noun = lambda e: any(x == e and i in nouns for i, x in ent_of.items())
    LABEL = {("ut", "sg"): "te", ("ut", "pl"): "ete", ("nt", "sg"): "to", ("nt", "pl"): "oto"}

    def recent(reg, e):
        """Was e mentioned in this register in the current or the previous sentence?"""
        return seen_in[reg].get(e) in (cur_sent, last_sent[reg])

    def earlier_in_clause(w, f):
        """Was the focus referred to earlier in w's clause (or does the clause lack a subject)?"""
        pred = clause_pred(w, words)
        subj = clause_subj(pred, words)
        if subj is None:
            # no overt subject ("Had known his father", "... and brought her home"): the
            # sentence's main subject stands in; none at all counts as the focus
            root = next((x for x in words if x["sent"] == w["sent"] and x["head"] < 0), None)
            rs = clause_subj(root, words) if root is not None else None
            return rs is None or ent_of.get(rs["i"]) == f
        if subj["i"] < w["i"] and ent_of.get(subj["i"]) == f:
            return True
        return any(j < w["i"] and ent_of.get(j) == f and clause_pred(words[j], words)["i"] == pred["i"]
                   for j in ent_of if words[j]["sent"] == w["sent"])

    def noun_lus(e, w):
        """LUs of the entity's latest name mention before w (else its latest noun), or None."""
        cands = [m for m in (chains[e] if isinstance(e, int) else [])
                 if "zero" not in m and m["head"] < w["i"] and m["head"] in nouns]
        if not cands:
            return None
        names = [m for m in cands if words[m["head"]]["upos"] == "PROPN"]
        best = max(names or cands, key=lambda m: m["head"])
        span = [words[j] for j in range(best["start"], best["end"])]
        h = words[best["head"]]
        if len(span) > 4 or any(x["upos"] in ("PRON", "VERB", "AUX") or "Poss=Yes" in x["feats"] for x in span):
            span = sorted([h] + [x for x in words if x["head"] == h["i"] and x["deprel"]
                                 in ("flat", "flat:name", "compound", "nmod:desc")], key=lambda x: x["i"])
        span = [x for x in span if not (x["upos"] == "DET" and x["i"] < h["i"])]
        ks = []
        for x in span:
            k = lu_at.get(x["i"])
            if k is not None and k not in ks:
                ks.append(k)
        out = [lus[k] for k in ks]
        if e not in CLASH:                 # a re-mention: neutral (Senyor, gami), see stage_manfem
            out = [l.replace("<gsx>", "<gnx>") for l in out]
        return out or None

    def mention(reg, e):
        referred[reg].add(e)
        seen_in[reg][e] = cur_sent

    def zero_subject(v):
        """A Spanish dropped subject (the verb v stands for it): dropped subjects continue the
        subject/topic (Carminati 2002; Filiaci, Sorace & Carreiras 2014), so te needs nothing
        (the rtx inserts it); a switch the source left to agreement/context gets an explicit
        hinte / dente / the referent's name before the verb."""
        e, reg, k = ent_of[v["i"]], reg_of.get(v["i"], "narr"), lu_at[v["i"]]
        ec = entity_cat(e)
        if ec is None or ec[0] != "ut" or not has_noun(e):
            return                                   # things: the coref step's to/oto insertion
        cat = ("ut", "pl" if feats(v).get("Number") == "Plur" else "sg")
        f, sec = focus[reg].get(cat), second[reg].get(cat)
        label, vs = LABEL[cat], SLASH.split(lus[k])[0]
        if f is None or e == f:
            if f is None:
                focus[reg][cat] = e
            mention(reg, e)
            trace(vs, label + " (dropped subject)", f"{reg}: focus kept")
            return
        if sec is not None and sec != e and recent(reg, sec):
            repl = noun_lus(e, v)
            if repl:
                insert[k] = repl
                trace(vs, "noun (dropped subject, third character)", f"{reg} {label}")
            else:
                trace(vs, "noun? (post-edit)", f"{reg} {label}: dropped subject of a third character")
            second[reg][cat] = e
            mention(reg, e)
            return
        tag = "hin" if main_clause(v, words) else "den"
        insert[k] = [f"él/él<prn><tn><p3><m><{cat[1]}><crfut><{tag}>"]
        if tag == "hin":
            focus[reg][cat], second[reg][cat] = e, f
        else:
            second[reg][cat] = e
        mention(reg, e)
        trace(vs, tag + label + " (dropped subject)", f"{reg}: the dropped subject switches to the "
              f"{'secondary referent, main clause -> new focus' if tag == 'hin' else 'secondary referent'}")

    for w in words:
        if w["sent"] != cur_sent:
            for reg in ("narr", "dial"):
                if cur_sent is not None and cur_sent in seen_in[reg].values():
                    last_sent[reg] = cur_sent
                referred[reg] = set()
            cur_sent = w["sent"]
        i = w["i"]
        if i in zeros:
            zero_subject(w)
            continue
        if i not in ent_of or (i not in pron and i not in nouns):
            continue
        e = ent_of[i]
        reg = reg_of.get(i, "narr")
        k = lu_at.get(i)
        if i in pron:
            own = focus_class(SLASH.split(lus[k])[1:])
            cat = own if (own[0] and own[1] and pron[i] == "prn") else entity_cat(e)
        else:
            cat = entity_cat(e)
        ccls = cast_of(e, "cast_cls")
        if ccls and cat:                                     # the cast's te/to (a ship called "she")
            cat = (ccls, cat[1])
        if cat and cat[0] == "nt" and not has_noun(e):
            cat = None                                       # it/that of an event or a clause
        if cat is None:
            if i in pron:
                trace(SLASH.split(lus[k])[0], "keep", f"{reg}: (fallback: no te/to class, number or "
                      f"noun antecedent)")
            continue
        f, sec = focus[reg].get(cat), second[reg].get(cat)
        label = LABEL[cat]
        if i not in pron:                                    # noun / name mention
            if appositive(w, words):
                continue                                     # "Sir Richard Conway, soldier, ...": same mention
            if (e != f and is_subject(w, words) and not quantified(flat_head(w, words), words)
                    and (f is None or f not in referred[reg])):
                focus[reg][cat] = e
                if f is not None:
                    second[reg][cat] = f
                trace(w["text"], "new focus", f"{reg} {label}: subject noun; previous focus "
                      f"{'none' if f is None else 'not referred to in this sentence'}")
                seen_in[reg][e] = cur_sent                   # the establishing mention: not 'referred'
            else:
                if e != f:
                    second[reg][cat] = e
                mention(reg, e)
            continue
        kind = pron[i]
        fields = SLASH.split(lus[k])
        surface = fields[0]
        if f is None and i in DPRON and kind == "prn":
            # no known focus (an unclassified name before it), but the source's demonstrative
            # says the referent is not the topic: hinte as main-clause subject, else dente
            if w["deprel"].startswith("nsubj") and w["head"] >= 0 and main_clause(words[w["head"]], words):
                lus[k] = "/".join([fields[0]] + add_focus_tag(fields[1:], "hin"))
                focus[reg][cat] = e
                dem_topic.add(e)
                trace(surface, "hin" + label, f"{reg}: demonstrative, no known focus: topic shift")
            else:
                lus[k] = "/".join([fields[0]] + add_focus_tag(fields[1:], "den"))
                second[reg][cat] = e
                trace(surface, ("den" + label) if kind == "prn" else "densu",
                      f"{reg}: demonstrative, no known focus: not the topic")
            mention(reg, e)
            continue
        if f is None:
            focus[reg][cat] = e
            # the first pronoun of a dialogue takes the referent's name (Christie: 'He adores
            # her' -> Portal daylubi te); in narration a first pronoun is simply the focus
            repl = noun_lus(e, w) if kind == "prn" and cat[0] == "ut" and reg == "dial" else None
            if repl:
                edits.append((k, repl, surface))
                trace(surface, "noun (first in register)", f"{reg} {label}: no focus yet; referent named before")
            else:
                trace(surface, "focus", f"{reg} {label}: first referent")
            mention(reg, e)
            continue
        if e == f:
            mention(reg, e)
            if (LANG == "spa" and kind == "prn" and w["deprel"].startswith("nsubj") and i not in DPRON):
                trace(surface, label + " (hint)", f"{reg}: overt subject pronoun for the focus; in Spanish "
                      f"an overt subject is as often a switch as not (Filiaci et al. 2014)")
                continue
            if i in DPRON and e not in dem_topic:
                trace(surface, label + " (post-edit?)", f"{reg}: the source's demonstrative points away "
                      f"from the topic, but the chain makes it the focus (coref, or a der topic chain)")
            else:
                trace(surface, label, f"{reg}: focus")
            continue
        if sec is not None and sec != e and recent(reg, sec):
            sx = SEX.get(("w", i)) or SEX.get(e)
            rivals = {SEX.get(f), SEX.get(sec)}
            if ("focusgender" in setvars() and cat[0] == "ut" and sx and None not in rivals
                    and sx not in rivals and "<zero>" not in lus[k]):   # jpn: only overt 彼/彼女
                # the third character's sex tells it apart: mante/femte (mantesu/femtesu)
                lus[k] = "/".join([fields[0]] + add_focus_tag(fields[1:], "gsx" + sx))
                trace(surface, ("man" if sx == "m" else "fem") + (label if kind == "prn" else "tesu"),
                      f"{reg} {label}: third character; its sex differs from the focus and the "
                      f"secondary referent (AP_SETVAR=focusgender)")
                second[reg][cat] = e
                mention(reg, e)
                continue
            repl = noun_lus(e, w) if kind == "prn" else None
            if repl:
                edits.append((k, repl, surface))
                trace(surface, "noun (third character)", f"{reg} {label}: the secondary referent "
                      f"is another, mentioned in this or the previous sentence")
            else:
                trace(surface, "noun? (post-edit)", f"{reg} {label}: third character, "
                      f"{'possessive' if kind == 'poss' else 'no earlier noun mention'}; keeps the pronoun")
            second[reg][cat] = e
            mention(reg, e)
            continue
        if kind == "prn" and w["deprel"].startswith("nsubj") and w["head"] >= 0 \
                and main_clause(words[w["head"]], words):
            lus[k] = "/".join([fields[0]] + add_focus_tag(fields[1:], "hin"))
            focus[reg][cat], second[reg][cat] = e, f
            if i in DPRON:
                dem_topic.add(e)                 # a demonstrative made it the topic: der ... der chain
            trace(surface, "hin" + label, f"{reg}: secondary referent as main-clause subject -> new focus")
        elif earlier_in_clause(w, f):
            second[reg][cat] = e
            trace(surface, label + " (dente reduced)" if kind == "prn" else "tesu (densu reduced)",
                  f"{reg}: secondary referent; focus referred to earlier in the clause")
        else:
            second[reg][cat] = e
            lus[k] = "/".join([fields[0]] + add_focus_tag(fields[1:], "den"))
            trace(surface, ("den" + label) if kind == "prn" else "densu", f"{reg}: secondary referent")
        mention(reg, e)
    for i, kind in pron.items():            # cast glb_marking=gendered: mante/femte, mantesu/femtesu
        e, k = ent_of.get(i), lu_at.get(i)
        sx = SEX.get(e) if e is not None else None
        if (k is None or cast_of(e, "cast_marking") != "gendered" or sx is None
                or "<den>" in lus[k] or "<hin>" in lus[k] or "<gsx" in lus[k]):
            continue
        fields = SLASH.split(lus[k])
        lus[k] = "/".join([fields[0]] + add_focus_tag(fields[1:], "gsx" + sx))
        trace(fields[0], ("man" if sx == "m" else "fem") + "te/-tesu", "cast: glb_marking gendered")
    for k, new in insert.items():            # spa: pronoun/name before the verb, in one pass
        fields = SLASH.split(lus[k])
        verb = lus[k]
        if fields[0][:1].isupper():          # a sentence-initial verb hands its capital over
            verb = "/".join([fields[0][:1].lower() + fields[0][1:]]
                            + [r[:1].lower() + r[1:] for r in fields[1:]])
            first = SLASH.split(new[0])
            new = ["/".join([first[0][:1].upper() + first[0][1:]]
                            + [r[:1].upper() + r[1:] for r in first[1:]])] + new[1:]
        edits.append((k, new + [verb], ""))
    for k, repl, surface in sorted(edits, key=lambda x: -x[0]):
        if "replacement_lus" in globals():       # plugin: e.g. jpn keeps the pronoun's particle
            repl = replacement_lus(repl, lus[k])
        if surface[:1].isupper():
            first = SLASH.split(repl[0])
            repl = ["/".join([first[0][:1].upper() + first[0][1:]]
                             + [r[:1].upper() + r[1:] for r in first[1:]])] + repl[1:]
        lus[k:k + 1] = repl
        blanks[k + 1:k + 1] = [" "] * (len(repl) - 1)


# ── deu/nld demonstrative pronouns and former/latter ──────────────────────
#
# German der/die/das and pronominal dieser, Dutch die/deze/dat/dit point away from the current
# topic/subject: der "avoid topic", a topic shifter (Bosch & Umbach 2007; agentivity: Schumacher
# et al. 2016; dieser also avoids the discourse topic, Frontiers in Communication 2024); Dutch
# die avoids the preceding subject (Kaiser 2011). Globasa expresses that with the focus rules,
# so a d-pronoun that refers to a noun/name gets a personal-pronoun reading (its case, the
# referent's te/to class) and enters stage_focus: dente / hinte (secondary as main-clause
# subject) / te; a d-pronoun the rules resolve to the focus is only flagged (der can also
# continue a topic chain). Possessive dessen/deren, Dutch diens -> densu by the same rules.
# Former/latter: the user's guideline (2026-11-23) - unyum te/to and duayum te/to, not den/hin:
# ersterer/letzterer (der Erstere/Letztere), jener (the former) with dieser (the latter) in
# one contrast, Dutch eerstgenoemde/laatstgenoemde. Without a known class: tø (post-edit).

DEMONSTRATIVE = {"deu": {"der", "die", "das", "dem", "den", "denen", "dieser", "diese", "dieses",
                         "diesem", "diesen"},
                 "nld": {"die", "deze", "dat", "dit"},
                 # éste alone: "Juan saludó a Pedro, y éste sonrió" (Pedro: not the topic);
                 # aquél alone: distal, also not the topic; neuter esto/eso/aquello: clauses
                 "spa": {"éste", "ésta", "éstos", "éstas", "este", "esta", "estos", "estas",
                         "aquél", "aquélla", "aquéllos", "aquéllas", "aquel", "aquella", "aquellos",
                         "aquellas"},
                 "fra": set()}
# Romance "closest / furthest" forms (Calgary French grammar: celui-ci and ce dernier = the
# closest, celui-là = the furthest; Charolles 1995: ce dernier picks one referent among
# candidates). With exactly two candidates of the class they are the user's former/latter
# (unyum/duayum te); otherwise they are a "not the topic" signal for the focus rules.
ROM_LATTER = {"spa": ("éste", "ésta", "éstos", "éstas", "este", "esta", "estos", "estas"),
              "fra": ("celui-ci", "celle-ci", "ceux-ci", "celles-ci")}
ROM_FORMER = {"spa": ("aquél", "aquélla", "aquéllos", "aquéllas", "aquel", "aquella", "aquellos",
                      "aquellas"),
              "fra": ("celui-là", "celle-là", "ceux-là", "celles-là")}
ROM_LAST = {"spa": ("último", "última", "últimos", "últimas"),        # este último
            "fra": ("dernier", "dernière", "derniers", "dernières")}   # ce dernier
DEM_POSS = {"deu": {"dessen", "deren"}, "nld": {"diens"}}
FORMER = {"deu": ("erster", "erstere", "jener", "jene", "jenes", "jenem", "jenen"), "nld": ("eerstgenoemde",)}
LATTER = {"deu": ("letzter", "letztere"), "nld": ("laatstgenoemde",)}
ORDINAL = {"deu": ("erste<adj><ord>", "zweite<adj><ord>"), "nld": ("eerste<adj><sint>", "tweede<adj><sint>"),
           "spa": ("primero<adj><{g}><{n}>", "segundo<adj><{g}><{n}>"),
           "fra": ("premier<adj><{g}><{n}>", "second<adj><{g}><{n}>")}
ROM_POSS = {"spa": {"su", "sus"}, "fra": {"son", "sa", "ses", "leur", "leurs"}}
DPRON = set()       # word indices of converted d-pronouns (stage_focus flags a focus reading)


def _former_latter(w):
    t = w["text"].lower()
    if t.startswith(FORMER.get(LANG, ("\0",))):
        return "former"
    if t.startswith(LATTER.get(LANG, ("\0",))):
        return "latter"
    return None


def _pron_reading(w, cls, poss=False, head=None):
    """A personal pronoun / possessive reading of the pair's analyser for word w."""
    f = feats(w)
    num = "pl" if f.get("Number") == "Plur" else "sg"
    if cls is None:
        g = "GD"
    elif cls == "nt":
        g = "nt"
    else:
        g = {"Masc": "m", "Fem": "f"}.get(f.get("Gender"), "m") if num == "sg" else "mf"
    crf = "" if cls is None else f"<crf{cls}>"
    if LANG in ("spa", "fra"):
        lemma = "él" if LANG == "spa" else ("il" if w["deprel"].startswith("nsubj") else "lui")
        return f"{lemma}<prn><tn><p3><{g}><{num}>{crf}"
    if LANG == "nld":
        if poss:
            return f"zijn<det><pos><p3><mfn><sp>{crf}"
        role = "subj" if w["deprel"].startswith("nsubj") else "obj"
        return f"prpers<prn><{role}><p3><{g}><{num}>{crf}"
    case = {"Nom": "nom", "Acc": "acc", "Dat": "dat", "Gen": "gen"}.get(f.get("Case"), "nom")
    if poss:
        hf = feats(head) if head is not None else {}
        hg = {"Masc": "m", "Fem": "f", "Neut": "nt"}.get(hf.get("Gender"), "m")
        hn = "pl" if hf.get("Number") == "Plur" else "sg"
        hc = {"Nom": "nom", "Acc": "acc", "Dat": "dat", "Gen": "gen"}.get(hf.get("Case"), "nom")
        return f"prpers<det><pos><p3><{hg}><{hn}><{hc}>{crf}"
    role = {"nom": "subj", "acc": "dobj", "dat": "iobj"}.get(case, "subj")
    return f"prpers<prn><{role}><p3><{g}><{num}><{case if case != 'gen' else 'nom'}>{crf}"


def lu_range(ws):
    """LU indices covering the characters of words ws (celui-ci: two LUs, *Celui and *ci)."""
    lo, hi = min(x["start"] for x in ws), max(x["end"] for x in ws)
    ks = [k for k, (a, b) in enumerate(spans) if b > a and a < hi and b > lo]
    return (min(ks), max(ks) + 1) if ks else None


def candidates(w, cls, words, chains, lu_at, targets, anaphor, entities):
    """Distinct referents of class cls named in the last sentences before w: counted by name
    (or noun lemma), not by chain - coref may merge two names (Pierre ... Paul)."""
    out = set()
    key = lambda h: h["text"] if h["upos"] == "PROPN" else ("n", h["lemma"].lower())
    for c, chain in enumerate(chains):
        for m in chain:
            if "zero" in m:
                continue
            h = words[m["head"]]
            if h["i"] >= w["i"] or h["sent"] < w["sent"] - 2 or h["upos"] not in ("NOUN", "PROPN"):
                continue
            v = (("ut" if person_name(h, lus, lu_at, entities) else None) if h["upos"] == "PROPN"
                 else noun_class(lus[lu_at[h["i"]]], targets, anaphor)[0] if h["i"] in lu_at else None)
            if v == cls:
                out.add(key(h))
    for x in words:                                  # nouns/names outside every chain
        if (x["i"] < w["i"] and x["sent"] >= w["sent"] - 2 and x["upos"] in ("NOUN", "PROPN")
                and chain_of(x, chains) is None and x["i"] in lu_at):
            v = ("ut" if person_name(x, lus, lu_at, entities) else None) if x["upos"] == "PROPN" \
                else noun_class(lus[lu_at[x["i"]]], targets, anaphor)[0]
            if v == cls:
                out.add(key(x))
    return out


def stage_demonstratives(blanks, lus, words, chains, lu_at, entities=()):
    """Rewrites d-pronouns in place; returns (k_start, k_end, new LUs) for former/latter."""
    DPRON.clear()
    if LANG not in DEMONSTRATIVE:
        return []
    anaphor = load_anaphor()
    heads = {m["head"] for c in chains for m in c if "zero" not in m}
    targets = bidix([r for i in heads if i in lu_at for r in SLASH.split(lus[lu_at[i]])[1:]]
                    + [r for x in words if x["upos"] == "NOUN" and x["i"] in lu_at
                       for r in SLASH.split(lus[lu_at[x["i"]]])[1:]])
    ops = []
    if LANG in ("spa", "fra"):
        return stage_romance(blanks, lus, words, chains, lu_at, entities, anaphor, targets)
    for w in words:
        k = lu_at.get(w["i"])
        if k is None:
            continue
        t = w["text"].lower()
        f = feats(w)
        fl = _former_latter(w) if w["upos"] in ("PRON", "ADJ", "NOUN", "DET") and w["deprel"] != "det" else None
        if fl and t.startswith(("jen",)) and w["upos"] != "PRON":
            fl = None                                  # jener Mann: a determiner
        # stanza tags der as PronType=Dem,Rel either way: a relative opens an acl:relcl clause
        # (der Mann, der kam); a standalone dieser is DET with a non-det relation
        rel = "Rel" in f.get("PronType", "") and (
            f.get("PronType") == "Rel" or (w["head"] >= 0 and (words[w["head"]]["deprel"] == "acl:relcl"
                                                               or w["deprel"] == "acl:relcl")))
        dem = (t in DEMONSTRATIVE[LANG] and w["upos"] in ("PRON", "DET") and not rel
               and not w["deprel"].startswith("det") and w["deprel"] not in ("fixed", "flat", "case"))
        dposs = t in DEM_POSS.get(LANG, ()) and not rel and w["head"] >= 0
        if dposs and words[w["head"]]["deprel"] == "acl:relcl":
            dposs = False                              # der Mann, dessen Hund ...: relative
        if not (fl or dem or dposs):
            continue
        c = chain_of(w, chains)
        cls, why = (chain_verdict(chains[c], {w["i"]}, words, lus, lu_at, targets, anaphor, entities)
                    if c is not None else (None, "no coreference chain"))
        surface = SLASH.split(lus[k])[0]
        if dem and t.startswith("dies") and any(x["sent"] in (w["sent"], w["sent"] - 1)
                                                and x["text"].lower().startswith("jen") and x["upos"] == "PRON"
                                                for x in words):
            fl, dem = "latter", False                  # dieser ... jener: the latter
        if fl:
            if cls is None:
                # the class of the referent the source points at: the last (latter) or the
                # second-last (former) noun/name mentioned before
                cands = [x for x in words if x["i"] < w["i"] and x["upos"] in ("NOUN", "PROPN")
                         and x["sent"] >= w["sent"] - 1 and x["i"] in lu_at]
                pick = cands[-1] if fl == "latter" and cands else cands[-2] if len(cands) > 1 else None
                if pick is not None:
                    if pick["upos"] == "PROPN":
                        cls = "ut" if person_name(pick, lus, lu_at, entities) else None
                    else:
                        cls = noun_class(lus[lu_at[pick["i"]]], bidix(SLASH.split(lus[lu_at[pick["i"]]])[1:]),
                                         anaphor)[0]
                    why = f"{fl}: {pick['text']}" + ("" if cls else " (fallback: class unknown -> tø)")
            ordinal = ORDINAL[LANG][0 if fl == "former" else 1]
            start = k
            art = [x for x in words if x["head"] == w["i"] and x["deprel"] == "det" and x["i"] in lu_at]
            if art and lu_at[art[0]["i"]] == k - 1:
                start = k - 1                          # der Letztere -> duayum te (no article)
            cap = SLASH.split(lus[start])[0][:1].isupper()
            word = ordinal[0].upper() + ordinal[1:] if cap else ordinal
            new = [f"{word.split('<')[0]}/{word}", f"{surface}/{_pron_reading(w, cls)}"]
            ops.append((start, k + 1, new))
            trace(surface, ("unyum " if fl == "former" else "duayum ")
                  + ({"ut": "te", "nt": "to"}.get(cls, "tø")), f"{fl}: {why}")
            continue
        if cls is None:
            trace(surface, "keep", f"demonstrative: {why} (fallback: bidix translation)")
            continue
        head = words[w["head"]] if dposs else None
        lus[k] = f"{surface}/{_pron_reading(w, cls, poss=dposs, head=head)}"
        DPRON.add(w["i"])
        trace(surface, "d-pronoun -> focus rules", f"{'possessive ' if dposs else ''}demonstrative "
              f"pointing away from the topic; {why}")
    return ops


def stage_romance(blanks, lus, words, chains, lu_at, entities, anaphor, targets):
    """spa/fra: demonstratives, closest/furthest forms, and explicit owners (su X de ella)."""
    ops = []
    texts = {x["i"]: x["text"].lower() for x in words}
    for w in words:
        k = lu_at.get(w["i"])
        if k is None:
            continue
        t, f = texts[w["i"]], feats(w)
        # su hermano de ella / son frère à elle: the owner is stated - "hermano de te"
        if t in ROM_POSS[LANG] and w["upos"] == "DET" and w["head"] > w["i"]:
            n = words[w["head"]]
            nxt = [x for x in words if n["i"] < x["i"] <= n["i"] + 2]
            if (len(nxt) == 2 and nxt[0]["upos"] == "ADP" and texts[nxt[0]["i"]] in ("de", "à")
                    and nxt[1]["upos"] == "PRON" and "Person=3" in nxt[1]["feats"]
                    and "PronType=Prs" in nxt[1]["feats"]):
                ops.append((k, k + 1, [], None))
                ka = lu_at.get(nxt[0]["i"])
                if ka is not None and texts[nxt[0]["i"]] == "à":
                    fields = SLASH.split(lus[ka])
                    lus[ka] = "/".join([fields[0]] + [re.sub(r"^à<pr>", "de<pr>", r) for r in fields[1:]])
                trace(SLASH.split(lus[k])[0], "owner stated",
                      f"{t} ... {nxt[0]['text']} {nxt[1]['text']}: the possessive goes, "
                      f"{n['text']} de + pronoun (focus rules)")
                continue
        last = t in ROM_LAST[LANG] and w["upos"] in ("ADJ", "NOUN", "PRON") and any(
            x["head"] == w["i"] and x["deprel"] == "det" and "PronType=Dem" in x["feats"] for x in words)
        dem = (w["upos"] in ("PRON", "DET") and f.get("PronType") == "Dem" and not w["deprel"].startswith("det")
               and (t in DEMONSTRATIVE[LANG] or t in ROM_LATTER[LANG] or t in ROM_FORMER[LANG]))
        if not (last or dem):
            continue
        c = chain_of(w, chains)
        cls, why = (chain_verdict(chains[c], {w["i"]}, words, lus, lu_at, targets, anaphor, entities)
                    if c is not None else (None, "no coreference chain"))
        side = "latter" if (last or t in ROM_LATTER[LANG]) else "former" if t in ROM_FORMER[LANG] else None
        if LANG == "spa" and side:
            # éste/aquél are latter/former only as a pair (éste ... aquél in one contrast)
            other = ROM_FORMER["spa"] if side == "latter" else ROM_LATTER["spa"]
            if not last and not any(texts[x["i"]] in other and x["upos"] == "PRON" and x["i"] != w["i"]
                                    and abs(x["sent"] - w["sent"]) <= 1 for x in words):
                side = None
        if cls is None and side:
            # no chain: the referent the form points at - the last (latter) or the second-last
            # (former) noun/name in this or the previous sentence
            cands = [x for x in words if x["i"] < w["i"] and x["upos"] in ("NOUN", "PROPN")
                     and x["sent"] >= w["sent"] - 2 and x["i"] in lu_at]
            pick = cands[-1] if side == "latter" and cands else cands[-2] if len(cands) > 1 else None
            if pick is not None:
                cls = (("ut" if person_name(pick, lus, lu_at, entities) else None) if pick["upos"] == "PROPN"
                       else noun_class(lus[lu_at[pick["i"]]], targets, anaphor)[0])
                why = f"{side}: {pick['text']}" + ("" if cls else " (class unknown)")
                # the form names its referent: it joins that referent's chain for the focus rules
                pc = chain_of(pick, chains)
                me = {"start": w["i"], "end": w["i"] + 1, "head": w["i"]}
                if pc is None:
                    chains.append([{"start": pick["i"], "end": pick["i"] + 1, "head": pick["i"]}, me])
                else:
                    chains[pc].append(me)
        det = [x for x in words if x["head"] == w["i"] and x["deprel"] == "det"]
        span = lu_range([w] + det) or (k, k + 1)
        surface = SLASH.split(lus[span[0]])[0]
        n_cand = len(candidates(w, cls, words, chains, lu_at, targets, anaphor, entities)) if cls else 0
        if side and cls and n_cand == 2:
            g = {"Masc": "m", "Fem": "f"}.get(f.get("Gender"), "m")
            num = "pl" if f.get("Number") == "Plur" else "sg"
            ordinal = ORDINAL[LANG][0 if side == "former" else 1].format(g=g, n=num)
            cap = surface[:1].isupper()
            word = (ordinal[0].upper() + ordinal[1:]) if cap else ordinal
            ops.append((span[0], span[1], [f"{word.split('<')[0]}/{word}",
                                           f"{w['text']}/{_pron_reading(w, cls)}"], None))
            trace(surface, ("unyum " if side == "former" else "duayum ") + {"ut": "te", "nt": "to"}[cls],
                  f"{side}: two candidates of the class; {why}")
            continue
        if cls is None:
            trace(surface, "keep", f"demonstrative: {why} (fallback: bidix translation)")
            continue
        # a "not the topic" signal: a pronoun reading for the focus rules
        ops.append((span[0], span[1], [f"{surface}/{_pron_reading(w, cls)}"], w["i"]))
        DPRON.add(w["i"])
        trace(surface, "demonstrative -> focus rules",
              (f"{side}, but {n_cand} candidate(s) of the class; " if side else "") + why)
    return ops


def apply_ops(blanks, lus, lu_at, ops):
    """Apply (k_start, k_end, new LUs) replacements from the end; keeps lu_at valid (words in a
    replaced span drop out: former/latter is explicit and needs no tracking)."""
    for op in sorted(ops, key=lambda o: -o[0]):
        start, end, new = op[:3]
        keep = op[3] if len(op) > 3 else None         # word that stays tracked on new[-1]
        if new:
            lus[start:end] = new
            blanks[start + 1:end] = [" "] * (len(new) - 1)
        else:                                         # deletion: keep the blank before it
            del lus[start:end]
            del blanks[start + 1:end + 1]
        delta = len(new) - (end - start)
        for i, k in list(lu_at.items()):
            if start <= k < end:
                del lu_at[i]
            elif k >= end:
                lu_at[i] = k + delta
        if keep is not None and new:
            lu_at[keep] = start + len(new) - 1


# ── man-/fem-: gendered nouns and titles ──────────────────────────────────
#
# The user's guideline (Christie excerpt, 2026-11-23): a sex-specific noun or title takes its
# man-/fem- form on the referent's first mention (Mansenyor Satterthwaite, tesu femgami) and the
# neutral form afterwards (Senyor Satterthwaite, sesu gami), except where the distinction
# matters: another referent of the other sex would get the same neutral form - the same title
# and surname (Femsenyor Portal next to Alex Portal), or the same bare noun (femixu / manixu in
# a passage about women and men). Marks <gsx> (keep man-/fem-) / <gnx> (neutral) on the source
# reading; the manfem stage after lt-proc -b keeps the matching translations. AP_SETVAR=nomanfem
# switches it off.

TITLES = {"eng": {"mr": "m", "mrs": "f", "miss": "f", "ms": "f"}}
SEX = {}            # entity (chain index, ("s", i)) or ("w", i) -> 'm' | 'f'
CLASH = set()       # entities whose gendered form is kept on every mention
MANFEM_WINDOW = 30  # sentences either side in which a clash counts


def qgb_sex(lemma, tags, lemmas):
    """'m' / 'f' for a man-/fem- translation, else None: its m/f tag, or (bidixes that tag
    every target GD, deu) a man-/fem- lemma whose base is another translation of the word."""
    # the translation's own gender is the tag after the PoS (jpn copies the source's <m>/<f>
    # onto every target: gami<n><ut><m><sg>)
    g = tags[1] if len(tags) > 1 else None
    if g in ("m", "f"):
        return g
    low = lemma.lower()
    if low[:3] in ("man", "fem") and low[3:] in lemmas:
        return "m" if low[:3] == "man" else "f"
    return None


def noun_targets(readings, targets):
    """(neutral lemmas, gendered {lemma: sex}) among a noun LU's Globasa translations."""
    neutral, gendered = [], {}
    tgts = [reading_info(t) for r in readings if reading_info(r)[1][:1] == ["n"]
            for t in targets.get(r, [])]
    lemmas = {l.lower() for l, _, _ in tgts}
    for lemma, tags, _ in tgts:
        if tags[:1] != ["n"]:
            continue
        sx = qgb_sex(lemma, tags, lemmas)
        if sx:
            gendered.setdefault(lemma.lower(), sx)
        elif lemma.lower() not in neutral:
            neutral.append(lemma.lower())
    return neutral, gendered


def compute_sex(lus, words, chains, lu_at):
    """SEX for entities and words: English he/she/his/her, a sex-specific noun, a title."""
    SEX.clear()
    ent = {}
    for c, chain in enumerate(chains):
        for m in chain:
            if "zero" not in m:
                ent.setdefault(m["head"], c)
                if m["end"] - m["start"] == 1:
                    ent.setdefault(m["start"], c)
    heads = [w["i"] for w in words if w["upos"] == "NOUN" and w["i"] in lu_at]
    targets = bidix([r for i in heads for r in SLASH.split(lus[lu_at[i]])[1:]])
    votes, pvotes, natural, unnatural = {}, {}, set(), set()
    for w in words:
        k = lu_at.get(w["i"])
        if k is None:
            continue
        readings = SLASH.split(lus[k])[1:]
        sx = None
        if w["upos"] in ("PRON", "DET") and focus_kind(readings):
            tags = {t for r in readings for t in reading_info(r)[1]}
            # natural sex only where the pronoun expresses it (he/she, 彼/彼女); in spa/fra/deu/nld
            # it agrees with the antecedent's grammatical gender (die Person ... sie, das Mädchen
            # ... es, la victime ... elle): there sex comes from names and sex-specific nouns
            if len({"m", "f"} & tags) == 1:
                if LANG in ("eng", "jpn"):
                    sx = "m" if "m" in tags else "f"
                elif LANG in ("spa", "fra"):
                    # natural only when the chain's nouns are people of a known sex (checked below)
                    pvotes.setdefault(ent.get(w["i"], ("s", w["i"])), []).append("m" if "m" in tags else "f")
        elif w["upos"] == "NOUN":
            neutral, gendered = noun_targets(readings, targets)
            sexes = set(gendered.values())
            e_w = ent.get(w["i"], ("s", w["i"]))
            src = {t for r in readings for t in reading_info(r)[1]}
            if LANG in ("spa", "fra"):
                if sexes or "mf" in src:
                    natural.add(e_w)
                else:
                    unnatural.add(e_w)               # la persona, la víctima, la personne
                if not sexes and "mf" in src and feats(w).get("Gender") in ("Masc", "Fem") \
                        and feats(w).get("Number") != "Plur":
                    # common-gender noun: the article tells the sex (la periodista, le touriste)
                    sexes = {"m" if feats(w)["Gender"] == "Masc" else "f"}
            if len(sexes) == 1 and not (LANG != "eng" and next(iter(sexes)) == "m"
                                        and feats(w).get("Number") == "Plur"):
                sx = next(iter(sexes))
        elif w["upos"] == "PROPN" and w["text"].lower() not in TITLES.get(LANG, {}):
            # a given name the analyser knows as m or f (Tom<np><ant><m>)
            gs = {("m" if "m" in t else "f") for r in readings for t in [reading_info(r)[1]]
                  if ("np" in t or "pn" in t) and "ant" in t and len({"m", "f"} & set(t)) == 1}
            if len(gs) == 1:
                sx = gs.pop()
        elif w["upos"] == "PROPN" and w["text"].lower() in TITLES.get(LANG, {}):
            sx = TITLES[LANG][w["text"].lower()]
            # the title's sex belongs to the name it stands before
            if w["head"] >= 0:
                h = words[w["head"]]
                votes.setdefault(ent.get(h["i"], ("s", h["i"])), []).append(sx)
        if sx:
            SEX[("w", w["i"])] = sx
            votes.setdefault(ent.get(w["i"], ("s", w["i"])), []).append(sx)
    for e, v in pvotes.items():                     # spa/fra pronoun gender as natural sex
        named = any(words[i]["upos"] == "PROPN" for i, x in ent.items() if x == e)
        if (e in natural or named) and e not in unnatural:
            votes.setdefault(e, []).extend(v)
    for e, v in votes.items():
        if len(set(v)) == 1:
            SEX[e] = v[0]
    for c, chain in enumerate(chains):           # the translator-confirmed cast wins
        cs = {m["cast_sex"] for m in chain if m.get("cast_sex")}
        if len(cs) == 1:
            SEX[c] = cs.pop()
    return ent, targets


_MALE = None


def male_nouns():
    """LANG's lexically male person nouns (qgb-male-nouns.tsv in apertium-qgb)."""
    global _MALE
    if _MALE is None:
        _MALE = set()
        for path in (os.path.join(HERE, "qgb-male-nouns.tsv"),
                     os.path.join(HERE, "..", "apertium-qgb", "qgb-male-nouns.tsv")):
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    for line in f:
                        if line.strip() and not line.startswith("#"):
                            lang, lemma = line.rstrip("\n").split("\t")[:2]
                            if lang == LANG:
                                _MALE.add(lemma)
                break
    return _MALE


def unmarked_masculine(w, readings):
    """Is w a masculine singular whose sex is not part of its meaning? In spa/fra/deu the
    masculine of a gender pair (ami/amie, hermano/hermana, Lehrer/Lehrerin) is the unmarked
    form (Mon ami -> Misu doste); lexically male nouns (garçon, homme, frère; the curated
    qgb-male-nouns.tsv) are not."""
    if LANG not in ("fra", "spa", "deu") or feats(w).get("Gender") != "Masc":
        return False
    lemmas = {reading_info(r)[0] for r in readings if reading_info(r)[1][:1] == ["n"]} | {w["lemma"]}
    return not (lemmas & male_nouns())


def stage_manfem(blanks, lus, words, chains, lu_at, ent, targets):
    CLASH.clear()
    titles = TITLES.get(LANG, {})
    first_at = {}
    for i, e in sorted(ent.items()):
        first_at.setdefault(e, i)
    # name tokens per entity (for title clashes): every PROPN mention head and its flat parts
    names = {}
    for c, chain in enumerate(chains):
        for m in chain:
            if "zero" in m:
                continue
            h = words[m["head"]]
            # the head's own name parts only ("any other woman Mr Satterthwaite had met": not his)
            for x in [h] + [x for x in words if x["head"] == h["i"]
                            and x["deprel"] in ("flat", "flat:name", "compound", "nmod:desc")]:
                if x["upos"] == "PROPN" and x["text"].lower() not in titles:
                    names.setdefault(x["text"], set()).add(c)
    items = []                                        # (word, entity, key, sex, kind)
    for w in words:
        k = lu_at.get(w["i"])
        if k is None:
            continue
        readings = SLASH.split(lus[k])[1:]
        low = w["text"].lower()
        if low in titles and any("<np>" in r for r in readings) and w["head"] >= 0:
            h = flat_head(words[w["head"]], words) if words[w["head"]]["upos"] == "PROPN" else words[w["head"]]
            surname = words[w["head"]]["text"]
            e = ent.get(words[w["head"]]["i"], ("s", words[w["head"]]["i"]))
            items.append((w, e, ("senyor", surname), titles[low], "title"))
            continue
        if w["upos"] != "NOUN":
            continue
        neutral, gendered = noun_targets(readings, targets)
        if not neutral or not gendered:
            continue
        sx = SEX.get(("w", w["i"]))
        if sx is None:
            continue
        kids = [x for x in words if x["head"] == w["i"]]
        if (LANG == "eng" and w["lemma"].lower() == "man" and feats(w).get("Number") != "Plur"
                and not any(x["deprel"] in ("det", "nmod:poss") for x in kids)):
            continue                                  # generic man: count/mass decides (insan)
        unmarked = sx == "m" and unmarked_masculine(w, readings)
        poss = next((x for x in kids if x["deprel"] == "nmod:poss"), None)
        owner = None if poss is None else ent.get(poss["i"], poss["text"].lower())
        e = ent.get(w["i"], ("s", w["i"]))
        items.append((w, e, (neutral[0], owner), sx, "unmarked" if unmarked else "noun"))
    for w, e, key, sx, kind in items:
        if kind == "title":
            same = names.get(key[1], set())
            # another referent of the other sex with this name (Alex Portal next to Mrs Portal)
            clash = any(x != e and SEX.get(x) not in (None, sx) for x in same)
        else:
            clash = any(x is not w and y != e and k2 == key and s2 != sx
                        and abs(x["sent"] - w["sent"]) <= MANFEM_WINDOW
                        for x, y, k2, s2, kd in items if kd in ("noun", "unmarked"))
        first = first_at.get(e, w["i"]) >= w["i"] or (kind == "title" and
                                                      first_at.get(e, w["i"]) >= w["i"] - 1)
        if clash:
            CLASH.add(e)
        # the unmarked masculine of a pair keeps its man- form only where the sexes contrast
        tag = "gsx" if (clash or (first and kind != "unmarked")) else "gnx"
        marking = {m.get("cast_marking") for m in (chains[e] if isinstance(e, int) else []) if m.get("cast_marking")}
        if len(marking) == 1:                    # the cast decides for this character
            tag = "gsx" if marking.pop() == "gendered" else "gnx"
        k = lu_at[w["i"]]
        fields = SLASH.split(lus[k])
        if kind == "title":
            fields = [fields[0], f"{fields[0]}<n><sg>"]
        lus[k] = "/".join([fields[0]] + [put_tag(r, tag) if reading_info(r)[1][:1] == ["n"] else r
                                         for r in fields[1:]])
        trace(w["text"], "man-/fem-" if tag == "gsx" else "neutral",
              f"{kind} {key[0]} ({sx}): " + ("other sex with the same "
                                             + ("name" if kind == "title" else "neutral form")
                                             if clash else "first mention" if first else "re-mention"))


def drop_name_case_variants(stream):
    """After lt-proc -b: a name with an inner capital (WebAssembly, McDonald) matches the
    bidix's name regex twice, as written and case-normalised (Webassembly, Mcdonald), and both
    came out (WebAssembly/Webassembly). A name translation that only differs in case from one
    spelled exactly like the source is dropped."""
    def fix(m):
        lu = m.group(1)
        fields = SLASH.split(lu)
        if len(fields) < 3 or "<np>" not in fields[0]:
            return m.group(0)
        src = reading_info(fields[0])[0]
        tgts = fields[1:]
        lemmas = [reading_info(t)[0] for t in tgts]
        if src not in lemmas:
            return m.group(0)
        keep = [t for t, l in zip(tgts, lemmas)
                if not ("<np>" in t and l != src and l.lower() == src.lower())]
        return "^" + "/".join([fields[0]] + keep) + "$"
    return TOKEN.sub(fix, stream)


def stage_manfem_filter(stream):
    """After lt-proc -b: <gsx> keeps the man-/fem- translations, <gnx> the neutral ones,
    <gsxm>/<gsxf> turn a te/ete/tesu translation into mante/femte/...; markers are removed."""
    def fix(m):
        lu = m.group(1)
        if "<gs" not in lu and "<gnx>" not in lu:
            return m.group(0)
        mark = next(t for t in ("gsxm", "gsxf", "gsx", "gnx") if f"<{t}>" in lu)
        fields = SLASH.split(lu)
        # a pronoun keeps its mark on the source side: the deu/nld rtx read it (sexmark)
        src = fields[0] if mark in ("gsxm", "gsxf") else fields[0].replace(f"<{mark}>", "")
        tgts = [f.replace(f"<{mark}>", "") for f in fields[1:]]
        infos = [reading_info(t) for t in tgts]
        lemmas = {l.lower() for l, _, _ in infos}
        sexes = [qgb_sex(l, g, lemmas) for l, g, _ in infos]
        tagsets = [g for _, g, _ in infos]
        if mark == "gsx":
            keep = [t for t, x in zip(tgts, sexes) if x]
        elif mark == "gnx":
            keep = [t for t, x in zip(tgts, sexes) if not x]
        else:
            sx, other = ("m", "f") if mark == "gsxm" else ("f", "m")
            keep = []
            for t, g in zip(tgts, tagsets):
                if other in g:
                    continue
                t = t.replace("<ut>", f"<{sx}>", 1) if "ut" in g else t
                if t not in keep:
                    keep.append(t)
        return "^" + "/".join([src] + (keep or tgts)) + "$"
    return TOKEN.sub(fix, stream)


# ── per-work supplement: terms (AP_SETVAR=supplement=PATH or cast=PATH) ───
#
# Special terms of a work (Jedi, lightsaber, the Force) with the Globasa lemma the translator
# chose. After the bidix the translation keeps its part of speech and tags (word order,
# determiners and number go through transfer as for any noun), only its lemma becomes
# ⟦lemma⟧; a lemma the generator does not know comes out #⟦lemma⟧ and render prints it (a
# Globasa lemma is its own surface). A word the analyser does not know (*Jedi) is replaced
# whole. Multiword terms match consecutive words. glb_class gives the term te/to for the
# coreference and focus steps.

_SUPPLEMENT = None


def supplement():
    """The cast_list.load() entries of the work's supplement, [] without one."""
    global _SUPPLEMENT
    if _SUPPLEMENT is None:
        _SUPPLEMENT = []
        path = setvars().get("supplement") or setvars().get("cast")
        if path:
            for d in (HERE, os.path.join(HERE, "..", "apertium-qgb")):
                if os.path.exists(os.path.join(d, "cast_list.py")):
                    sys.path.insert(0, d)
                    break
            import cast_list
            try:
                _SUPPLEMENT = cast_list.load(path)
            except OSError as e:
                print(f"qgb-neural: (fallback: supplement {path} unreadable: {e})", file=sys.stderr)
    return _SUPPLEMENT


def term_class(lemma):
    for e in supplement():
        if e["kind"] == "term" and e["cls"] and e["src"].lower() == lemma.lower():
            return e["cls"]
    return None


def apply_terms(stream):
    """After lt-proc -b: the supplement's terms get the translator's Globasa lemma."""
    terms = [e for e in supplement() if e["kind"] == "term" and e["glb"]]
    if not terms:
        return stream
    parts = TOKEN.split(stream)
    blanks, lus = parts[0::2], parts[1::2]
    def src_lemma(lu):
        return unescape(re.split(r"(?<!\\)[<+]", SLASH.split(lu, 1)[0], 1)[0]).lstrip("*")
    def src_pos(lu):
        t = TAG.findall(SLASH.split(lu, 1)[0])
        return t[0] if t else None
    k = 0
    while k < len(lus):
        for e in sorted(terms, key=lambda e: -len(e["src"].split())):
            toks = e["src"].split()
            span = lus[k:k + len(toks)]
            if len(span) < len(toks) or any(src_lemma(l).lower() != t.lower() for l, t in zip(span, toks)):
                continue
            if any(blanks[k + j + 1].strip() for j in range(len(toks) - 1)):
                continue                                # punctuation between the words: no match
            if e["pos"] and src_pos(span[0]) not in (e["pos"], None):
                continue
            mark = "⟦" + e["glb"].replace(" ", "_") + "⟧"
            # a multiword term takes its head noun's analysis: the last noun in eng/deu/nld/jpn
            # (light saber), the first in spa/fra (sable de luz)
            nouns = [l for l in span if src_pos(l) in ("n", "np")]
            head = (nouns[0] if LANG in ("spa", "fra") else nouns[-1]) if nouns else span[0]
            fields = SLASH.split(head)
            if fields[0].startswith("*") or len(fields) < 2:   # unknown to the analyser
                # a real reading (the term's PoS, else a noun), so transfer treats it as one:
                # "the Jedi" drops the article, "a young Jedi Knight" is adjective + noun
                pos = e["pos"] or "n"
                cls = e["cls"] or "GD"
                word = unescape(fields[0].lstrip("*")).replace(" ", "_")
                new = f"{word}<{pos}><sg>/{mark}<{pos}>" + (f"<{cls}>" if pos == "n" else "") + "<sg>"
            else:
                tgts = []
                for t in fields[1:]:
                    lemma_end = re.search(r"(?<!\\)<", t)
                    tags = t[lemma_end.start():] if lemma_end else ""
                    if e["cls"]:                         # the term's te/to after the PoS tag
                        tags = re.sub(r"^(<[^>]+>)<(?:ut|nt|m|f|GD|mf)>", r"\1<" + e["cls"] + ">", tags)
                    tgts.append(mark + tags)
                new = "/".join([fields[0]] + tgts)
            lus[k:k + len(toks)] = [new]
            del blanks[k + 1:k + len(toks)]
            trace(e["src"], "term", e["glb"])
            break
        k += 1
    return "".join(b + "^" + l + "$" for b, l in zip(blanks, lus)) + blanks[-1]


# ── per-work character list (AP_SETVAR=cast=PATH; cast_list.py) ───────────
#
# The translator-confirmed cast (aliases, sex, number per character) is the source of truth
# for who is who: chains naming two characters split, chains naming one character merge (also
# across analysis pieces), and the cast's sex replaces inferred sex for man-/fem- and
# focusgender. A name that fits two characters (bare "Portal") decides nothing.

CAST_LEMMAS = {}    # cast id -> {source lemma: Globasa lemma}


def cast_lemmas(lus, words, chains, lu_at):
    """Name parts of a character's mentions -> the Globasa lemma the cast asks for: the LU becomes
    an unknown word *⟦lemma⟧ that passes every stage unchanged; qgb-neural.py render strips the
    brackets after generation (the X->qgb bidixes do not all pass proper names through)."""
    done = set()
    for chain in chains:
        for m in chain:
            lem = CAST_LEMMAS.get(m.get("cast_id"))
            if not lem or "zero" in m:
                continue
            h = words[m["head"]]
            parts = [h] + [x for x in words if x["head"] == h["i"] and x["upos"] == "PROPN"
                           and x["deprel"] in ("flat", "flat:name", "compound")]
            for x in parts:
                k = lu_at.get(x["i"])
                target = lem.get(x["text"]) or lem.get(x["lemma"])
                if k is None or target is None or k in done:
                    continue
                surface = SLASH.split(lus[k])[0]
                # unknown words travel by their surface form: it carries the target too
                mark = f"⟦{target.replace(' ', '_')}⟧"
                lus[k] = f"{mark}/*{mark}"
                done.add(k)
                trace(surface, "cast lemma", target)


def cast_chains(words, chains, path, lus=None, lu_at=None):
    for d in (HERE, os.path.join(HERE, "..", "apertium-qgb")):
        if os.path.exists(os.path.join(d, "cast_list.py")):
            sys.path.insert(0, d)
            break
    import cast_list
    try:
        cast = cast_list.load(path)
    except OSError as e:
        print(f"qgb-neural: (fallback: cast list {path} unreadable: {e})", file=sys.stderr)
        return chains
    match = cast_list.matcher(cast)
    char = {e["id"]: e for e in cast}

    def pron_gender(m):
        """Gender of a pronoun mention in the source (m/f/nt), from the analysis or the parse."""
        k = lu_at.get(m["head"]) if lu_at else None
        tags = {t for r in (SLASH.split(lus[k])[1:] if k is not None else []) for t in reading_info(r)[1]}
        for g in ("m", "f", "nt"):
            if g in tags and not ({"m", "f", "nt"} - {g}) & tags:
                return g
        return {"Masc": "m", "Fem": "f", "Neut": "nt"}.get(feats(words[m["head"]]).get("Gender"))

    def fits(m, cid):
        """A pronoun agrees with the character's grammatical gender (es: das Mädchen) or sex."""
        g = pron_gender(m)
        e = char[cid]
        return g is None or g in ({e["gram"].get(LANG), e["sex"]} - {None}) or not (e["gram"].get(LANG) or e["sex"])

    def name_of(h):
        parts = [h] + [x for x in words if x["head"] == h["i"] and x["upos"] == "PROPN"
                       and x["deprel"] in ("flat", "flat:name", "compound", "nmod:desc")]
        titles = [x for x in words if x["head"] == h["i"] and x["text"].lower() in cast_list.TITLES]
        return " ".join(x["text"] for x in sorted(parts + titles, key=lambda x: x["i"]))

    by_id, rest = {}, []
    for chain in chains:
        ids = {}
        for m in chain:
            if "zero" not in m and words[m["head"]]["upos"] == "PROPN":
                cid = match(name_of(words[m["head"]]))
                if cid:
                    ids.setdefault(cid, []).append(m)
        if not ids:
            rest.append(chain)
        elif len(ids) == 1:
            by_id.setdefault(next(iter(ids)), []).extend(chain)
        else:                                           # one chain, two characters: split
            # the model merged the characters' stretches: a pronoun goes to the character
            # named nearest before it in the chain (before the first name: the first one)
            named = sorted(((m["head"], cid) for cid, ms in ids.items() for m in ms))
            for cid, ms in ids.items():
                by_id.setdefault(cid, []).extend(ms)
            moved = Counter()
            for m in chain:
                if any(m is x for ms in ids.values() for x in ms):
                    continue
                pos = m["head"]
                # nearest character named before it whose gender/sex the pronoun agrees with
                before = [cid for h, cid in named if h < pos and fits(m, cid)]
                after = [cid for h, cid in named if h >= pos and fits(m, cid)]
                cid = before[-1] if before else after[0] if after else None
                if cid is None:
                    moved["(unresolved)"] += 1
                    continue
                by_id[cid].append(m)
                moved[cid] += 1
            trace(" / ".join(ids), "cast split", f"one chain names {len(ids)} characters; other mentions "
                  f"to the nearest character named before them (fallback: recency): {dict(moved)}")
    out = []
    for cid, ms in by_id.items():
        seen, chain = set(), []
        for m in sorted(ms, key=lambda m: (m["start"], m["end"])):
            key = (m["start"], m["end"], m["head"], "zero" in m)
            if key not in seen:
                seen.add(key)
                chain.append(m)
        e = char[cid]                              # carried by the mentions through later splits
        chain = [dict(m, cast_id=cid, cast_sex=e["sex"], cast_cls=e["cls"], cast_marking=e["marking"],
                      cast_gram=e["gram"].get(LANG)) for m in chain]
        out.append(chain)
        CAST_LEMMAS[cid] = e["lemmas"]
    if len(out) < len(by_id) or any(len(v) for v in by_id.values()):
        trace("cast", "chains", f"{len(by_id)} characters from the cast list, {len(rest)} other chains")
    return out + rest


# ── chain cleanup: hard constraints split wrongly merged chains ───────────
#
# The coreference model sometimes merges two referents (Pierre ... Paul; Lady Laura ... Mrs
# Portal; eerstgenoemde ... Jan). Before any stage uses the chains, five grammatical facts give
# cannot-link pairs between a chain's names/nouns (classic constraint-based coreference:
# Denis & Baldridge 2007; Finkel & Manning 2008), each with no known exceptions in narrative:
#   coordination   conjuncts are different referents (Paul et Jacques)
#   same clause    a predicate's subject and its non-reflexive object / indirect object
#                  (Pierre a vu Paul; binding: a non-reflexive argument is not the subject)
#   natural sex    names / sex-specific nouns of opposite sex (pronouns only in eng/jpn)
#   number         a singular noun/name and a plural noun/name (Portal vs the Portals)
#   given names    two different known given names (Pierre vs Paul)
# A chain with a cannot-link pair is split into groups around its names/nouns; a pronoun joins
# a group only when its own number/natural sex fits exactly one; otherwise it leaves the chain
# (trace "split", fallback: the stage's no-chain behaviour). AP_SETVAR=nosplit switches it off.

def _anchor_sex(w, lus, lu_at, targets):
    """Natural sex of a mention head: name (analyser <ant> m/f, English given names), a
    sex-specific noun, or (eng/jpn) a he/she pronoun; else None."""
    k = lu_at.get(w["i"])
    readings = SLASH.split(lus[k])[1:] if k is not None else []
    if w["upos"] == "PROPN":
        gs = {("m" if "m" in t else "f") for t in (reading_info(r)[1] for r in readings)
              if ("np" in t or "pn" in t) and "ant" in t and len({"m", "f"} & set(t)) == 1}
        if len(gs) == 1:
            return gs.pop()
        return given_name_sex(w["text"])
    if w["upos"] == "NOUN":
        sexes = set(noun_targets(readings, targets)[1].values())
        return sexes.pop() if len(sexes) == 1 else None
    if w["upos"] == "PRON" and LANG in ("eng", "jpn"):
        tags = {t for r in readings for t in reading_info(r)[1]}
        if len({"m", "f"} & tags) == 1 and "p3" in tags:
            return "m" if "m" in tags else "f"
    return None


def _given(w, lus, lu_at, entities):
    return w["upos"] == "PROPN" and bool(person_name(w, lus, lu_at, entities))


SPLIT_LOG = []      # (rule, head a, head b) of every cannot-link found (test/coref_split_eval.py)


AND = {"and", "et", "y", "e", "und", "en", "ji", "と", "や"}
AS = {"as", "comme", "como", "als", "zoals"}
RECIPROCAL = {"each", "einander", "elkaar", "elkander"}


def split_chains(words, chains, lus, lu_at, entities=()):
    heads = [m["head"] for c in chains for m in c if "zero" not in m
             and words[m["head"]]["upos"] == "NOUN" and m["head"] in lu_at]
    targets = bidix([r for i in heads for r in SLASH.split(lus[lu_at[i]])[1:]])
    reflexive = lambda w: "Reflex=Yes" in w["feats"] or w["lemma"].lower() in ("se", "sich", "zich", "zichzelf")
    out = []
    for chain in chains:
        ms = [m for m in chain if "zero" not in m]
        anchors = [m for m in ms if words[m["head"]]["upos"] in ("NOUN", "PROPN")]
        info = {}
        for m in ms:
            h = words[m["head"]]
            info[m["head"]] = {"sex": _anchor_sex(h, lus, lu_at, targets),
                               "num": ("pl" if feats(h).get("Number") == "Plur" else "sg")
                               if h["upos"] in ("NOUN", "PROPN") else None}
        def argument(x):
            """A third-person argument: a noun/name or a 3rd-person pronoun, not reflexive or
            reciprocal (each other, l'un l'autre), not a predicate nominal."""
            f = feats(x)
            if reflexive(x) or f.get("PronType") == "Rcp" or x["lemma"].lower() in RECIPROCAL:
                return False
            if x["upos"] == "PRON" and f.get("Person", "3") != "3":
                return False
            return x["upos"] in ("NOUN", "PROPN", "PRON")

        def cannot(a, b):
            x, y = words[a["head"]], words[b["head"]]
            if x["i"] == y["i"]:
                return None
            # coordinated subjects/objects joined by "and" (not "or"; not coordinated predicate
            # nominals "a hub ... and the birthplace", not "as a schoolteacher and as a reporter")
            for c, d in ((x, y), (y, x)):
                if c["deprel"] == "conj" and c["head"] == d["i"] and d["deprel"].split(":")[0] in ("nsubj", "obj", "iobj") \
                        and c["upos"] in ("NOUN", "PROPN") and d["upos"] in ("NOUN", "PROPN"):
                    ccs = [z["lemma"].lower() for z in words if z["head"] == c["i"] and z["deprel"] == "cc"]
                    cases = {z["lemma"].lower() for z in words if z["head"] in (c["i"], d["i"]) and z["deprel"] == "case"}
                    cop = any(z["head"] == d["i"] and z["deprel"] == "cop" for z in words)
                    if ccs and all(cc in AND for cc in ccs) and not cases & AS and not cop:
                        return "coordinated"
            if x["head"] == y["head"] and x["head"] >= 0 and argument(x) and argument(y):
                r = {x["deprel"].split(":")[0], y["deprel"].split(":")[0]}
                if "nsubj" in r and r & {"obj", "iobj"}:
                    return "subject and object of one predicate"
            sx, sy = info[x["i"]]["sex"], info[y["i"]]["sex"]
            if sx and sy and sx != sy and x["upos"] != "PROPN" and y["upos"] != "PROPN":
                return "opposite natural sex"
            return None

        conflicts = [(a, b, why) for i, a in enumerate(ms) for b in ms[i + 1:]
                     for why in [cannot(a, b)] if why]
        SPLIT_LOG.extend((why, a["head"], b["head"]) for a, b, why in conflicts)
        if not conflicts:
            out.append(chain)
            continue
        # groups around the anchors: an anchor joins the first group it has no conflict with
        groups = []
        for a in anchors:
            for g in groups:
                if not any(cannot(a, b) for b in g):
                    g.append(a)
                    break
            else:
                groups.append([a])
        def fits(m, g):
            if any(cannot(m, b) for b in g):
                return False
            sx = info[m["head"]]["sex"]
            if sx and not (any(info[b["head"]]["sex"] == sx for b in g)
                           and not any(info[b["head"]]["sex"] not in (None, sx) for b in g)):
                return False
            f = feats(words[m["head"]])
            if "Number" in f and LANG != "eng":     # English they can be singular
                num = "pl" if f["Number"] == "Plur" else "sg"
                if any(info[b["head"]]["num"] not in (None, num) for b in g):
                    return False
            return True
        dropped = []
        for m in ms:
            if m in anchors:
                continue
            ok = [g for g in groups if fits(m, g)]
            if len(ok) == 1:
                ok[0].append(m)
            else:
                dropped.append(m)
        zeros = [m for m in chain if "zero" in m]
        for g in groups:
            out.append(sorted(g, key=lambda m: m["start"]) + (zeros if g is groups[0] and len(groups) == 1 else []))
        a, b, why = conflicts[0]
        trace(" / ".join(words[m["head"]]["text"] for m in anchors), "split",
              f"{why}: {words[a['head']]['text']} vs {words[b['head']]['text']}; {len(groups)} referents"
              + (f"; (fallback: unresolved after the split: "
                 f"{', '.join(words[m['head']]['text'] for m in dropped + zeros)})" if dropped or (zeros and len(groups) > 1) else ""))
    return out


# ── main ──────────────────────────────────────────────────────────────────

stream = sys.stdin.read()
if LANG not in PORTS or STAGE not in ("parse", "coref", "focus", "manfem", "render"):
    sys.exit("usage: qgb-neural.py eng|spa|fra|deu|nld|jpn parse|coref|focus|manfem|render")
if STAGE == "manfem":                    # after lt-proc -b; no service needed (+ name case variants)
    sys.stdout.write(apply_terms(stage_manfem_filter(drop_name_case_variants(stream))))
    sys.exit(0)
if STAGE == "render":                    # after generation: the cast's Globasa lemmas
    sys.stdout.write(re.sub(r"[*@#~]?⟦([^⟧]*)⟧", lambda m: m.group(1).replace("_", " "), stream))
    sys.exit(0)
if STAGE == "focus" and {"nofocus", "nomanfem"} <= set(setvars()):
    sys.stdout.write(stream)
    sys.exit(0)
if os.environ.get("QGB_NEURAL", "1") == "0" or "^" not in stream:
    sys.stdout.write(stream)
    sys.exit(0)
blanks, lus = parse(stream)

# Per-pair plugin: qgb-neural-LANG.py next to this copy (in the pair directory) is executed
# in this module's namespace, so it can extend PRONOUNS/POSSESSIVES/PRODROP/WH and reuse every
# helper. It may define plugin_parse(ctx) and plugin_coref(ctx), run after the shared stage;
# ctx = {"blanks", "lus", "words", "chains", "entities", "lu_at", "spans", "result"}, and the
# plugin edits ctx["blanks"] / ctx["lus"] in place (insertions allowed, in reverse order).
# plugin_analyze(blanks, lus) -> (result, lu_at) replaces the NLP service (jpn: the analysis is
# built from the stream's own tags); replacement_lus(repl, pronoun_lu) adapts a noun that
# replaces a pronoun.
PLUGIN = os.path.join(HERE, f"qgb-neural-{LANG}.py")
if os.path.exists(PLUGIN):
    with open(PLUGIN, encoding="utf-8") as f:
        exec(compile(f.read(), PLUGIN, "exec"), globals())
spans = []
if "plugin_analyze" in globals():
    result, lu_at = plugin_analyze(blanks, lus)
else:
    text, spans = to_text(blanks, lus)
    try:
        result = analyze(text)
    except Exception as e:                   # service down: rule-based behaviour, labelled
        print(f"qgb-neural {LANG} {STAGE}: (fallback: NLP service unavailable at {URL}: {e};"
              f" rule-based only)", file=sys.stderr)
        sys.stdout.write(stream)
        sys.exit(0)
    lu_at = lu_of_words(spans, result["words"])
words = result["words"]
if STAGE in ("coref", "focus") and (setvars().get("cast") or setvars().get("supplement")) and result.get("coref"):
    result["coref"] = cast_chains(words, result["coref"], setvars().get("supplement") or setvars()["cast"],
                                  lus, lu_at)
if STAGE in ("coref", "focus") and "nosplit" not in setvars() and result.get("coref"):
    result["coref"] = split_chains(words, result["coref"], lus, lu_at, result.get("entities", []))
ctx = {"blanks": blanks, "lus": lus, "words": words, "chains": result.get("coref", []),
       "entities": result.get("entities", []), "lu_at": lu_at, "spans": spans, "result": result}
if STAGE == "parse":
    stage_questions(blanks, lus, words, lu_at)
    stage_se(lus, words, lu_at)
    if "plugin_parse" in globals():
        plugin_parse(ctx)
elif STAGE == "focus":
    if "nofocus" not in setvars():           # deu/nld: d-pronouns, former/latter (unyum/duayum te)
        apply_ops(blanks, lus, lu_at, stage_demonstratives(blanks, lus, words, ctx["chains"], lu_at,
                                                           ctx["entities"]))
    ent, noun_tgts = compute_sex(lus, words, ctx["chains"], lu_at)
    if "nomanfem" not in setvars():      # before stage_focus, which may insert LUs
        stage_manfem(blanks, lus, words, ctx["chains"], lu_at, ent, noun_tgts)
    if CAST_LEMMAS:                       # the cast's Globasa lemmas for the name parts
        cast_lemmas(lus, words, ctx["chains"], lu_at)
    if "nofocus" not in setvars():
        stage_focus(blanks, lus, words, ctx["chains"], lu_at, ctx["entities"])
else:
    stage_coref(blanks, lus, words, ctx["chains"], lu_at, ctx["entities"])
    if "plugin_coref" in globals():
        plugin_coref(ctx)
sys.stdout.write(render(blanks, lus))
