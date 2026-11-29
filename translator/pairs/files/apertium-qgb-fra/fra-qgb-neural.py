"""Neural annotation of the French stream for fra->qgb (stage given as argument).

  gender  after cg-proc -w. A noun the CG left with both masculine and feminine analyses
          (la/le tour, une/un livre, le/la poste, mémoire, voile ...) keeps only the gender
          spaCy's fr_dep_news_trf gives it in context; the bidix keys the Globasa word on the
          gender (tour<f> -> towa, tour<m> -> turi), when stanza's tagger agrees. Readings of other parts of speech, <mf>
          readings and the last reading are never removed, and the kept reading must translate.
  coref   after cg-proc -w, before the tagger. A stanza coreference chain decides the referent
          of il/elle/ils/elles, le/la/les/lui/leur/eux and son/sa/ses/leur(s):
             <crfnt>  every noun antecedent has a Globasa nt (to) translation  -> to / oto / tosu
             <crfut>  every noun antecedent is ut (te), or a person name       -> te / ete / tesu
                      (person name: Apertium <ant>, or stanza NER PER on this or another
                      mention of the name, e.g. the unknown word *Pepper)
          The rtx (prn/det) reads the tag before apertium-anaphora's heuristic antecedent,
          which still decides wherever the chain does not (no chain, mixed or unknown classes).
          A possessive coreferent with the subject of its own clause becomes reflexive
          (son<det><pos><ref> -> sesu): "Le garçon a perdu son chien" -> ... sesu bwaw.

The models run in fra-nlp-service.py (see there). When it is not reachable, or FRA_QGB_NEURAL=0,
the stream passes through unchanged; the first case writes a fallback note to stderr.
FRA_QGB_NEURAL_TRACE=<file> appends one TSV line per decision (stage, word, action, why).
With a trace, definite NPs (le/la/les) whose referent was mentioned before but not in the
previous sentence get a "hin? (post-edit)" line (reactivation); the output is unchanged.
Subject il/elle/ils/elles outside every chain (or in a chain without a noun) become te;
expletive il and object clitics never do. FRA_QGB_COREF_NOCHAIN=anaphora leaves them to
apertium-anaphora instead.

Reads the whole input: coreference needs the context of the preceding lines."""
import json
import os
import re
import subprocess
import sys
import urllib.request

STAGE = sys.argv[1] if len(sys.argv) > 1 else ""
HERE = os.path.dirname(os.path.abspath(__file__))
URL = os.environ.get("FRA_NLP_URL", "http://127.0.0.1:8598") + "/analyze"
TRACE = os.environ.get("FRA_QGB_NEURAL_TRACE")
# a subject pronoun outside every chain: "te" (default; P&C pronoun words 28 vs 27 of 53) or
# "anaphora" (leave it to apertium-anaphora)
NO_CHAIN = os.environ.get("FRA_QGB_COREF_NOCHAIN", "te")

TOKEN = re.compile(r"\^((?:[^$\\]|\\.)*)\$")
SUPERBLANK = re.compile(r"\[(?:[^\]\\]|\\.)*\]")
SLASH = re.compile(r"(?<!\\)/")
TAG = re.compile(r"<([^>]+)>")

PRONOUNS = {"il", "le", "lui", "leur", "eux"}      # the rtx's p3_anaphors
POSSESSIVES = {"son", "leur"}
SPACY_GENDER = {"Masc": "m", "Fem": "f"}
QGB_CLASS = {"nt": "nt", "ut": "ut", "m": "ut", "f": "ut"}   # GD: no recorded pronoun
TE_TO = {"te": "ut", "to": "nt"}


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
        print("fra-qgb-neural: (fallback: no qgb-anaphor.tsv; bidix gender tags only)", file=sys.stderr)
    return out


ANAPHOR = load_anaphor() if STAGE == "coref" else {}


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


# ── stream <-> text ───────────────────────────────────────────────────────

def parse(stream):
    parts = TOKEN.split(stream)
    return parts[0::2], parts[1::2]              # blanks (len n+1), LUs (len n)


def to_text(blanks, lus):
    text, spans = [], []
    pos = 0
    for blank, lu in zip(blanks, lus):
        plain = SUPERBLANK.sub("", blank)
        # a newline travels inside a superblank ([\n]): it is a sentence break
        sep = "\n\n" if "\n" in blank else (" " if plain else "")
        if pos == 0:
            sep = ""
        surface = unescape(SLASH.split(lu, 1)[0])
        text.append(sep + surface)
        pos += len(sep)
        spans.append((pos, pos + len(surface)))
        pos += len(surface)
    return "".join(text), spans


def destxt_dot(blanks, lus):
    """Index of apertium-destxt's extra final "." glued to the final punctuation ("va..": one
    token for the parser, which spoils the last sentence's parse), or None. The text for the
    service leaves it out (empty span); the stream keeps it. Same rule as qgb-neural-fra.py."""
    n = len(lus)
    if n < 2 or blanks[n - 1] != "" or SLASH.split(lus[-1], 1)[0] != ".":
        return None
    if not any("<sent>" in r or "<punct>" in r for r in SLASH.split(lus[-2])[1:]):
        return None
    return n - 1


def service_text(blanks, lus):
    k = destxt_dot(blanks, lus)
    if k is None:
        return to_text(blanks, lus)
    text, spans = to_text(blanks[:k] + [""], lus[:k])
    return text, spans + [(len(text), len(text))] * (len(lus) - k)


def render(blanks, lus):
    return "".join(b + "^" + l + "$" for b, l in zip(blanks, lus)) + blanks[-1]


def analyze(text):
    req = urllib.request.Request(URL, data=json.dumps({"text": text}).encode(),
                                 headers={"Content-Type": "application/json"})
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never proxy localhost
    with direct.open(req, timeout=1200) as r:
        return json.loads(r.read())


def by_span(items):
    out = {}
    for x in items:
        out.setdefault((x["start"], x["end"]), []).append(x)
    return out


def bidix(readings):
    """reading -> list of Globasa target analyses (lt-proc -b on the bare analysis)."""
    readings = sorted(set(readings))
    if not readings:
        return {}
    out = subprocess.run(["lt-proc", "-b", os.path.join(HERE, "fra-qgb.autobil.bin")],
                         input="".join(f"^{r}$\n" for r in readings),
                         capture_output=True, text=True).stdout
    return {r: [t for t in SLASH.split(lu)[1:] if t and not t.startswith("@") and not t.startswith("*")]
            for r, lu in zip(readings, TOKEN.findall(out))}


# ── gender ────────────────────────────────────────────────────────────────

def noun_gender(reading):
    lemma, tags, comp = reading_info(reading)
    if comp or not tags or tags[0] != "n":
        return None
    return next((t for t in tags[1:] if t in ("m", "f", "mf")), None)


GENDER_FEAT = re.compile(r"Gender=(Masc|Fem)\b")


def stage_gender(lus, spans, nouns, words):
    """Acts only where spaCy and stanza (two independently trained taggers) agree: on plural
    homographs (les tours, plusieurs tours) each alone is often wrong, and they then disagree."""
    spacy_at, stanza_at = by_span(nouns), by_span(words)
    proposals = {}
    for k, span in enumerate(spans):
        toks = spacy_at.get(span, [])
        if len(toks) != 1 or toks[0]["gender"] not in SPACY_GENDER:
            continue
        ws = stanza_at.get(span, [])
        g2 = GENDER_FEAT.search(ws[0]["feats"]) if len(ws) == 1 else None
        if not g2 or g2.group(1) != toks[0]["gender"]:
            if g2 and any(noun_gender(r) == "m" for r in SLASH.split(lus[k])[1:]) \
                    and any(noun_gender(r) == "f" for r in SLASH.split(lus[k])[1:]):
                trace(SLASH.split(lus[k])[0], "keep", f"spaCy {toks[0]['gender']}, stanza {g2.group(1)}")
            continue
        fields = SLASH.split(lus[k])
        readings = fields[1:]
        genders = [noun_gender(r) for r in readings]
        if not ("m" in genders and "f" in genders):
            continue
        want = SPACY_GENDER[toks[0]["gender"]]
        keep = [g is None or g in (want, "mf") for g in genders]
        if all(keep) or not any(keep):
            continue
        proposals[k] = (fields, keep, want)
    can = bidix([r for fields, _, _ in proposals.values() for r in fields[1:]])
    for k, (fields, keep, want) in proposals.items():
        kept = [r for r, x in zip(fields[1:], keep) if x]
        dropped = [r for r, x in zip(fields[1:], keep) if not x]
        if not any(can.get(r) for r in kept if noun_gender(r)) and any(can.get(r) for r in dropped):
            trace(fields[0], "keep", f"spaCy {want}, but no {want} reading translates")
            continue
        lus[k] = "/".join([fields[0]] + kept)
        trace(fields[0], "remove " + " ".join(dropped), f"spaCy and stanza Gender={want}")


# ── coref ─────────────────────────────────────────────────────────────────

def anaphor_kind(readings):
    """'prn' / 'poss' when the LU is a third-person pronoun or possessive the rtx resolves."""
    for r in readings:
        lemma, tags, comp = reading_info(r)
        if comp or not tags:
            continue
        lemma = lemma.lower()
        if lemma in PRONOUNS and tags[0] == "prn" and "p3" in tags:
            return "prn"
        if lemma in POSSESSIVES and tags[:2] == ["det", "pos"]:
            return "poss"
    return None


def chain_of(w, chains):
    return next((k for k, c in enumerate(chains)
                 if any(m["head"] == w["i"] or (m["start"] == w["i"] and m["end"] == w["i"] + 1)
                        for m in c)), None)


def antecedent_class(h, lu, targets):
    """('nt'|'ut'|None, why) for an antecedent head word and its LU (or None)."""
    if lu is None:
        return None, f"{h['text']}: no Apertium unit"
    readings = SLASH.split(lu)[1:]
    if h["upos"] == "PROPN":
        tags = [t for r in readings for t in reading_info(r)[1]]
        if "ant" in tags:
            return "ut", f"{h['text']}: person name"
        if h["i"] in PERSONS:
            return "ut", f"{h['text']}: person name ({PERSONS[h['i']]})"
        return None, f"{h['text']}: name (not a person)"
    qgb = []                                  # (Globasa lemma, class or None), bidix order
    for r in readings:
        if reading_info(r)[1][:1] != ["n"]:
            continue
        for t in targets.get(r, []):
            lemma, tags, _ = reading_info(t)
            labels = ANAPHOR.get(lemma)
            if labels is None:                # no recorded pronoun: the bidix gender tag
                g = next((x for x in tags if x in QGB_CLASS), None)
                labels = {QGB_CLASS[g]} if g else None
            if (lemma, labels) not in qgb:
                qgb.append((lemma, labels))
    names = "/".join(l for l, _ in qgb) or "no bidix entry"
    if not qgb or qgb[0][1] is None:
        return None, f"{h['lemma']} -> {names}: no Globasa pronoun for the default translation"
    known = set().union(*(c for _, c in qgb if c))
    if len(known) != 1:
        return None, f"{h['lemma']} -> {names}: te and to senses"
    cls = next(iter(known))
    unlabelled = [l for l, c in qgb if c is None]
    note = f"; fallback: no pronoun recorded for {'/'.join(unlabelled)}" if unlabelled else ""
    return cls, f"{h['lemma']} -> {names} ({'to' if cls == 'nt' else 'te'}{note})"


def feats(w):
    return dict(kv.split("=", 1) for kv in w["feats"].split("|") if "=" in kv)


PERSONS = {}          # word index -> why: a name with evidence of an animate referent (te)


def find_persons(words, entities):
    """Names (PROPN) that refer to someone animate (Globasa te = animate: people and animals):
      - addressed: the name is a vocative (Pepper, tu fais honte ...);
      - stanza NER (WikiNER) tags it PER, and no mention of the same name gets another type
        (comic text is noisy: Komona, a town, was PER 3 times and LOC once -> no verdict).
    The evidence holds for every mention of the same name in the text."""
    def name_of(e):
        toks = [words[i] for i in range(e["start"], e["end"]) if words[i]["upos"] != "PUNCT"]
        return " ".join(w["text"] for w in toks) if toks and all(w["upos"] == "PROPN" for w in toks) else None
    per, other = {}, set()
    for e in entities:
        name = name_of(e)
        if name is None:
            continue
        if e["type"] == "PER":
            per.setdefault(name, "NER PER")
        else:
            other.add(name)
    for w in words:
        if w["upos"] != "PROPN" or w["head"] < 0:
            continue
        # stanza often parses "Pepper, tu ..." as dislocated: a dislocated name whose clause
        # has a 2nd-person subject is the addressee too
        addressed = (w["deprel"] == "vocative" or (
            w["deprel"].startswith("dislocated") and any(
                x["head"] == w["head"] and x["deprel"].startswith("nsubj")
                and feats(x).get("Person") == "2" for x in words))) \
            and not any(x["head"] == w["head"] and x["upos"] == "PRON"   # not a topic taken up
                        and feats(x).get("Person") == "3" for x in words)  # (Komona, tu la connais ?)
        if addressed:
            per[w["text"]] = f"addressed ({w['deprel']}, sentence {w['sent'] + 1})"
            other.discard(w["text"])
    return {w["i"]: per[w["text"]] for w in words
            if w["upos"] == "PROPN" and w["text"] in per and w["text"] not in other}


def flag_reactivation(words, chains):
    """Trace-only post-edit flags for definite NPs (le/la/les/l', also inside du/au/des/aux)
    that may want hin: the referent was mentioned before, but not in the previous sentence
    (reactivation). The output keeps the bare noun (Globasa ∅); ported from eng-qgb-neural.py
    (on the English Vanege gold: 4 of 4 hin caught, 53 false alarms in 163), so it only flags."""
    for w in words:
        if w["lemma"].lower() != "le" or w["upos"] != "DET" or w["deprel"] != "det" or w["head"] < 0 \
                or "Definite=Def" not in w["feats"]:
            continue
        head = words[w["head"]]
        if head["upos"] not in ("NOUN", "PROPN", "ADJ"):
            continue
        k = chain_of(head, chains)
        if k is None:
            continue
        before = [words[m["head"]] for m in chains[k]
                  if m["start"] < w["i"] and m["head"] != head["i"]]
        # active referent: mentioned in this or the previous sentence (the English port also
        # flagged same-sentence mentions: la sorcière in apposition to notre fille)
        if not before or any(head["sent"] - 1 <= b["sent"] <= head["sent"] for b in before):
            continue
        if w["i"] > 0 and words[w["i"] - 1]["lemma"].lower() == "tout":
            continue                    # tout le monde, tout le village: moy, no hin question
        last = max(before, key=lambda b: b["i"])
        np_text = " ".join(x["text"] for x in words[w["i"]:head["i"] + 1])
        sentence = " ".join(x["text"] for x in words if x["sent"] == head["sent"])
        trace(np_text, "hin? (post-edit)",
              f"reactivation: last mentioned {head['sent'] - last['sent']} sentence(s) back"
              f" as '{last['text']}'; output keeps ∅; sentence {head['sent'] + 1}: {sentence}")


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
    seen = set()
    while node["i"] not in seen:
        seen.add(node["i"])
        subj = [x for x in words if x["head"] == node["i"] and x["deprel"].startswith("nsubj")]
        if subj:
            return subj[0], "subject"
        if node["head"] < 0:
            return None, "no subject"
        parent = words[node["head"]]
        if node["deprel"] == "xcomp":
            if any(x["head"] == parent["i"] and x["deprel"] in ("obj", "iobj") for x in words):
                return None, "object control"
            node = parent
        elif node["deprel"] in ("conj", "advcl"):
            node = parent
        elif node["deprel"] == "acl" and parent["upos"] in ("NOUN", "PROPN"):
            return parent, "modified noun"
        else:
            return None, f"subjectless {node['deprel']} clause"
    return None, "no subject"


def add_tag(readings, kind, tag):
    """Append the referent tag to the pronoun readings. A noun referent also rules out the
    neuter clitic (le<prn><pro><p3><nt>, 'it/so' for a clause), which the tagger may prefer."""
    out = []
    for r in readings:
        lemma, tags, comp = reading_info(r)
        if not comp and lemma.lower() in (PRONOUNS if kind == "prn" else POSSESSIVES) \
                and tags and tags[0] in ("prn", "det"):
            if kind == "prn" and "nt" in tags and any("nt" not in reading_info(x)[1] for x in readings):
                continue
            r = r + f"<{tag}>"
        out.append(r)
    return out


def make_reflexive(readings):
    """son<det><pos>... -> son<det><pos><ref>... (bidix: se<det><pos> = sesu); other
    analyses (son<n> 'sound') are dropped so the tagger cannot fall back to them."""
    out = [r.replace("<det><pos>", "<det><pos><ref>", 1) for r in readings
           if reading_info(r)[0].lower() in POSSESSIVES and reading_info(r)[1][:2] == ["det", "pos"]]
    return out or readings


def stage_coref(lus, spans, words, chains, entities=()):
    PERSONS.update(find_persons(words, entities))
    if TRACE:
        flag_reactivation(words, chains)
    word_at = by_span(words)
    aligned = {k: ws[0] for k, span in enumerate(spans)
               if len(ws := word_at.get(span, [])) == 1 and not ws[0]["mwt"]}
    lu_of_word = {w["i"]: k for k, w in aligned.items()}
    todo = [(k, w, kind) for k, w in aligned.items()
            if (kind := anaphor_kind(SLASH.split(lus[k])[1:]))]
    if not todo:
        return
    heads = {m["head"] for c in chains for m in c}
    targets = bidix([r for i in heads if i in lu_of_word
                     for r in SLASH.split(lus[lu_of_word[i]])[1:]])
    for k, w, kind in todo:
        fields = SLASH.split(lus[k])
        surface = fields[0]
        c = chain_of(w, chains)
        if kind == "poss" and c is not None:
            subj, how = clause_subject(w, words)
            if subj is not None and chain_of(subj, chains) == c:
                lus[k] = "/".join([surface] + make_reflexive(fields[1:]))
                trace(surface, "sesu", f"coreferent with {how} {subj['text']}")
                continue
            trace(surface, "not sesu", how if subj is None else f"{how} {subj['text']}: other chain")
        nominal = c is not None and any(
            words[m["head"]]["i"] != w["i"] and words[m["head"]]["upos"] not in ("PRON", "DET")
            for m in chains[c])
        if not nominal:                 # no chain, a singleton, or pronouns only
            why = "no coreference chain" if c is None else "no noun in its chain"
            # subject il/elle/ils/elles only: object clitics (le/la/les) often refer to things
            subject = any("tn" in reading_info(r)[1] for r in fields[1:]) and w["deprel"].startswith("nsubj")
            if NO_CHAIN == "te" and kind == "prn" and subject:
                lus[k] = "/".join([surface] + add_tag(fields[1:], kind, "crfut"))
                trace(surface, "te", f"{why} (FRA_QGB_COREF_NOCHAIN=te)")
            else:
                trace(surface, "keep", f"{why} (apertium-anaphora decides)")
            continue
        verdicts, why = [], []
        for m in chains[c]:
            h = words[m["head"]]
            if h["i"] == w["i"] or h["upos"] in ("PRON", "DET"):
                continue
            if h["upos"] not in ("NOUN", "PROPN"):
                verdicts.append(None)
                why.append(f"{h['text']} is {h['upos']}")
                continue
            lu = lus[lu_of_word[h["i"]]] if h["i"] in lu_of_word else None
            cls, reason = antecedent_class(h, lu, targets)
            verdicts.append(cls)
            why.append(reason)
        if verdicts and None not in verdicts and len(set(verdicts)) == 1:
            cls = verdicts[0]
            lus[k] = "/".join([surface] + add_tag(fields[1:], kind, "crf" + cls))
            trace(surface, "to" if cls == "nt" else "te", "; ".join(why))
        else:
            trace(surface, "keep", ("; ".join(why) or "no noun antecedent") + " (apertium-anaphora decides)")


# ── main ──────────────────────────────────────────────────────────────────

stream = sys.stdin.read()
if STAGE not in ("gender", "coref"):
    sys.exit("usage: fra-qgb-neural.py gender|coref")
if os.environ.get("FRA_QGB_NEURAL", "1") == "0" or "^" not in stream:
    sys.stdout.write(stream)
    sys.exit(0)
blanks, lus = parse(stream)
text, spans = service_text(blanks, lus)
try:
    result = analyze(text)
except Exception as e:                   # service down: rule-based behaviour, labelled
    print(f"fra-qgb-neural {STAGE}: (fallback: NLP service unavailable at {URL}: {e};"
          f" rule-based {'gender' if STAGE == 'gender' else 'anaphora'} only)", file=sys.stderr)
    sys.stdout.write(stream)
    sys.exit(0)
if STAGE == "gender":
    stage_gender(lus, spans, result["nouns"], result["words"])
else:
    stage_coref(lus, spans, result["words"], result["coref"], result.get("entities", []))
sys.stdout.write(render(blanks, lus))
