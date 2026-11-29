"""After the tagger: German/Dutch clause order -> Globasa SVO, before the bidix.

Usage (in modes.xml): python3 -I germanic-v2-reorder.py deu|nld
The same file lives in apertium-qgb-deu and apertium-qgb-nld; keep the two copies identical.

German and Dutch are verb-second (V2) in main clauses and verb-final in subordinate clauses,
and split the verb group around the middle field (the "verb bracket"). Globasa is SVO with
the tense particle and the verb together. rtx cannot match a middle field of any length
between the finite verb and the clause-final verbs, so this step moves the verbs next to
each other and the subject in front of them; the rtx then only sees local patterns
(haben + pp -> le V, werden + inf -> xa V, nicht + V -> no V).

References (English-language grammars):
  [C05]  Collins, Koehn & Kucerova 2005, "Clause Restructuring for Statistical Machine
         Translation", ACL: the six German->English rules (verb initial, verb 2nd, move
         subject, particles, infinitives, negation) that this step adapts to Globasa.
  [V2]   Wikipedia, "V2 word order": the finite verb is the second constituent of a main
         clause; anything (adverb, PP, object, subordinate clause) can fill the first slot,
         and the subject then follows the finite verb.
  [GG]   Wikipedia, "German grammar" (Word order; Verb bracket / Satzklammer) and "German
         verbs" (separable verbs; Perfekt with haben or sein; werden for future and passive;
         Konjunktiv II with wuerde).
  [DG]   Wikipedia, "Dutch grammar" (Word order; verb clusters: in a subordinate clause the
         participle may stand before or after the auxiliary, "heeft gelezen"/"gelezen heeft").
Globasa side: xwexi-pages-grav 03.gramati/08.jumlemonli-estrutur (relative clauses: subject
"hu da V", object "hu S V da", preposition "hu P da S V"; "cel na" = in order to).

Conservative tier: a rule fires only on a clause shape it recognises; any other clause
passes through unchanged. With QGB_REORDER_DEBUG=1 every clause left alone is reported on
stderr as "(fallback: why)".
"""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEBUG = os.environ.get("QGB_REORDER_DEBUG")

LANGS = {
    "deu": dict(
        analyser="deu-qgb.automorf.bin",
        case=True,                       # nominative marks the subject
        neg={"nicht"},
        coord={"und", "aber", "oder", "denn", "sondern", "sowie"},
        zu="zu",
        inf_intro={"um", "ohne", "statt", "anstatt"},
        rel_lemma="der",
        have="haben", be="sein", werden="werden",
        # [GG] separable particles: the finite verb's particle goes to the end of a main clause
        particles={"ab", "an", "auf", "aus", "bei", "dar", "durch", "ein", "empor", "entgegen", "fest",
                   "fort", "frei", "heim", "her", "herab", "heran", "herauf", "heraus", "herein",
                   "herum", "herunter", "hervor", "hin", "hinab", "hinauf", "hinaus", "hinein",
                   "hinunter", "los", "mit", "nach", "nieder", "statt", "teil", "um", "vor",
                   "vorbei", "voran", "weg", "weiter", "wieder", "zu", "zurück", "zusammen"},
        # [GG] Perfekt with sein: verbs of motion and change of state, plus sein/bleiben/werden
        sein_verbs={"sein", "bleiben", "werden", "gehen", "kommen", "fahren", "laufen", "fliegen",
                    "fallen", "steigen", "sterben", "wachsen", "geschehen", "passieren", "gelingen",
                    "begegnen", "folgen", "reisen", "rennen", "springen", "schwimmen", "wandern",
                    "erscheinen", "verschwinden", "aufwachen", "einschlafen", "entstehen",
                    "erwachen", "ziehen", "eilen", "kriechen", "sinken", "treten", "weichen",
                    "fliehen", "schmelzen", "platzen", "landen", "starten", "stürzen", "rutschen",
                    "gleiten", "reiten", "segeln", "klettern", "schleichen", "fließen", "strömen"},
        inseparable=("be", "ge", "er", "ver", "zer", "ent", "emp", "miss"),
        cluster="reverse",               # gesehen haben wird -> wird haben gesehen
        question_tok="^ob<cnjcoo>$",     # bidix: ob<cnjcoo> -> kam (only the reorder makes it)
        articles={"der", "ein"},
        present="pri",
        # als + verb-final clause is temporal "when" (als<cnjadv> is also comparative "than");
        # waehrend + verb-final clause is "while" (waehrend<pr> is "during")
        sub_lemmas={"als", "während"},
    ),
    "nld": dict(
        analyser="nld-qgb.automorf.bin",
        case=False,
        neg={"niet"},
        coord={"en", "maar", "of", "want", "dus"},
        zu="te",
        inf_intro={"om", "zonder", "door"},
        rel_lemma=None,                  # die/dat/wat: tag prn rel
        have="hebben", be="zijn", werden="worden",
        particles={"aan", "af", "bij", "binnen", "buiten", "door", "in", "los", "mee", "na", "neer",
                   "om", "omhoog", "omlaag", "op", "open", "over", "terug", "thuis", "toe", "uit",
                   "vast", "voor", "voorbij", "weg", "samen", "dicht", "tegen"},
        sein_verbs={"zijn", "blijven", "worden", "gaan", "komen", "vallen", "sterven", "groeien",
                    "gebeuren", "beginnen", "vertrekken", "verdwijnen", "verschijnen", "ontstaan",
                    "worden", "stijgen", "zinken", "vluchten", "slagen", "lukken", "ontsnappen",
                    "wakker", "landen", "springen", "rennen", "lopen", "vliegen", "rijden"},
        inseparable=("be", "ge", "er", "ver", "her", "ont"),
        cluster="pp_last",               # gelezen heeft -> heeft gelezen; zal moeten gaan stays
        question_tok="^of<cnjcoo><itg>$",
        articles={"de", "het", "een"},
        present="pres",
        # subordinators the tagger reads as preposition/coordinator (als<pr>, of<cnjcoo>):
        # a subordinate clause when the clause is verb-final
        sub_lemmas={"als", "of"},
    ),
}

LANG = sys.argv[1] if len(sys.argv) > 1 else "deu"
L = LANGS[LANG]

VERB = {"vblex", "vbser", "vbhaver", "vaux", "vbmod"}
FINITE = {"pri", "pii", "prs", "pis", "pres", "past", "imp"}
NONFIN = {"inf", "pp"}
BOUNDARY = {"sent", "cm", "lpar", "rpar", "lquot", "rquot", "guio", "quot", "apos"}
NP_MOD = {"det", "num", "preadv", "adj"}
NP_HEAD = {"n", "np"}
LU = re.compile(r"\^((?:\\.|[^$\\])*)\$")


class Tok:
    def __init__(self, raw):
        self.raw = raw
        body = raw[1:-1]
        self.unknown = body.startswith("*")
        if self.unknown:
            self.lemma, self.tags = body[1:], []
        else:
            first = body.split("+")[0]
            self.lemma = first.split("<", 1)[0]
            self.tags = re.findall(r"<([^>]+)>", first)
        self.joined = "+" in body

    @property
    def cat(self):
        return self.tags[0] if self.tags else None

    def render(self):
        if self.unknown or self.joined or not self.tags:
            return self.raw
        return "^" + self.lemma + "".join(f"<{t}>" for t in self.tags) + "$"

    def low(self):
        return self.lemma.lower()

    def __repr__(self):
        return self.render()


def is_verb(t):
    return t.cat in VERB


def is_finite(t):
    return is_verb(t) and any(x in FINITE for x in t.tags)


def is_nonfinite(t):
    return is_verb(t) and any(x in NONFIN for x in t.tags) and not is_finite(t)


def is_zu(t):
    return t.low() == L["zu"] and (t.cat == "ito" or (LANG == "nld" and t.cat in ("pr", "preadv")))


def is_rel(t):
    return t.cat == "rel" or (t.cat == "prn" and "rel" in t.tags)


def is_compound_hyphen(toks, k):
    """Zaubertrank-Wettbewerb: a hyphen with no blank on either side joins words, it does
    not separate clauses (a dash " - " does)."""
    before = getattr(toks[k], "blank", " ")
    after = getattr(toks[k + 1], "blank", " ") if k + 1 < len(toks) else " "
    return before == "" and after == ""


def is_boundary(t):
    return t.cat in BOUNDARY


def is_neg(t):
    return t.low() in L["neg"] and t.cat == "adv"


def case_of(t):
    for c in ("nom", "acc", "dat", "gen"):
        if c in t.tags:
            return c
    return None


def is_head(t):
    if t.cat in NP_HEAD:
        return True
    return t.unknown and t.lemma[:1].isupper()   # unknown capitalised word: a name


def np_chunk(toks, i):
    """(end, case) of the noun phrase starting at toks[i], or None. [C05] subject = an NP.
    det/num/adj modifiers, a noun or name head (compounds: more heads), then genitive NPs."""
    n = len(toks)
    if i >= n:
        return None
    t = toks[i]
    if t.cat == "prn" and not is_rel(t):
        return i + 1, case_of(t) or ("nom" if "subj" in t.tags else None)
    j = i
    while j < n and toks[j].cat in NP_MOD:
        j += 1
    if j >= n or not is_head(toks[j]):
        # a determiner used as a pronoun (Jeder hat ..., Alle warten): one-word NP
        if t.cat == "det" and t.low() not in L["articles"] and j == i + 1:
            return i + 1, case_of(t)
        # a bare adjective/num NP is too ambiguous to move
        return None
    head = toks[j]
    j += 1
    while j < n and is_head(toks[j]):
        head = toks[j]
        j += 1
    case = case_of(head) or next((case_of(x) for x in toks[i:j] if case_of(x)), None)
    # genitive attributes: das Haus des Mannes
    while j < n:
        g = np_chunk_simple(toks, j)
        if not g or g[1] != "gen":
            break
        j = g[0]
    return j, case


def np_chunk_simple(toks, i):
    n = len(toks)
    j = i
    while j < n and toks[j].cat in NP_MOD:
        j += 1
    if j >= n or not is_head(toks[j]):
        return None
    head = toks[j]
    j += 1
    return j, case_of(head) or case_of(toks[i])


def is_subject_np(toks, span):
    s, e, case = span
    if L["case"]:
        # nominative, or no case at all (an unknown name: Gestern hat Maria ...)
        return case in ("nom", None)
    t = toks[s]
    if t.cat == "prn":
        return "obj" not in t.tags and "dobj" not in t.tags and "iobj" not in t.tags
    return True


def find_subject(toks, start, stop):
    """First subject NP in toks[start:stop] -> (s, e) or None. German: the first nominative
    NP among the NPs and adverbs right after the finite verb ([V2]: the subject follows the
    verb when something else is first). Dutch (no case): the first NP, unless it is an
    object pronoun."""
    j = start
    while j < stop:
        t = toks[j]
        if t.cat in ("adv", "preadv") and not is_neg(t):
            j += 1
            continue
        c = np_chunk(toks, j)
        if not c or c[0] > stop:
            return None
        if is_subject_np(toks, (j, c[0], c[1])):
            return j, c[0]
        if not L["case"]:
            return None
        j = c[0]
    return None


def single_np(toks, s, e):
    """toks[s:e] is exactly one NP -> case (or "" if caseless), else None."""
    c = np_chunk(toks, s)
    if c and c[0] == e:
        return c[1] or ""
    return None


_known = {}


def analysable_verb(lemma):
    """Is the joined separable verb (an + sehen -> ansehen) in the pair's trimmed analyser
    (= the bidix)? [GG] separable verbs."""
    if lemma not in _known:
        out = subprocess.run(["lt-proc", os.path.join(HERE, L["analyser"])], input=lemma + "\n",
                             capture_output=True, text=True).stdout
        _known[lemma] = bool(re.search(r"/" + re.escape(lemma) + r"<vblex>", out))
    return _known[lemma]


def sein_perfect(pp):
    lem = pp.low()
    for base in L["sein_verbs"]:
        if lem == base:
            return True
        if lem.endswith(base) and not lem[: -len(base)].endswith(L["inseparable"]) \
                and not lem.startswith(L["inseparable"]):
            return True
    return False


def order_cluster(fin, rest):
    """Finite verb first, then the non-finite verbs in Globasa (head-first) order.
    German clusters are head-final: reverse them (gesehen haben wird -> wird haben gesehen,
    machen koennen -> koennen machen). Dutch clusters are mostly head-first already; only
    the participle moves last (gelezen heeft -> heeft gelezen). [GG] [DG]"""
    if L["cluster"] == "reverse":
        rest = list(reversed(rest))
    else:
        rest = [t for t in rest if "pp" not in t.tags] + [t for t in rest if "pp" in t.tags]
    return ([fin] if fin else []) + rest


def mark_aux(fin, nonfin):
    """haben/sein + pp is a perfect, werden + inf a future, werden + pp a passive: give the
    auxiliary the tag the rtx and the bidix expect (the tagger often reads them as vblex)."""
    if not fin or not nonfin:
        return
    head = nonfin[-1] if L["cluster"] == "reverse" else nonfin[0]
    lem = fin.low()
    has_pp = any("pp" in t.tags for t in nonfin)
    has_inf = any("inf" in t.tags for t in nonfin)
    if lem == L["have"] and has_pp:
        fin.tags[0] = "vbhaver"
    elif lem == L["be"] and has_pp:
        pps = [t for t in nonfin if "pp" in t.tags]
        # sein + pp of a sein-verb (ist gegangen) is a perfect; otherwise a state/passive
        if any(sein_perfect(p) or p.low() == L["werden"] for p in pps):
            fin.tags[0] = "vbhaver"
    elif lem == L["werden"] and (has_pp or has_inf):
        fin.tags[0] = "vaux"
    for t in nonfin:     # haben/werden inside the cluster (wird gesehen haben)
        if t.low() == L["have"] and t is not head:
            t.tags[0] = "vbhaver"
        elif t.low() == L["werden"] and "pp" in t.tags:
            t.tags[0] = "vaux"


AGENT = {"deu": "von", "nld": "door"}


def mark_agent(toks, s, e):
    """In a werden/worden passive, von/door + NP is the agent: Globasa fal (eng-qgb: by)."""
    for t in toks[s:e]:
        if t.cat == "pr" and t.low() == AGENT[LANG]:
            t.lemma, t.tags = "AGENT", ["pr"]
            return


def log(why, toks):
    if DEBUG:
        sys.stderr.write(f"(fallback: {why}) {' '.join(t.render() for t in toks)}\n")


def tail_cluster(toks, s, e, allow_finite):
    """Start index of the run of verbs (and zu) at the end of toks[s:e]."""
    j = e
    while j > s:
        t = toks[j - 1]
        if is_nonfinite(t) or is_zu(t) or (allow_finite and is_finite(t)):
            j -= 1
        else:
            break
    return j


def main_clause(toks, s, e, after_sub, question):
    """[V2][C05] verb 2nd + move subject + verb bracket + particles + negation."""
    i = s
    prefix = []
    while i < e and (toks[i].cat == "cnjcoo" or toks[i].low() in L["coord"] and toks[i].cat in ("cnjcoo", "cnjadv")):
        prefix.append(toks[i])
        i += 1
    f = next((k for k in range(i, e) if is_finite(toks[k])), None)
    if f is None:
        return toks[s:e]
    vfin = toks[f]
    # verb bracket at the end of the clause
    end = e
    particle = None
    last = toks[end - 1] if end - 1 > f else None
    if last and last.low() in L["particles"] and last.cat in ("pr", "adv", None, "n", "preadv"):
        particle = last
        end -= 1
    b = tail_cluster(toks, f + 1, end, allow_finite=False)
    bracket = toks[b:end]
    neg = None
    if b - 1 > f and is_neg(toks[b - 1]) and (bracket or particle or b == end):
        neg = toks[b - 1]
        mid_end = b - 1
    else:
        mid_end = b
    if neg is None and not bracket and not particle and end - 1 > f and is_neg(toks[end - 1]):
        neg, mid_end = toks[end - 1], end - 1
    if particle and not bracket:
        joined = particle.low() + vfin.low()
        if analysable_verb(joined):
            vfin.lemma = joined
            particle = None
        else:
            log(f"separable {joined} not in the bidix", toks[s:e])
    mark_aux(vfin, bracket)
    if vfin.cat == "vaux" and any("pp" in t.tags for t in bracket):
        mark_agent(toks, f + 1, mid_end)
    vorfeld = toks[i:f]
    if vfin.lemma == "HAY":
        # existential: no subject; hay goes after the first constituent
        out = list(prefix)
        if question and not vorfeld and not PARSED[0]:
            out.append(Tok(L["question_tok"]))
        return out + vorfeld + [vfin] + ([neg] if neg else []) + toks[f + 1:mid_end] + bracket
    if "imp" in vfin.tags and vorfeld:
        # an imperative is verb-first; after a first constituent it is the present (ik denk)
        vfin.tags[vfin.tags.index("imp")] = L["present"]
    mittel = toks[f + 1:mid_end]
    subj, topic = None, None
    if not vorfeld:
        if question or after_sub:
            sp = find_subject(toks, f + 1, mid_end)
            if sp:
                subj = toks[sp[0]:sp[1]]
                mittel = toks[f + 1:sp[0]] + toks[sp[1]:mid_end]
            else:
                log("verb-first clause without a subject", toks[s:e])
        elif "imp" not in vfin.tags:
            log("verb-first clause (imperative or conditional)", toks[s:e])
            return toks[s:e]
        # an imperative (Lies das nicht!) has no subject: only the bracket and nicht move
    else:
        vf_case = single_np(toks, i, f)
        vf_is_subj = vf_case is not None and (vf_case in ("nom", "") if L["case"] else True)
        if "itg" in vorfeld[0].tags:
            # Was hast du gesehen: a question word is first, the subject follows the verb
            vf_is_subj = False
        if L["case"] and vf_case is None and len(vorfeld) == 1 and vorfeld[0].cat == "prn" \
                and not is_rel(vorfeld[0]) and "itg" not in vorfeld[0].tags:
            vf_is_subj = case_of(vorfeld[0]) in (None, "nom")
        if not L["case"] and vf_is_subj:
            # Dutch: "Dat boek heb ik gelezen" - a subject pronoun right after the verb
            nxt = toks[f + 1] if f + 1 < mid_end else None
            v0 = vorfeld[0]
            # ...unless the first constituent is itself a nominative-only pronoun: ik, wij/we
            # (p1) and hij (p3 m); "Ik heb het gedaan" (het, ze, je are also objects)
            nom_only = (len(vorfeld) == 1 and v0.cat == "prn" and "subj" in v0.tags
                        and ("p1" in v0.tags or ("p3" in v0.tags and "m" in v0.tags)))
            # a name first and het after the verb: "Bob geeft het aan Els" (het is the object)
            nom_only = nom_only or (len(vorfeld) == 1 and (v0.cat == "np" or (
                v0.unknown and v0.lemma[:1].isupper())) and nxt is not None and "nt" in nxt.tags)
            if nxt is not None and nxt.cat == "prn" and "subj" in nxt.tags and not nom_only:
                vf_is_subj = False
        if not vf_is_subj:
            sp = find_subject(toks, f + 1, mid_end)
            if sp:
                subj = toks[sp[0]:sp[1]]
                mittel = toks[f + 1:sp[0]] + toks[sp[1]:mid_end]
                # a fronted object (Den Hund sieht der Mann) goes back after the verb
                if (vf_case in ("acc", "dat") or (not L["case"] and vf_case is not None)) \
                        and "itg" not in vorfeld[0].tags:
                    topic = vorfeld
                    vorfeld = []
            elif vf_case is None or vf_case not in ("acc", "dat"):
                log("no subject found after the finite verb", toks[s:e])
    out = list(prefix)
    if question and not toks[i:f] and not PARSED[0]:
        out.append(Tok(L["question_tok"]))
    out += vorfeld + (subj or []) + [vfin] + ([neg] if neg else []) + order_cluster(None, bracket)
    out += (topic or []) + mittel + ([particle] if particle else [])
    return out


def sub_clause(toks, s, e):
    """[C05] verb initial (in Globasa order: after the subject) for verb-final clauses."""
    intro_end = s + 1
    rel = toks[s]
    pr = None
    if rel.cat == "pr" and s + 1 < e and is_rel(toks[s + 1]):
        pr, rel = toks[s], toks[s + 1]
        intro_end = s + 2
    b = tail_cluster(toks, intro_end, e, allow_finite=True)
    cluster = toks[b:e]
    fins = [t for t in cluster if is_finite(t)]
    if len(fins) != 1:
        log("subordinate clause without one clause-final finite verb", toks[s:e])
        return toks[s:e]
    fin = fins[0]
    rest = [t for t in cluster if t is not fin]
    mark_aux(fin, rest)
    if fin.cat == "vaux" and any("pp" in t.tags for t in rest):
        mark_agent(toks, intro_end, b)
    neg = None
    mid_end = b
    if b - 1 >= intro_end and is_neg(toks[b - 1]):
        neg, mid_end = toks[b - 1], b - 1
    verbs = order_cluster(fin, rest)
    verbs = verbs[:1] + ([neg] if neg else []) + verbs[1:]
    if is_rel(rel):
        return relative(toks, s, e, pr, rel, intro_end, mid_end, verbs)
    sp = find_subject(toks, intro_end, mid_end)
    if sp:
        return (toks[s:intro_end] + toks[sp[0]:sp[1]] + verbs
                + toks[intro_end:sp[0]] + toks[sp[1]:mid_end])
    log("subordinate clause without a subject NP", toks[s:e])
    return toks[s:intro_end] + verbs + toks[intro_end:mid_end]


def rel_tok(kind):
    # synthetic units the bidix maps to hu<cnjsub> / da<prn> (never produced by the analyser)
    return Tok("^REL<cnjsub><rel>$" if kind == "hu" else "^REL<prn><rel>$")


def relative(toks, s, e, pr, rel, intro_end, mid_end, verbs):
    """Globasa relatives (xwexi 08.jumlemonli-estrutur): subject "hu da V ...", object
    "hu S V ... da", with a preposition "hu P da S V ..."."""
    mid = toks[intro_end:mid_end]
    if "gen" in rel.tags:
        log("genitive relative (dessen/deren)", toks[s:e])
        return toks[s:e]
    if pr is not None:
        sp = find_subject(toks, intro_end, mid_end)
        if not sp:
            log("prepositional relative without a subject", toks[s:e])
            return [rel_tok("hu"), pr, rel_tok("da")] + verbs + mid
        return ([rel_tok("hu"), pr, rel_tok("da")] + toks[sp[0]:sp[1]] + verbs
                + toks[intro_end:sp[0]] + toks[sp[1]:mid_end])
    if L["case"]:
        subj_rel = case_of(rel) == "nom" or (case_of(rel) is None and not find_subject(toks, intro_end, mid_end))
    else:
        first = toks[intro_end] if intro_end < mid_end else None
        subj_rel = not (first is not None and first.cat == "prn" and "subj" in first.tags)
        if subj_rel and np_chunk(toks, intro_end):
            log("Dutch relative read as subject relative", toks[s:e])
    if subj_rel:
        return [rel_tok("hu"), rel_tok("da")] + verbs + mid
    sp = find_subject(toks, intro_end, mid_end)
    if not sp:
        log("object relative without a subject", toks[s:e])
        return toks[s:e]
    return ([rel_tok("hu")] + toks[sp[0]:sp[1]] + verbs + toks[intro_end:sp[0]]
            + toks[sp[1]:mid_end] + [rel_tok("da")])


# [ANS 10.3.2.3, 19.3.3] the om of om ... te is "het grammatisch verbindende om", a conjunction
# with no meaning of its own (the preposition om, "around" = wey, is a different word). te gives
# Globasa na. The purpose reading (cel) comes from the clause's function, not from om: an
# adverbial of purpose (Ik heb het gedaan om hem te helpen) -> cel na. A clause that only
# completes a noun (tijd om te lezen), an adjective (moeilijk om, te moe om, genoeg om) or a verb
# (proberen/beloven (om) ... te) gets no cel: om is dropped and te gives na.
OM_NOUNS = {"tijd", "reden", "kans", "mogelijkheid", "zin", "moeite", "recht", "plaats", "plek",
            "manier", "gelegenheid", "behoefte", "neiging", "poging", "besluit", "plan", "opdracht",
            "beslissing", "belofte", "wens", "angst", "durf", "lust", "geduld", "macht", "kracht",
            "iets", "niets", "wat", "veel", "weinig", "genoeg", "niks"}
OM_VERBS = {"proberen", "pogen", "trachten", "beloven", "besluiten", "weigeren", "vergeten",
            "hopen", "durven", "wensen", "verlangen", "vragen", "beginnen", "ophouden", "stoppen",
            "leren", "toestaan", "verbieden", "aanraden", "voorstellen", "dreigen", "afspreken",
            "kiezen", "overwegen", "vrezen", "weten", "nalaten", "verzoeken", "dwingen"}


def om_is_purpose(toks, s):
    """Is the om at toks[s] the purpose om (cel na)? Uncertain cases count as purpose, the
    reading om must have when nothing before it governs the clause."""
    prev = toks[s - 1] if s > 0 else None
    if prev is None or is_boundary(prev):
        return True
    low = prev.low()
    if prev.cat == "adj" or low == "genoeg":
        return False                    # moeilijk om, te moe om, groot genoeg om
    if low in OM_NOUNS and prev.cat in ("n", "prn", "adv", "det", None):
        return False                    # tijd om te lezen, iets om te schrijven
    if is_verb(prev) and low in OM_VERBS:
        return False                    # ik probeer om ... te lezen
    if prev.cat in ("adv", "pr") and low.startswith(("er", "daar")) and len(low) > 3:
        return False                    # ik verlang ernaar om ...
    return True


def inf_clause(toks, s, e):
    """[C05] infinitives: (um) ... zu V -> (um) zu V ... -> (cel) na V ..."""
    intro_end = s + 1 if toks[s].low() in L["inf_intro"] else s
    if intro_end > s and toks[s].low() in ("um", "om"):
        if LANG == "nld" and not om_is_purpose(toks, s):
            drop(toks[s], toks)
            s += 1                      # connective om: dropped; te still gives na
        else:
            toks[s].tags = ["cnjsub"]   # purpose clause: om<cnjsub> -> cel (bidix), te -> na
    b = tail_cluster(toks, intro_end, e, allow_finite=False)
    run = toks[b:e]
    zus = [t for t in run if is_zu(t)]
    if len(zus) != 1:
        return toks[s:e]
    verbs = [t for t in run if not is_zu(t)]
    return toks[s:intro_end] + [zus[0]] + order_cluster(None, verbs) + toks[intro_end:b]


def clause_kind(toks, s, e, first_seg):
    t = toks[s]
    if t.cat == "cnjsub" and t.low() in L["inf_intro"] and not any(is_finite(x) for x in toks[s:e]):
        return "inf"
    if t.cat == "cnjsub" or is_rel(t) or (t.cat == "pr" and s + 1 < e and is_rel(toks[s + 1])):
        return "sub"
    if t.cat in ("pr", "cnjcoo", "cnjadv") and t.low() in L["sub_lemmas"] and e - 1 > s and is_finite(toks[e - 1]):
        t.tags = ["cnjsub"]
        return "sub"
    if t.cat == "cnjadv" and e - 1 > s and is_finite(toks[e - 1]):
        return "sub"     # Dutch toen/voordat/omdat (and German weil) tagged cnjadv: verb-final
    if "itg" in t.tags and not first_seg and e - 1 > s and is_finite(toks[e - 1]):
        return "sub"     # indirect question: ich weiss nicht, wer kommt
    if not any(is_finite(x) for x in toks[s:e]):
        if any(is_zu(x) for x in toks[s:e]):
            return "inf"
        return None
    return "main"


def retag_rel(toks, s, e):
    """der/die/das after a comma: a relative pronoun if its clause is verb-final (Der Mann,
    den ich sah, ...), an article if a noun follows and the clause has no finite verb (Er
    versucht, das Buch zu lesen). The tagger cannot see the clause; [GG] relative clauses."""
    k = s + 1 if toks[s].cat == "pr" and s + 1 < e else s
    t = toks[k]
    if not (is_rel(t) or (t.cat == "prn" and "dem" in t.tags)):
        return
    if L["rel_lemma"] and t.low() != L["rel_lemma"]:
        return
    if is_finite(toks[e - 1]):
        if "dem" in t.tags and not is_rel(t):
            t.tags[t.tags.index("dem")] = "rel"
    elif not any(is_finite(x) for x in toks[s:e]) and k + 1 < e and np_chunk_simple(toks, k + 1):
        t.tags = ["det", "def"] + [x for x in t.tags if x not in ("prn", "rel", "dem")]


def split_embedded(toks, s, e):
    """Clause boundaries without a comma (Dutch writes none before a relative or an om-clause):
      - a relative: die/dat right after a noun, its clause ending in the segment's last
        finite verb (De man die ik zag, slaapt): [De man] [die ik zag]
      - om/um ... te/zu + infinitive at the end (Zij werkt om geld te verdienen):
        [Zij werkt] [om geld te verdienen]
      - a subordinator with a finite verb on both sides (Dutch writes no comma before dat,
        omdat, of: Ik denk dat ze zal komen): [Ik denk] [dat ze zal komen]"""
    for k in range(s + 1, e - 1):
        if (toks[k].cat == "cnjsub" and any(is_finite(x) for x in toks[s:k])
                and any(is_finite(x) for x in toks[k + 1:e])):
            return [(s, k)] + split_embedded(toks, k, e)
    for k in range(s + 1, e - 1):
        t = toks[k]
        if t.cat == "pr" and k + 1 < e and is_rel(toks[k + 1]) and toks[k - 1].cat in NP_HEAD \
                and is_finite(toks[e - 1]) and not any(is_finite(x) for x in toks[k:e - 1]):
            return [(s, k), (k, e)]      # De vrouw [met wie ik praat]
        if (toks[k - 1].cat in NP_HEAD and t.low() in ("die", "dat", "der")
                and (is_rel(t) or "dem" in t.tags) and is_finite(toks[e - 1])
                and not any(is_finite(x) for x in toks[k:e - 1])
                and any(is_finite(x) or is_nonfinite(x) for x in toks[k + 1:e])):
            if not is_rel(t):
                t.tags = ["rel"] + [x for x in t.tags if x not in ("det", "prn", "dem")]
            return [(s, k), (k, e)]
    z = e - 1
    while z > s and is_verb(toks[z]) and "inf" in toks[z].tags:
        z -= 1                          # te + one or more infinitives (te kunnen kopen)
    if e - s > 3 and z < e - 1 and is_zu(toks[z]):
        for k in range(z - 1, s, -1):
            t = toks[k]
            if t.low() in L["inf_intro"] and t.cat in ("pr", "cnjsub", "adv") and \
                    any(is_finite(x) for x in toks[s:k]):
                return [(s, k), (k, e)]
    return [(s, e)]


def split_coordination(toks, s, e):
    """Split a segment at a coordinator that joins two finite clauses (ich komme und er geht)."""
    out, start = [], s
    seen_fin = False
    for k in range(s, e):
        t = toks[k]
        if t.cat == "cnjcoo" and seen_fin and any(is_finite(x) for x in toks[k + 1:e]):
            out.append((start, k))
            start, seen_fin = k, False
        elif is_finite(t):
            seen_fin = True
    out.append((start, e))
    return out


EXIST = {"deu": ("es", "geben"), "nld": ("er", "zijn")}


def existential(toks):
    """"es gibt X" / "er is X" (and inverted "gibt es", "is er") -> Globasa hay X (eng-qgb:
    there is -> hay). The verb keeps its tense tags; the bidix maps HAY<vblex> -> hay. Run
    before the reorder: a hay clause has no subject to move."""
    pron, verb = EXIST[LANG]
    out, k = [], 0
    while k < len(toks):
        t = toks[k]
        nxt = toks[k + 1] if k + 1 < len(toks) else None
        pair = None
        if nxt is not None and t.low() == pron and is_finite(nxt) and nxt.low() == verb:
            pair = (nxt, t)
        elif nxt is not None and is_finite(t) and t.low() == verb and nxt.low() == pron:
            pair = (t, nxt)
        if pair and any(is_verb(x) and "pp" in x.tags for x in clause_rest(toks, k + 2)):
            # "Wat is er gebeurd?": zijn + participle is a perfect, not an existential
            pair = None
        if pair:
            v, p = pair
            v.lemma, v.tags[0] = "HAY", "vblex"
            drop(p, toks)
            out.append(v)
            k += 2
            continue
        out.append(t)
        k += 1
    return out


def clause_rest(toks, k):
    """The tokens from k up to the next boundary."""
    out = []
    while k < len(toks) and not is_boundary(toks[k]):
        out.append(toks[k])
        k += 1
    return out


def segments(toks):
    """(start, end) spans between boundary tokens."""
    out, start = [], 0
    for k, t in enumerate(toks):
        if is_boundary(t):
            if k > start:
                out.append((start, k))
            start = k + 1
    if start < len(toks):
        out.append((start, len(toks)))
    return out


# [ANS 18.5.4.2] liggen, zitten, hangen, staan, lopen + (te) infinitive: posture, and "dat de
# werking voortduurt" (often weakened to "bezig zijn met"). [ANS 18.5.4.24] te wachten/gebeuren/
# doen/bezien staan are fixed expressions with another meaning.
POSTURE = {"zitten", "liggen", "staan", "lopen", "hangen"}
STAAN_FIXED = {"wachten", "gebeuren", "doen", "bezien"}
# [ANS 8.6.3.2] the subject after presentative er is indefinite
INDEF = {"een", "geen", "iemand", "niemand", "iets", "niets", "wat", "veel", "weinig", "enkele",
         "sommige", "meer", "minder", "allerlei", "genoeg"}


def dutch_aspect(toks):
    """Dutch aspect and future periphrases, before the reorder, as auxiliaries the rtx knows:
      * zijn aan het + infinitive [ANS 18.5.4.15, 18.5.5.2: 'bezig zijn met']   -> PROG<vaux>
      * zitten/liggen/staan/lopen/hangen (te) + infinitive [ANS 18.5.4.2]      -> PROG<vaux>
      * present gaan + infinitive [ANS 18.5.4.3.iii: movement, inchoative and plain future
        all place the event after the moment of speaking]                       -> zullen<vaux>
    PROG becomes the Globasa present/past active (nun nun, le nun: xwexi 07). Only a clause
    with exactly one finite verb is touched; anything else is left as it was."""
    if LANG != "nld":
        return toks
    dropped = set()
    spans = []
    for s, e in segments(toks):
        # a subordinator, relative or coordinator starts a new clause (dat hij aan het werken is)
        cuts = [k for k in range(s + 1, e)
                if toks[k].cat in ("cnjsub", "cnjadv", "rel") or "rel" in toks[k].tags
                or toks[k].low() in L["coord"]]
        bounds = [s] + cuts + [e]
        spans += [(a, z) for a, z in zip(bounds, bounds[1:]) if z > a]
    for s, e in spans:
        seg = toks[s:e]
        fins = [t for t in seg if is_finite(t)]
        if len(fins) != 1:
            continue
        fin = fins[0]
        lem = fin.low()
        intro = any(t.low() in L["inf_intro"] for t in seg)
        done = False
        if lem == L["be"]:
            for k in range(s, e - 2):
                a, h, v = toks[k], toks[k + 1], toks[k + 2]
                # het: the tagger lemmatises it as de<det><def><nt>
                if (a.low() == "aan" and (h.low() == "het" or (h.low() == "de" and "nt" in h.tags))
                        and v.cat == "vblex"
                        and ("inf" in v.tags or "ger" in v.tags)):
                    fin.lemma, fin.tags[0] = "PROG", "vaux"
                    v.tags = ["vblex", "inf"]
                    for x in (a, h):
                        drop(x, toks)
                        dropped.add(id(x))
                    done = True
                    break
        if not done and lem in POSTURE and not intro:
            for k in range(s, e - 1):
                te, v = toks[k], toks[k + 1]
                if is_zu(te) and v.cat == "vblex" and "inf" in v.tags:
                    if lem == "staan" and v.low() in STAAN_FIXED:
                        break
                    fin.lemma, fin.tags[0] = "PROG", "vaux"
                    drop(te, toks)
                    dropped.add(id(te))
                    done = True
                    break
        if not done and lem == "gaan" and L["present"] in fin.tags and not intro:
            k = next(i for i in range(s, e) if toks[i] is fin)
            if any(t.cat == "vblex" and "inf" in t.tags and not (i > s and is_zu(toks[i - 1]))
                   for i, t in ((i, toks[i]) for i in range(k + 1, e))):
                fin.lemma, fin.tags[0] = "zullen", "vaux"
    return [t for t in toks if id(t) not in dropped]


def dat_pronoun(toks):
    """"om dat te zeggen": dat right before te + infinitive is the object pronoun, not the
    conjunction (the trimmed analyser keeps only dat<cnjsub> and dat<rel> there)."""
    if LANG != "nld":
        return
    for k in range(len(toks) - 2):
        t = toks[k]
        if (t.low() == "dat" and t.cat in ("cnjsub", "rel") and is_zu(toks[k + 1])
                and is_verb(toks[k + 2]) and "inf" in toks[k + 2].tags):
            t.lemma, t.tags = "prpers", ["prn", "obj", "p3", "nt", "sg"]   # as het -> to


PREP_PARTICLES = {"door", "op", "aan", "in", "uit", "over", "om", "voor", "bij", "na", "tegen",
                  "achter", "onder", "langs"}


def split_particle_prep(toks):
    """"De weg gaat door het bos": the analyser reads gaat door as the separable verb doorgaan
    ("continue"). When the particle is also a preposition and a noun phrase follows, it is the
    preposition: split into the base verb (gaan) + door<pr>, if the base verb is in the bidix."""
    if LANG != "nld":
        return toks
    out = []
    for k, t in enumerate(toks):
        nxt = toks[k + 1] if k + 1 < len(toks) else None
        part = next((p for p in PREP_PARTICLES if t.low().startswith(p)), None)
        if (part and is_verb(t) and "sep" in t.tags and nxt is not None
                and (nxt.cat in ("det", "n", "np") or "pos" in nxt.tags)
                and analysable_verb(t.low()[len(part):])):
            t.lemma = t.lemma[len(part):]
            t.tags = [x for x in t.tags if x not in ("sep", "fm")]
            out += [t, Tok("^" + part + "<pr>$")]
            continue
        out.append(t)
    return out


def presentative_er(toks):
    """[ANS 8.6.3] presentative er ('plaatsonderwerp') only fills a slot before a new,
    indefinite subject; Globasa has no counterpart, so it is dropped (er zijn is hay, see
    existential). Dropped when it opens the clause before the finite verb, or follows the
    finite verb before an indefinite subject or a participle (Wat is er gebeurd?).
    Other er (locative, prepositional, quantitative) is left alone. It is only marked here:
    a clause-initial er still holds the first position while the reorder finds the subject
    (Er staat een man -> een man staat), and remove_presentative drops it afterwards."""
    if LANG != "nld":
        return toks
    for k, t in enumerate(toks):
        if t.low() == "er" and t.cat == "adv":
            prev = toks[k - 1] if k > 0 else None
            nxt = toks[k + 1] if k + 1 < len(toks) else None
            opens = (prev is None or is_boundary(prev) or prev.low() in L["coord"])
            if ((nxt is not None and opens and is_finite(nxt))
                    or (prev is not None and is_finite(prev) and nxt is not None
                        and (nxt.low() in INDEF or nxt.cat == "num"
                             or (is_verb(nxt) and "pp" in nxt.tags)))):
                t.presentative = True
    return toks


def remove_presentative(toks):
    out = []
    for t in toks:
        if getattr(t, "presentative", False):
            drop(t, toks)
        else:
            out.append(t)
    return out


PARSED = [False]
SENT_MARKED = [False]      # process(): the sentence had a [KAM]/[NOKAM] past its first unit


def extract_relatives(toks):
    """Relative clauses found by the parse (qgb-neural.py nld parse: [RELB] in the blank before
    the pronoun, [RELE] in the blank after the clause; Dutch writes no comma before a relative,
    so the segmenter cannot see where one ends: De man die daar staat is mijn vader). Each
    marked clause right after a noun is cut out; returns (rest, [(noun, clause)])."""
    out, rels, k = [], [], 0
    while k < len(toks):
        t = toks[k]
        if getattr(t, "relb", False) and is_rel(t) and out and out[-1].cat in NP_HEAD:
            e = next((j for j in range(k + 1, len(toks)) if getattr(toks[j], "rele", False)), None)
            if e is not None and not any(is_boundary(x) for x in toks[k:e]):
                rels.append((out[-1], toks[k:e]))
                k = e
                continue
        out.append(t)
        k += 1
    return out, rels


def insert_relatives(out, rels):
    """Each cut-out clause, reordered as a relative (hu ... da), goes back after its noun."""
    for noun, clause in rels:
        sub = drop_articles(remove_presentative(sub_clause(clause, 0, len(clause))))
        k = next((i for i, x in enumerate(out) if x is noun), None)
        if k is None:
            log("(fallback: relative clause's noun lost in the reorder) clause appended", clause)
            k = len(out) - 1 if out and out[-1].cat == "sent" else len(out)
            out[k:k] = sub
        else:
            out[k + 1:k + 1] = sub
    return out


def reorder_sentence(toks):
    """toks: one sentence, boundary tokens included. Returns the reordered token list."""
    # qgb-neural.py (parse) already decided this sentence: [KAM] (qgb-kam.py adds kam) or
    # [NOKAM] (wh-question, fragment, tag question). The verb-first rule would add a second kam.
    PARSED[0] = SENT_MARKED[0] or any("[KAM]" in t.blank or "[NOKAM]" in t.blank for t in toks if hasattr(t, "blank"))
    toks = existential(toks)
    toks = split_particle_prep(toks)
    dat_pronoun(toks)
    toks = presentative_er(toks)
    toks = dutch_aspect(toks)
    toks, rels = extract_relatives(toks)
    segs, start = [], 0
    for k, t in enumerate(toks):
        if is_boundary(t) and not (t.cat == "guio" and is_compound_hyphen(toks, k)):
            if k > start:
                segs.append((start, k))
            start = k + 1
    if start < len(toks):
        segs.append((start, len(toks)))
    seg_starts = {s for s, _ in segs if s > 0 and toks[s - 1].cat == "cm"}
    for k, t in enumerate(toks[:-1]):
        nxt = toks[k + 1]
        if (k not in seg_starts and t.cat == "prn" and "dem" in t.tags and t.low() in L["articles"]
                and (nxt.cat in ("adj", "n", "num") or (nxt.unknown and nxt.lemma[:1].isupper()))):
            # "der Gemeinschaft", "die angeborene Wuerde": the tagger reads the article as a
            # demonstrative pronoun (Globasa dente) before a noun phrase
            t.tags = ["det", "def"] + [x for x in t.tags if x not in ("prn", "dem")]
    question = any(t.cat == "sent" and t.lemma == "?" for t in toks)
    result = {}
    first_kind = None
    seen_main = False
    for n, (s, e) in enumerate(segs):
        if n > 0:
            retag_rel(toks, s, e)
        parts = [p for (a0, z0) in split_coordination(toks, s, e) for p in split_embedded(toks, a0, z0)]
        for (a, z) in parts:
            kind = clause_kind(toks, a, z, n == 0)
            if first_kind is None:
                first_kind = kind
            if kind == "main":
                # after a fronted subordinate or om/um-clause the main clause is verb-first
                after_sub = first_kind in ("sub", "inf") and not seen_main
                result[(a, z)] = main_clause(toks, a, z, after_sub, question)
                seen_main = True
            elif kind == "sub":
                result[(a, z)] = sub_clause(toks, a, z)
            elif kind == "inf":
                result[(a, z)] = inf_clause(toks, a, z)
    # rebuild: boundaries stay where they were
    out, k = [], 0
    spans = sorted(result)
    while k < len(toks):
        span = next((sp for sp in spans if sp[0] == k), None)
        if span:
            out += result[span]
            k = span[1]
        else:
            out.append(toks[k])
            k += 1
    fix_case(toks, out)
    return insert_relatives(drop_articles(remove_presentative(out)), rels)


def drop_articles(toks):
    """Globasa has no articles (eng-qgb drops the/a too). They are removed here, after the
    reorder has used their case; the bidix maps them to an empty lemma that would otherwise
    reach the generator. zum/zur/am/im (zu<pr>+der<det>) keep only the preposition."""
    out = []
    for t in toks:
        if t.joined and re.search(r"\+(?:%s)<det><(?:def|ind)>" % "|".join(L["articles"]), t.raw):
            t.raw = re.sub(r"\+(?:%s)<det><(?:def|ind)>(?:<[^>]+>)*" % "|".join(L["articles"]), "", t.raw)
            t.joined = "+" in t.raw
        if t.cat == "det" and t.low() in L["articles"] and ("def" in t.tags or "ind" in t.tags):
            drop(t, toks)
            continue
        out.append(t)
    return right_verb(out)


def drop(t, toks):
    """A dropped unit's blank may carry text (an unanalysed "=", formatting): the next unit
    takes it over."""
    blank = getattr(t, "blank", "")
    if blank.strip():
        k = next((i for i, x in enumerate(toks) if x is t), None)
        if k is not None and k + 1 < len(toks):
            nxt = toks[k + 1]
            nxt.blank = blank + getattr(nxt, "blank", "").lstrip()


RIGHT = {"deu": ({"haben"}, {"Recht", "Anspruch"}, {"auf"}),
         "nld": ({"hebben"}, {"recht"}, {"op"})}


def right_verb(toks):
    """"hat (das) Recht auf X", "hat Anspruch auf X" -> the Globasa verb haki X (eng-qgb: has
    the right to; UDHR gold "Moyte haki jiwa"). The finite verb keeps its tense tags; the
    bidix maps HAKI<vblex> -> haki<vblex>. Done here because rtx reduces haben<vblex> to a
    verb phrase before it can see the noun."""
    have, nouns, preps = RIGHT[LANG]
    out, k = [], 0
    while k < len(toks):
        t = toks[k]
        nxt = toks[k + 1] if k + 1 < len(toks) else None
        if is_finite(t) and t.low() in have and nxt is not None and nxt.cat == "n" and nxt.lemma in nouns:
            t.lemma, t.tags[0] = "HAKI", "vblex"
            out.append(t)
            drop(nxt, toks)
            k += 2
            if k < len(toks) and toks[k].cat == "pr" and toks[k].low() in preps:
                drop(toks[k], toks)
                k += 1
            continue
        out.append(t)
        k += 1
    return out


def fix_case(before, after):
    """A sentence-initial capital belongs to the position, not to the word (German nouns and
    names keep theirs): lower it, whatever moves; germanic-qgb-postformat.py capitalises the
    first word of the Globasa sentence."""
    if not before:
        return
    old = before[0]
    if old.lemma[:1].isupper() and old.cat not in NP_HEAD and not old.unknown \
            and not old.lemma.isupper():
        old.lemma = old.lemma[:1].lower() + old.lemma[1:]


def strip_marks(blank):
    return blank.replace("[RELB]", "").replace("[RELE]", "")


def process(data):
    """Reorder each sentence; the blanks between units stay where they were."""
    parts = LU.split(data)
    # parts: blank, lu, blank, lu, ..., blank
    blanks, units = parts[0::2], ["^" + p + "$" for p in parts[1::2]]
    toks = [Tok(u) for u in units]
    # each unit carries the blank before it (punctuation keeps its glued ""); the first
    # position of a sentence keeps the sentence's own leading blank
    for k, t in enumerate(toks):
        t.relb, t.rele = "[RELB]" in blanks[k], "[RELE]" in blanks[k]
        t.blank = strip_marks(blanks[k])
    res = []
    start = 0
    for k, t in enumerate(toks):
        if t.cat == "sent" or k == len(toks) - 1:
            sent = toks[start:k + 1]
            lead = sent[0].blank
            # [KAM]/[NOKAM] (qgb-neural.py) mark the start of the question clause, not a word:
            # after the reorder they go to the first unit that was not before them
            # (Meneer, kunt u ...? -> Meneer, [KAM] u kunt ...)
            marks = []
            for n, u in enumerate(sent[1:], 1):
                for m in ("[KAM]", "[NOKAM]"):
                    if m in u.blank:
                        u.blank = u.blank.replace(m, "", 1)
                        marks.append((m, {id(x) for x in sent[:n]}, u))
            SENT_MARKED[0] = bool(marks)
            out = reorder_sentence(sent)
            for m, before, u in marks:
                target = next((x for x in out if id(x) not in before and not is_boundary(x)), u)
                target.mark = getattr(target, "mark", "") + m
            for n, u in enumerate(out):
                if n == 0:
                    blank = lead
                else:
                    blank = getattr(u, "blank", " ")
                    if u is sent[0] or (not blank and not is_boundary(u) and u.cat != "sent"):
                        blank = " "
                res += [blank + getattr(u, "mark", ""), u.render()]
            start = k + 1
    res.append(strip_marks(blanks[-1]))
    return "".join(res)


def main():
    data = sys.stdin.read()
    try:
        sys.stdout.write(process(data))
    except Exception as exc:         # never lose a sentence: pass it through unchanged
        if DEBUG == "raise":
            raise
        sys.stderr.write(f"(fallback: reorder failed: {exc!r})\n")
        sys.stdout.write(strip_marks(data))
    sys.stdout.flush()


main()
