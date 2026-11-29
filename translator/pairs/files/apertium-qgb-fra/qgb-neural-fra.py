"""French plugin of the shared qgb-neural.py (parse stage), executed in its namespace (helpers:
SLASH, TOKEN, feats, reading_info, bidix, noun_class, load_anaphor, trace). Run by the mode
`qgb-neural.py fra parse`, after fra-qgb-neural.py gender/coref and before the tagger.

  se     The clitic se/s' keeps, drops or turns into a passive by the parse (stanza fr UD):
           <clrfx>   true reflexive, the clitic stays as Globasa object se:
                       Il se lave -> Te woxa se  [xw darsu 09: "Manixu banyo se"]
                     when the parse makes se the direct object (obj), or the verb is on the
                     rtx's curated `reflexive` list and has no other object (se laver les
                     mains: se is dative, dropped as before); never for a thing subject.
           <clpv>    inherent se (expl:pv: s'en aller, se souvenir): dropped, as before; a
                     companion en of the same verb (expl:comp / expl:pv) also gets <clpv> and is
                     dropped: Elle s'en va -> Te idi (not "Te idi to").
           <clpass>  passive/middle se (expl:pass), simple tense, a subject noun whose Globasa
                     translation is a thing (to) and a middle adverb (bien, facilement, souvent;
                     without one it may be anticausative: La porte s'ouvre): be- passive
                     [xw 08:194-199]:
                       Les maisons se vendent bien -> Baytu bemaydo bon.
         Impersonal se with an expletive il (Il se dit que ...: il = expl:subj, or se =
         expl:impers) retags il as on (-> ren, word list: ren = on, se): Ren loga ki ...
         Everything else keeps the rtx's default (se dropped).
  vous   vous/votre/vos with evidence of ONE addressee get <vsg> (curated bidix entries:
         -> yu / yusu); evidence (same sentence, vous not coordinated): a singular vocative noun
         or an uncoordinated vocative name (Madame, vous ... / Pepper, vous ...), a predicate adjective or participle agreeing with vous in the
         singular (stanza Number=Sing and Apertium <sg>, not <sp>: vous êtes gentille). Plural
         evidence (plural vocative or agreement, floating tous/toutes, a coordinated vous)
         blocks it. A coreference chain spreads a sentence's verdict to the chain's other vous
         mentions when no mention has contrary evidence. Otherwise unchanged (uyu).
  kam    French-specific question checks (see plugin_parse)."""

# ── the deformatter's extra full stop ────────────────────────────────────
# apertium-destxt appends "." to the input ("Elle va." -> "Elle va..[][\n]"); glued to the final
# punctuation it reaches the parser as one token ("va.."), which spoils the parse of the last
# sentence (s'en va: en became iobj). The text for the parser leaves that "." out (empty span);
# the stream keeps it. Computed at load time, so the shared stages use the same analysis.

def destxt_dot(blanks, lus):
    """Index of the deformatter's final "." (glued to other final punctuation), or None."""
    n = len(lus)
    if n < 2 or blanks[n - 1] != "" or SLASH.split(lus[-1], 1)[0] != ".":
        return None
    prev = SLASH.split(lus[-2])
    if not any("<sent>" in r or "<punct>" in r for r in prev[1:]):
        return None
    return n - 1


def text_without(blanks, lus, skip):
    text, spans = to_text(blanks[:skip] + [""], lus[:skip])
    return text, spans + [(len(text), len(text))] * (len(lus) - skip)


_dot = destxt_dot(blanks, lus)
if _dot is not None:
    _text, _spans = text_without(blanks, lus, _dot)
    try:
        result = analyze(_text)
        text, spans, words = _text, _spans, result["words"]
        lu_at = lu_of_words(spans, words)
    except Exception as e:
        print(f"qgb-neural-fra: (fallback: re-analysis without the deformatter's final '.' failed: {e};"
              f" parse of the text with it)", file=sys.stderr)


FRA_REFLEXIVE = {"laver", "baigner", "doucher", "peigner", "habiller", "raser", "maquiller",
                 "sécher", "regarder", "couper", "blesser", "défendre", "préparer", "soigner"}
SE_FORMS = {"se", "s'", "s’"}
# adverbs of the French middle (se vendre bien, se lire facilement, se dire souvent)
MIDDLE_ADV = {"bien", "mal", "mieux", "facilement", "difficilement", "aisément", "vite",
              "rapidement", "lentement", "souvent", "partout", "couramment", "toujours"}


def _add_tag(lu, tag, pred=None):
    """Append <tag> to the LU's readings (those for which pred(reading) holds)."""
    fields = SLASH.split(lu)
    out = [fields[0]]
    for r in fields[1:]:
        if (pred is None or pred(r)) and f"<{tag}>" not in r:
            r = r + f"<{tag}>"
        out.append(r)
    return "/".join(out)


def _is_se(r):
    lemma, tags, comp = reading_info(r)
    return not comp and lemma.lower() == "se" and tags[:1] == ["prn"]


def _kids(v, words):
    return [x for x in words if x["head"] == v["i"]]


def fra_se(ctx):
    lus, words, lu_at = ctx["lus"], ctx["words"], ctx["lu_at"]
    anaphor = None
    for w in words:
        if w["text"].lower() not in SE_FORMS or w["upos"] != "PRON" or w["head"] < 0:
            continue
        k = lu_at.get(w["i"])
        if k is None or not any(_is_se(r) for r in SLASH.split(lus[k])[1:]):
            continue
        v = words[w["head"]]
        if v["upos"] not in ("VERB", "AUX"):
            trace(w["text"], "keep", f"head {v['text']} is {v['upos']}")
            continue
        kids = _kids(v, words)
        subj = [x for x in kids if x["deprel"].startswith("nsubj")]
        expl = [x for x in kids if x["deprel"] in ("expl:subj", "expl") and x["lemma"].lower() in ("il", "lui")]
        dep = w["deprel"]
        surface = SLASH.split(lus[k])[0]
        # the subject's class: a noun with a to translation is a thing
        thing, why_subj = False, "no noun subject"
        if subj and subj[0]["upos"] == "NOUN" and subj[0]["i"] in lu_at:
            anaphor = anaphor if anaphor is not None else load_anaphor()
            sk = lu_at[subj[0]["i"]]
            cls, why_subj = noun_class(lus[sk], bidix(SLASH.split(lus[sk])[1:]), anaphor)
            thing = cls == "nt"
        has_obj = any(x["deprel"] in ("obj", "ccomp", "xcomp") and x["i"] != w["i"] for x in kids)
        curated = v["lemma"].lower() in FRA_REFLEXIVE
        if curated and not thing and not has_obj and dep in ("expl:pv", "expl:pass", "obj", "iobj"):
            # the parser's label for these varies (Il se lave: expl:pass; Il ne se lave pas: expl:pv)
            lus[k] = _add_tag(lus[k], "clrfx", _is_se)
            trace(surface, "se (reflexive)", f"{dep} of {v['text']} (curated reflexive verb, no object)")
            continue
        if dep == "expl:pv":
            lus[k] = _add_tag(lus[k], "clpv", _is_se)
            trace(surface, "drop (inherent)", f"expl:pv of {v['text']}")
            for x in kids:
                if x["lemma"].lower() == "en" and x["upos"] == "PRON" and x["deprel"] in ("expl:comp", "expl:pv") \
                        and x["i"] in lu_at and x["i"] < v["i"]:
                    kx = lu_at[x["i"]]
                    lus[kx] = _add_tag(lus[kx], "clpv", lambda r: reading_info(r)[0].lower() == "en" and reading_info(r)[1][:3] == ["prn", "pro", "adv"])
                    trace(x["text"], "drop (inherent)", f"{x['deprel']} of pronominal {v['text']}")
            continue
        if expl or dep == "expl:impers":
            il = [x for x in (expl or subj) if x["lemma"].lower() in ("il", "lui") and x["i"] in lu_at]
            if il and not any(x["deprel"].startswith("nsubj") and x["upos"] != "PRON" for x in kids):
                ki = lu_at[il[0]["i"]]
                fields = SLASH.split(lus[ki])
                ons = [re.sub(r"^il<prn><tn><p3><m><sg>", "on<prn><tn><p3><mf><sg>", r, flags=re.I)
                       for r in fields[1:] if reading_info(r)[0].lower() == "il"
                       and reading_info(r)[1][:5] == ["prn", "tn", "p3", "m", "sg"]]
                if ons:
                    lus[ki] = "/".join([fields[0]] + ons)
                    trace(surface, "ren", f"impersonal se: expletive {il[0]['text']} ({il[0]['deprel']}) + {v['text']}")
                    continue
            trace(surface, "keep", f"impersonal se without an expletive il pronoun ({dep})")
            continue
        if dep == "expl:pass" and thing:
            tense = feats(v).get("Tense")
            aux = [x for x in kids if x["upos"] == "AUX"]
            # middle/passive reading only with a manner or frequency adverb (se vend bien, se
            # dit souvent); without one it is often anticausative (La porte s'ouvre: buka)
            adv = [x for x in kids if x["deprel"] == "advmod" and x["lemma"].lower() in MIDDLE_ADV]
            if not adv:
                trace(surface, "keep", f"expl:pass of {v['text']}, thing subject, no middle adverb"
                      " (maybe anticausative)")
            elif tense in ("Pres", "Imp", "Fut") and not aux:
                lus[k] = _add_tag(lus[k], "clpass", _is_se)
                trace(surface, "be- passive", f"expl:pass of {v['text']}, thing subject {subj[0]['text']}: {why_subj}")
            else:
                trace(surface, "keep", f"expl:pass of {v['text']}: tense {tense}, aux {len(aux)}")
            continue
        if thing:
            trace(surface, "keep", f"{dep} of {v['text']}, thing subject {subj[0]['text']}: {why_subj}")
            continue
        if dep == "obj":
            lus[k] = _add_tag(lus[k], "clrfx", _is_se)
            trace(surface, "se (reflexive)", f"obj of {v['text']}")
            continue
        trace(surface, "keep", f"{dep} of {v['text']} (rtx default: dropped)")


# ── vous: one addressee or several ────────────────────────────────────────

def _apertium_numbers(lu, pos):
    return {t for r in SLASH.split(lu)[1:] if reading_info(r)[1][:1] == [pos]
            for t in reading_info(r)[1] if t in ("sg", "pl", "sp")}


def _resumed(x, words):
    """A dislocated phrase taken up by a 3rd-person pronoun of its clause is a topic, not the
    addressee: Pepper, vous la connaissez ?"""
    return any(y["head"] == x["head"] and y["upos"] == "PRON" and feats(y).get("Person") == "3"
               for y in words)


def _vous_evidence(w, words, lus, lu_at):
    """('sg'|'pl'|None, why) from the sentence of vous (word w)."""
    sent = [x for x in words if x["sent"] == w["sent"]]
    if any(x["head"] == w["i"] and x["deprel"] == "conj" for x in words) or w["deprel"] == "conj":
        return "pl", "coordinated vous"
    ev = []
    for x in sent:
        f = feats(x)
        # the addressee: a vocative (stanza also parses "Pepper, vous ..." as dislocated);
        # a name is one addressee unless coordinated (Pepper et Carrot, vous ...)
        if x["upos"] in ("NOUN", "PROPN") and not _resumed(x, words) and (x["deprel"] == "vocative" or (
                x["deprel"].startswith("dislocated") and x["head"] == w["head"] and w["deprel"].startswith("nsubj"))):
            num = f.get("Number")
            coord = any(y["head"] == x["i"] and y["deprel"] == "conj" for y in sent)
            if x["upos"] == "PROPN" and not num and not coord:
                num = "Sing"
            if coord:
                ev.append(("pl", f"coordinated vocative {x['text']}"))
            elif num in ("Sing", "Plur"):
                ev.append(("sg" if num == "Sing" else "pl", f"vocative {x['text']}"))
        if x["lemma"].lower() == "tout" and x["upos"] in ("PRON", "DET", "ADJ") and x["head"] >= 0 \
                and f.get("Number") == "Plur" and x["deprel"] not in ("det",):
            ev.append(("pl", f"floating {x['text']}"))
    # agreement: vous is the subject of a predicate adjective / participle
    if w["deprel"].startswith("nsubj") and w["head"] >= 0:
        p = words[w["head"]]
        pf = feats(p)
        # a participle agrees with its subject only after être (vous êtes venue), not avoir
        agree = p["upos"] == "ADJ" or (p["upos"] == "VERB" and pf.get("VerbForm") == "Part"
                                        and any(a["head"] == p["i"] and a["upos"] == "AUX"
                                                and a["lemma"].lower() == "être" for a in words))
        if agree and p["i"] in lu_at and pf.get("Number") in ("Sing", "Plur"):
            nums = _apertium_numbers(lus[lu_at[p["i"]]], "adj" if p["upos"] == "ADJ" else "vblex")
            num = "sg" if pf["Number"] == "Sing" else "pl"
            if nums == {num}:
                ev.append((num, f"agreement {p['text']}"))
    kinds = {e[0] for e in ev}
    if len(kinds) == 1:
        return kinds.pop(), "; ".join(e[1] for e in ev)
    if len(kinds) > 1:
        return "pl", "conflicting evidence: " + "; ".join(e[1] for e in ev)
    return None, "no evidence"


def _vous_lu(lu):
    def pred(r):
        lemma, tags, comp = reading_info(r)
        return not comp and ((lemma.lower() == "vous" and tags[:1] == ["prn"])
                             or (lemma.lower() == "votre" and tags[:2] == ["det", "pos"]))
    return pred


def fra_vous(ctx):
    lus, words, lu_at, chains = ctx["lus"], ctx["words"], ctx["lu_at"], ctx["chains"]
    vous = [w for w in words if w["text"].lower().lstrip("-") in ("vous", "votre", "vos")
            and w["i"] in lu_at and any(_vous_lu(lus[lu_at[w["i"]]])(r) for r in SLASH.split(lus[lu_at[w["i"]]])[1:])]
    if not vous:
        return
    verdict = {}
    for w in vous:
        verdict[w["i"]] = _vous_evidence(w, words, lus, lu_at)
    # a vous/votre without evidence takes the verdict of another in its sentence (same addressee)
    for w in vous:
        if verdict[w["i"]][0] is None:
            same = [verdict[x["i"]] for x in vous if x["sent"] == w["sent"] and verdict[x["i"]][0]]
            if same and len({v for v, _ in same}) == 1:
                verdict[w["i"]] = (same[0][0], "same sentence: " + same[0][1])
    # coreference: spread a verdict along a chain without contrary evidence
    for c in chains:
        ids = [m["head"] for m in c if m["head"] in verdict]
        found = {verdict[i][0] for i in ids if verdict[i][0]}
        if len(found) == 1:
            v = found.pop()
            src = next(verdict[i][1] for i in ids if verdict[i][0] == v)
            for i in ids:
                if verdict[i][0] is None:
                    verdict[i] = (v, f"coreference chain: {src}")
    for w in vous:
        v, why = verdict[w["i"]]
        k = lu_at[w["i"]]
        if v == "sg":
            lus[k] = _add_tag(lus[k], "vsg", _vous_lu(lus[k]))
            trace(w["text"], "yu", why)
        else:
            trace(w["text"], "keep (uyu)", why)


# ── yes/no questions: French-specific checks ─────────────────────────────
# The shared stage marks [KAM]/[NOKAM] at the first LU of each sentence. Two French cases:
#   est-ce que + statement: its que is not the wh-word que (shared WH list) -> [KAM]
#     (the bidix already gives est-ce que -> kam; qgb-kam.py adds no second kam);
#   an interrupted sentence (Potion de... ??!!) -> [NOKAM];
#   tag questions (..., non ? / ..., hein ? / ..., n'est-ce pas ? / ..., oui ?): the statement
#     is asserted, the tag asks -> [NOKAM]: Te sen denloka, no? (not Kam te sen ..., no?).
TAGS = {"non", "hein", "oui", "pas"}


def fra_questions(ctx):
    blanks, words, lu_at = ctx["blanks"], ctx["words"], ctx["lu_at"]
    by_sent = {}
    for w in words:
        by_sent.setdefault(w["sent"], []).append(w)
    for sent in by_sent.values():
        k0 = lu_at.get(sent[0]["i"])
        if k0 is None or not any("?" in w["text"] for w in sent[-3:] if w["upos"] == "PUNCT"):
            continue
        surface = " ".join(w["text"] for w in sent)[:80]
        toks = [w for w in sent if w["upos"] != "PUNCT"]
        low = [w["text"].lower() for w in toks]
        if "[NOKAM]" in blanks[k0] and low[:3] == ["est", "-ce", "que"]:
            rest = [w for w in toks[3:] if ("Int" in feats(w).get("PronType", "")
                                            or w["text"].lower() in WH["fra"]) and main_clause(w, words)]
            if not rest:
                blanks[k0] = blanks[k0].replace("[NOKAM]", "[KAM]")
                trace(surface, "kam", "est-ce que + statement (its que is no wh-word)")
            continue
        # an interrupted sentence (... ? / …?!) is not a question about the statement
        tail = "".join(w["text"] for w in sent[len(toks) and sent.index(toks[-1]) + 1:])
        if "[KAM]" in blanks[k0] and ("..." in tail or "…" in tail
                                      or toks and toks[-1]["text"] in ("...", "…")):
            blanks[k0] = blanks[k0].replace("[KAM]", "[NOKAM]")
            trace(surface, "no kam", "interrupted sentence (... before ?)")
            continue
        if "[KAM]" in blanks[k0] and toks and low[-1] in TAGS:
            last = toks[-1]
            before = [w for w in sent if w["i"] < last["i"]]
            tag_start = next((w for w in reversed(before) if w["text"] == ","), None)
            if tag_start is not None and (low[-1] != "pas" or "n'" in low[-4:-1]):
                blanks[k0] = blanks[k0].replace("[KAM]", "[NOKAM]")
                trace(surface, "no kam", f"tag question (..., {last['text']} ?)")


def plugin_parse(ctx):
    fra_questions(ctx)
    fra_se(ctx)
    fra_vous(ctx)
