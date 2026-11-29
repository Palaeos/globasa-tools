"""German plugin of qgb-neural.py (executed in its namespace: reuses SLASH, TAG, reading_info,
feats, trace, chain_of, clause_subject, noun_class, bidix, load_anaphor ...).

  parse   (after cg-proc -w, before the tagger; the shared yes/no-question step runs first)
    separable verbs  a particle the parser links to its verb (compound:prt: "hört ... auf",
                     "Mach die Tür zu") is joined to the verb lemma (aufhören, zumachen) when
                     the pair's analyser knows the joined verb (trimmed = in the bidix), and its
                     own unit is removed. germanic-v2-reorder.py joins clause-final particles
                     too, but only when nothing else stands in the verb bracket (mit dem Rauchen
                     auf: Rauchen<vblex><inf> looked like a bracket verb) and only for particle
                     tags pr/adv/n/preadv (Tür zu<ito>).
    relative case    a relative pronoun (der/die/das) the parser makes the object (obj/iobj) or
                     subject (nsubj) of its acl:relcl keeps only the readings of that case, so
                     the reorder builds the object relative "hu S V ... da" (Das Buch, das ich
                     las -> Kitabu hu mi le doxo da) instead of the subject relative.
    Sie              number of the subject Sie/sie from the evidence only:
                       a 3rd-sg finite verb (Sie ruft an)        -> sie = she (p3 f sg)
                       polite Sie (plural verb) with a singular addressee: a singular person
                       noun/name set off by a comma before it (Frau Müller, Sie ...) or a
                       singular predicate nominal (Sie sind Lehrer)  -> yu (p2 sg)
                     alle/beide with Sie, a plural addressee or no evidence: unchanged (uyu).
  coref   (after the parse stage)
    pronouns         er/sie/es/ihn/ihm/ihnen in a coreference chain whose noun antecedents are
                     all to (Tisch) or all te (Frau, person names: NER PER or <ant>) get
                     <crfnt>/<crfut>; the rtx (prn) makes them to/oto or te/ete.
    possessives      sein-/ihr- coreferent with the subject of their clause -> <ref> (bidix
                     prpers<det><pos><ref> = se -> sesu); otherwise a chain decides tosu
                     (<crfnt>) and the possessor's number (ihr: her -> tesu, their -> etesu:
                     the analyser reads every ihr- as plural). A possessive ihr that the
                     analyser left as a pronoun (ihr Buch) becomes a determiner only when the
                     chain gives its possessor.
    hin? flag        trace only (QGB_NEURAL_TRACE): a definite der/die/das NP whose referent
                     was mentioned before but not in the previous sentence (reactivation) may
                     want hin; the output keeps the bare noun (port of eng-qgb-neural.py).
"""

DEU_ANALYSER = os.path.join(HERE, "deu-qgb.automorf.bin")
VERB_TAGS = ("vblex", "vbser", "vbhaver", "vaux", "vbmod")
CASES = ("nom", "acc", "dat", "gen")
_deu_known = {}


def deu_known_verb(lemma):
    """Is lemma<vblex> in the pair's trimmed analyser (= has a bidix entry)?"""
    if lemma not in _deu_known:
        import subprocess
        out = subprocess.run(["lt-proc", DEU_ANALYSER], input=lemma + "\n",
                             capture_output=True, text=True).stdout
        _deu_known[lemma] = bool(re.search(r"/" + re.escape(lemma) + r"<vblex>", out))
    return _deu_known[lemma]


def deu_remove(blanks, lus, k):
    """Drop LU k; its superblanks (formatting, [KAM]) survive in the following blank."""
    keep = "".join(SUPERBLANK.findall(blanks[k]))
    blanks[k + 1] = keep + blanks[k + 1]
    del lus[k]
    del blanks[k]


def deu_retag(lu, keep, change=None):
    """New LU text with the readings keep() accepts (changed by change()); None when that
    would leave no reading or change nothing."""
    fields = SLASH.split(lu)
    out = [change(r) if change else r for r in fields[1:] if keep(r)]
    if not out or out == fields[1:]:
        return None
    return "/".join([fields[0]] + out)


# ── parse ─────────────────────────────────────────────────────────────────

def deu_separable(ctx, drop):
    words, lus, lu_at = ctx["words"], ctx["lus"], ctx["lu_at"]
    for w in words:
        if w["deprel"] != "compound:prt" or w["head"] < 0:
            continue
        v = words[w["head"]]
        kp, kv = lu_at.get(w["i"]), lu_at.get(v["i"])
        if kp is None or kv is None or kp == kv or kp in drop:
            continue
        pfields = SLASH.split(lus[kp])
        if unescape(pfields[0]).lower() != w["text"].lower() or not w["text"].isalpha():
            continue
        vfields = SLASH.split(lus[kv])
        verbs = [r for r in vfields[1:] if reading_info(r)[1][:1] and reading_info(r)[1][0] in VERB_TAGS
                 and not reading_info(r)[2]]
        if not verbs:
            trace(w["text"], "keep particle", f"{vfields[0]}: no verb reading")
            continue
        base = reading_info(verbs[0])[0]
        joined = w["text"].lower() + base.lower()
        if not deu_known_verb(joined):
            trace(w["text"], "keep particle", f"separable {joined} not in the bidix")
            continue
        if base[:1].isupper():
            joined = joined[:1].upper() + joined[1:]

        def rename(r, joined=joined):
            lemma, tags, comp = reading_info(r)
            if comp or not tags or tags[0] not in VERB_TAGS:
                return r
            return joined + r[len(lemma):].replace("<vbmod>", "<vblex>", 1).replace(
                "<vaux>", "<vblex>", 1).replace("<vbhaver>", "<vblex>", 1).replace("<vbser>", "<vblex>", 1)
        lus[kv] = "/".join([vfields[0]] + [rename(r) for r in vfields[1:]])
        drop.add(kp)
        trace(w["text"], f"join {joined}", f"compound:prt of {v['text']}")


def deu_relative_case(ctx):
    words, lus, lu_at = ctx["words"], ctx["lus"], ctx["lu_at"]
    want_of = {"obj": "acc", "iobj": "dat", "nsubj": "nom", "nsubj:pass": "nom"}
    for w in words:
        if w["upos"] != "PRON" or "Rel" not in feats(w).get("PronType", "") or w["head"] < 0:
            continue
        if words[w["head"]]["deprel"] != "acl:relcl" or w["deprel"] not in want_of:
            continue
        k = lu_at.get(w["i"])
        if k is None:
            continue
        want = want_of[w["deprel"]]
        case = feats(w).get("Case", "").lower()[:3]
        if case and case != want:
            trace(w["text"], "keep", f"relative: deprel {w['deprel']} but Case={case}")
            continue
        # the reorder builds a relative only around one finite verb: the parser's finite verb
        # of the clause keeps its finite readings (wir ... haben werden: werden pri, not inf)
        v = words[w["head"]]
        fin = [x for x in words if (x["i"] == v["i"] or (x["head"] == v["i"] and x["deprel"].startswith("aux")))
               and feats(x).get("VerbForm") == "Fin"]
        if len(fin) != 1 or lu_at.get(fin[0]["i"]) is None:
            trace(w["text"], "keep", "relative clause without one finite verb in the parse")
            continue
        fk, ff = lu_at[fin[0]["i"]], feats(fin[0])
        person, number = "p" + ff.get("Person", "?"), {"Sing": "sg", "Plur": "pl"}.get(ff.get("Number"))

        def finite_match(r):
            t = reading_info(r)[1]
            # number only: apertium-deu gives a preterite 1st = 3rd singular (las) only p3
            return t[:1] and t[0] in VERB_TAGS and any(x in t for x in FINITE) and number in t
        if not any(finite_match(r) for r in SLASH.split(lus[fk])[1:]):
            trace(w["text"], "keep", f"relative clause: {fin[0]['text']} has no finite {number} reading")
            continue
        new = deu_retag(lus[k], lambda r: reading_info(r)[1][:2] == ["prn", "rel"] and want in reading_info(r)[1])
        if new:
            newv = deu_retag(lus[fk], finite_match)
            if newv:
                lus[fk] = newv
            lus[k] = new
            trace(w["text"], f"relative {want}", f"{w['deprel']} of {words[w['head']]['text']} (acl:relcl)")


def deu_person_nominal(x, ents):
    """Is word x a singular person noun/name (an addressee)?"""
    if feats(x).get("Number") != "Sing":
        return False
    if x["upos"] == "PROPN":
        return True
    return x["upos"] == "NOUN" and x["lemma"] in ("Frau", "Herr", "Fräulein", "Doktor", "Professor")


def deu_sie(ctx):
    words, lus, lu_at, ents = ctx["words"], ctx["lus"], ctx["lu_at"], ctx["entities"]
    for w in words:
        if w["text"] not in ("Sie", "sie") or not w["deprel"].startswith("nsubj") or w["head"] < 0:
            continue
        k = lu_at.get(w["i"])
        if k is None:
            continue
        sent = [x for x in words if x["sent"] == w["sent"]]
        head = words[w["head"]]
        verb = head if head["upos"] in ("VERB", "AUX") else next(
            (x for x in words if x["head"] == head["i"] and x["deprel"] == "cop"), head)
        vf = feats(verb)
        vk = lu_at.get(verb["i"])
        verb_3sg = vk is not None and any(
            (lambda t: t[:1] and t[0] in VERB_TAGS and "p3" in t and "sg" in t and any(x in t for x in FINITE))(reading_info(r)[1])
            for r in SLASH.split(lus[vk])[1:])
        if vf.get("Person") == "3" and vf.get("Number") == "Sing" and verb_3sg:
            new = deu_retag(lus[k], lambda r: (lambda t: "p3" in t and "sg" in t and "nom" in t)(reading_info(r)[1]))
            if new:
                lus[k] = new
                trace(w["text"], "sie = she", f"3rd singular verb {verb['text']}")
            continue
        if vf.get("Number") != "Plur":
            continue
        if any(x["head"] == w["i"] and x["lemma"].lower() in ("alle", "all", "beide") for x in words):
            trace(w["text"], "keep", "Sie alle/beide: plural")
            continue
        why = None
        # a singular person set off by a comma before Sie (Frau Müller, Sie ...)
        before = [x for x in sent if x["i"] < w["i"]]
        if before and before[-1]["text"] == "," and len(before) >= 2:
            np = [x for x in before[:-1] if x["upos"] != "PUNCT"]
            if np and len(np) <= 4 and deu_person_nominal(np[-1], ents) \
                    and not any(x["upos"] in ("VERB", "AUX") for x in np):
                why = f"singular addressee '{' '.join(x['text'] for x in np)}'"
        # a singular predicate nominal: Sie sind Lehrer
        if why is None and head["upos"] in ("NOUN", "PROPN") and feats(head).get("Number") == "Sing" \
                and any(x["head"] == head["i"] and x["deprel"] == "cop" for x in words):
            why = f"singular predicate nominal {head['text']}"
        if why is None:
            trace(w["text"], "keep", "no evidence for the addressee's number")
            continue
        new = deu_retag(lus[k], lambda r: "p2" in reading_info(r)[1],
                        lambda r: r.replace("<p2><mf><pl>", "<p2><mf><sg>", 1))
        if new:
            lus[k] = new
            trace(w["text"], "yu", f"polite Sie, {why}")


FINITE = ("pri", "pii", "prs", "pis")


def deu_questions(ctx):
    """stanza tags a capitalised sentence-initial verb it does not know as INTJ/X (Magst du
    Tee? Mach ...), so the shared step calls the question a fragment. When every Apertium
    reading of that first word is a finite, non-imperative verb and the parser gives it a
    subject, it is a verb-first yes/no question: [NOKAM] -> [KAM]."""
    words, blanks, lus, lu_at = ctx["words"], ctx["blanks"], ctx["lus"], ctx["lu_at"]
    by_sent = {}
    for w in words:
        by_sent.setdefault(w["sent"], []).append(w)
    for sent in by_sent.values():
        root, first = next((w for w in sent if w["head"] < 0), None), sent[0]
        k = lu_at.get(first["i"])
        if root is not first or k is None or "[NOKAM]" not in blanks[k] or root["upos"] not in ("INTJ", "X"):
            continue
        readings = SLASH.split(lus[k])[1:]
        infos = [reading_info(r) for r in readings]
        if not infos or not all(t[:1] and t[0] in VERB_TAGS and any(x in t for x in FINITE) and not c
                                for _, t, c in infos):
            continue
        if not any(x["head"] == first["i"] and x["deprel"].startswith("nsubj") for x in sent):
            continue
        if any(x["text"].lower() in WH["deu"] for x in sent):
            continue
        blanks[k] = blanks[k].replace("[NOKAM]", "[KAM]", 1)
        trace(first["text"], "kam", f"verb-first question (stanza {root['upos']}, Apertium finite verb)")


def plugin_parse(ctx):
    deu_questions(ctx)
    drop = set()
    deu_separable(ctx, drop)
    deu_relative_case(ctx)
    deu_sie(ctx)
    for k in sorted(drop, reverse=True):
        deu_remove(ctx["blanks"], ctx["lus"], k)


# ── coref ─────────────────────────────────────────────────────────────────

def deu_person_name(h, lu, ents):
    if any(e["start"] <= h["start"] < e["end"] and e["type"] == "PER" for e in ents):
        return True
    return lu is not None and any("ant" in reading_info(r)[1] for r in SLASH.split(lu)[1:])


def deu_chain(chain, skip, ctx, targets, anaphor):
    """(class 'nt'|'ut'|None, possessor number 'sg'|'pl'|None, why) of a chain's antecedents."""
    words, lus, lu_at, ents = ctx["words"], ctx["lus"], ctx["lu_at"], ctx["entities"]
    verdicts, numbers, why = [], set(), []
    for m in chain:
        if "zero" in m:
            continue
        h = words[m["head"]]
        if h["i"] in skip:
            continue
        f = feats(h)
        if h["upos"] in ("PRON", "DET"):
            if f.get("Person") in ("1", "2"):
                return None, None, f"{h['text']}: 1st/2nd person in the chain"
            if f.get("Person") == "3" and f.get("PronType") == "Prs" and f.get("Number"):
                numbers.add(f["Number"])
            continue
        if f.get("Number"):
            numbers.add(f["Number"])
        lu = lus[lu_at[h["i"]]] if h["i"] in lu_at else None
        if h["upos"] == "PROPN":
            if deu_person_name(h, lu, ents):
                verdicts.append("ut")
                why.append(f"{h['text']}: person name")
            else:
                verdicts.append(None)
                why.append(f"{h['text']}: name (not a person)")
            continue
        if h["upos"] != "NOUN":
            verdicts.append(None)
            why.append(f"{h['text']} is {h['upos']}")
            continue
        if lu is None:
            verdicts.append(None)
            why.append(f"{h['text']}: no Apertium unit")
            continue
        cls, reason = noun_class(lu, targets, anaphor)
        verdicts.append(cls)
        why.append(f"{h['lemma']} -> {reason}")
    number = {"Sing": "sg", "Plur": "pl"}[next(iter(numbers))] if len(numbers) == 1 else None
    ok = verdicts and None not in verdicts and len(set(verdicts)) == 1
    return (verdicts[0] if ok else None), number, "; ".join(why) or "no noun in the chain"


def deu_p3_prn(r):
    lemma, tags, comp = reading_info(r)
    return not comp and lemma.lower() == "prpers" and tags[:1] == ["prn"] and "p3" in tags


def deu_p3_pos(r):
    lemma, tags, comp = reading_info(r)
    return not comp and lemma.lower() == "prpers" and tags[:2] == ["det", "pos"] and "p3" in tags


def deu_set_number(r, number):
    """prpers<det><pos><p3><m><pl><nom> -> ...<sg>...: the first number tag after p3."""
    head, sep, tail = r.partition("<p3>")
    return head + sep + re.sub(r"<(sg|pl|sp)>", f"<{number}>", tail, count=1)


def flag_reactivation_deu(words, chains):
    for w in words:
        f = feats(w)
        if w["deprel"] != "det" or f.get("Definite") != "Def" or f.get("PronType") != "Art" or w["head"] < 0:
            continue
        head = words[w["head"]]
        if head["upos"] not in ("NOUN", "PROPN", "ADJ"):
            continue
        k = chain_of(head, chains)
        if k is None:
            continue
        before = [words[m["head"]] for m in chains[k]
                  if "zero" not in m and m["start"] < w["i"] and m["head"] != head["i"]]
        if not before or any(b["sent"] == head["sent"] - 1 for b in before):
            continue
        if any(b["sent"] == head["sent"] for b in before):
            continue
        last = max(before, key=lambda b: b["i"])
        np_text = " ".join(x["text"] for x in words[w["i"]:head["i"] + 1])
        sentence = " ".join(x["text"] for x in words if x["sent"] == head["sent"])
        trace(np_text, "hin? (post-edit)",
              f"reactivation: last mentioned {head['sent'] - last['sent']} sentence(s) back"
              f" as '{last['text']}'; output keeps ∅; sentence {head['sent'] + 1}: {sentence}")


def plugin_coref(ctx):
    words, lus, lu_at, chains = ctx["words"], ctx["lus"], ctx["lu_at"], ctx["chains"]
    if TRACE:
        flag_reactivation_deu(words, chains)
    anaphor = load_anaphor()
    heads = {m["head"] for c in chains for m in c if "zero" not in m}
    targets = bidix([r for i in heads if i in lu_at for r in SLASH.split(lus[lu_at[i]])[1:]])
    for w in words:
        k = lu_at.get(w["i"])
        if k is None or w["upos"] not in ("PRON", "DET"):
            continue
        fields = SLASH.split(lus[k])
        if unescape(fields[0]).lower() != w["text"].lower():
            continue
        f = feats(w)
        poss = w["upos"] == "DET" and f.get("Poss") == "Yes" and f.get("Person") == "3" \
            and w["text"][:1].islower()                   # Ihr- (polite) is 2nd person
        prn = w["upos"] == "PRON" and f.get("PronType") == "Prs" and f.get("Person") == "3" \
            and any(deu_p3_prn(r) for r in fields[1:])
        if not (poss or prn):
            continue
        c = chain_of(w, chains)
        if poss:
            readings = [r for r in fields[1:] if deu_p3_pos(r)]
            if c is not None:
                subj, how = clause_subject(w, words)
                if subj is not None and chain_of(subj, chains) == c:
                    if not readings:          # ihr Buch: the analyser gave pronoun readings only
                        case = f.get("Case", "Nom").lower()[:3]
                        readings = [f"prpers<det><pos><p3><mf><sg><{case if case in CASES else 'nom'}>"]
                    lus[k] = "/".join([fields[0]] + [r.replace("<det><pos>", "<det><pos><ref>", 1)
                                                     for r in readings])
                    trace(fields[0], "sesu", f"coreferent with {how} {subj['text']}")
                    continue
                trace(fields[0], "not sesu", how if subj is None else f"{how} {subj['text']}: other chain")
            if c is None:
                trace(fields[0], "keep", "no coreference chain")
                continue
            cls, number, why = deu_chain(chains[c], {w["i"]}, ctx, targets, anaphor)
            if w["text"].lower().startswith("sein"):
                number = "sg"                     # sein-: his/its, always one possessor
            if not readings:
                if number is None:
                    trace(fields[0], "keep", f"possessive ihr read as a pronoun; possessor number unknown ({why})")
                    continue
                case = f.get("Case", "Nom").lower()[:3]
                readings = [f"prpers<det><pos><p3><mf><{number}><{case if case in CASES else 'nom'}>"]
            out = readings
            if number:
                out = [deu_set_number(r, number) for r in out]
            if cls:
                out = [r + f"<crf{cls}>" for r in out]
            if out == fields[1:]:
                trace(fields[0], "keep", why)
                continue
            lus[k] = "/".join([fields[0]] + out)
            trace(fields[0], f"possessor {cls or '?'} {number or '?'}", why)
            continue
        # personal pronoun
        if c is None:
            trace(fields[0], "keep", "no coreference chain (gender of the German pronoun)")
            continue
        cls, number, why = deu_chain(chains[c], {w["i"]}, ctx, targets, anaphor)
        if not cls:
            trace(fields[0], "keep", why + " (gender of the German pronoun)")
            continue
        # sie (f sg / pl): the chain's number picks the reading (dass sie [die Bestimmung] ...)
        p3 = [r for r in fields[1:] if deu_p3_prn(r)]
        same = [r for r in p3 if number and f"<{number}>" in r]
        ud = {"sg": "Sing", "pl": "Plur"}.get(number)
        agree = feats(w).get("Number") == ud or (
            w["deprel"].startswith("nsubj") and w["head"] >= 0 and feats(words[w["head"]]).get("Number") == ud)
        if w["text"].lower() == "sie" and same and len(same) < len(p3) and agree:
            fields = [fields[0]] + [r for r in fields[1:] if r in same or not deu_p3_prn(r)]
            why += f"; number {number} from the chain"
        out = []
        for r in fields[1:]:
            if deu_p3_prn(r):
                r = r + f"<crf{cls}>"
            out.append(r)
        lus[k] = "/".join([fields[0]] + out)
        trace(fields[0], "to" if cls == "nt" else "te", why)
