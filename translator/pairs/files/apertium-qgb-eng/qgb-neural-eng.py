"""English plugin of the shared qgb-neural.py (parse stage), executed in its namespace (helpers:
SLASH, TOKEN, feats, reading_info, main_clause, trace, WH). Run by the mode
`qgb-neural.py eng parse`, after eng-qgb-neural.py coref and before the tagger.

  kam    English questions replace the shared stage's [KAM]/[NOKAM] markers (eng_questions):
         every "?" asks the clause before it; inside a quotation only the quoted clause
         (She says, "Why are you still orange?" got kam on "She"; "Mr. Owl, would you help
         me?" she asked got none). A yes/no question is marked by subject-auxiliary inversion:
           Do you like tea? / Are you happy? / Can you swim?    -> [KAM] (after a vocative)
           declarative order (You like tea?)                    -> [NOKAM]: Yu suki cay?
           tag questions (..., right? / ..., isn't it?)        -> [NOKAM]: ..., no sen to?
           wh-questions, fragments, imperatives                 -> [NOKAM]
         In a kam question the auxiliary/copula (not do: the rtx's do-kam rule) moves behind
         the subject phrase, since Globasa keeps statement order after kam: Kam yu sen hox?
         (was Kam sen yu hox?); and a question do the CG read as imperative (do<vbdo><imp>,
         which the rtx wrote as jussive am: Kam yu am aham mi?) is retagged <pres>.
  you    you/your are one addressee (yu/yusu) by default. Evidence of several addressees in the
         sentence retags them plural (prpers ... <p2><mf><pl> -> uyu, your -> uyusu):
           a plural vocative noun or coordinated vocatives (Children, you must ...),
           floating all/both (You should all go home; you both), "you two", "you guys",
           a plural predicate nominal (You are my friends), yourselves.
         Singular evidence (singular vocative / predicate nominal, yourself) blocks it:
         You are my best friend -> yu. Conflicting evidence keeps yu. A coreference chain
         spreads a sentence's plural verdict to the chain's other you mentions when no
         mention has contrary evidence. Otherwise unchanged (yu)."""

# ── yes/no questions ──────────────────────────────────────────────────────

ENG_TAG_WORDS = {"right", "ok", "okay", "eh", "huh", "yes", "no", "yeah", "correct", "true", "innit"}
QUOTES = "\"“”‘’«»"


def _eng_tag_question(toks):
    """'..., right?' / '..., isn't it?' / '..., don't you?' / '..., can she?' -> the tag text."""
    comma = max((j for j, w in enumerate(toks) if w["text"] == ","), default=None)
    if comma is None:
        return None
    tag = [w for w in toks[comma + 1:] if w["upos"] != "PUNCT"]
    if not tag or len(tag) > 3:
        return None
    t = [w["text"].lower() for w in tag]
    if len(t) == 1 and t[0] in ENG_TAG_WORDS:
        return t[0]
    # auxiliary (+ n't / not) + subject pronoun: isn't it, don't you, can she, won't they
    if tag[0]["upos"] == "AUX" and tag[-1]["upos"] == "PRON" \
            and all(w["upos"] in ("AUX", "PART", "PRON") for w in tag):
        return " ".join(t)
    return None


def _question_spans(sent):
    """(span words, '?' word) for each '?' of a sentence. A '?' inside a quotation asks only the
    quoted clause (She says, "Why are you still orange?" / "Mr. Owl, would you help me?" she
    asked): the span starts after the quote that is open at the '?'; otherwise after the
    previous '?' of the sentence."""
    out, begin, open_at = [], 0, None
    for j, w in enumerate(sent):
        if w["upos"] == "PUNCT" and any(q in w["text"] for q in QUOTES):
            opening = w["text"] in "“‘«" or (w["text"] in "\"'" and open_at is None)
            open_at = j if opening else None
        if "?" in w["text"] and w["upos"] == "PUNCT":
            first = open_at + 1 if open_at is not None else begin
            span = [x for x in sent[first:j] if x["upos"] != "PUNCT" or x["text"] == ","]
            if span:
                out.append((span, w))
            begin = j + 1
    return out


def _in_main(w, root, words):
    """Is w in the clause of root (no subordinate relation between them)?"""
    seen = set()
    while w["i"] != root["i"] and w["head"] >= 0 and w["i"] not in seen:
        seen.add(w["i"])
        if w["deprel"] in SUBORDINATE:
            return False
        w = words[w["head"]]
    return w["i"] == root["i"]


def _span_root(span, words):
    ids = {w["i"] for w in span}
    tops = [w for w in span if w["head"] < 0 or w["head"] not in ids]
    return next((w for w in tops if w["deprel"] not in ("vocative", "discourse", "punct", "dislocated")
                 and w["upos"] not in ("PUNCT", "INTJ")), None)


def _judge(span, words):
    """(True: kam | False: no kam, why, first word of the clause)."""
    content = [w for w in span if w["upos"] != "PUNCT"]
    root = _span_root(span, words)
    if root is None or not finite(root, words):
        return False, "no finite clause (fragment)", content[0]
    tag = _eng_tag_question(span)
    if tag:
        return False, f"tag question (..., {tag}?)", content[0]
    wh = [w for w in content if ("Int" in feats(w).get("PronType", "") or w["text"].lower() in WH["eng"])
          and feats(w).get("PronType") != "Rel" and _in_main(w, root, words)]
    if wh:
        return False, f"wh-question: {wh[0]['text']}", content[0]
    # the clause starts after a vocative / interjection and its comma: Mr. Owl, would you ...
    lead = [w for w in content if _in_main(w, root, words) and w["deprel"] not in ("vocative", "discourse")
            and not (w["head"] >= 0 and words[w["head"]]["deprel"] in ("vocative", "discourse"))]
    first = lead[0] if lead else content[0]
    subj = [x for x in content if x["head"] == root["i"] and x["deprel"].startswith(("nsubj", "csubj", "expl"))]
    if not subj:
        return False, "no subject (imperative or fragment)", first
    s = subj[0]
    aux = [x for x in content if x["head"] == root["i"] and x["deprel"] in ("aux", "aux:pass", "cop") and x["i"] < s["i"]]
    if aux:
        return True, f"inversion: {aux[0]['text']} before the subject {s['text']}", first
    if root["upos"] in ("AUX", "VERB") and root["i"] < s["i"] and root["lemma"].lower() in ("be", "have"):
        return True, f"inversion: {root['text']} before the subject {s['text']}", first
    return False, f"declarative word order ({s['text']} {root['text']}): intonation question", first


def _do_present(lu):
    """Sentence-initial question do is read as an imperative by the CG (do<vbdo><imp>), and the
    rtx then writes the jussive am: Kam yu am aham mi? -> Kam yu aham mi?"""
    fields = SLASH.split(lu)
    out = [fields[0]] + [r.replace("<vbdo><imp>", "<vbdo><pres>", 1) if reading_info(r)[1][:2] == ["vbdo", "imp"] else r
                         for r in fields[1:]]
    return "/".join(out)


def _subtree(w, words):
    ids = {w["i"]}
    for x in words:
        if x["sent"] != w["sent"]:
            continue
        node, seen = x, set()
        while node["head"] >= 0 and node["i"] not in seen and node["i"] != w["i"]:
            seen.add(node["i"])
            node = words[node["head"]]
        if node["i"] == w["i"]:
            ids.add(x["i"])
    return ids


def _uninvert(span, words, blanks, lus, lu_at):
    """Globasa keeps statement order after kam: Are you happy? -> Kam yu sen hox? (not
    "Kam sen yu hox?"). The auxiliary/copula before the subject (be, have, modals; do is the
    rtx's) moves behind the subject phrase, with a following not/n't. Only when the LUs map
    one to one onto those words and the blanks between them are plain spaces. Returns why or None."""
    content = [w for w in span if w["upos"] != "PUNCT"]
    root = _span_root(span, words)
    subj = [x for x in content if x["head"] == root["i"] and x["deprel"].startswith(("nsubj", "expl"))]
    if not subj:
        return None
    s = subj[0]
    aux = [x for x in content if x["i"] < s["i"] and (x["head"] == root["i"] and x["deprel"] in ("aux", "aux:pass", "cop")
                                                       or x is root)]
    if not aux or aux[0]["lemma"].lower() == "do":
        return None
    a = aux[0]
    neg = [x for x in content if x["i"] == a["i"] + 1 and x["deprel"] == "advmod" and x["lemma"].lower() in ("not", "n't")]
    moved = [a] + neg
    sub = sorted(_subtree(s, words))
    if not all(x["i"] in lu_at for x in moved) or moved[-1]["i"] + 1 != sub[0]:
        return None
    if sub != list(range(sub[0], sub[-1] + 1)) or not all(i in lu_at for i in sub):
        return None
    ka, kn = lu_at[a["i"]], lu_at[moved[-1]["i"]]       # Isn't: one LU (be+not)
    ks, ke = lu_at[sub[0]], lu_at[sub[-1]]
    if kn + 1 != ks or ka > kn:
        return None
    if any(SUPERBLANK.sub("", blanks[k]).strip() or SUPERBLANK.search(blanks[k]) for k in range(ka + 1, ke + 1)):
        return None
    head = lus[ka:kn + 1]
    # the sentence-initial capital stays at the front (postformat capitalises the subject):
    # Are/Be<vbser> -> are/be<vbser>; a name (all readings capitalised as written) keeps it
    fields = SLASH.split(head[0])
    if fields[0][:1].isupper() and all(reading_info(r)[0][:1].isupper() for r in fields[1:]):
        lowered = [r[:1].lower() + r[1:] for r in fields[1:]]
        if all(reading_info(r)[0].lower() in ("be", "have", "can", "could", "will", "would", "shall", "should",
                                              "may", "might", "must", "ought", "need", "dare")
               for r in lowered):
            head[0] = "/".join([fields[0][:1].lower() + fields[0][1:]] + lowered)
    lus[ka:ke + 1] = lus[ks:ke + 1] + head
    return f"{' '.join(x['text'] for x in moved)} after the subject {' '.join(words[i]['text'] for i in sub)}"


def eng_questions(ctx):
    """English questions replace the shared stage's markers: yes/no questions are marked by
    subject-auxiliary inversion, and a quotation is its own question."""
    blanks, lus, words, lu_at = ctx["blanks"], ctx["lus"], ctx["words"], ctx["lu_at"]
    by_sent = {}
    for w in words:
        by_sent.setdefault(w["sent"], []).append(w)
    for sent in by_sent.values():
        spans = _question_spans(sent)
        if not spans:
            continue
        for k in {lu_at.get(w["i"]) for w in sent}:
            if k is not None:
                blanks[k] = blanks[k].replace("[KAM]", "").replace("[NOKAM]", "")
        for span, q in spans:
            kam, why, first = _judge(span, words)
            surface = " ".join(w["text"] for w in span)[:80]
            k = lu_at.get(first["i"])
            if k is None:
                continue
            blanks[k] = blanks[k] + ("[KAM]" if kam else "[NOKAM]")
            trace(surface, "kam" if kam else "no kam", why)
            if not kam:
                continue
            moved = _uninvert(span, words, blanks, lus, lu_at)
            if moved:
                trace(surface, "statement order", moved)
            for w in span:
                f = feats(w)
                if w["lemma"].lower() == "do" and w["upos"] == "AUX" and f.get("Mood", "Ind") == "Ind" \
                        and f.get("Tense") == "Pres" and w["i"] in lu_at \
                        and "<vbdo><imp>" in lus[lu_at[w["i"]]] and "<vbdo><pres>" not in lus[lu_at[w["i"]]]:
                    lus[lu_at[w["i"]]] = _do_present(lus[lu_at[w["i"]]])
                    trace(w["text"], "do pres", "question do (parse: Mood=Ind Tense=Pres), not imperative")


# ── you: one addressee or several ─────────────────────────────────────────

YOU_FORMS = {"you", "your", "yours", "yourself", "yourselves", "ya", "ye"}


def _you_reading(r):
    lemma, tags, comp = reading_info(r)
    return (not comp and lemma.lower() == "prpers" and "p2" in tags
            and (tags[:1] == ["prn"] or tags[:2] == ["det", "pos"]))


def _you_evidence(w, words):
    """('sg'|'pl'|None, why) from the sentence of the you-word w."""
    sent = [x for x in words if x["sent"] == w["sent"]]
    ev = []
    for x in sent:
        f = feats(x)
        low = x["text"].lower()
        # vocative: Children, you ... / Tom and Mary, you ... / John, you ...
        if x["deprel"] == "vocative" and x["upos"] in ("NOUN", "PROPN"):
            coord = any(y["head"] == x["i"] and y["deprel"] == "conj" for y in sent)
            num = f.get("Number")
            if coord:
                ev.append(("pl", f"coordinated vocative {x['text']}"))
            elif x["upos"] == "PROPN" and num != "Plur":
                ev.append(("sg", f"vocative name {x['text']}"))
            elif num in ("Sing", "Plur"):
                ev.append(("sg" if num == "Sing" else "pl", f"vocative {x['text']}"))
        if low == "yourselves":
            ev.append(("pl", "yourselves"))
        elif low == "yourself":
            ev.append(("sg", "yourself"))
    # words attached to you itself: you all / you both / you two / you guys / you children
    for x in sent:
        if x["head"] != w["i"]:
            continue
        low = x["text"].lower()
        if low in ("all", "both"):
            ev.append(("pl", f"you {x['text']}"))
        elif x["deprel"] == "nummod" or (low in ("two", "three", "four") and x["upos"] == "NUM"):
            ev.append(("pl", f"you {x['text']}"))
        elif x["upos"] == "NOUN" and x["deprel"] in ("appos", "compound", "nmod", "dep") \
                and feats(x).get("Number") == "Plur":
            ev.append(("pl", f"you {x['text']}"))
    # all of you / both of you
    if w["deprel"].startswith("nmod") and w["head"] >= 0 and words[w["head"]]["text"].lower() in ("all", "both", "each") \
            and words[w["head"]]["text"].lower() != "each":
        ev.append(("pl", f"{words[w['head']]['text']} of you"))
    # floating quantifier on the clause of a subject you: You should all go home
    if w["deprel"].startswith("nsubj") and w["head"] >= 0:
        p = words[w["head"]]
        for x in sent:
            if x["head"] == p["i"] and x["text"].lower() in ("all", "both") and x["i"] > w["i"] \
                    and x["deprel"] in ("advmod", "det", "obl:npmod", "obl:unmarked", "nsubj", "dep", "appos"):
                if x["deprel"] == "nsubj" and x["i"] < w["i"]:
                    continue
                ev.append(("pl", f"floating {x['text']}"))
        # predicate nominal: You are my best friend / You are my friends
        if p["upos"] in ("NOUN",) and any(c["head"] == p["i"] and c["deprel"] == "cop" for c in sent):
            num = feats(p).get("Number")
            coord = any(y["head"] == p["i"] and y["deprel"] == "conj" for y in sent)
            if num == "Plur":
                ev.append(("pl", f"predicate nominal {p['text']}"))
            elif num == "Sing" and not coord:
                ev.append(("sg", f"predicate nominal {p['text']}"))
    kinds = {e[0] for e in ev}
    if len(kinds) == 1:
        return kinds.pop(), "; ".join(e[1] for e in ev)
    if len(kinds) > 1:
        return None, "conflicting evidence: " + "; ".join(e[1] for e in ev)
    return None, "no evidence"


def _pluralise_you(lu):
    """prpers ... <p2><mf><sp|sg> -> <pl> on the p2 readings; other readings of the form
    (you<prn><pers>..., You<np>, your<det><pos><sp>) are dropped so the tagger cannot fall
    back to them (never the last reading)."""
    fields = SLASH.split(lu)
    keep = [re.sub(r"<p2><mf><(?:sp|sg)>", "<p2><mf><pl>", r) for r in fields[1:] if _you_reading(r)]
    if not keep:
        return lu
    return "/".join([fields[0]] + keep)


def eng_you(ctx):
    lus, words, lu_at, chains = ctx["lus"], ctx["words"], ctx["lu_at"], ctx["chains"]
    yous = [w for w in words if w["text"].lower() in YOU_FORMS and w["i"] in lu_at
            and any(_you_reading(r) for r in SLASH.split(lus[lu_at[w["i"]]])[1:])]
    if not yous:
        return
    verdict = {w["i"]: _you_evidence(w, words) for w in yous}
    # spread along a coreference chain when its mentions do not disagree
    for c in chains:
        ids = [m["head"] for m in c if m["head"] in verdict]
        found = {verdict[i][0] for i in ids if verdict[i][0]}
        if len(found) == 1:
            v = found.pop()
            src = next(verdict[i][1] for i in ids if verdict[i][0] == v)
            for i in ids:
                if verdict[i][0] is None and not verdict[i][1].startswith("conflicting"):
                    verdict[i] = (v, f"coreference chain: {src}")
    for w in yous:
        v, why = verdict[w["i"]]
        k = lu_at[w["i"]]
        if v == "pl":
            lus[k] = _pluralise_you(lus[k])
            trace(w["text"], "uyu", why)
        else:
            trace(w["text"], "keep (yu)", why)


def plugin_parse(ctx):
    eng_questions(ctx)
    eng_you(ctx)
