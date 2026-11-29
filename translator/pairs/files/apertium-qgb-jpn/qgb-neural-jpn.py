# Japanese plugin for qgb-neural.py (exec'd in its namespace; see the end of qgb-neural.py).
#
# There is no Japanese NLP service: the analysis that stage_focus / stage_manfem need is built
# from the stream after anaphora_resolve.py, whose tags carry it:
#   mentions   names (<pn>), nouns, third-person pronouns (overt 彼/彼女/あいつ..., and the
#              zero ∅ placeholders, which carry the implied pronoun)
#   chains     <coref:LEMMA> names the antecedent by lemma: the mention links to the nearest
#              earlier mention with that lemma (so a chain of 彼 ... 彼 ends at its name); names
#              and nouns repeated by lemma are one referent
#   subjects   +は<tpc>, +って<tpc>, +が<nom>, and zero <nom>
#   clauses    each subject/argument belongs to the next predicate; the sentence's last
#              predicate is the main clause; は marks the main clause's topic (Japanese は is
#              not used inside subordinate clauses)
# Deixis (the user, 2026-11-23): in narration hinte/dente follow focus; where the source points
# - ko-/so-/a- person forms in dialogue (この人, この方, こいつ / その人, あの人, そいつ, あいつ)
# - they are hinte / dente as demonstratives (<dxs>), and the focus stage leaves them alone.
# (Narration その人/あの人 are anaphoric: the focus rules decide.)

FOCUS_PRONOUNS["jpn"] = {"彼", "彼女", "あいつ", "そいつ", "こいつ", "それ", "それら"}
KO_PERSON = {"こいつ", "こやつ"}
SO_A_PERSON = {"そいつ", "あいつ", "そやつ", "あやつ"}
KO_DET, SO_A_DET = {"この"}, {"その", "あの"}
PERSON_HEADS = {"人", "方", "人たち", "方々"}
ZERO_PARTICLE = {"nom": "が<nom>", "acc": "を<acc>", "dat": "に<dat>"}


def _parts(reading):
    """(word part, particle part or '') of a jpn reading: 彼女<prn>...+は<tpc>."""
    m = re.search(r"(?<!\\)\+", reading)
    return (reading, "") if not m else (reading[:m.start()], reading[m.start() + 1:])


def _deixis(blanks, lus):
    """Dialogue ko-/so-/a- person forms -> <hin>/<den> demonstrative pronouns (<dxs>)."""
    reg = registers(blanks, lus)
    k = len(lus) - 1
    while k >= 0:
        fields = SLASH.split(lus[k])
        word, particle = _parts(fields[1]) if len(fields) > 1 else ("", "")
        lemma = word.split("<", 1)[0]
        if reg[k] == "dial" and lemma in KO_PERSON | SO_A_PERSON and any("<prn>" in x for x in fields[1:]):
            tag = "hin" if lemma in KO_PERSON else "den"
            lus[k] = "/".join([fields[0]] + [put_tag(put_tag(r, tag), "dxs") for r in fields[1:]])
            trace(fields[0], tag + "te (deixis)", "dialogue demonstrative person form")
        elif (reg[k] == "dial" and k > 0 and lemma in PERSON_HEADS and "<n>" in word):
            prev = SLASH.split(lus[k - 1])
            plemma = prev[1].split("<", 1)[0] if len(prev) > 1 else ""
            if plemma in KO_DET | SO_A_DET and "<det>" in prev[1]:
                tag = "hin" if plemma in KO_DET else "den"
                num = "pl" if lemma in ("人たち", "方々") else "sg"
                pron = f"彼<prn><pers><p3><mf><{num}><{tag}><dxs>" + (f"+{particle}" if particle else "")
                lus[k - 1:k + 1] = [f"{prev[0]}{fields[0]}/{pron}"]
                del blanks[k]
                trace(prev[0] + fields[0], tag + "te (deixis)", "dialogue demonstrative + person noun")
                k -= 1
        k -= 1


def plugin_analyze(blanks, lus):
    _deixis(blanks, lus)
    words, mentions = [], []
    sent = 0
    for k, lu in enumerate(lus):
        fields = SLASH.split(lu)
        r = fields[1] if len(fields) > 1 else ""
        word, particle = _parts(r)
        lemma, tags, _ = reading_info(word)
        tagset = set(tags)
        if "prn" in tagset:
            upos = "PRON"
        elif "pn" in tagset or "np" in tagset:
            upos = "PROPN"
        elif "v" in tagset or "vblex" in tagset or "cop" in tagset or "adj" in tagset:
            upos = "VERB"
        elif "n" in tagset:
            upos = "NOUN"
        elif "det" in tagset:
            upos = "DET"
        elif "sent" in tagset or "punct" in tagset or "cm" in tagset or "lquot" in tagset or "rquot" in tagset:
            upos = "PUNCT"
        else:
            upos = "X"
        ptags = set(TAG.findall(particle))
        subj = bool(ptags & {"tpc", "nom"}) or ("zero" in tagset and "nom" in tagset)
        coref = next((t[6:] for t in tags if t.startswith("coref:")), None)
        words.append({"i": k, "sent": sent, "start": 0, "end": 0, "text": unescape(fields[0]),
                      "lemma": lemma, "upos": upos, "head": -1, "deprel": "dep",
                      "feats": "Number=Plur" if "pl" in tagset else "",
                      "_subj": subj, "_tpc": "tpc" in ptags, "_gen": "gen" in ptags,
                      "_acc": "acc" in ptags, "_coref": coref, "_pred": "cop" in tagset})
        if "sent" in tagset:
            sent += 1
    # clauses: every word attaches to the next predicate; the sentence's last predicate is the root
    by_sent = {}
    for w in words:
        by_sent.setdefault(w["sent"], []).append(w)
    for ws in by_sent.values():
        preds = [w for w in ws if w["upos"] == "VERB" or w["_pred"]]
        root = preds[-1] if preds else next((w for w in reversed(ws) if w["upos"] != "PUNCT"), ws[-1])
        root["deprel"], root["head"] = "root", -1
        for w in ws:
            if w is root:
                continue
            nxt = next((p for p in preds if p["i"] > w["i"]), root)
            if w in preds:
                w["deprel"], w["head"] = "advcl", root["i"]
                continue
            if w["_subj"]:
                # は is the main clause's topic; が and zero subjects belong to their predicate
                w["head"] = root["i"] if w["_tpc"] else nxt["i"]
                w["deprel"] = "nsubj"
            else:
                w["head"] = nxt["i"]
                w["deprel"] = "nmod:poss" if w["_gen"] else "obj" if w["_acc"] else "obl"
    # chains: <coref:LEMMA> -> nearest earlier mention with that lemma; names/nouns by lemma
    entity, chains = {}, []
    seen = []                                     # (word, entity) in order
    for w in words:
        if w["upos"] not in ("PRON", "PROPN", "NOUN"):
            continue
        if w["upos"] == "PRON" and not w["_coref"] and w["lemma"] not in FOCUS_PRONOUNS["jpn"]:
            continue
        key = w["_coref"] if w["_coref"] else w["lemma"]
        prev = next((e for x, e in reversed(seen) if x["lemma"] == key), None)
        if prev is None:
            prev = len(chains)
            chains.append([])
        chains[prev].append({"start": w["i"], "end": w["i"] + 1, "head": w["i"]})
        entity[w["i"]] = prev
        seen.append((w, prev))
    for w in words:
        for key in [k for k in w if k.startswith("_")]:
            del w[key]
    return {"words": words, "coref": chains, "entities": []}, {w["i"]: w["i"] for w in words}


def replacement_lus(repl, pronoun_lu):
    """A noun replacing a pronoun takes the pronoun's particle (a zero's case particle)."""
    fields = SLASH.split(pronoun_lu)
    pron = fields[1] if len(fields) > 1 else ""
    _, particle = _parts(pron)
    if not particle:
        case = next((c for c in ("nom", "acc", "dat") if f"<{c}>" in pron), None)
        particle = ZERO_PARTICLE.get(case, "")
    head = SLASH.split(repl[-1])
    noun = re.sub(r"<coref:[^>]*>", "", _parts(head[1])[0])      # keeps <gsx>/<gnx>
    return [f"{fields[0]}/{noun}" + (f"+{particle}" if particle else "")]
