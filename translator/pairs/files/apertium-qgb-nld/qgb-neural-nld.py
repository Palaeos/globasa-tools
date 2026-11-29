"""Dutch plugin of the shared qgb-neural.py, executed in its namespace (helpers: SLASH, TOKEN,
SUPERBLANK, feats, reading_info, trace, HERE). Run by the mode as `qgb-neural.py nld parse` and
`qgb-neural.py nld coref` (both after cg-proc, before the tagger). Parse: stanza nl
(UD Alpino/LassySmall); coreference: the German coref model run zero-shot on the Dutch words
(no Dutch coref model exists).

  coref     the shared stage, with the Dutch lemmas below: hij/zij/ze/hem/het/hen/ie are all
            prpers<prn>...<p3> in apertium-nld, the possessives zijn/haar/hun. Dutch refers to
            de-word THINGS with hij/hem/zij/haar (Ik heb een tafel gekocht. Hij is erg mooi.):
            a chain whose nouns are all Globasa to -> <crfnt> (rtx: to/oto/tosu), all te ->
            <crfut>; a possessive coreferent with its clause subject -> <ref> (bidix: sesu).
  particles separable verbs (stanza compound:prt): the particle is joined to its verb when
            the joined lemma is in the pair's (trimmed) analyser = the bidix, and the particle
            unit is dropped: Ze belt haar moeder op -> opbellen (telifon). The verb's readings
            come from the pair's analyser, or for a verb it lacks (belt: bellen has no
            translation of its own) from the untrimmed analyser, with the lemma replaced.
            germanic-v2-reorder.py joins only a clause-final particle of a known verb; this
            covers the rest (unknown base verb, particle before a prepositional phrase).
  relatives dat/die heading a relative clause (PronType=Rel, the clause's verb an acl:relcl
            of the noun before it): keep only the relative readings (dat<cnjsub> is the
            conjunction ki), and mark the clause span with [RELB] (blank before the pronoun)
            and [RELE] (blank after the clause) for germanic-v2-reorder.py, which reorders the
            span as a relative clause (hu ... da) and the rest as the main clause:
            Het boek dat ik las is lang -> Kitabu hu mi le doxo da sen gao.
            Only when no comma precedes the pronoun (the reorder already splits at commas).
            The clause's verb keeps only its verb readings (staat<n> vs staan<vblex>).
  ze/zij    singular (te) or plural (ete) from the number of the finite verb, when the parse
            and the Apertium verb readings agree (Ze belt haar moeder op -> Te ...).
  homographs haar/zijn/hun/jullie: possessive, personal pronoun or verb from the parse.
  kam       tag questions (..., toch?) get no kam."""

PRONOUNS["nld"] = {"prpers"}
POSSESSIVES["nld"] = {"zijn", "haar", "hun"}


def _lt(binary, words):
    """surface -> list of readings, from lt-proc on one word per line."""
    import subprocess
    words = sorted(set(words))
    if not words:
        return {}
    out = subprocess.run(["lt-proc", os.path.join(HERE, binary)],
                         input="".join(w + "\n" for w in words), capture_output=True, text=True).stdout
    found = TOKEN.findall(out)
    return {w: [r for r in SLASH.split(lu)[1:] if r and r[0] not in "*@#"] for w, lu in zip(words, found)}


def _verb_readings(readings):
    return [r for r in readings if not reading_info(r)[2] and reading_info(r)[1][:1] == ["vblex"]
            and "<compound" not in r]


def _drop_lu(blanks, lus, k):
    """Remove unit k; its blank keeps only its superblanks, the following blank its spacing."""
    keep = "".join(SUPERBLANK.findall(blanks[k]))
    blanks[k + 1] = keep + blanks[k + 1]
    del blanks[k]
    del lus[k]


def nld_particles(ctx, drops):
    lus, words, lu_at = ctx["lus"], ctx["words"], ctx["lu_at"]
    pairs = []
    for p in words:
        if p["deprel"] != "compound:prt" or p["head"] < 0 or p["i"] not in lu_at:
            continue
        v = words[p["head"]]
        if v["upos"] not in ("VERB", "AUX") or v["i"] not in lu_at or v["i"] > p["i"]:
            continue
        pairs.append((p, v))
    if not pairs:
        return
    surfaces = [unescape(SLASH.split(lus[lu_at[v["i"]]], 1)[0]) for _, v in pairs]
    untrimmed = _lt("nld-qgb.automorf-untrimmed.bin", [s.lower() for s in surfaces])
    cands = {}
    for (p, v), surf in zip(pairs, surfaces):
        k = lu_at[v["i"]]
        own = _verb_readings(SLASH.split(lus[k])[1:])
        src = "analyser"
        if not own:
            own, src = _verb_readings(untrimmed.get(surf.lower(), [])), "untrimmed analyser"
        prt = p["text"].lower()
        cands[(p["i"], v["i"])] = (own, src, prt)
    joined = {prt + reading_info(r)[0].lower() for own, _, prt in cands.values() for r in own}
    known = _lt("nld-qgb.automorf.bin", joined)
    for (p, v) in pairs:
        own, src, prt = cands[(p["i"], v["i"])]
        k, pk = lu_at[v["i"]], lu_at[p["i"]]
        new = []
        for r in own:
            lemma = reading_info(r)[0]
            j = prt + lemma.lower()
            if any(reading_info(x)[0] == j and reading_info(x)[1][:1] == ["vblex"] for x in known.get(j, [])):
                new.append(j + r[len(lemma):])
        surface = SLASH.split(lus[k], 1)[0]
        if not new:
            trace(f"{surface} … {p['text']}", "keep", f"compound:prt: no joined verb {prt}+"
                  f"{'/'.join(sorted({reading_info(r)[0] for r in own})) or v['lemma']} in the bidix ({src})")
            continue
        lus[k] = "/".join([surface] + sorted(set(new), key=new.index))
        drops.append(pk)
        trace(f"{surface} … {p['text']}", reading_info(new[0])[0], f"compound:prt, verb from the {src}")


REL_FORMS = {"die", "dat"}
VERB_TAGS = {"vblex", "vbser", "vbhaver", "vbmod", "vaux"}


def _subtree_end(w, words):
    """Index of the last word in w's subtree (contiguous for a Dutch relative clause)."""
    kids = {}
    for x in words:
        kids.setdefault(x["head"], []).append(x["i"])
    last, todo = w["i"], [w["i"]]
    while todo:
        i = todo.pop()
        last = max(last, i)
        todo += kids.get(i, [])
    return last


def nld_relatives(ctx):
    blanks, lus, words, lu_at = ctx["blanks"], ctx["lus"], ctx["words"], ctx["lu_at"]
    spans = []
    for w in words:
        if w["text"].lower() not in REL_FORMS or "Rel" not in feats(w).get("PronType", "") or w["head"] < 0:
            continue
        v = words[w["head"]]
        k = lu_at.get(w["i"])
        if v["deprel"] != "acl:relcl" or k is None or v["head"] < 0:
            continue
        noun = words[v["head"]]
        fields = SLASH.split(lus[k])
        rel = [r for r in fields[1:] if reading_info(r)[1][:1] == ["rel"]]
        # dat: the analyser's die<rel><nt><sg> is the relative pronoun (dat<rel><an> is wat-like)
        if w["text"].lower() == "dat":
            rel = [r for r in rel if reading_info(r)[0].lower() == "die"] or rel
        if not rel:
            trace(fields[0], "keep", "relative pronoun: no rel reading in the analyser")
            continue
        if rel != fields[1:]:
            lus[k] = "/".join([fields[0]] + rel)
        trace(fields[0], "rel", f"PronType=Rel, acl:relcl {v['text']} of {noun['text']}")
        # the clause's verb: the parse says VERB/AUX; keep only the analyser's verb readings
        # (De man die daar staat: staat<n> "state" vs staan<vblex>), else the reorder finds
        # no finite verb in the clause
        kv = lu_at.get(v["i"])
        if kv is not None and v["upos"] in ("VERB", "AUX"):
            vf = SLASH.split(lus[kv])
            verbs = [r for r in vf[1:] if reading_info(r)[1][:1] and reading_info(r)[1][0] in VERB_TAGS]
            if verbs and len(verbs) < len(vf) - 1:
                lus[kv] = "/".join([vf[0]] + verbs)
                trace(vf[0], "verb", f"acl:relcl verb ({v['upos']}) of relative {fields[0]}")
        # the clause span for the reorder: noun right before the pronoun, no comma
        if w["i"] == 0 or words[w["i"] - 1]["i"] != noun["i"] or w["i"] - 1 not in lu_at:
            trace(fields[0], "no span", f"pronoun not right after its noun {noun['text']}")
            continue
        end = _subtree_end(v, words)
        while end > w["i"] and words[end]["upos"] == "PUNCT":
            end -= 1
        ke = lu_at.get(end)
        if ke is None or ke + 1 >= len(lus) or ke < k:
            continue
        if any(s <= k <= e or s <= ke <= e for s, e in spans):
            trace(fields[0], "no span", "nested relative clause")
            continue
        spans.append((k, ke))
    for k, ke in spans:
        blanks[k] = blanks[k] + "[RELB]"
        blanks[ke + 1] = "[RELE]" + blanks[ke + 1]


# ── ze / zij: singular she or plural they, from the verb's number ─────────────
# apertium-nld: ze = prpers<prn><subj><p3><f><sg> / <mf><pl> (+ object pl), zij the same; the
# tagger often picks the plural (Ze belt haar moeder op -> Ete ...). A subject ze/zij whose
# finite verb is singular in the parse (Number=Sing) AND in every Apertium verb reading keeps
# only the singular readings; plural in both keeps only the plural ones.

def _verb_numbers(lu):
    """sg/pl of the unit's 3rd-person indicative verb readings (imperative, p1, p2 ignored)."""
    out = set()
    for r in SLASH.split(lu)[1:]:
        tags = reading_info(r)[1]
        if tags[:1] and tags[0] in VERB_TAGS and "imp" not in tags and not {"p1", "p2"} & set(tags):
            out |= {t for t in tags if t in ("sg", "pl")}
    return out


def nld_ze_number(ctx):
    lus, words, lu_at = ctx["lus"], ctx["words"], ctx["lu_at"]
    for w in words:
        if w["text"].lower() not in ("ze", "zij") or not w["deprel"].startswith("nsubj") or w["head"] < 0:
            continue
        k = lu_at.get(w["i"])
        if k is None:
            continue
        h = words[w["head"]]
        fin = [x for x in [h] + [y for y in words if y["head"] == h["i"] and y["deprel"] in ("aux", "cop", "aux:pass")]
               if x["upos"] in ("VERB", "AUX") and feats(x).get("VerbForm") == "Fin" and x["i"] in lu_at]
        if len(fin) != 1:
            continue
        num = {"Sing": "sg", "Plur": "pl"}.get(feats(fin[0]).get("Number"))
        if not num or _verb_numbers(lus[lu_at[fin[0]["i"]]]) != {num}:
            continue
        fields = SLASH.split(lus[k])
        keep = [r for r in fields[1:] if num in reading_info(r)[1]]
        if keep and len(keep) < len(fields) - 1:
            lus[k] = "/".join([fields[0]] + keep)
            trace(fields[0], "te" if num == "sg" else "ete", f"subject of {fin[0]['text']} (Number={feats(fin[0])['Number']}, Apertium {num})")


# ── possessive / pronoun homographs (haar, zijn, hun, jullie) ─────────────────
# apertium-nld: haar = hair<n> / her<det><pos> / her<prn>; zijn = be<vbser> / his<det><pos>;
# hun = their<det><pos> / them<prn>. The tagger's choice decides tesu vs te vs a noun (Ik vond
# haar mooi -> "belo"), and the coref stage needs the right kind. The parse decides: Poss=Yes
# keeps the possessive readings, a personal PRON the prpers readings, a VERB/AUX the verb
# readings. The trimmed analyser has no possessive jullie: Poss=Yes retags it as the synthetic
# JULLIE<det><pos> (curated bidix: uyusu; apertium-nld's jullie<det><pos> in the bidix would
# let the tagger read every subject jullie as uyusu).
POSS_FORMS = {"haar", "zijn", "hun", "jullie"}


def nld_homographs(ctx):
    lus, words, lu_at = ctx["lus"], ctx["words"], ctx["lu_at"]
    for w in words:
        low = w["text"].lower()
        k = lu_at.get(w["i"])
        if low not in POSS_FORMS or k is None:
            continue
        fields = SLASH.split(lus[k])
        f = feats(w)
        if w["upos"] in ("PRON", "DET") and f.get("Poss") == "Yes":
            keep, what = [r for r in fields[1:] if reading_info(r)[1][:2] == ["det", "pos"]], "possessive"
            if not keep and low == "jullie" and any(reading_info(r)[0].lower() == "prpers" for r in fields[1:]):
                # synthetic unit (never produced by the analyser) -> bidix uyusu
                lus[k] = fields[0] + "/JULLIE<det><pos><mfn><sp>"
                trace(fields[0], "possessive", "Poss=Yes (retagged JULLIE: the trimmed analyser has no possessive jullie)")
                continue
        elif w["upos"] == "PRON" and "Prs" in f.get("PronType", ""):
            keep, what = [r for r in fields[1:] if reading_info(r)[0].lower() == "prpers"], "personal pronoun"
        elif w["upos"] in ("VERB", "AUX"):
            keep, what = [r for r in fields[1:] if reading_info(r)[1][:1] and reading_info(r)[1][0] in VERB_TAGS], "verb"
        else:
            continue
        if keep and len(keep) < len(fields) - 1:
            lus[k] = "/".join([fields[0]] + keep)
            trace(fields[0], what, f"parse {w['upos']} {w['feats']}")


# ── yes/no questions: Dutch checks after the shared stage ──────────────────────
# (The shared stage already puts [KAM] after a vocative: Meneer is parataxis; the reorder keeps
# it at the clause start.) A tag question (Jij komt ook, toch? / ..., hè? / ..., niet?):
# the statement is asserted, the tag asks -> [NOKAM] (as in the French plugin).
TAGQ = {"toch", "hè", "he", "niet", "ja", "oké", "ok", "nee", "hoor"}


def nld_questions(ctx):
    blanks, words, lu_at = ctx["blanks"], ctx["words"], ctx["lu_at"]
    by_sent = {}
    for w in words:
        by_sent.setdefault(w["sent"], []).append(w)
    for sent in by_sent.values():
        marked = next((lu_at[w["i"]] for w in sent if w["i"] in lu_at and "[KAM]" in blanks[lu_at[w["i"]]]), None)
        if marked is None:
            continue
        toks = [w for w in sent if w["upos"] != "PUNCT"]
        if len(toks) >= 2 and toks[-1]["text"].lower() in TAGQ and toks[-1]["deprel"] in ("parataxis", "advmod", "discourse") \
                and any(w["text"] == "," and w["i"] == toks[-1]["i"] - 1 for w in sent):
            blanks[marked] = blanks[marked].replace("[KAM]", "[NOKAM]")
            trace(" ".join(w["text"] for w in sent)[:80], "no kam", f"tag question (..., {toks[-1]['text']}?)")


def plugin_parse(ctx):
    nld_questions(ctx)
    nld_homographs(ctx)
    nld_relatives(ctx)
    drops = []
    nld_particles(ctx, drops)          # before ze/zij: an unknown verb gets its readings here
    nld_ze_number(ctx)
    for k in sorted(set(drops), reverse=True):
        _drop_lu(ctx["blanks"], ctx["lus"], k)
