"""Long inputs for the per-language NLP services (qgb-nlp-service.py, eng-nlp-service.py,
fra-nlp-service.py): analysed in pieces so memory stays bounded, with overlapping context so
coreference chains continue across the cuts.

Each piece after the first is analysed together with the last sentences of the previous one
(up to OVERLAP_SENTS sentences / OVERLAP_CHARS characters). Words in that overlap are already
in the output; a chain of the new piece that contains an overlap mention joins the chain that
mention belongs to (the model's own decision on the same words, not a name heuristic), so a
character introduced in piece 1 and referred to as "he" in piece 2 stays one chain.

    analyze_long(text, analyze_piece, max_chars=4000, overlap=True,
                 char_lists=("entities",), word_lists=())
analyze_piece(text) -> {"words": [{"i", "sent", "start", "end", "head", ...}],
                        "coref": [[{"start", "end", "head", "zero"?}, ...]], other lists}
char_lists: result lists whose items carry character offsets (start/end, start_char/end_char);
word_lists: lists whose items carry word indices (start/end) and maybe start_char/end_char.
"""
import re

SPLIT = re.compile(r"(?<=\n\n)|(?<=[.!?…»”\"])\s+(?=[A-ZÀ-ÝŒ¿¡«“\"(—–-])")
OVERLAP_SENTS = 3
OVERLAP_CHARS = 1200


def chunks(text, max_chars, split=SPLIT):
    """[(start, end)] pieces of at most max_chars, cut at paragraph breaks, else sentence ends."""
    if len(text) <= max_chars:
        return [(0, len(text))]
    cuts, start, last = [], 0, 0
    for b in [m.end() for m in split.finditer(text)] + [len(text)]:
        if b - start > max_chars and last > start:
            cuts.append((start, last))
            start = last
        last = b
    cuts.append((start, len(text)))
    return [(a, b) for a, b in cuts if text[a:b].strip()]


def analyze_long(text, analyze_piece, max_chars=4000, overlap=True, char_lists=("entities",),
                 word_lists=(), split=SPLIT):
    pieces = chunks(text, max_chars, split)
    if len(pieces) == 1:
        return analyze_piece(text)
    out = {"words": [], "coref": []}
    for key in tuple(char_lists) + tuple(word_lists):
        out[key] = []
    by_start = {}                 # global char start -> global word index
    chain_of = {}                 # global head word -> output chain index
    sent_base = 0
    for n, (a, b) in enumerate(pieces):
        ctx = a
        if overlap and n and out["words"]:
            # the last sentences of what is already analysed (within OVERLAP_CHARS)
            sents = {}
            for w in out["words"]:
                sents.setdefault(w["sent"], w["start"])
            starts = [s for s in sorted(sents.values()) if s >= a - OVERLAP_CHARS]
            if starts:
                ctx = starts[-OVERLAP_SENTS] if len(starts) >= OVERLAP_SENTS else starts[0]
        part = analyze_piece(text[ctx:b])
        local = {}                # piece word index -> global index (None: unmatched overlap)
        new_sents = sorted({w["sent"] for w in part["words"] if w["start"] + ctx >= a})
        first_new = new_sents[0] if new_sents else 0
        base_i = len(out["words"])
        fresh = []
        for w in part["words"]:
            g = w["start"] + ctx
            if g < a:                                        # overlap: already in the output
                local[w["i"]] = by_start.get(g)
                continue
            local[w["i"]] = base_i + len(fresh)
            fresh.append(w)
        for w in fresh:
            w2 = dict(w)
            w2["i"] = local[w["i"]]
            w2["sent"] = sent_base + max(0, w["sent"] - first_new)
            w2["start"] = w["start"] + ctx
            w2["end"] = w["end"] + ctx
            h = local.get(w["head"]) if w["head"] >= 0 else None
            w2["head"] = h if h is not None else -1
            by_start.setdefault(w2["start"], w2["i"])
            out["words"].append(w2)
        for chain in part.get("coref", []):
            new, links = [], set()
            for m in chain:
                head = local.get(m["head"])
                in_new = m["head"] in local and head is not None and head >= base_i
                if "zero" in m:
                    if m["zero"][0] >= first_new and in_new:
                        z = dict(m)
                        z["zero"] = [sent_base + m["zero"][0] - first_new] + list(m["zero"][1:])
                        z["start"] = z["end"] = z["head"] = head
                        new.append(z)
                    continue
                if in_new:
                    s = local.get(m["start"])
                    e = local.get(m["end"] - 1)
                    new.append({"start": s if s is not None and s >= base_i else head,
                                "end": (e + 1) if e is not None else head + 1, "head": head})
                elif head is not None and head in chain_of:
                    links.add(chain_of[head])          # an overlap mention: continue its chain
            if not new:
                continue
            if links:
                target = min(links)
                for other in sorted(links - {target}):  # the new piece joins two old chains
                    for m in out["coref"][other] or []:
                        chain_of[m["head"]] = target
                    out["coref"][target].extend(out["coref"][other] or [])
                    out["coref"][other] = None
            else:
                target = len(out["coref"])
                out["coref"].append([])
            out["coref"][target].extend(new)
            for m in new:
                chain_of[m["head"]] = target
        for key in char_lists:
            for item in part.get(key, []):
                it = dict(item)
                for f in ("start", "end", "start_char", "end_char"):
                    if f in it:
                        it[f] += ctx
                if it.get("start", it.get("start_char", a)) >= a:
                    out[key].append(it)
        for key in word_lists:
            for item in part.get(key, []):
                s, e = local.get(item["start"]), local.get(item["end"] - 1)
                if s is None or s < base_i or e is None:
                    continue
                it = dict(item, start=s, end=e + 1)
                for f in ("start_char", "end_char"):
                    if f in it:
                        it[f] += ctx
                out[key].append(it)
        if out["words"]:
            sent_base = out["words"][-1]["sent"] + 1
    out["coref"] = [c for c in out["coref"] if c]
    return out
