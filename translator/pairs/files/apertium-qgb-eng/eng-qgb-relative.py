"""After the bidix (lt-proc -b): English relative clauses -> Globasa hu ... da.

The gold (Thirty Short Stories, Tell-Tale Heart, UDHR) uses the resumptive da:
  subject relative  "shadows that scare him"        -> saye hu da fobi te
  object relative   "music that only the house could hear" -> musika hu sol baytu abil na ore da
  pied-piped prep.  "a world in which human beings shall enjoy" -> globa hu in da insan xa befuraha

The rtx cannot do this reliably: rtx-proc's branch filter drops a REL chunk as soon as more
words follow the clause, even when the REL rule outweighs the alternative. The tagger CG
(apertium-qgb-eng.eng-qgb.rlx) has already decided which "that"s are relative pronouns, so the
rewrite here is deterministic:

  rel pronoun (that/which/who/whom <prn><rel>)     -> ^that<cnjsub><rel>/hu<cnjsub>$
  followed (after adverbs) by a verb               -> hu da ...          (subject relative)
  otherwise: skip the subject up to the first verb,
  then the verb chain (modals, not, to + infinitive) -> hu S V da          (object relative)
  a preposition before the pronoun                -> hu pr da S V

When no verb is found before the clause ends, only hu is written (fallback: no gap found)."""
import re
import sys

TOKEN = re.compile(r"\^((?:[^$\\]|\\.)*)\$")

VERB_TAGS = ("<vblex>", "<vbser>", "<vbmod>", "<vbhaver>", "<vbdo>")
CLAUSE_END = ("<sent>", "<cm>", "<cnjcoo>", "<cnjsub>", "<cnjadv>", "<lpar>", "<rpar>",
              "<lquot>", "<rquot>")
DA = "da<prn>/da<prn>"


def source(tok):
    return tok.split("/", 1)[0]


def tags(tok):
    return source(tok)[source(tok).find("<"):] if "<" in source(tok) else ""


def is_verb(tok):
    t = tags(tok)
    return any(t.startswith(v) for v in VERB_TAGS)


def is_adv(tok):
    return tags(tok).startswith("<adv>")


def is_end(tok):
    t = tags(tok)
    return tok.startswith("*") or any(t.startswith(c) for c in CLAUSE_END) or "<prn><rel>" in t


def is_rel(tok):
    return "<prn><rel>" in tags(tok)


AUX_LEMMAS = {"be", "have", "do", "will", "shall", "can", "could", "may", "might", "must",
              "would", "should", "get"}


def is_aux(tok):
    t = tags(tok)
    if t.startswith(("<vbmod>", "<vbhaver>", "<vbdo>")):
        return True
    return is_verb(tok) and source(tok).split("<", 1)[0].lower() in AUX_LEMMAS


def verb_chain_end(toks, i):
    """toks[i] is the first verb; return the index after the verb chain: auxiliaries and
    adverbs up to the main verb, plus "to" + infinitive after it ("want to see")."""
    n = len(toks)
    while i < n:
        t = toks[i]
        if is_adv(t) and i + 1 < n and is_verb(toks[i + 1]):
            i += 1
        elif is_aux(t) and i + 1 < n and (is_verb(toks[i + 1]) or is_adv(toks[i + 1])):
            i += 1
        elif is_verb(t):
            i += 1
            if (i + 1 < n and source(toks[i]).startswith("to<pr>") and is_verb(toks[i + 1])):
                i += 1
                continue
            break
        else:
            break
    return i


def rewrite(toks, pre):
    """toks: token contents; pre: the blank before each token. Returns (token, blank) pairs;
    inserted tokens get a single space before them, moved tokens keep their own blank."""
    out = []
    i = 0
    n = len(toks)
    while i < n:
        tok = toks[i]
        if not is_rel(tok):
            out.append((tok, pre[i]))
            i += 1
            continue
        prep = None
        if out and tags(out[-1][0]).startswith("<pr>"):
            prep = out.pop()
        lemma = source(tok).split("<", 1)[0]
        out.append((f"{lemma}<cnjsub><rel>/hu<cnjsub>", prep[1] if prep else pre[i]))
        j = i + 1
        k = j
        while k < n and is_adv(toks[k]):
            k += 1
        if prep is not None:                # gold: globa hu in da insan xa befuraha ...
            out.append((prep[0], " "))
            out.append((DA, " "))
            i = j
            continue
        if k < n and is_verb(toks[k]):
            out.append((DA, " "))           # subject relative: hu da V
            i = j
            continue
        # object relative: find the clause's verb, then put da after its chain
        v = j
        while v < n and v - j < 8 and not is_verb(toks[v]) and not is_end(toks[v]):
            v += 1
        if v < n and is_verb(toks[v]):
            e = verb_chain_end(toks, v)
            out.extend(zip(toks[j:e], pre[j:e]))
            out.append((DA, " "))
            i = e
        else:                               # (fallback: no gap found) keep hu only
            i = j
    return out


def process(line):
    parts = TOKEN.split(line)
    blanks = parts[0::2]                    # blank before token k is blanks[k]; last = trailing
    toks = parts[1::2]
    if not any(is_rel(t) for t in toks):
        return line
    res = []
    for tok, blank in rewrite(toks, blanks[:-1]):
        res.append(blank + "^" + tok + "$")
    return "".join(res) + blanks[-1]


def main():
    for line in sys.stdin:
        sys.stdout.write(process(line))
        sys.stdout.flush()


main()
