"""After the rtx (qgb->deu/nld): Globasa order -> the German/Dutch verb bracket.

Usage (in modes.xml, right after rtx-proc): python3 -I germanic-qgb-order.py deu|nld
The same file lives in apertium-qgb-deu and apertium-qgb-nld; keep the two copies identical.
The reverse of germanic-v2-reorder.py (deu/nld->qgb), which closes the bracket so that the rtx
sees Globasa's SVO order with the verbs together: here the rtx writes the verbs together, in
Globasa order and already inflected, and this step opens the bracket.

The rtx marks what may move with the tag <vmove>: the infinitive or participle of the verb group
(werden/zullen/a modal + infinitive) and the verbal negation (nicht/niet). Per clause:
  - main clause: the <vmove> units go to the clause end, the negation first
    (ich werde nicht sehen den Hund -> ich werde den Hund nicht sehen) [GG, DG: verb bracket];
    after a fronted adverb the finite verb comes before the subject (heute ich esse -> heute esse
    ich) [V2];
  - subordinate clause (after dass/ob/weil/... or an embedded wh-word): the finite verb goes to
    the very end, after the <vmove> units (dass du mich sehen wirst) [GG: verb-final].
Clauses end at sentence punctuation, commas and the start of a subordinate clause. The <vmove>
tags are removed. Conservative: a clause without a finite verb, or with a shape this step does not
know, keeps its order.

References: [GG] Wikipedia "German grammar" (word order, verb bracket); [DG] Wikipedia "Dutch
grammar" (word order, verb clusters); [V2] Wikipedia "V2 word order".
"""
import re
import sys

LANG = sys.argv[1] if len(sys.argv) > 1 else "deu"
UNIT = re.compile(r"\^((?:\\.|[^$\\])*)\$")
FINITE = {"deu": ("pri", "pii", "pis", "prs", "imp"), "nld": ("pres", "past", "imp")}[LANG]
VERBS = ("vblex", "vbser", "vbmod", "vaux", "vbhaver")
SUBORDINATORS = {"deu": {"dass", "ob", "weil", "wenn", "als", "obwohl", "damit", "bevor", "nachdem",
                         "bis", "während", "falls", "sodass"},
                 "nld": {"dat", "of", "omdat", "als", "wanneer", "toen", "terwijl", "voordat", "nadat",
                         "hoewel", "zodat", "indien"}}[LANG]


def tags(u):
    return re.findall(r"<([^>]+)>", u)


def lemma(u):
    return u.split("<", 1)[0]


def is_finite(u):
    t = tags(u)
    return bool(t) and t[0] in VERBS and any(x in FINITE for x in t[1:]) and "vmove" not in t


def is_boundary(u):
    t = tags(u)
    return "sent" in t or "cm" in t


def starts_subclause(u, rest=()):
    """u starts a subordinate clause; rest: the units after it up to the clause end. Dutch "of" is
    <cnjcoo> (or / whether): a subordinator when its clause ends in a finite verb (of jij mij bemint)."""
    t = tags(u)
    if t[:1] == ["cnjcoo"] and lemma(u) == "of" and LANG == "nld":
        return bool(rest) and is_finite(rest[-1])
    return ((t[:1] == ["cnjsub"] and lemma(u) in SUBORDINATORS)
            or ("itg" in t and t[0] in ("prn", "adv", "rel")))


def reorder(units, sub):
    """units: [(blank_before, unit)] of one clause; returns the reordered list."""
    fin = next((k for k, (_, u) in enumerate(units) if is_finite(u)), None)
    if fin is None:
        return units
    moving = [x for k, x in enumerate(units) if k > fin and "vmove" in tags(x[1])]
    if sub:
        finite = units[fin]
        rest = [x for k, x in enumerate(units) if k != fin and x not in moving]
        neg = [x for x in moving if tags(x[1])[0] == "adv"]
        nonfin = [x for x in moving if tags(x[1])[0] != "adv"]
        return rest + neg + nonfin + [(finite[0] or " ", finite[1])]
    out = [x for x in units if x not in moving]
    neg = [x for x in moving if tags(x[1])[0] == "adv"]
    nonfin = [x for x in moving if tags(x[1])[0] != "adv"]
    out = out + [(b or " ", u) for b, u in neg + nonfin]
    # V2 after a fronted adverb or prepositional phrase: X + subject + finite verb -> X + verb +
    # subject (heute ich esse -> heute esse ich; in der Nacht ich esse -> in der Nacht esse ich)
    first = 0
    if out and tags(out[0][1])[:1] == ["adv"] and "itg" not in tags(out[0][1]):
        first = 1
    elif out and tags(out[0][1])[:1] == ["pr"]:
        k = 1
        while k < len(out) and tags(out[k][1])[:1] in (["det"], ["adj"], ["num"]):
            k += 1
        if k < len(out) and tags(out[k][1])[:1] in (["n"], ["np"]):
            first = k + 1
    if (first and first + 1 < len(out) and tags(out[first][1])[:1] in (["prn"], ["n"], ["np"])
            and is_finite(out[first + 1][1])):
        out[first], out[first + 1] = (out[first][0], out[first + 1][1]), (out[first + 1][0], out[first][1])
    return out


def process(text):
    parts = UNIT.split(text)            # blank, unit, blank, unit, ..., blank
    blanks, units = parts[0::2], parts[1::2]
    out, clause, sub = [blanks[0]], [], False

    def flush():
        nonlocal clause
        if clause:
            for b, u in reorder(clause, sub):
                out.append(b)
                out.append("^" + u + "$")
        clause = []

    for k, u in enumerate(units):
        blank_before = "" if k == 0 else blanks[k]
        if k == 0:
            blank_before = ""
        if is_boundary(u):
            flush()
            out.append(blank_before)
            out.append("^" + u + "$")
            sub = False
            continue
        rest = []
        for v in units[k + 1:]:
            if is_boundary(v):
                break
            rest.append(v)
        if clause and starts_subclause(u, rest):
            flush()
            sub = True
            clause.append((blank_before, u))
            continue
        if not clause and starts_subclause(u, rest) and tags(u)[:1] in (["cnjsub"], ["cnjcoo"]):
            sub = True
        clause.append((blank_before, u))
    flush()
    out.append(blanks[-1] if len(blanks) > len(units) else "")
    return re.sub(r"<vmove>", "", "".join(out))


def main():
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    data = sys.stdin.read()
    sys.stdout.write("\0".join(process(t) for t in data.split("\0")))


main()
