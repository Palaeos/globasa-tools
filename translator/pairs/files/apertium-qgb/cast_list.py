"""Per-work translation supplements for the X->qgb pairs: the characters (who is who) and the
special terms of a work (Jedi, lightsaber, the Force), the source of truth for both.

    python3 cast_list.py suggest TEXT LANG > WORK.cast.tsv     (the pair's NLP service must run)

writes a draft from the text: name mentions grouped into characters by the names they share
in a coreference chain (Mr Satterthwaite / Satterthwaite), sex from titles (Mr/Mrs/Miss),
he/she (eng) and sex-specific nouns in the chain, number, and the mention count. Every inferred
value is marked "?" for the translator, who confirms or corrects the file; the pipeline reads
the edited file with AP_SETVAR=cast=PATH (qgb-neural.py: chain merge/split, sex for man-/fem-
and focusgender).

Format: TSV with a header row naming the columns (# lines are comments; a file without a
header is read as the first five columns, all characters):
  id           a short key
  kind         character (default) or term
  src_pos      terms: the source part of speech (n, adj, vblex, np ...; blank: any)
  aliases      characters: the names as they occur in the source text, | separated
  src_lemma    characters: source lemmas of the name parts, | separated (Alex | Portal);
               terms: the source lemma, words separated by spaces for a multiword term
               (Jedi; Jedi Knight; lightsaber)
  glb_lemma    the Globasa lemma wanted for each, aligned with src_lemma ("=" keeps the source
               form); the output then has exactly this form. Characters: qgb-neural.py focus
               (name parts), terms: qgb-neural.py manfem (after the bidix, keeping the word's
               part of speech for transfer); qgb-neural.py render prints it
  sex          natural sex: m / f / -
  number       sg / pl
  glb_class    Globasa class: te / to (blank: from the nouns and pronouns)
  glb_marking  man-/fem- forms for this character: auto (first mention / contrast rules),
               gendered (always mante/femte, Mansenyor ...), neutral (always te, Senyor)
  gram         grammatical gender per language, space separated: deu:nt fra:f spa:f nld:nt
               (das Mädchen ... es); pronouns are matched to characters by it or by sex
  note
"""
import json
import os
import re
import sys
import urllib.request
from collections import Counter, defaultdict

PORTS = {"eng": 8597, "fra": 8598, "spa": 8599, "deu": 8600, "nld": 8601}
TITLES = {"mr": "m", "mrs": "f", "miss": "f", "ms": "f", "sir": "m", "lady": "f", "lord": "m",
          "monsieur": "m", "madame": "f", "mademoiselle": "f", "m.": "m", "mme": "f", "mlle": "f",
          "señor": "m", "señora": "f", "señorita": "f", "don": "m", "doña": "f", "sr.": "m", "sra.": "f",
          "herr": "m", "frau": "f", "fräulein": "f", "meneer": "m", "mevrouw": "f", "juffrouw": "f"}
HE = {"he", "him", "his", "himself"}
SHE = {"she", "her", "hers", "herself"}


COLUMNS = ["id", "kind", "aliases", "src_lemma", "src_pos", "glb_lemma", "sex", "number",
           "glb_class", "glb_marking", "gram", "note"]
OLD_COLUMNS = ["id", "aliases", "sex", "number", "note"]


def _clean(v, allowed):
    v = v.strip()
    return v if v in allowed else None          # '?' suggestions and blanks count as unset


def load(path):
    """[{id, aliases, lemmas {src: qgb}, sex, number, cls, marking, gram {lang: g}}]"""
    out, cols = [], None
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            c = [x.strip() for x in line.rstrip("\n").split("\t")]
            if cols is None and c[0] == "id":
                cols = c                               # header row
                continue
            row = dict(zip(cols or OLD_COLUMNS, c + [""] * 10))
            src = [x.strip() for x in row.get("src_lemma", "").split("|") if x.strip()]
            qgb = [x.strip() for x in row.get("glb_lemma", "").split("|")]
            lemmas = {}
            for k, sl in enumerate(src):
                tl = qgb[k] if k < len(qgb) else ""
                if tl and tl not in ("=", "?") and not tl.endswith("?"):
                    lemmas[sl] = tl
            gram = {}
            for g in row.get("gram", "").split():
                if ":" in g and not g.endswith("?"):
                    lang, val = g.split(":", 1)
                    gram[lang] = val
            kind = row.get("kind", "").strip() or "character"
            if kind == "term":
                tl = row.get("glb_lemma", "").strip()
                out.append({"id": row["id"], "kind": "term", "src": row.get("src_lemma", "").strip(),
                            "pos": row.get("src_pos", "").strip() or None,
                            "glb": None if tl in ("", "=", "?") or tl.endswith("?") else tl,
                            "cls": {"te": "ut", "to": "nt"}.get(row.get("glb_class", "").strip()),
                            "aliases": []})
                continue
            out.append({"id": row["id"], "kind": "character",
                        "aliases": [a.strip() for a in row.get("aliases", "").split("|") if a.strip()],
                        "lemmas": lemmas,
                        "sex": _clean(row.get("sex", ""), ("m", "f")),
                        "number": _clean(row.get("number", ""), ("sg", "pl")),
                        "cls": {"te": "ut", "to": "nt"}.get(row.get("glb_class", "").strip()),
                        "marking": _clean(row.get("glb_marking", ""), ("gendered", "neutral")),
                        "gram": gram})
    return out


def name_tokens(text):
    return [t for t in re.findall(r"[\w.'’-]+", text) if t.lower() not in TITLES]


def matcher(cast):
    """mention name string -> cast id, or None when no entry or more than one entry fits."""
    exact = {}
    by_token = defaultdict(set)
    for e in (e for e in cast if e["kind"] == "character"):
        for a in e["aliases"]:
            exact.setdefault(a.lower(), set()).add(e["id"])
            for t in name_tokens(a):
                by_token[t.lower()].add(e["id"])

    def match(name):
        ids = exact.get(name.lower())
        if ids and len(ids) == 1:
            return next(iter(ids))
        toks = [t.lower() for t in name_tokens(name)]
        if not toks:
            return None
        cands = set.intersection(*(by_token.get(t, set()) for t in toks))
        title = next((TITLES[t.lower()] for t in re.findall(r"[\w.]+", name) if t.lower() in TITLES), None)
        if title and len(cands) > 1:
            cands = {i for i in cands if next(e for e in cast if e["id"] == i).get("sex") in (None, title)}
        return next(iter(cands)) if len(cands) == 1 else None
    return match


def suggest(text, lang):
    req = urllib.request.Request(f"http://127.0.0.1:{PORTS[lang]}/analyze", data=json.dumps({"text": text}).encode(),
                                 headers={"Content-Type": "application/json"})
    res = json.loads(urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=7200).read())
    words, chains = res["words"], res["coref"]

    def full_name(h):
        parts = [h] + [x for x in words if x["head"] == h["i"] and x["deprel"] in ("flat", "flat:name", "compound", "nmod:desc")
                       and x["upos"] == "PROPN"]
        return " ".join(x["text"] for x in sorted(parts, key=lambda x: x["i"]))

    # characters: union of name strings that share a chain and a name token
    def is_name(h):
        """A PROPN used as a name: not a predicate noun (Luke was a Jedi) and without an
        indefinite article (a Jedi: a common noun, a term candidate)."""
        if h["upos"] != "PROPN" or h["deprel"] == "xcomp":
            return False
        kids = [x for x in words if x["head"] == h["i"]]
        if any(x["deprel"] == "cop" for x in kids):
            return False
        return not any(x["deprel"] == "det" and "Definite=Ind" in x["feats"] for x in kids)

    groups = []                       # [{names: Counter, sex votes, numbers}]
    for chain in chains:
        names = [full_name(words[m["head"]]) for m in chain if "zero" not in m and is_name(words[m["head"]])]
        if not names:
            continue
        votes = Counter()
        for m in chain:
            if "zero" in m:
                continue
            t = words[m["head"]]["text"].lower()
            if lang == "eng" and t in HE:
                votes["m"] += 1
            elif lang == "eng" and t in SHE:
                votes["f"] += 1
            for x in words[m["start"]:m["end"]]:
                if x["text"].lower() in TITLES:
                    votes[TITLES[x["text"].lower()]] += 3
        num = Counter("pl" if "Number=Plur" in words[m["head"]]["feats"] else "sg"
                      for m in chain if "zero" not in m and words[m["head"]]["upos"] == "PROPN")
        toks = {t.lower() for n in names for t in name_tokens(n)}
        # grammatical gender in the source language: pronouns/determiners of the chain
        gram = Counter()
        if lang != "eng":
            for m in chain:
                if "zero" in m:
                    continue
                f = dict(kv.split("=", 1) for kv in words[m["head"]]["feats"].split("|") if "=" in kv)
                if words[m["head"]]["upos"] in ("PRON", "NOUN") and f.get("Gender"):
                    gram[{"Masc": "m", "Fem": "f", "Neut": "nt", "Com": "ut"}.get(f["Gender"], f["Gender"])] += 1
        lemmas = {words[x]["lemma"] for m in chain if "zero" not in m and is_name(words[m["head"]])
                  for x in [m["head"]] + [y["i"] for y in words if y["head"] == m["head"]
                                         and y["deprel"] in ("flat", "flat:name") and y["upos"] == "PROPN"]}
        home = next((g for g in groups if g["tokens"] & toks and not (g["sex"] and votes and
                     max(votes, key=votes.get) != max(g["sex"], key=g["sex"].get))), None)
        if home is None:
            home = {"names": Counter(), "sex": Counter(), "num": Counter(), "tokens": set(),
                    "gram": Counter(), "lemmas": set()}
            groups.append(home)
        home["names"].update(names)
        home["sex"].update(votes)
        home["num"].update(num)
        home["tokens"] |= toks
        home["gram"].update(gram)
        home["lemmas"] |= lemmas
    groups.sort(key=lambda g: -sum(g["names"].values()))
    print("# Character list (draft from cast_list.py suggest; '?' = inferred, confirm or correct;")
    print("# glb_lemma '=' keeps the source form; see cast_list.py for the columns)")
    print("\t".join(COLUMNS))
    for k, g in enumerate(groups, 1):
        num = max(g["num"], key=g["num"].get) + "?" if g["num"] else "sg?"
        # a group has no sex (plural), or no evidence of being a person at all (a place?)
        sex = max(g["sex"], key=g["sex"].get) + "?" if g["sex"] and not num.startswith("pl") else "-"
        note = "" if g["sex"] else "; no he/she/title: a person?"
        aliases = " | ".join(n for n, _ in g["names"].most_common())
        src = " | ".join(sorted(g["lemmas"]))
        qgb = " | ".join("=" for _ in sorted(g["lemmas"]))
        cls = "te?" if g["sex"] else "?"
        gram = f"{lang}:{max(g['gram'], key=g['gram'].get)}?" if g["gram"] else ""
        kind = "character" if g["sex"] else "term?"          # no he/she/title: the Force, Dagobah?
        print("\t".join([f"c{k}", kind, aliases, src, "", qgb, sex, num, cls, "auto", gram,
                         f"{sum(g['names'].values())} name mentions{note}"]))
    # candidate terms: words the pair's analyser does not know, recurring, not a character name
    names = {t for g in groups for t in g["tokens"]}
    pair = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", f"apertium-qgb-{lang}")
    import subprocess
    # words unknown to the analyser (*Jedi) or without a bidix translation (@lightsaber)
    stream = subprocess.run(["apertium", "-d", pair, f"{lang}-qgb-biltrans"], input=text,
                            capture_output=True, text=True).stdout
    unknown, why = Counter(), {}
    for lu in re.findall(r"\^((?:[^$\\]|\\.)*)\$", stream):
        src, _, tgt = lu.partition("/")
        pos = re.findall(r"<([^>]+)>", src)[:1]
        word = re.split(r"[<+]", src.lstrip("*"), 1)[0]
        if src.startswith("*"):
            unknown[word] += 1
            why[word] = f"unknown to the {lang} analyser"
        elif tgt.startswith("@") and pos and pos[0] in ("n", "np", "adj", "vblex"):
            unknown[word] += 1                       # content words only: articles have no target
            why[word] = f"{pos[0]}, no translation in the bidix"
    k = 0
    for w, n in unknown.most_common():
        if n < 2 or w.lower() in names:
            continue
        k += 1
        print("\t".join([f"t{k}", "term", "", w, "", "=", "", "", "?", "", "",
                         f"{n} occurrences; {why[w]}"]))


if __name__ == "__main__" and len(sys.argv) > 3 and sys.argv[1] == "suggest":
    suggest(open(sys.argv[2], encoding="utf-8").read(), sys.argv[3])
