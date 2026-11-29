"""Japanese names in jpn→qgb: translator renditions first, else a transliteration.

Three uses:

  python3 names.py mark      pipeline step after lt-proc -b: a proper noun the bidix does not
                             know (^トム<pn>…/@トム<pn>…$) gets its target lemma rewritten to
                             @⟦トム|とむ⟧ (name and kana reading). The Globasa generator copies
                             unknown @-lemmas through untouched, so the name survives transfer.
  python3 names.py render    pipeline step after generation: every @⟦name|reading⟧ becomes the
                             translator's rendition if there is one, else the transliteration.
  python3 names.py suggest [FILE]
                             for translators: translate FILE (or stdin) up to the bidix, list
                             every name found as a names-file line (name, proposed Globasa,
                             how, count), already-supplied ones marked. Copy lines into your
                             names file and edit the Globasa column.

Translator renditions (names files): TSV, '#' comments, one name per line:

    Japanese<TAB>Globasa[<TAB>note]

The Japanese column is the name as written (トム, 花子) or its kana reading (はなこ); the
written form is tried first. Files are read in this order, the first match winning:

  1. every file in $JPN_QGB_NAMES (':'-separated), e.g. one per book or translator;
  2. names.tsv next to this script (the pair's shared list).

Transliteration (no rendition supplied):

  - Katakana (foreign names): kana → Globasa letters (シ x, チ c, ジ j, ツ ts, フ f, ヴ v,
    ティ ti, ウィ wi, …); long vowels (ー, doubled vowels) and ッ gemination drop; the vowel
    Japanese adds after a consonant (u after most consonants, o after t/d word-finally, i after
    c/j/x word-finally after a long vowel or ッ) drops wherever Globasa's proper-noun
    phonotactics allow, (C)(C)V(C)(C) [xwexi 01: Madrid, Polska, Budapest].
    トム → Tom, スミス → Smis, ドナルド → Donard, ブラウン → Brawn.
  - Kanji or hiragana (Japanese names): the kana reading, Hepburn-like, as the Word Selector
    does (word_selection/translit.py HEPBURN): long vowels drop (おう, えい → o, e), ッ doubles
    a stop. 東京 とうきょう → Tokyo, 花子 はなこ → Hanako.
  - Both: a vowel + i/u before a consonant or at the end is spelled with y/w (ay, aw, ey, …),
    Globasa's spelling convention [xwexi 01]; the first letter is capitalised.
  - Katakana ラ行 is written r; foreign names often have l (William, Michael). `suggest` shows
    the l variant; a translator picks it by supplying the rendition.

A kanji name without a reading stays @name (fallback: no reading to transliterate).
"""

import os
import re
import subprocess
import sys
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
# After generation the stream escapes Apertium's special characters (\@, \|): allow them.
MARK_RE = re.compile(r"\\?@⟦((?:\\.|[^|⟧\\])*)\\?\|((?:\\.|[^⟧\\])*)⟧")
# The middle dot between the parts of a name (ジョン・スミス) is an unknown unit of its own
DOT_RE = re.compile(r"\s*\\?@・\s*")
UNESCAPE_RE = re.compile(r"\\(.)")
# Not names, but the same route: digits the bidix does not know pass the generator as \@３,
# and are written here in ASCII.
DIGITS_RE = re.compile(r"\\?@([0-9０-９]+)")
# A comma the rtx inserts (it cannot write one literally): COMMA → "," (generator marks it #)
COMMA_RE = re.compile(r"\\?#COMMA")
FULLWIDTH = str.maketrans("０１２３４５６７８９", "0123456789")
UNIT_RE = re.compile(r"\^([^/$]*)/(@[^$]*)\$")
KATAKANA = re.compile(r"^[゠-ヿ・]+$")

# ── Kana tables ─────────────────────────────────────────────────────────
# Each kana (or two-kana combination) → (consonant in Globasa letters, vowel).

_BASE = {
    "ア": ("", "a"), "イ": ("", "i"), "ウ": ("", "u"), "エ": ("", "e"), "オ": ("", "o"),
    "カ": ("k", "a"), "キ": ("k", "i"), "ク": ("k", "u"), "ケ": ("k", "e"), "コ": ("k", "o"),
    "ガ": ("g", "a"), "ギ": ("g", "i"), "グ": ("g", "u"), "ゲ": ("g", "e"), "ゴ": ("g", "o"),
    "サ": ("s", "a"), "シ": ("x", "i"), "ス": ("s", "u"), "セ": ("s", "e"), "ソ": ("s", "o"),
    "ザ": ("z", "a"), "ジ": ("j", "i"), "ズ": ("z", "u"), "ゼ": ("z", "e"), "ゾ": ("z", "o"),
    "タ": ("t", "a"), "チ": ("c", "i"), "ツ": ("ts", "u"), "テ": ("t", "e"), "ト": ("t", "o"),
    "ダ": ("d", "a"), "ヂ": ("j", "i"), "ヅ": ("z", "u"), "デ": ("d", "e"), "ド": ("d", "o"),
    "ナ": ("n", "a"), "ニ": ("n", "i"), "ヌ": ("n", "u"), "ネ": ("n", "e"), "ノ": ("n", "o"),
    "ハ": ("h", "a"), "ヒ": ("h", "i"), "フ": ("f", "u"), "ヘ": ("h", "e"), "ホ": ("h", "o"),
    "バ": ("b", "a"), "ビ": ("b", "i"), "ブ": ("b", "u"), "ベ": ("b", "e"), "ボ": ("b", "o"),
    "パ": ("p", "a"), "ピ": ("p", "i"), "プ": ("p", "u"), "ペ": ("p", "e"), "ポ": ("p", "o"),
    "マ": ("m", "a"), "ミ": ("m", "i"), "ム": ("m", "u"), "メ": ("m", "e"), "モ": ("m", "o"),
    "ヤ": ("y", "a"), "ユ": ("y", "u"), "ヨ": ("y", "o"),
    "ラ": ("r", "a"), "リ": ("r", "i"), "ル": ("r", "u"), "レ": ("r", "e"), "ロ": ("r", "o"),
    "ワ": ("w", "a"), "ヰ": ("w", "i"), "ヱ": ("w", "e"), "ヲ": ("", "o"),
    "ヴ": ("v", "u"),
    "ァ": ("", "a"), "ィ": ("", "i"), "ゥ": ("", "u"), "ェ": ("", "e"), "ォ": ("", "o"),
    "ャ": ("y", "a"), "ュ": ("y", "u"), "ョ": ("y", "o"), "ヮ": ("w", "a"),
}

# Consonant + small ャュョ (palatal) and the extended katakana for foreign sounds
_PAIRS = {}
for k, c in {"キ": "ky", "ギ": "gy", "ニ": "ny", "ヒ": "hy", "ビ": "by", "ピ": "py",
             "ミ": "my", "リ": "ry", "シ": "x", "ジ": "j", "チ": "c", "ヂ": "j"}.items():
    for s, v in (("ャ", "a"), ("ュ", "u"), ("ョ", "o")):
        _PAIRS[k + s] = (c, v)
for k, c in {"シ": "x", "ジ": "j", "チ": "c"}.items():
    _PAIRS[k + "ェ"] = (c, "e")
for k, c in {"フ": "f", "ヴ": "v", "ウ": "w", "ツ": "ts", "ク": "kw", "グ": "gw"}.items():
    for s, v in (("ァ", "a"), ("ィ", "i"), ("ェ", "e"), ("ォ", "o")):
        _PAIRS[k + s] = (c, v)
_PAIRS.update({
    "ティ": ("t", "i"), "ディ": ("d", "i"), "トゥ": ("t", "u"), "ドゥ": ("d", "u"),
    "テュ": ("ty", "u"), "デュ": ("dy", "u"), "フュ": ("fy", "u"), "ヴュ": ("vy", "u"),
    "イェ": ("y", "e"), "スィ": ("s", "i"), "ズィ": ("z", "i"), "ウゥ": ("w", "u"),
    "ウュ": ("y", "u"),
})

VOWELS = set("aeiou")
STOPS = set("kgtdpbc")


def to_katakana(s):
    """Hiragana → katakana (same sounds; the tables are written in katakana)."""
    return "".join(chr(ord(ch) + 0x60) if "ぁ" <= ch <= "ゖ" else ch for ch in s)


def morae(kana):
    """[(consonant, vowel, kind)]; kind: 'cv', 'n' (ン), 'q' (ッ), 'long' (ー)."""
    k = to_katakana(unicodedata.normalize("NFC", kana))
    out, i = [], 0
    while i < len(k):
        two, one = k[i:i + 2], k[i]
        if two in _PAIRS:
            c, v = _PAIRS[two]
            out.append((c, v, "cv"))
            i += 2
            continue
        if one == "ン":
            out.append(("n", "", "n"))
        elif one == "ッ":
            out.append(("", "", "q"))
        elif one == "ー":
            out.append(("", "", "long"))
        elif one in _BASE:
            c, v = _BASE[one]
            out.append((c, v, "cv"))
        # anything else (・, punctuation, kanji) is not a mora
        i += 1
    return out


# ── Transliteration ─────────────────────────────────────────────────────

def _cluster_ok(letters):
    """Globasa proper-noun phonotactics, (C)(C)V(C)(C) [xwexi 01]: at most two consonants
    at either edge of the word and three between vowels (CC.C / C.CC). y/w next to a vowel
    count as consonants, as in Globasa."""
    runs = re.split(r"[aeiou]+", letters)
    if len(runs) == 1:            # no vowel left
        return False
    return (len(runs[0]) <= 2 and len(runs[-1]) <= 2
            and all(len(r) <= 3 for r in runs[1:-1]))


def _foreign(ms):
    """Katakana: long vowels and gemination drop, epenthetic vowels drop where allowed."""
    units = []                    # [consonant, vowel, epenthetic?]
    after_q = False               # ッ before this mora: its consonant closed a syllable
    for idx, (c, v, kind) in enumerate(ms):
        if kind in ("long", "q"):
            after_q = kind == "q"
            continue
        if kind == "n":
            units.append(["n", "", False])
            after_q = False
            continue
        last = idx == len(ms) - 1
        lengthened = idx + 1 < len(ms) and ms[idx + 1][2] == "long"   # ルー: a real vowel
        epenthetic = (
            c and not lengthened and not c.endswith("y") and c not in ("w", "y", "n")
            and ((v == "u" and (c != "ts" or last))
                 or (v == "o" and c in ("t", "d") and last)
                 or (v == "i" and c in ("c", "j", "x") and last and after_q)))
        # the same vowel written twice (アア, イイ) is a long vowel
        if not c and units and units[-1][1] == v:
            continue
        units.append([c, v, bool(epenthetic)])
        after_q = False

    def spell(us):
        return "".join(c + v for c, v, _ in us)

    # right to left, so a final epenthetic vowel goes before an earlier one (ブッシュ → Bux)
    for i in reversed(range(len(units))):
        if units[i][2]:
            trial = [u[:] for u in units]
            trial[i][1] = ""
            if _cluster_ok(spell(trial)):
                units = trial
    return spell(units)


def _japanese(ms):
    """Kanji/hiragana readings: Hepburn-like, long vowels drop, ッ doubles a stop."""
    s, gem = "", False
    for c, v, kind in ms:
        if kind == "long":
            continue
        if kind == "q":
            gem = True
            continue
        if kind == "n":
            s += "n"
            continue
        if gem and c and c[0] in STOPS:
            s += c[0]
        gem = False
        s += c + v
    # long vowels: おう ou, おお oo → o; えい ei → e; うう → u; ああ, いい → a, i
    s = re.sub(r"ou|oo", "o", s)
    s = re.sub(r"ei", "e", s)
    s = re.sub(r"(a|i|u|e)\1", r"\1", s)
    return s


def _diphthongs(s):
    """Vowel + i/u before a consonant or at the end → y/w (ay aw ey ew oy ow) [xwexi 01]."""
    return re.sub(r"([aeo])([iu])(?![aeiou])",
                  lambda m: m.group(1) + ("y" if m.group(2) == "i" else "w"), s)


def transliterate(name, reading=""):
    """(rendition, how). how names the method; a fallback is labelled as one."""
    parts = [p for p in re.split(r"[・\s]+", name) if p]
    if parts and all(KATAKANA.match(p) for p in parts):
        words = [_diphthongs(_foreign(morae(p))) for p in parts]
        how = "katakana"
    elif reading and re.fullmatch(r"[ぁ-ゟ゠-ヿ・]+", reading):
        words = [_diphthongs(_japanese(morae(p))) for p in re.split(r"・", reading) if p]
        how = "reading"
    else:
        return "", "(fallback: no reading to transliterate)"
    words = [w[:1].upper() + w[1:] for w in words if w]
    return " ".join(words), how


def l_variant(rendition):
    """The same rendition with r → l (foreign names often have l: William, Michael)."""
    return rendition.replace("r", "l").replace("R", "L")


# ── Translator renditions ───────────────────────────────────────────────

def load_renditions():
    """{japanese: (globasa, source file)}; earlier files win."""
    files = [p for p in os.environ.get("JPN_QGB_NAMES", "").split(":") if p]
    files.append(os.path.join(HERE, "names.tsv"))
    table = {}
    for path in files:
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                cols = line.split("\t")
                if len(cols) < 2 or not cols[0].strip() or not cols[1].strip():
                    continue
                key = unicodedata.normalize("NFC", cols[0].strip())
                table.setdefault(key, (cols[1].strip(), path))
    return table


def render(name, reading, table):
    """(rendition, how) for a marked name."""
    for key in (name, reading):
        if key and key in table:
            g, path = table[key]
            return g, f"rendition ({os.path.basename(path)})"
    return transliterate(name, reading)


# ── Pipeline steps ──────────────────────────────────────────────────────

def _mark_unit(m):
    source, target = m.group(1), m.group(2)
    if "<pn>" not in source:
        return m.group(0)
    name = source.split("<", 1)[0]
    rd = re.search(r"<rd:([^>]*)>", source)
    reading = rd.group(1) if rd else ""
    tags = target[target.index("<"):] if "<" in target else ""
    return f"^{source}/@⟦{name}|{reading}⟧{tags}$"


def mark(stream_in, stream_out):
    for line in stream_in:
        stream_out.write(UNIT_RE.sub(_mark_unit, line))
        stream_out.flush()


def render_stream(stream_in, stream_out):
    table = load_renditions()

    def sub(m):
        name, reading = (UNESCAPE_RE.sub(r"\1", g) for g in m.groups())
        g, _ = render(name, reading, table)
        # fallback: nothing to transliterate, keep Apertium's "not in the bidix" mark
        return g or "\\@" + name

    for line in stream_in:
        line = DOT_RE.sub(" ", line)
        line = COMMA_RE.sub(",", line)
        line = DIGITS_RE.sub(lambda m: m.group(1).translate(FULLWIDTH), line)
        stream_out.write(MARK_RE.sub(sub, line))
        stream_out.flush()


def suggest(path):
    text = open(path, encoding="utf-8").read() if path else sys.stdin.read()
    out = subprocess.run(["apertium", "-d", HERE, "jpn-qgb-biltrans"], input=text,
                         capture_output=True, text=True, check=True).stdout
    table = load_renditions()
    seen = {}
    for m in UNIT_RE.finditer(out):
        source = m.group(1)
        if "<pn>" not in source or not m.group(2).startswith("@"):
            continue
        name = source.split("<", 1)[0]
        rd = re.search(r"<rd:([^>]*)>", source)
        key = (name, rd.group(1) if rd else "")
        seen[key] = seen.get(key, 0) + 1
    print("# Japanese\tGlobasa\thow\tcount\t(r → l variant)")
    for (name, reading), n in sorted(seen.items(), key=lambda kv: -kv[1]):
        g, how = render(name, reading, table)
        alt = l_variant(g) if how == "katakana" and "r" in g.lower() else ""
        print(f"{name}\t{g}\t{how}{' ' + reading if reading and how != 'katakana' else ''}\t{n}\t{alt}")


if __name__ == "__main__":
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "mark":
        mark(sys.stdin, sys.stdout)
    elif cmd == "render":
        render_stream(sys.stdin, sys.stdout)
    elif cmd == "suggest":
        suggest(sys.argv[2] if len(sys.argv) > 2 else "")
    else:
        sys.exit(__doc__)
