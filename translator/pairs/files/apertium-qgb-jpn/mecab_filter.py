"""Post-analysis filter for apertium-jpn.

tokenize.py glues MeCab-split particles and auxiliaries back onto their host
word and records MeCab's segmentation in a superblank right before it, e.g.

    [mecab:愛し|た]^愛した/愛する<v>…/愛す<v>…/愛した<v><ifml><npst>$

Because MeCab put a boundary before た, readings that treat た as inflection
are preferred over readings whose lemma absorbs た into the stem.

For every reading, absorb = the number of glued segments its lemma swallows
(the largest k with lemma.startswith(H + P1 + … + Pk)).  Only readings with the
minimal absorb value are kept; if all readings tie, nothing is removed.
Readings that contradict MeCab's segmentation of ので/のに (one conjunction vs.
nominaliser の + particle) are also dropped when an agreeing reading exists.
For proper nouns the blank also carries MeCab's subtype and reading
([mecab:田中;pn=cog;rd=たなか]): among the <pn> readings only those of the
matching class are kept (田中<pn><ant><cog>, not 田中<pn><top>), and the reading
is added as a tag after the class tags: 田中<pn><ant><cog><rd:たなか>.  For other
nouns the blank says pn=- and proper-noun homographs are dropped (車<n>, not
車<pn><top>).

Readings whose part of speech disagrees with MeCab's for the first token are
dropped (若 形容詞: 若い<adj>, not 若<n>), readings whose lemma is not MeCab's
base form are dropped (行った: 行く, not 行う), as are readings whose first lemma
splits MeCab's first token (大学 → 大<pref>+学) are
dropped when a reading keeps it whole.

The [mecab:…] blanks are always stripped from the output; all other stream
content (superblanks, other wordbound blanks, NUL flushes) passes through.
"""

import sys

PREFIX = '[mecab:'


def unescape(s):
    out = []
    i = 0
    while i < len(s):
        if s[i] == '\\' and i + 1 < len(s):
            out.append(s[i + 1])
            i += 2
        else:
            out.append(s[i])
            i += 1
    return ''.join(out)


def split_unescaped(s, sep):
    parts = []
    buf = []
    i = 0
    while i < len(s):
        c = s[i]
        if c == '\\' and i + 1 < len(s):
            buf.append(s[i:i + 2])
            i += 2
            continue
        if c == sep:
            parts.append(''.join(buf))
            buf = []
        else:
            buf.append(c)
        i += 1
    parts.append(''.join(buf))
    return parts


def lemma_of(reading):
    """Unescaped text before the first unescaped '<'."""
    out = []
    i = 0
    while i < len(reading):
        c = reading[i]
        if c == '\\' and i + 1 < len(reading):
            out.append(reading[i + 1])
            i += 2
            continue
        if c == '<':
            break
        out.append(c)
        i += 1
    return ''.join(out)


def absorb(lemma, segs):
    k = 0
    prefix = segs[0]
    for i, seg in enumerate(segs[1:], 1):
        prefix += seg
        if lemma.startswith(prefix):
            k = i
        else:
            break
    return k


# Particles that MeCab keeps as one token (ので, のに: 接続助詞) or splits
# (の|で, の|に: nominaliser + case particle).  Readings that contradict MeCab's
# choice are dropped: (fused surface, fused reading, split reading).
FUSED = [('ので', 'ので<cnjsub>', '+の<n><nz>'),
         ('のに', 'のに<cnjsub>', '+の<n><nz>')]


def prefer(readings, pred):
    kept = [r for r in readings if pred(r)]
    return kept if kept else readings


def segmentation_agrees(readings, segs):
    for fused, fused_r, split_r in FUSED:
        if fused in segs[1:]:
            readings = prefer(readings, lambda r: fused_r in r)
        elif any(a + b == fused for a, b in zip(segs[1:], segs[2:])):
            readings = prefer(readings, lambda r: fused_r not in r)
    return readings


PN_TAGS = {'pn', 'ant', 'cog', 'giv', 'top', 'cntry', 'org', 'al', 'm', 'f'}


def pn_class_end(reading):
    """Index just after the run of proper-noun class tags starting at <pn>."""
    i = reading.find('<pn>')
    if i < 0:
        return -1
    while reading.startswith('<', i):
        j = reading.find('>', i)
        if j < 0 or reading[i + 1:j] not in PN_TAGS:
            break
        i = j + 1
    return i


def pn_class(reading):
    end = pn_class_end(reading)
    if end < 0:
        return None
    start = reading.find('<pn>')
    tags = [t for t in reading[start + 1:end - 1].split('><') if t not in ('m', 'f')]
    return tags[-1]


def proper_noun(readings, info):
    cls, rd = info.get('pn'), info.get('rd')
    if cls == '-':           # MeCab: a common noun, not a proper noun
        return prefer(readings, lambda r: '<pn>' not in r)
    if cls:
        readings = prefer(readings, lambda r: pn_class(r) in (None, cls))
    if rd:
        out = []
        for r in readings:
            end = pn_class_end(r)
            out.append(r if end < 0 else r[:end] + '<rd:' + rd + '>' + r[end:])
        readings = out
    return readings


def keeps_first_segment(readings, segs):
    """Drop readings whose first lemma splits MeCab's first token (大学 →
    大<pref>+学, 日本人 → 日本<pn>+人<suff>) if another reading keeps it whole."""
    first = segs[0]

    def whole(r):
        lemma = lemma_of(r)
        return not (len(lemma) < len(first) and first.startswith(lemma))
    return prefer(readings, whole)


# MeCab POS of the first token (pos1 or pos1,pos2) → acceptable first tags of a
# reading.  Readings that disagree are dropped if an agreeing one exists.
POS_AGREE = {
    '動詞': {'v'}, '形容詞': {'adj'}, '副詞': {'adv', 'det'}, '連体詞': {'det'},
    '接続詞': {'cnjcoo'}, '感動詞': {'ij'}, 'フィラー': {'ij'}, '接頭詞': {'pref'},
    '名詞,数': {'num'}, '名詞,代名詞': {'prn', 'det'}, '名詞,固有名詞': {'pn'},
    '名詞,形容動詞語幹': {'adj', 'n'}, '名詞,サ変接続': {'n', 'v'},
    '名詞,ナイ形容詞語幹': {'adj', 'n'},
    '助詞': {'nom', 'acc', 'dat', 'all', 'loc', 'agt', 'ins', 'com', 'quot', 'abl', 'term',
           'cmp', 'tow', 'gen', 'tpc', 'foc', 'lim', 'appr', 'etc', 'emph', 'mod',
           'cnjsub', 'cnjcoo', 'postp'},
    '助動詞': {'cop'},
    '記号': {'sent', 'cm', 'lquot', 'rquot', 'lpar', 'rpar'},
    '名詞': {'n', 'pn', 'prn', 'num', 'adj', 'v', 'adv', 'det'},
}


# preferred tag when several agree: 好き (形容動詞語幹) is adj rather than n,
# そう (副詞) adv rather than det
POS_FIRST = {'副詞': 'adv', '名詞,形容動詞語幹': 'adj'}


def first_tag(reading):
    j = reading.find('<')
    k = reading.find('>', j)
    return reading[j + 1:k] if j >= 0 and k > j else ''


def pos_agrees(readings, info):
    """Keep readings whose part of speech matches MeCab's for the first token
    (若 形容詞 → 若い<adj>, not 若<n>; 来 動詞 → not 来<pref>+…)."""
    pos = info.get('pos')
    if not pos:
        return readings
    p1 = pos.split(',')[0]
    ok = POS_AGREE.get(pos, POS_AGREE.get(p1))
    if not ok:
        return readings
    readings = prefer(readings, lambda r: first_tag(r) in ok)
    # within the agreeing set, the first-choice tag if present
    best = POS_FIRST.get(pos, POS_FIRST.get(p1))
    return prefer(readings, lambda r: first_tag(r) == best) if best else readings


def lemma_agrees(readings, info):
    """Prefer readings whose first lemma is MeCab's base form of the first
    token: 行った (base 行く) → 行く<v>, not 行う<v>; 申し込む → the lexicalised
    verb, 書き|始める (base 書く) → 書く<v>…+始める."""
    base = info.get('base')
    if not base:
        return readings

    def potential(r):         # 書く<v><v5k><pot>…: ipadic lists 書ける as a verb
        first = r.split('+', 1)[0]
        return '<pot>' in first and lemma_of(r) != base and base.endswith('る')
    # both survive: 書ける is mostly 書く<pot>, but 開ける is a verb of its own
    return prefer(readings, lambda r: lemma_of(r) == base or potential(r))


def filter_lu(body, segs, info=None):
    """body: LU content without ^ and $."""
    parts = split_unescaped(body, '/')
    surface, readings = parts[0], parts[1:]
    if not readings or any(r.startswith('*') for r in readings):
        return body
    if len(segs) > 1 and len(readings) > 1:
        scores = [absorb(lemma_of(r), segs) for r in readings]
        best = min(scores)
        readings = [r for r, s in zip(readings, scores) if s == best]
        readings = segmentation_agrees(readings, segs)
    if len(readings) > 1:
        readings = keeps_first_segment(readings, segs)
    if info:
        if len(readings) > 1:
            readings = pos_agrees(readings, info)
        if len(readings) > 1:
            readings = lemma_agrees(readings, info)
        readings = proper_noun(readings, info)
    return '/'.join([surface] + readings)


def process(text, keep_blanks=False):
    out = []
    i = 0
    n = len(text)
    pending = None       # segmentation for the next LU
    pending_info = None  # proper-noun subtype / reading for the next LU
    while i < n:
        c = text[i]
        if c == '\\' and i + 1 < n:
            out.append(text[i:i + 2])
            i += 2
        elif text.startswith('[[', i):
            j = text.find(']]', i)
            if j < 0:
                out.append(text[i:])
                break
            out.append(text[i:j + 2])
            i = j + 2
        elif c == '[':
            j = i + 1
            while j < n and text[j] != ']':
                j += 2 if text[j] == '\\' else 1
            blank = text[i:j + 1]
            if blank.startswith(PREFIX):
                fields = split_unescaped(blank[len(PREFIX):-1], ';')
                pending = [unescape(s) for s in split_unescaped(fields[0], '|')]
                pending_info = dict(f.split('=', 1) for f in fields[1:] if '=' in f)
                if keep_blanks:
                    out.append(blank)
            else:
                out.append(blank)
            i = j + 1
        elif c == '^':
            j = i + 1
            while j < n and text[j] != '$':
                j += 2 if text[j] == '\\' else 1
            body = text[i + 1:j]
            if pending:
                body = filter_lu(body, pending, pending_info)
            pending = None
            pending_info = None
            out.append('^' + body + '$')
            i = j + 1
        else:
            out.append(c)
            i += 1
    return ''.join(out)


def main():
    sys.stdin.reconfigure(encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8')
    keep = '--keep-blanks' in sys.argv[1:]   # debugging / dev/gapreport.py
    sys.stdout.write(process(sys.stdin.read(), keep_blanks=keep))
    sys.stdout.flush()


if __name__ == '__main__':
    main()
