"""MeCab-based tokenizer for apertium-jpn.

MeCab splits particles and auxiliaries (た, ない, ます, は, …) off their host
word, but the HFST/lttoolbox analyser models them as inflection on the host.
This script therefore:

  1. segments each line with MeCab (full feature output, not -Owakati);
  2. glues tokens of "inflectional" POS classes back onto the preceding host,
     taking the longest glued form that the analyser actually recognises;
  3. prefixes every glued word with a superblank recording MeCab's
     segmentation, e.g. ``[mecab:愛し|た]愛した``, so that mecab_filter.py
     can later prefer readings in which the glued material is inflection
     rather than part of the stem.  For proper nouns the blank also carries
     MeCab's subtype and kana reading: ``[mecab:東京|へ;pn=top;rd=とうきょう]``.
     Every word gets a blank, so the filter also knows where MeCab did *not*
     split (大学 is not 大<pref>+学).

Usage: python3 tokenize.py [--segment] ANALYSER.bin < text
  ANALYSER.bin  lttoolbox analyser (jpn.automorf.bin) used to check whether a
                glued form is analysable.
  --segment     emit the merged words without the [mecab:…] blanks.

Environment: JPN_MECAB_ARGS  extra MeCab.Tagger arguments (e.g. "-d /path").
Superblanks ``[…]`` and NUL flush characters are passed through verbatim.
"""

import os
import subprocess
import sys

import MeCab

# POS (ipadic) of tokens that attach to the preceding token.
GLUE_POS1 = {'助動詞', '助詞'}
GLUE_POS12 = {('動詞', '接尾'), ('動詞', '非自立'),
              ('形容詞', '非自立'), ('名詞', '接尾')}
NO_HOST_POS1 = {'記号'}
# verbs that form a する-verb with a preceding サ変接続 noun (勉強|する)
SURU_BASES = {'する', 'できる', 'なさる', 'いたす', '致す', '出来る'}
# second verbs of compound verbs, glued onto a preceding 連用形 verb (書き|始める);
# must match LEXICON CompoundV in the lexc file
V2_BASES = {'始める', 'はじめる', '続ける', 'つづける', '終わる', 'おわる', '終える',
            '出す', 'だす', '込む', 'こむ', '過ぎる', 'すぎる', '直す', 'なおす',
            '合う', 'あう', '掛ける', 'かける', '切る', 'きる', '忘れる', 'わすれる',
            '損なう', 'そこなう', '慣れる', 'なれる', '回る', 'まわる', '上げる',
            '抜く', '付ける', 'つける', '返す', 'かえす', '得る', 'なさる',
            'やすい', 'にくい'}
# te-form auxiliaries (must match LEXICON TeFollow); MeCab sometimes tags them
# 動詞,自立 (書い|て|ある), so they glue after the te-particle regardless
TE_AUX_BASES = {'いる', 'おる', 'ある', 'しまう', 'おく', 'みる', 'あげる', 'くれる', 'もらう',
                'いく', 'くる', 'くださる', 'ほしい', '居る', '有る', '置く', '見る',
                '上げる', '呉れる', '貰う', '行く', '来る', '下さる', '欲しい'}
# nominal auxiliaries and nominalisers (MeCab: 名詞,非自立 / 名詞,特殊), glued
# after an inflected word or の (書く|はず|だ, 雨|の|よう|だ, 雨|だ|そう|です,
# 行く|ん|です); must match ModalAux / NounModal / Nominaliser in the lexc file
MODAL_NOUNS = {'はず', '筈', 'つもり', 'わけ', 'よう', 'みたい', 'こと', '事', 'そう',
               'の', 'ん', 'もの', '物'}
MODAL_HOST_POS1 = {'動詞', '形容詞', '助動詞'}
# verbs and adjectives that are bound in multi-word grammar and glue after a
# particle or auxiliary: かも|しれ|ない, なけれ|ば|なら|ない, ては|いけ|ない,
# こと|が|できる, で|は|ない, ちゃ|だめ
BOUND_BASES = {'しれる', '知れる', 'なる', 'いける', 'できる', '出来る', 'ある',
               'ない', 'だめ', '駄目', '構う', 'かまう', 'よい', '良い', 'いい'}
# verbs completing an honorific お/ご + continuative (お持ち|する, ご説明|いたす);
# must match LEXICON HonRest
HON_REST_BASES = {'する', 'いたす', '致す', 'くださる', '下さる', 'いただく', '頂く'}

# Characters that are special in the Apertium stream format.
STREAM_SPECIAL = set('\\[]^$/<>@{}|')
ESCAPE = set('\\^$/<>@{}[]')


def escape(s):
    return ''.join('\\' + c if c in ESCAPE else c for c in s)


def make_tagger():
    args = os.environ.get('JPN_MECAB_ARGS', '')
    tagger = MeCab.Tagger(args)
    charset = tagger.dictionary_info().charset.lower().replace('-', '').replace('_', '')
    if charset not in ('utf8', 'utf8mb4'):
        sys.stderr.write(
            'tokenize.py: the MeCab dictionary uses charset %r, but UTF-8 is '
            'required.\nInstall a UTF-8 dictionary (e.g. `apt install '
            'mecab-ipadic-utf8`) or point JPN_MECAB_ARGS at one, e.g.\n'
            '  JPN_MECAB_ARGS="-d /path/to/ipadic-utf8"\n'
            % tagger.dictionary_info().charset)
        sys.exit(2)
    return tagger


# proper-noun subtypes (MeCab pos2..pos4 = 固有名詞,X,Y) → lexc class tag
PN_CLASS = {('人名', '姓'): 'cog', ('人名', '名'): 'giv', ('人名', '一般'): 'ant',
            ('地域', '国'): 'cntry', ('地域', '一般'): 'top', ('組織', '*'): 'org',
            ('一般', '*'): 'al'}


def kata2hira(s):
    return ''.join(chr(ord(c) - 0x60) if 'ァ' <= c <= 'ヶ' else c for c in s)


class Token:
    __slots__ = ('surface', 'pos1', 'pos2', 'base', 'cform', 'counter', 'pos3', 'pos4',
                 'reading')

    def __init__(self, surface, pos1, pos2, base=None, cform='*', pos3='*', pos4='*',
                 reading='*'):
        self.surface = surface
        self.pos1 = pos1
        self.pos2 = pos2
        self.pos3 = pos3
        self.pos4 = pos4
        self.reading = reading   # katakana reading (feature 7)
        self.base = base or surface
        self.cform = cform       # MeCab 活用形, e.g. 連用形
        self.counter = False   # may be part of the lemma: counter after a
                               # number (27|月), ない after 仕方 (仕方ない)

    @property
    def special(self):
        return any(c in STREAM_SPECIAL for c in self.surface)

    @property
    def glues(self):
        return (not self.special and
                (self.pos1 in GLUE_POS1 or (self.pos1, self.pos2) in GLUE_POS12))

    @property
    def proper(self):
        """(lexc class tag, hiragana reading) for proper nouns, ('-', '') for
        other nouns (their proper-noun homographs are dropped), else None."""
        if self.pos1 != '名詞' or self.special:
            return None
        if self.pos2 != '固有名詞':
            return '-', ''
        rd = kata2hira(self.reading) if self.reading not in ('*', '') else ''
        return PN_CLASS.get((self.pos3, self.pos4)), rd

    @property
    def can_host(self):
        return not self.special and self.pos1 not in NO_HOST_POS1


def mecab_tokens(tagger, text):
    toks = []
    for line in tagger.parse(text).splitlines():
        if line == 'EOS' or not line:
            continue
        surface, _, feats = line.partition('\t')
        f = feats.split(',')
        base = f[6] if len(f) > 6 and f[6] != '*' else surface
        cform = f[5] if len(f) > 5 else '*'
        f += ['*'] * (9 - len(f))
        toks.append(Token(surface, f[0], f[1], base, cform, f[2], f[3], f[7]))
    return toks


def groups(toks):
    """Split a token list into runs: host followed by glue tokens."""
    out = []
    for t in toks:
        # a noun right after a number is a counter (27|月, 8|分) even when
        # MeCab tags it 名詞,一般; the analysability check still guards it
        counter = (out and out[-1][-1].pos2 == '数' and t.pos1 == '名詞'
                   and t.pos2 != '数' and not t.special)
        suru = (out and 'サ変接続' in (out[-1][-1].pos2, out[-1][-1].pos3) and t.pos1 == '動詞'
                and t.base in SURU_BASES and not t.special)
        v2 = (out and out[-1][-1].pos1 == '動詞' and out[-1][-1].cform.startswith('連用')
              and t.base in V2_BASES and not t.special)
        te_aux = (out and out[-1][-1].pos1 == '助詞' and out[-1][-1].surface in ('て', 'で')
                  and t.base in TE_AUX_BASES and not t.special)
        prev = out[-1][-1] if out else None
        # MeCab splits numbers digit by digit (２|０|１|０, 二|十|五)
        digit = (prev and prev.pos2 == '数' and t.pos1 == '名詞' and t.pos2 == '数'
                 and not t.special)
        # prefixes glue forward onto the next word (不|必要, お|読み, 第|二)
        prefix = (prev and prev.pos1 == '接頭詞' and not prev.special and not t.special
                  and t.pos1 in ('名詞', '動詞', '形容詞'))
        modal = (prev and t.pos1 == '名詞' and t.base in MODAL_NOUNS and not t.special
                 and (prev.pos1 in MODAL_HOST_POS1
                      or (prev.pos1 == '助詞' and prev.surface == 'の')
                      or (prev.pos1 == '名詞' and t.surface == 'の')))   # 私|の|は
        bound = (prev and (prev.glues or prev.pos2 == 'ナイ形容詞語幹')
                 and t.base in BOUND_BASES and not t.special)
        hon = (out and out[-1][0].pos1 == '接頭詞' and out[-1][0].surface in ('お', 'ご', '御')
               and t.base in HON_REST_BASES and not t.special)
        if out and (t.glues or counter or suru or v2 or te_aux or modal or bound or digit
                    or prefix or hon) \
                and out[-1][0].can_host:
            t.counter = (bool(counter) or bool(digit)
                         or (prev.pos2 == 'ナイ形容詞語幹' and t.base == 'ない'))
            out[-1].append(t)
        else:
            out.append([t])
    return out


def _lemma(reading):
    """Unescaped text of an analysis before its first tag."""
    out, i = [], 0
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


def known_forms(analyser, candidates):
    """Map each candidate the analyser recognises as one word to its lemmas."""
    if not candidates:
        return {}
    cands = sorted(candidates)
    inp = ''.join(escape(c) + '\n' for c in cands)
    res = subprocess.run(['lt-proc', '-w', analyser], input=inp.encode('utf-8'),
                         stdout=subprocess.PIPE, check=True)
    lines = res.stdout.decode('utf-8').split('\n')
    known = {}
    for cand, line in zip(cands, lines):
        line = line.strip()
        # exactly one lexical unit whose surface is the candidate, not unknown
        if not (line.startswith('^') and line.endswith('$') and line.count('^') == 1):
            continue
        surf, _, readings = line[1:-1].partition('/')
        if surf == escape(cand) and readings and not readings.startswith('*'):
            known[cand] = [_lemma(r) for r in readings.split('/')]
    return known


def absorbs(lemma, segs, exempt=()):
    """Number of glued segments (after the host) that the lemma swallows.

    Segments whose index is in `exempt` (counters such as 月 in 27|月) may be
    part of the lemma without counting.
    """
    k, n, prefix = 0, 0, segs[0]
    for i, seg in enumerate(segs[1:], 1):
        prefix += seg
        if not lemma.startswith(prefix):
            break
        if i not in exempt:
            n += 1
    return n


def merge_group(group, known):
    """Greedy longest merge of a host+glue run.

    A span is merged only if the analyser knows it *and* at least one reading
    treats every glued segment as inflection (its lemma absorbs none of them);
    otherwise a shorter span is tried.  This keeps e.g. し|て|も from becoming
    the kana noun して + も instead of the te-form して.

    Returns a list of (surface, segments, tokens) triples; segments has length 1
    for unmerged tokens.
    """
    out = []
    i = 0
    n = len(group)
    while i < n:
        best = i
        for j in range(n - 1, i, -1):
            span = group[i:j + 1]
            segs = [t.surface for t in span]
            exempt = {x for x, t in enumerate(span) if t.counter}
            lemmas = known.get(''.join(segs))
            if lemmas and min(absorbs(l, segs, exempt) for l in lemmas) == 0:
                best = j
                break
        span = group[i:best + 1]
        segs = [t.surface for t in span]
        out.append((''.join(segs), segs, span))
        i = best + 1
    return out


def tokenize_lines(tagger, analyser, chunks, segment_only):
    """chunks: list of plain-text strings (no superblanks). Returns strings."""
    parsed = [[groups(mecab_tokens(tagger, line)) if line.strip() else []
               for line in chunk.split('\n')] for chunk in chunks]
    cands = set()
    for chunk in parsed:
        for line in chunk:
            for g in line:
                for i in range(len(g)):
                    for j in range(i + 1, len(g)):
                        cands.add(''.join(t.surface for t in g[i:j + 1]))
    known = known_forms(analyser, cands) if analyser else {}

    results = []
    for chunk, raw in zip(parsed, chunks):
        out_lines = []
        for line, rawline in zip(chunk, raw.split('\n')):
            words = []
            for g in line:
                for surface, segs, span in merge_group(g, known):
                    w = escape(surface)
                    pn = span[0].proper
                    if not segment_only:
                        # a plain superblank: unlike a wordbound blank it
                        # survives apertium-wblank-attach in the `apertium` wrapper
                        info = '|'.join(segs) + ';pos=%s,%s' % (span[0].pos1, span[0].pos2)
                        if span[0].base and not any(c in STREAM_SPECIAL or c in ';=|'
                                                    for c in span[0].base):
                            info += ';base=' + span[0].base
                        if pn and pn[0]:
                            info += ';pn=' + pn[0]
                        if pn and pn[1]:
                            info += ';rd=' + pn[1]
                        w = '[mecab:%s]%s' % (info, w)
                    words.append(w)
            text = ' '.join(words)
            # keep leading/trailing whitespace of the original line
            lead = rawline[:len(rawline) - len(rawline.lstrip())]
            trail = rawline[len(rawline.rstrip()):]
            out_lines.append(lead + text + trail if text else rawline)
        results.append('\n'.join(out_lines))
    return results


def split_superblanks(text):
    """Yield (is_blank, string) pieces; superblanks are [...] with escapes."""
    pieces = []
    buf = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if c == '\\' and i + 1 < n:
            buf.append(text[i:i + 2])
            i += 2
            continue
        if c == '[':
            if buf:
                pieces.append((False, ''.join(buf)))
                buf = []
            j = i + 1
            while j < n and text[j] != ']':
                j += 2 if text[j] == '\\' else 1
            pieces.append((True, text[i:j + 1]))
            i = j + 1
            continue
        if c == '\0':
            if buf:
                pieces.append((False, ''.join(buf)))
                buf = []
            pieces.append((True, c))
            i += 1
            continue
        buf.append(c)
        i += 1
    if buf:
        pieces.append((False, ''.join(buf)))
    return pieces


def process_text(sin, sout, analyser=None, segment_only=False):
    tagger = make_tagger()
    text = sin.read()
    pieces = split_superblanks(text)
    plain = [p for blank, p in pieces if not blank]
    done = iter(tokenize_lines(tagger, analyser, plain, segment_only))
    sout.write(''.join(p if blank else next(done) for blank, p in pieces))
    sout.flush()


def main(argv):
    segment_only = '--segment' in argv
    files = [a for a in argv if not a.startswith('--')]
    analyser = None
    for f in files:
        if f.endswith('.bin'):
            analyser = f
    sys.stdin.reconfigure(encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8')
    process_text(sys.stdin, sys.stdout, analyser, segment_only)


if __name__ == '__main__':
    main(sys.argv[1:])
