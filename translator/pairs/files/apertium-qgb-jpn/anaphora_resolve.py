#!/usr/bin/env python3
"""Anaphora resolution for apertium-jpn (opt-in modes jpn-disam-ref, jpn-disam-zero).

Runs after CG (and, for zeros, after apertium-jpn.jpn.zero.rlx).  It resolves

  * zero anaphors (the ∅ placeholders of zero.rlx) to the implied Japanese
    pronoun, with no particle: the omission itself is information structure
    (given, topic-continuing, unemphatic), marked <zero>:
        ^∅/∅<prn><zero><nom>$  →  ^∅/彼女<prn><pers><p3><f><sg><zero><nom><coref:花子>$
  * overt third-person anaphors (それ これ あれ, 彼 彼女 あいつ…, 自分,
    その人/あの人) to their antecedent, adding <coref:LEMMA> and the number
    (and for gender-neutral person pronouns the gender) taken from it.

Three lightweight linear models (numpy-free at run time, weights in
jpn.zero.model.json, trained by dev/ml/train.py on Tatoeba translations):
  A  implied pronoun of a zero (私 私たち あなた あなたたち 彼 彼女 彼ら それ
     それら 人 none)
  B  antecedent ranking (mention ranking with a "no antecedent" option)
  C  number (sg/pl) of a demonstrative or third-person anaphor
Without a model file, rules take over (CG hints, centering: the most recent
compatible topic, else subject).

Usage: anaphora_resolve.py [--zeros] [--overt] [--model FILE] [--lexdata FILE]
                           [--p2-number decide|mark-uncertain]
"""

import json
import math
import os
import re
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
DELETE = object()     # edit marker: remove the unit (a spurious placeholder)

LABELS = ['私', '私たち', 'あなた', 'あなたたち', '彼', '彼女', '彼ら', 'それ', 'それら', '人',
          'none']
# implied pronoun → (lemma, tags) exactly as the analyser gives the overt pronoun
PRONOUN = {
    '私': ('私', '<prn><pers><p1><sg>'),
    '私たち': ('私', '<prn><pers><p1><pl>'),
    'あなた': ('あなた', '<prn><pers><p2><sg>'),
    'あなたたち': ('あなた', '<prn><pers><p2><pl>'),
    '彼': ('彼', '<prn><pers><p3><m><sg>'),
    '彼女': ('彼女', '<prn><pers><p3><f><sg>'),
    '彼ら': ('彼', '<prn><pers><p3><m><pl>'),
    'それ': ('それ', '<prn><dem><sg>'),
    'それら': ('それ', '<prn><dem><pl>'),
    '人': ('人', '<prn><ind>'),
}
THIRD_PERSON = {'彼', '彼女', '彼ら'}
THIRD_THING = {'それ', 'それら'}
CASE_TAGS = ('tpc', 'nom', 'acc', 'dat', 'all', 'loc', 'agt', 'ins', 'com', 'gen', 'foc',
             'abl', 'term', 'tow', 'quot')
PERSON_SUFFIX = {'者', '人', '員', '家', '手', 'さん', 'ちゃん', '君', '様', '氏', 'くん',
                 '先生', '達', 'たち'}
DEM_ANAPHORS = {'これ', 'それ', 'あれ'}
PERSON_PRONOUNS = {'彼', '彼女', 'あいつ', 'そいつ', 'こいつ'}
DET_PERSON = {'その', 'あの', 'この'}
PERSON_HEAD = {'人', '方', '男', '女', '男性', '女性'}
PLURAL_CUES = {'たくさん', '沢山', '多く', 'みんな', '皆', '全部', '全て', 'すべて', '両方',
               '色々', 'いろいろ', '様々', '数々', '大勢', '何人', '何冊', '何個'}
P2_PLURAL_ADDRESS = {'皆さん', 'みなさん', '皆様', 'みなさま', 'みんな', '諸君', '君たち',
                     'お前ら', 'あなた方', 'あなたがた'}
CLAUSE_END = {'sent', 'cnjsub', 'rquot', 'lquot'}
NON_ANTECEDENTS = {'自分', '皆さん', 'みなさん', '皆様', 'みなさま', 'みんな', '皆', '何', '誰',
                   'どれ', 'どこ', 'ここ', 'そこ', 'あそこ', 'こと', 'もの', 'の', 'ん', 'よう',
                   'ため', 'とき', '時', '方', 'ところ', '所', 'はず', 'わけ', 'つもり',
                   '今日', '明日', '昨日', '今', '毎日', '毎朝', '毎晩', '朝', '夜', '昼', '晩',
                   '今晩', '今夜', '今朝', '去年', '来年', '今年', '来週', '先週', '今週', '来月',
                   '先月', '今月', '最近', '将来', '週末', '午前', '午後', '後', '前', '中'}
PLACE_TOPIC_CASES = ('loc', 'dat')
RECEIVE = {'もらう', '貰う', 'いただく', '頂く'}     # 日本では, この国では: generic statements


# ---------------------------------------------------------------- stream

LU_RE = re.compile(r'\^((?:\\.|[^$\\])*)\$')


def split_unescaped(s, sep):
    if '\\' not in s:                 # fast path: no escapes (the usual case)
        return s.split(sep)
    out, buf, i = [], [], 0
    while i < len(s):
        c = s[i]
        if c == '\\' and i + 1 < len(s):
            buf.append(s[i:i + 2])
            i += 2
            continue
        if c == sep:
            out.append(''.join(buf))
            buf = []
        else:
            buf.append(c)
        i += 1
    out.append(''.join(buf))
    return out


def parse_part(part):
    j = part.find('<')
    if j < 0:
        return part.replace('\\', ''), []
    lemma = part[:j].replace('\\', '') if '\\' in part[:j] else part[:j]
    tail = part[j + 1:]
    if tail.endswith('>'):
        tail = tail[:-1]
    return lemma, tail.split('><') if tail else []


class Unit:
    """One lexical unit: surface and readings; parts of the first reading."""
    __slots__ = ('surface', 'readings', 'parts', 'start', 'end', 'index', 'sent', 'clause_id')

    def __init__(self, body, start, end):
        fields = split_unescaped(body, '/')
        self.surface = fields[0]
        self.readings = fields[1:]
        first = self.readings[0] if self.readings else ''
        self.parts = [parse_part(p) for p in split_unescaped(first, '+')] if first else []
        self.start, self.end = start, end
        self.index = 0
        self.sent = 0
        self.clause_id = 0

    @property
    def lemma(self):
        return self.parts[0][0] if self.parts else ''

    @property
    def tags(self):
        return self.parts[0][1] if self.parts else []

    def all_tags(self):
        return [t for _, ts in self.parts for t in ts]

    def all_lemmas(self):
        return [l for l, _ in self.parts]

    def case(self):
        """Particle / role of the unit: tpc, nom, acc … or '' (bare)."""
        for lem, ts in reversed(self.parts[1:]):
            for t in ts:
                if t in CASE_TAGS:
                    return t
        for t in self.tags:
            if t in ('nom', 'acc', 'dat') and 'zero' in self.tags:
                return t
        return ''

    def is_unknown(self):
        return not self.readings or self.readings[0].startswith('*')


def parse_line(line):
    units = []
    for m in LU_RE.finditer(line):
        units.append(Unit(m.group(1), m.start(), m.end()))
    return units


# ---------------------------------------------------------- lexical data

class LexData:
    def __init__(self, path):
        self.sem = {}
        if path and os.path.exists(path):
            with open(path, encoding='utf-8') as f:
                for line in f:
                    if line.startswith('#') or not line.strip():
                        continue
                    lemma, g, p = line.rstrip('\n').split('\t')
                    self.sem[lemma] = (g if g != '-' else '', p == '1')

    def gender(self, u):
        ts = u.tags
        if 'f' in ts:
            return 'f'
        if 'm' in ts and 'mf' not in ts:
            return 'm'
        return self.sem.get(u.lemma, ('', False))[0]

    def person(self, u):
        ts = u.tags
        if 'ant' in ts or ('pers' in ts and 'prn' in ts) or 'tit' in u.all_tags():
            return True
        if any(l in PERSON_SUFFIX for l in u.all_lemmas()[1:]):
            return True
        return self.sem.get(u.lemma, ('', False))[1]


def unit_plural(u, prev):
    if 'pl' in u.tags:
        return True
    if prev is not None and (prev.lemma in PLURAL_CUES or
                             ('num' in prev.tags and prev.lemma not in ('一', '1', '１'))):
        return True
    if u.lemma and len(u.lemma) >= 2 and u.lemma[-1] == '々':
        return True
    return False


# -------------------------------------------------------------- mentions

def next_plural(units, k):
    """A plural cue right after the noun (りんごをたくさん, 本を三冊) or a
    coordination before it (トムとメアリー)."""
    if k + 1 < len(units) and units[k].case() in ('acc', 'nom', ''):
        n = units[k + 1]     # a floating quantifier after を/が (本を三冊, 犬がたくさん)
        if n.lemma in PLURAL_CUES or ('num' in n.tags and n.lemma not in ('一', '1', '１')):
            return True
    if k > 0:
        p = units[k - 1]
        if p.parts and p.parts[-1][0] in ('と', 'や') and \
                ('cnjcoo' in p.parts[-1][1] or 'com' in p.parts[-1][1]) and \
                units[k].case() in ('tpc', 'nom') and is_nominal(p):
            return True
    return False


class Mention:
    __slots__ = ('unit', 'lemma', 'case', 'sent', 'index', 'person', 'gender', 'plural',
                 'kind', 'clause')

    def __init__(self, unit, lex, prev, clause):
        self.unit = unit
        self.lemma = unit.lemma
        self.case = unit.case()
        self.sent = unit.sent
        self.index = unit.index
        self.person = lex.person(unit)
        self.gender = lex.gender(unit)
        self.plural = unit_plural(unit, prev)
        ts = unit.tags
        self.kind = 'pn' if 'pn' in ts else 'prn' if 'prn' in ts else 'n'
        self.clause = clause


def is_nominal(u):
    ts = u.tags
    if u.is_unknown() or not ts:
        return False
    if 'zero' in ts:
        return 'zero' in ts and u.lemma != '∅'
    if 'n' in ts and 'nz' not in ts:
        return True
    if 'pn' in ts:
        return True
    if 'prn' in ts and ('pers' in ts or ('dem' in ts and u.lemma in DEM_ANAPHORS)):
        return True
    return False


def clause_ids(units):
    """Clause number of every unit: a new clause after a predicate cohort that
    ends a clause (te-form, conjunctive particle, finite verb) or punctuation."""
    ids, c = [], 0
    for u in units:
        ids.append(c)
        ts = u.all_tags()
        if any(t in CLAUSE_END for t in ts) or 'cm' in ts:
            c += 1
        elif ('v' in ts or 'adj' in ts or 'cop' in ts) and \
                any(t in ('cvb_te', 'ifml', 'pol', 'past', 'cond') for t in ts):
            c += 1
    return ids


# -------------------------------------------------------------- features

def hfeat(name):
    return zlib.crc32(name.encode('utf-8'))


def predicate_after(units, i):
    """The predicate an argument belongs to: the next unit with a verb/adj/cop."""
    for u in units[i + 1:]:
        if u.lemma == '∅':
            continue
        ts = u.all_tags()
        if 'v' in ts or 'adj' in ts or 'cop' in ts:
            return u
        if 'sent' in ts:
            break
    return None


def zero_features(units, i, context):
    """Features for classifier A (the implied pronoun of the zero at units[i])."""
    z = units[i]
    role = next((t for t in z.tags if t in ('nom', 'acc', 'dat')), 'nom')
    hint = next((t for t in z.tags if t in ('p1', 'p2')), '')
    f = ['bias', 'role=' + role, 'hint=' + hint, 'role+hint=%s+%s' % (role, hint)]
    pred = predicate_after(units, i)
    if pred is not None:
        tags = pred.all_tags()
        lemmas = pred.all_lemmas()
        for t in tags:
            if t in ('imp', 'vol', 'des', 'pot', 'pass', 'caus', 'evid', 'hsay', 'neg', 'past',
                     'npst', 'pol', 'ifml', 'cvb_te', 'tv', 'iv', 'hon', 'mod', 'cop', 'adj',
                     'cond', 'nz'):
                f.append('ptag=' + t)
                f.append(role + '|ptag=' + t)
        for l in lemmas:
            f.append('plem=' + l)
            f.append(role + '|plem=' + l)
        f.append(role + '|head=' + lemmas[0])
        for l, ts in pred.parts[1:]:
            if 'mod' in ts:
                f.append('final=' + l)
        f.append('last=' + lemmas[-1])
    # sentence: question, other arguments, overt persons, plural address
    sent_units = [u for u in units if u.sent == z.sent]
    for u in sent_units:
        ts = u.all_tags()
        if u.surface in ('？', '?') or (u.parts and u.parts[-1][0] in ('か', 'の') and
                                        'mod' in u.parts[-1][1]):
            f.append('question')
        if 'prn' in u.tags and 'pers' in u.tags and u.lemma != '∅':
            pers = next((t for t in u.tags if t in ('p1', 'p2', 'p3')), '')
            f.append('overt=%s|%s' % (pers, u.case()))
            f.append(role + '|overt=' + pers)
        if u.lemma in P2_PLURAL_ADDRESS:
            f.append('p2pl_address')
        if 'zero' in u.tags and u is not z:
            f.append('other_zero=' + next((t for t in u.tags if t in ('nom', 'acc', 'dat')), ''))
        if u.lemma in ('「', '」') or 'lquot' in ts:
            f.append('quote')
    # discourse context (previous sentences)
    for key in ('p1', 'p2', 'p3', 'p2pl'):
        if context.get(key):
            f.append('ctx=' + key)
    return f


def pair_features(ana_kind, ana_role, ana_label, m, ana, units):
    """Features for ranker B: anaphor × candidate mention."""
    dsent = ana.sent - m.sent
    dcoh = ana.index - m.index
    f = ['bias', 'case=' + (m.case or 'none'), 'dsent=%d' % min(dsent, 3),
         'dcoh=%d' % min(dcoh // 3, 5), 'kind=' + m.kind,
         'person=%d' % m.person, 'ana=%s' % ana_kind,
         'ana+person=%s+%d' % (ana_kind, m.person),
         'ana+case=%s+%s' % (ana_kind, m.case or 'none'),
         'role+case=%s+%s' % (ana_role, m.case or 'none'),
         'sameclause=%d' % (m.sent == ana.sent and m.clause == ana.clause_id)]
    if ana_label:
        f.append('label+person=%s+%d' % (ana_label, m.person))
        if m.gender:
            f.append('label+gender=%s+%s' % (ana_label, m.gender))
        f.append('label+plural=%s+%d' % (ana_label, m.plural))
    pred = predicate_after(units, ana.index) if ana.index < len(units) else None
    if pred is not None:
        f.append('plem+person=%s+%d' % (pred.lemma, m.person))
    return f


def number_features(ana, ante, units):
    """Features for classifier C (sg/pl of a demonstrative / 3rd-person anaphor)."""
    f = ['bias', 'lemma=' + ana.lemma]
    if ante is not None:
        f.append('ante_plural=%d' % ante.plural)
        f.append('ante_person=%d' % ante.person)
    i = ana.index
    prev = units[i - 1] if i > 0 else None
    if prev is not None:
        f.append('prev=' + prev.lemma)
    pred = predicate_after(units, i)
    if pred is not None:
        f.append('plem=' + pred.lemma)
        for l in pred.all_lemmas()[1:]:
            f.append('plem2=' + l)
    for u in units:
        if u.sent == ana.sent and u.lemma in PLURAL_CUES:
            f.append('plural_cue')
    return f


# ----------------------------------------------------------------- models

class Linear:
    """Hashed sparse multinomial logistic regression (weights from JSON)."""

    def __init__(self, spec):
        self.labels = spec['labels']
        self.dim = spec['dim']
        self.w = {int(k): v for k, v in spec['w'].items()}

    def scores(self, feats):
        s = [0.0] * len(self.labels)
        for name in feats:
            row = self.w.get(hfeat(name) % self.dim)
            if row:
                for k, v in enumerate(row):
                    s[k] += v
        return s

    def probs(self, feats, allowed=None):
        s = self.scores(feats)
        idx = [k for k, l in enumerate(self.labels) if allowed is None or l in allowed]
        if not idx:
            idx = list(range(len(self.labels)))
        mx = max(s[k] for k in idx)
        ex = {k: math.exp(s[k] - mx) for k in idx}
        z = sum(ex.values())
        return {self.labels[k]: ex[k] / z for k in idx}


class Ranker:
    def __init__(self, spec):
        self.dim = spec['dim']
        self.w = {int(k): v for k, v in spec['w'].items()}

    def score(self, feats):
        return sum(self.w.get(hfeat(n) % self.dim, 0.0) for n in feats)


def load_models(path):
    if not path or not os.path.exists(path):
        return None, None, None
    with open(path, encoding='utf-8') as f:
        spec = json.load(f)
    a = Linear(spec['A']) if 'A' in spec else None
    b = Ranker(spec['B']) if 'B' in spec else None
    c = Linear(spec['C']) if 'C' in spec else None
    return a, b, c


# ---------------------------------------------------------- the resolver

class Resolver:
    def __init__(self, model=None, lexdata=None, zeros=True, overt=True, p2_number='decide',
                 window=3):
        self.A, self.B, self.C = load_models(model)
        self.lex = LexData(lexdata)
        self.zeros, self.overt = zeros, overt
        self.p2_number = p2_number
        self.window = window
        self.reset()

    def reset(self):
        self.history = []       # mentions of previous sentences (most recent last)
        self.context = {}
        self.sent_no = 0

    # --- antecedent selection ------------------------------------------
    def candidates(self, units, ana_i, mentions):
        """Mentions before the anaphor; same-clause case-marked co-arguments of a
        zero's predicate are excluded."""
        ana = units[ana_i]
        pred = predicate_after(units, ana_i) if ana.lemma == '∅' else None
        out = []
        for m in self.history + mentions:
            if m.sent == ana.sent and m.index >= ana_i:
                continue
            if m.unit is ana or m.lemma in NON_ANTECEDENTS:
                continue
            # speaker and addressee are not third-person antecedents
            if m.kind in ('prn', 'zero') and any(t in m.unit.tags for t in ('p1', 'p2')):
                continue
            if m.kind == 'zero' and m.lemma in ('私', 'あなた'):
                continue
            # case-marked co-arguments of the zero's own predicate
            if pred is not None and m.sent == ana.sent and m.clause == pred.clause_id and \
                    m.case and m.case not in ('tpc', 'gen'):
                continue
            out.append(m)
        return out

    def choose_antecedent(self, kind, role, label, ana_unit, cands, units):
        best, best_s = None, None
        for m in cands:
            # hard constraints
            if label in ('彼', '彼女', '彼ら') and not m.person:
                continue
            if label in ('それ', 'それら') and m.person:
                continue
            if label == '彼' and m.gender == 'f' or label == '彼女' and m.gender == 'm':
                continue
            if kind == 'ref' and m.case not in ('tpc', 'nom', ''):
                continue
            if self.B is not None and kind == 'zero':
                s = self.B.score(pair_features(kind, role, label, m, ana_unit, units))
            else:   # centering: topic > subject > others, recency
                s = {'tpc': 3.0, 'nom': 2.0, 'dat': 1.0, 'acc': 0.5}.get(m.case, 0.0)
                s -= 1.5 * (ana_unit.sent - m.sent) + 0.02 * max(0, ana_unit.index - m.index)
                s += 0.5 if m.kind == 'pn' else 0.0
            if best_s is None or s > best_s:
                best, best_s = m, s
        if best is not None and self.B is not None and kind == 'zero':
            none_s = self.B.score(['none_bias', 'none|ana=' + kind, 'none|label=%s' % label])
            if none_s > best_s:
                return None
        return best

    # --- zeros -------------------------------------------------------------
    def resolve_zero(self, units, i, mentions):
        z = units[i]
        role = next((t for t in z.tags if t in ('nom', 'acc', 'dat')), 'nom')
        hint = next((t for t in z.tags if t in ('p1', 'p2')), '')
        allowed = None
        if hint == 'p1':
            allowed = {'私', '私たち'}
        elif hint == 'p2':
            allowed = {'あなた', 'あなたたち'}
        feats = zero_features(units, i, self.context)
        if self.A is not None:
            probs = self.A.probs(feats, allowed)
        else:
            probs = self.rule_probs(role, hint)
        probs, salient = self.discourse_prior(units, i, mentions, role, hint, probs, feats)
        label = max(probs, key=probs.get)
        if label == 'none' and probs[label] < 0.6:
            label = max((l for l in probs if l != 'none'), key=probs.get, default='それ')
        ante = None
        number_uncertain = False
        if salient is not None and label in THIRD_PERSON | THIRD_THING and \
                self.label_from_antecedent(salient, label).replace('?', '') == label:
            ante = salient
            label = self.label_from_antecedent(salient, label)
        elif label in THIRD_PERSON | THIRD_THING:
            cands = self.candidates(units, i, mentions)
            # the antecedent decides person/thing, gender and number
            for try_label in ([label] + [l for l in ('彼', '彼女', '彼ら', 'それ', 'それら')
                                         if l != label]):
                if try_label != label and probs.get(try_label, 0) < 0.25:
                    continue
                ante = self.choose_antecedent('zero', role, try_label, z, cands, units)
                if ante is not None:
                    label = self.label_from_antecedent(ante, try_label)
                    break
        if label in ('あなた', 'あなたたち'):
            pl = probs.get('あなたたち', 0.0)
            sg = probs.get('あなた', 0.0)
            # discourse memory: an explicit plural address (皆さん、…) in this
            # sentence decides; one in the previous sentences weighs strongly
            if any(u.lemma in P2_PLURAL_ADDRESS and u.sent == z.sent for u in units) or \
                    self.context.get('p2pl'):
                pl += 3.0          # an explicit plural address decides
            label = 'あなたたち' if pl > sg else 'あなた'
            if self.p2_number == 'mark-uncertain' and abs(pl - sg) < 0.3 * (pl + sg):
                number_uncertain = True
        return label, role, ante, number_uncertain

    def discourse_prior(self, units, i, mentions, role, hint, probs, feats):
        """Discourse rules on top of the sentence-level model (which never saw
        discourse).  Centering (Walker, Iida & Cote 1994): a zero continues the
        salient referent of the previous sentence -- its topic/subject, or for
        objects and for property predicates its object; a zero subject also
        continues a zero subject of the previous sentence.  Returns (probs,
        antecedent mention or None)."""
        z = units[i]
        probs = dict(probs)
        pred = predicate_after(units, i)
        ptags = pred.all_tags() if pred is not None else []
        question = 'question' in feats
        cues = hint or any(f in feats for f in ('ptag=imp', 'ptag=vol', 'ptag=des'))
        # a vocative 皆さん、… in this sentence: the addressees are the subject
        voc = any(u.lemma in P2_PLURAL_ADDRESS and u.sent == z.sent and u.index < i and
                  k + 1 < len(units) and 'cm' in units[k + 1].tags
                  for k, u in enumerate(units))
        if voc and role == 'nom' and hint != 'p1' and 'ptag=vol' not in feats:
            return {'あなたたち': 1.0}, None
        if role == 'dat':
            # もらう/いただく: the に-argument is the giver; the speaker receives
            if pred is not None and any(l in RECEIVE for l in pred.all_lemmas()):
                for l in ('私', '私たち'):
                    probs.pop(l, None)
                if not probs:
                    probs = {'彼': 1.0}
            return probs, None
        if role == 'acc':
            # an object zero is a thing unless the model is sure of a person
            probs['それ'] = probs.get('それ', 0.0) + 0.5
        if cues:
            return probs, None
        if question and role == 'nom':
            probs['あなた'] = probs.get('あなた', 0.0) + 0.6
            return probs, None
        # generic statement: a place topic (日本では, この国では) and a plain
        # non-past predicate → people in general
        if role == 'nom' and 'npst' in ptags and any(
                u.sent == z.sent and u.index < i and u.parts and 'tpc' in u.parts[-1][1] and
                any(c in t for _, t in u.parts[1:-1] for c in PLACE_TOPIC_CASES)
                for u in units):
            probs['人'] = probs.get('人', 0.0) + 1.0
            return probs, None
        prev = [m for m in self.history + mentions
                if m.sent < z.sent and z.sent - m.sent <= 2 and m.lemma not in NON_ANTECEDENTS]
        property_pred = 'adj' in ptags or 'cop' in ptags or 'iv' in ptags or \
            (pred is not None and pred.lemma in ('ない', 'ある', 'いる'))
        # a property predicate after an object: the object (パンを焼いた。おいしかった)
        if role == 'nom' and property_pred:
            objs = [m for m in prev if m.case == 'acc' and not m.person and m.kind != 'zero']
            tops = [m for m in prev if m.case in ('tpc', 'nom') and m.kind != 'zero']
            if objs and not tops:
                m = max(objs, key=lambda m: (m.sent, m.index))
                lab = self.label_from_antecedent(m, 'それ')
                probs[lab] = probs.get(lab, 0.0) + 1.5
                return probs, m
        # continuity of a speaker/addressee zero subject
        if role == 'nom':
            chain = [m for m in prev if m.kind == 'zero' and m.case == 'nom' and
                     m.lemma in ('私', 'あなた')]
            third_topic = [m for m in prev if m.case in ('tpc', 'nom') and m.kind != 'zero']
            if chain and not third_topic:
                last = max(chain, key=lambda m: (m.sent, m.index))
                lab = {('私', False): '私', ('私', True): '私たち', ('あなた', False): 'あなた',
                       ('あなた', True): 'あなたたち'}[(last.lemma, last.plural)]
                probs[lab] = probs.get(lab, 0.0) + 1.0
                return probs, None
        def ok(m):
            return not (m.kind in ('prn', 'zero') and
                        any(t in m.unit.tags for t in ('p1', 'p2'))) and \
                not (m.kind == 'zero' and m.lemma in ('私', 'あなた'))
        prev = [m for m in prev if ok(m)]
        salient = []
        if role == 'nom':
            salient = [m for m in prev if m.case in ('tpc', 'nom')]
            if not salient and property_pred:
                salient = [m for m in prev if m.case == 'acc' and not m.person]
        else:
            salient = [m for m in prev if m.case == 'acc' and not m.person]
        if not salient:
            return probs, None
        m = max(salient, key=lambda m: (m.sent, {'tpc': 2, 'nom': 1, 'acc': 1}.get(m.case, 0),
                                        m.index))
        third = self.label_from_antecedent(m, '彼').replace('?', '')
        probs[third] = probs.get(third, 0.0) + 1.5
        return probs, m

    def label_from_antecedent(self, m, label):
        if m.person:
            if m.plural:
                return '彼ら'
            return {'f': '彼女', 'm': '彼'}.get(m.gender, '彼?')
        return 'それら' if m.plural else 'それ'

    def rule_probs(self, role, hint):
        if hint == 'p1':
            return {'私': 0.9, '私たち': 0.1}
        if hint == 'p2':
            return {'あなた': 0.9, 'あなたたち': 0.1}
        if role == 'acc':
            return {'それ': 0.7, '彼': 0.15, '彼女': 0.15}
        return {'私': 0.5, '彼': 0.3, 'あなた': 0.2}

    # --- overt anaphors ------------------------------------------------------
    def overt_kind(self, units, i):
        u = units[i]
        for r in u.readings[1:]:
            if '<prn><ref>' in r.split('+', 1)[0] and '<prn><ref>' not in u.readings[0]:
                u.readings = [r] + [x for x in u.readings if x is not r]
                u.parts = [parse_part(p) for p in split_unescaped(r, '+')]
        ts = u.tags
        if 'prn' in ts and 'ref' in ts:
            return 'ref'
        if 'prn' in ts and 'dem' in ts and u.lemma in DEM_ANAPHORS:
            return 'dem'
        if 'prn' in ts and u.lemma in PERSON_PRONOUNS:
            return 'pers'
        if u.lemma in PERSON_HEAD and i > 0 and units[i - 1].lemma in DET_PERSON:
            return 'detpers'
        return None

    # --- one sentence (line) -----------------------------------------------
    def process_line(self, line):
        units = parse_line(line)
        if not units:
            return line
        for k, u in enumerate(units):
            u.index = k
            u.sent = self.sent_no
            if 'sent' in u.tags:
                self.sent_no += 1
        cids = clause_ids(units)
        for u, c in zip(units, cids):
            u.clause_id = c
        mentions = []
        edits = {}
        for k, u in enumerate(units):
            if u.lemma == '∅' and 'zero' in u.tags:
                if not self.zeros:
                    continue
                label, role, ante, unc = self.resolve_zero(units, k, mentions)
                if label == 'none':
                    edits[k] = DELETE
                    continue
                edits[k] = self.render_zero(label, role, ante, unc)
                if ante is not None or label not in THIRD_THING:
                    mentions.append(self.zero_mention(u, label, role, ante, cids[k]))
                continue
            kind = self.overt_kind(units, k) if self.overt else None
            if kind:
                ante = self.resolve_overt(units, k, kind, mentions)
                new = self.render_overt(units, k, kind, ante)
                if new is not None:
                    edits[k] = new
                if ante is not None:
                    m = Mention(u, self.lex, units[k - 1] if k else None, cids[k])
                    m.lemma, m.person, m.plural = ante.lemma, ante.person, ante.plural
                    m.gender = m.gender or ante.gender
                    mentions.append(m)
                    continue
                if kind == 'dem':
                    continue
            if is_nominal(u):
                m = Mention(u, self.lex, units[k - 1] if k else None, cids[k])
                if next_plural(units, k):
                    m.plural = True
                    if k > 0 and is_nominal(units[k - 1]) and self.lex.person(units[k - 1]):
                        m.person = True
                mentions.append(m)
            if u.lemma in P2_PLURAL_ADDRESS:
                self.context['p2pl'] = True
            if 'prn' in u.tags and 'pers' in u.tags:
                p = next((t for t in u.tags if t in ('p1', 'p2', 'p3')), '')
                if p:
                    self.context[p] = True
                if p == 'p2' and 'sg' in u.tags:
                    self.context['p2pl'] = False
        out = self.apply_edits(line, units, edits)
        self.history = [m for m in self.history + mentions
                        if self.sent_no - m.sent < self.window]
        self.sent_no += 1
        return out

    def zero_mention(self, u, label, role, ante, clause):
        m = Mention.__new__(Mention)
        m.unit, m.lemma, m.case, m.sent, m.index = u, PRONOUN.get(label, ('', ''))[0], role, \
            u.sent, u.index
        m.person = label in ('私', '私たち', 'あなた', 'あなたたち', '彼', '彼女', '彼ら', '人')
        m.gender = ante.gender if ante is not None else {'彼': 'm', '彼女': 'f'}.get(label, '')
        m.plural = label in ('私たち', 'あなたたち', '彼ら', 'それら')
        m.kind, m.clause = 'zero', clause
        if ante is not None:      # chains: later anaphors may resolve to the antecedent
            m.lemma = ante.lemma
            m.person, m.plural = ante.person, ante.plural
        return m

    def resolve_overt(self, units, k, kind, mentions):
        u = units[k]
        label = {'dem': 'それ', 'pers': {'彼女': '彼女'}.get(u.lemma, '彼'),
                 'detpers': '', 'ref': ''}[kind]
        if kind == 'pers' and u.lemma in ('あいつ', 'そいつ', 'こいつ'):
            label = ''
        cands = self.candidates(units, k, mentions)
        if kind in ('pers', 'detpers', 'ref') and not label:
            cands = [m for m in cands if m.person]
        return self.choose_antecedent(kind, u.case(), label, u, cands, units)

    # --- rendering -----------------------------------------------------------
    def render_zero(self, label, role, ante, uncertain):
        unknown_gender = label == '彼?'
        if unknown_gender:
            label = '彼'
        lemma, tags = PRONOUN[label]
        if unknown_gender:
            tags = tags.replace('<m>', '<mf>')
        if uncertain:
            tags = tags.replace('<sg>', '<sp>').replace('<pl>', '<sp>')
        tags += '<zero><%s>' % role
        if ante is not None:
            tags += '<coref:%s>' % escape_tag(ante.lemma)
        return '^∅/%s%s$' % (lemma, tags)

    def render_overt(self, units, k, kind, ante):
        u = units[k]
        reading = u.readings[0]
        parts = split_unescaped(reading, '+')
        first = parts[0]
        add = ''
        if kind == 'dem' and '<pl>' not in first and '<sg>' not in first:
            add += '<pl>' if self.overt_plural(units, k, ante) else '<sg>'
        if kind == 'ref' and ante is not None:
            pers = 'p3'
            if ante.kind in ('prn', 'zero'):
                at = ante.unit.tags
                pers = next((t for t in at if t in ('p1', 'p2', 'p3')), 'p3')
            add += '<%s><%s>' % (pers, 'pl' if ante.plural else 'sg')
        if kind == 'detpers' and ante is not None and ante.gender and \
                '<m>' not in first and '<f>' not in first:
            first = first.replace('<n>', '<n><%s>' % ante.gender, 1)   # 人<n><f><sg>
        if ante is not None:
            add += '<coref:%s>' % escape_tag(ante.lemma)
        if not add:
            return None
        # insert after the pronoun's own tags, before later tags of the first part
        m = re.match(r'^((?:\\.|[^<])*(?:<(?:prn|pers|dem|ref|p1|p2|p3|m|f|sg|pl|n)>)*)', first)
        head = m.group(1)
        first = head + add + first[len(head):]
        new = '+'.join([first] + parts[1:])
        rest = [] if kind == 'ref' else u.readings[1:]
        return '^%s$' % '/'.join([u.surface, new] + rest)

    def overt_plural(self, units, k, ante):
        if ante is not None:          # the pronoun takes its antecedent's number
            return ante.plural
        if self.C is not None:
            p = self.C.probs(number_features(units[k], ante, units))
            return p.get('pl', 0) > p.get('sg', 0)
        return ante is not None and ante.plural

    def apply_edits(self, line, units, edits):
        if not edits:
            return line
        out, pos = [], 0
        for k, u in enumerate(units):
            if k not in edits:
                continue
            out.append(line[pos:u.start])
            if edits[k] is not DELETE:
                out.append(edits[k])
            pos = u.end
        out.append(line[pos:])
        return ''.join(out)


def escape_tag(s):
    return re.sub(r'([<>/^$\\@{}\[\]])', r'\\\1', s)


def process(sin, sout, resolver):
    for raw in sin:
        line = raw
        if '\0' in line or not line.strip():
            resolver.reset()
        sout.write(resolver.process_line(line) if line.strip() else line)
        if '\0' in line:
            sout.flush()


def main(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--zeros', action='store_true', help='resolve zero anaphors (∅)')
    ap.add_argument('--overt', action='store_true', help='resolve overt 3rd-person anaphors')
    ap.add_argument('--model', default=os.environ.get('JPN_ANAPHORA_MODEL',
                                                      os.path.join(HERE, 'jpn.zero.model.json')),
                    help='model file ("" or env JPN_ANAPHORA_MODEL="" for rules only)')
    ap.add_argument('--lexdata', default=os.path.join(HERE, 'jpn.anaphora.tsv'))
    ap.add_argument('--p2-number', choices=('decide', 'mark-uncertain'), default='decide')
    args = ap.parse_args(argv)
    if not args.zeros and not args.overt:
        args.zeros = args.overt = True
    sys.stdin.reconfigure(encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8')
    res = Resolver(args.model, args.lexdata, args.zeros, args.overt, args.p2_number)
    process(sys.stdin, sys.stdout, res)


if __name__ == '__main__':
    main(sys.argv[1:])
