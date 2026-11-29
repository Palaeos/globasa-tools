"""Story mode for every X->qgb pair: narrative past without le.

Globasa marks tense only where context does not already settle it. Narrative text set in the past
(the Thirty Short Stories: 16 of 162 past-tense sentences have le) leaves the simple past
unmarked; a first-person account like the Tell-Tale Heart retelling marks it (88 of 93).
So this is a switch, not a rule: AP_SETVAR=story (alone or in a comma list, e.g.
AP_SETVAR=story,victorian), or the same list in a [<STREAMCMD:SETVAR:...>] stream command.

Transfers mark the source simple past / preterite as ^u<vbpr><nar>$ (perfects and pluperfects
stay <past>: "had been saving" -> le dupul hifazi in both modes). The generator renders <nar> as
le, so without story mode this step changes nothing. With it, outside quotations:
  ^u<vbpr><nar>$        -> dropped           (Oliver le tabasum -> Oliver tabasum)
  ^u<vbpr><nar><neg>$   -> ^no<adv>$         (le no -> no)
  other <nar> particles -> left to the generator (le).

Quotations are not narration: inside one, <nar> stays and the generator gives le
("I knew it," she said -> "Mi le kone to," te loga). The quote state is carried across lines
and reset at a blank line (a paragraph break):
  * double quotes " “ ” « » „ ‟: the tokenisers collapse them to one token whose lquot/rquot tag
    is unreliable, so each one toggles. A line that opens with a quote while one is still open
    continues it (the multi-paragraph convention: no closing mark before the new paragraph).
  * single quotes: ‘ opens; ’ or ' closes when attached to the word before it; ' opens when it
    follows a blank and is attached to the word after it. Other apostrophes are left alone.
  * 「」『』 (Japanese) nest.
  * with the argument "dashes" (pairs whose sources write dialogue with dashes: fra, spa, epo),
    a line that starts with — or ― is speech, and each further dash on it toggles between speech
    and the narrator's inset (—Lo supe —dijo ella—. Pero ...). The line end closes it.
When the state is wrong the result is the default le, never a dropped one inside speech: an
uncertain case falls back to le. QGB_STORY_DEBUG=1 reports quotations still open at a paragraph
break on stderr, labelled "(fallback: unbalanced quote)".

Period setting for the source compound perfect (the German Perfekt; transfers mark it
^u<vbpr><cprf>$, which the generator renders as le). Whether it is a perfect or a plain past
depends on when the work was written:
  * Adelung (Umstaendliches Lehrgebaeude der deutschen Sprache, 1782, I sec. 410, II sec. 677,
    680): in the written standard the Imperfekt is the tense of connected narration (the
    "Tempus historicum der Hochdeutschen"); the Perfekt presents a past event "fuer sich allein,
    und ohne Beziehung auf eine andere Begebenheit" (es hat geblitzt; er ist schon weggegangen),
    or several reported events side by side. That is the Globasa present completed, nun le.
    He notes that in Bavarian, Upper Palatine and Franconian dialects the Perfekt is itself the
    narrative tense.
  * Later spoken German (and literary dialogue that imitates it, from realism and naturalism
    on) uses the Perfekt as the ordinary past: le.
So with AP_SETVAR=year=NNNN and the pair's argument cprf-before=YYYY (deu: 1880), a work written
before YYYY gets nun le; a later one, or one with no year, keeps le. AP_SETVAR=cprf=perfect or
cprf=past overrides the year (e.g. cprf=past for an Upper German author writing dialect-coloured
dialogue). Xwexi (03.gramati/07) defines the compound tenses as reporting the status of an event
"from the point of view of the present", so a clause that places the event at a past time
(jaledin, jalenoce, ledin, nerledin, denwatu, telileli, lefe, leya) keeps le even in an older
work: gestern hat es geblitzt -> Jaledin to le ...

Dates and clock times in Globasa order (always on). Xwexi 02.darsu/20 tells time with satu
before the number: satu sabe fe soba, (satu) oco, duades lima (8:25). The texts write dates from
the smallest unit up, linked by fe: "Fe din des dua fe mesi des un", "din 1, mesi 11",
"mesi des un fe hin nyan", "mesi 11 nyan 2025". Transfers keep the source order (12 mesi des un
2025, mesi des un 12, 2025, 8.25 satu, oco satumeter, 8 ihe 25), so this step rewrites:
  day month year / month day, year      -> din D fe mesi M fe nyan Y
  day month / month day / month year    -> din D fe mesi M / mesi M fe nyan Y
  H:MM, H.MM or H h MM + hour word      -> satu H:MM   (a preposition before it becomes fe)
  N + hour word (8 uur, oco satu)       -> satu N
  preposition + year 1000-2100          -> fe nyan Y   (not before a noun: in 1990 gevallen)
  epo je la oka (kaj duono/kvarono, matene) -> satu oco(, tigades/deslima)( fe soba)
  an hour word-less hour (at eight, um acht; 1-12) -> satu N only before a part of the day
  (in the morning -> fe soba) or after a schedule verb (start, meet, arrive, open, close...):
  "left school at fourteen" is an age
  a sentence-initial date gets fe unless a verb follows (then it is the subject)
  a date right after a verb gets fe (fra le 12 novembre, spa el 12 de noviembre: the article
  is dropped)
The outdated word-list month forms mesi un un / mesi un dua become mesi des un / mesi des dua
(Xwexi 03.gramati/06: 11 = des un, 12 = des dua). A time needs a colon or an hour word: a bare
"at eight" or "8.25" is left alone.

Runs after the transfer (and any post-transfer lsx) and before lt-proc -g. Each pair copies it
from apertium-qgb (see the pair's Makefile.am)."""
import os
import re
import sys


def settings(setvar):
    """AP_SETVAR as a dict: story,year=1782 -> {"story": "", "year": "1782"}."""
    out = {}
    for item in setvar.split(","):
        key, _, val = item.strip().partition("=")
        if key:
            out[key] = val.strip()
    return out


def story_on(setvar):
    return "story" in settings(setvar)


def cprf_perfect(setvar, before):
    """True when the source compound perfect should be the present completed (nun le)."""
    opts = settings(setvar)
    if opts.get("cprf") in ("perfect", "past"):
        return opts["cprf"] == "perfect"
    year = opts.get("year", "")
    return before is not None and year.isdigit() and int(year) < before


# Settings can also come in the stream, as Apertium's preferences mechanism (and the
# translation aide) passes them: [<STREAMCMD:SETVAR:story,victorian>]. The latest one wins.
STREAMCMD = re.compile(r"\[<STREAMCMD:SETVAR:([^>]*)>\]")

# A stream line as segments: lexical units, superblanks, and single blank characters.
SEGMENT = re.compile(r"\^(?:\\.|[^$\\])*\$|\[(?:\\.|[^\]\\])*\]|\\.|.", re.S)

NAR = "^u<vbpr><nar>$"
NAR_NEG = "^u<vbpr><nar><neg>$"
CPRF = {"^u<vbpr><cprf>$": "^u<vbpr><pres><perf>$",
        "^u<vbpr><cprf><neg>$": "^u<vbpr><pres><perf><neg>$"}
# Globasa words that place a clause's event at a past time (word-list.csv glosses: yesterday,
# last night, days gone by, a few days ago, at that time, long ago, ago/before, the past).
PAST_TIME = {"jaledin", "jalenoce", "ledin", "nerledin", "denwatu", "telileli", "lefe", "leya"}
# Tags that end a clause when looking for those words.
CLAUSE_END = re.compile(r"<(?:sent|cm|punct|lpar|rpar|guio|lquot|rquot|cnjsub|cnjcoo|rel)>")

DOUBLE = set('"“”«»„‟')
SINGLE_OPEN = set("‘‚")
SINGLE_CLOSE = set("’'")
CJK_OPEN = set("「『")
CJK_CLOSE = set("」』")
DASHES = set("—―")
SPACE = set(" \t")


def lemma(seg):
    """The lemma of a lexical unit (unknown-word marks stripped), else None."""
    if not seg.startswith("^"):
        return None
    lem = seg[1:].split("<", 1)[0].split("/", 1)[0].rstrip("$")
    return lem.lstrip("*@#")


class Quotes:
    def __init__(self, dashes):
        self.dashes = dashes
        self.double = False
        self.single = False
        self.cjk = 0
        self.speech = False   # dash dialogue, this line only
        self.line_no = 0
        self.cprf_before = None   # the pair's cut-off year for the compound perfect

    def inside(self):
        return self.double or self.single or self.cjk > 0 or self.speech

    def paragraph_break(self):
        if (self.double or self.single or self.cjk) and os.environ.get("QGB_STORY_DEBUG") == "1":
            sys.stderr.write("qgb-story: line %d: quotation open at a paragraph break "
                             "(fallback: unbalanced quote; closed here)\n" % self.line_no)
        self.double = self.single = False
        self.cjk = 0

    def mark(self, ch, first, before_blank, after_blank):
        """Update the state for one quote or dash character."""
        if ch in DOUBLE:
            if not (first and self.double):
                self.double = not self.double
        elif ch in SINGLE_OPEN:
            self.single = True
        elif ch in SINGLE_CLOSE:
            if self.single and not before_blank:
                self.single = False
            elif not self.single and before_blank and not after_blank:
                self.single = True
        elif ch in CJK_OPEN:
            self.cjk += 1
        elif ch in CJK_CLOSE:
            self.cjk = max(0, self.cjk - 1)
        elif ch in DASHES and self.dashes:
            if first:
                self.speech = True
            elif self.speech or self.dialogue_line:
                self.speech = not self.speech


def past_time_in_clause(segs, i):
    """Is there a PAST_TIME word in the clause around segs[i]?"""
    for step in (-1, 1):
        j = i + step
        while 0 <= j < len(segs):
            seg = segs[j]
            if seg.startswith("^"):
                if CLAUSE_END.search(seg):
                    break
                if (lemma(seg) or "").lower() in PAST_TIME:
                    return True
            j += step
    return False


MONTHS = {"mesi " + n for n in ("un", "dua", "tiga", "care", "lima", "sisa", "sabe", "oco", "nue",
                                "des", "des un", "des dua")}
OLD_MONTHS = {"mesi un un": "mesi des un", "mesi un dua": "mesi des dua"}
HOUR_WORDS = {"satu", "satumeter", "ihe"}
NUM_WORDS = {"un", "dua", "tiga", "care", "lima", "sisa", "sabe", "oco", "nue", "des", "des un",
             "des dua", "nil"}
DIGITS = re.compile(r"\^[*@#]?(\d+)(?:<num>[^$]*)?\$")
CLOCK = re.compile(r"\^[*@#]?(\d{1,2})[:.][*@#]?(\d{2})(?:<num>[^$]*)?\$")
# "at eight" alone could be an age (left school at fourteen): an hour without an hour word is a
# clock time only before a part of the day or after a verb of scheduled events.
DAYPARTS = {"soba", "dyernuru", "axam", "noce", "midinuru", "midinoce"}
SCHEDULE_VERBS = {"xoru", "xorucu", "xornavi", "tonata", "randevu", "preata", "xorata", "ata",
                  "buka", "bukacu", "klosi", "klosicu", "fini", "finicu", "jagecu", "exbistarcu",
                  "xorestay", "xoridi", "awidi", "axamyam"}
# Esperanto day parts after a time (je la oka matene); the bidix lacks these adverbs
EPO_DAYPARTS = {"matene": "soba", "posttagmeze": "dyernuru", "vespere": "axam", "nokte": "noce"}
FE = "^fe<pr>$"
SATU = "^satu<n><nt>$"


def dt_kind(seg):
    """(kind, value) of a segment for the date/time rewrite."""
    m = DIGITS.fullmatch(seg)
    if m:
        return "num", m[1]
    m = CLOCK.fullmatch(seg)
    if m:
        return "clock", m[1] + ":" + m[2]
    if seg in ("^*je$", "^*Je$"):
        return "pr", "je"           # Esperanto je (unanalysed in the pair's trimmed analyser)
    if re.fullmatch(r"\^<det>[^$]*\$", seg):
        return "edet", seg          # an article the transfer left without a lemma (spa el/las)
    lem = lemma(seg)
    if lem is None:
        return None, None
    tags = seg.split("<", 1)[1] if "<" in seg else ""
    if lem in OLD_MONTHS:
        lem = OLD_MONTHS[lem]
    if lem in MONTHS and tags.startswith("n>"):
        return "month", seg.replace(lemma(seg), lem, 1)
    if lem in HOUR_WORDS and tags.startswith("n>"):
        return "hour", None
    if lem in NUM_WORDS and tags.startswith("num>"):
        return "numword", "^" + lem + "<num>$"     # eng number words carry a stray <pl>
    if tags.startswith("pr>"):
        return "pr", lem
    if lem.endswith("yum") and lem[:-3] in NUM_WORDS and tags.startswith("adj>"):
        return "ordinal", "^" + lem[:-3] + "<num>$"   # epo la oka -> ocoyum
    if lem == "nyan" and tags.startswith("n>"):
        return "nyan", None
    if seg in ("^.<sent>$", "^:<sent>$", "^.<punct>$", "^:<punct>$"):
        return seg[1], None
    if seg == "^,<cm>$":
        return ",", None
    return None, None


def day(v):
    return v is not None and v.isdigit() and 1 <= int(v) <= 31


def year(v):
    return v is not None and v.isdigit() and len(v) in (3, 4)


def datetime_line(line):
    """Rewrite dates and clock times on one stream line (see the module docstring)."""
    # Globasa numbers do not inflect: eng number words arrive as oco<num><pl>, which the
    # generator cannot produce (#oco)
    line = re.sub(r"(\^[^$<]+<num>)<pl>\$", r"\1$", line)
    # Esperanto ordinal day: la 12-an -> the transfer reads -an as a noun (aya); keep the number
    line = re.sub(r"(\^[*@#]?\d+\$)-\^aya<n>[^$]*\$", r"\1", line)
    segs = SEGMENT.findall(line)
    pos = [k for k, x in enumerate(segs) if not (x in SPACE)]   # content segments
    kinds = [dt_kind(segs[k]) for k in pos]
    for n, k in enumerate(pos):              # outdated month forms everywhere
        if kinds[n][0] == "month":
            segs[k] = kinds[n][1]
    out_spans = []                           # (first pos index, last pos index, replacement)
    n = 0
    while n < len(pos):
        # inside a date, de/fe between the parts is only a connector (12 de noviembre de 2025):
        # look at the next tokens without it, but count it in the span length
        idx, j = [], n
        while j < len(pos) and len(idx) < 6:
            if idx and kinds[j][0] == "pr" and kinds[j][1] in ("de", "fe") and j + 1 < len(pos) \
                    and kinds[j + 1][0] in ("month", "num"):
                j += 1
                continue
            idx.append(j)
            j += 1
        K = [kinds[x][0] for x in idx] + [None] * 6
        V = [kinds[x][1] for x in idx] + [None] * 6
        span_end = lambda ln: idx[ln - 1] - n + 1     # length in pos units for ln tokens
        rep = None
        # dates
        if K[0] == "num" and day(V[0]):
            j = 1 if K[1] != "." else 2                       # 12. November (German ordinal)
            if K[j] == "month":
                d, mon = V[0], V[j]
                if K[j + 1] == "num" and year(V[j + 1]):
                    rep, ln = ["^din<n><nt>$", d, FE, mon, FE, "^nyan<n><nt>$", V[j + 1]], j + 2
                else:
                    rep, ln = ["^din<n><nt>$", d, FE, mon], j + 1
        elif K[0] == "month":
            mon = V[0]
            if K[1] == "num" and day(V[1]) and not year(V[1]):
                j = 3 if K[2] == "," else 2
                if K[j] == "num" and year(V[j]):
                    rep, ln = ["^din<n><nt>$", V[1], FE, mon, FE, "^nyan<n><nt>$", V[j]], j + 1
                else:
                    rep, ln = ["^din<n><nt>$", V[1], FE, mon], 2
            elif K[1] == "num" and year(V[1]):
                rep, ln = [mon, FE, "^nyan<n><nt>$", V[1]], 2
        if rep is None and K[0] == "nyan" and K[1] == "num" and year(V[1]):
            rep, ln = ["^nyan<n><nt>$", V[1]], 2                # im Jahr 1990
            if n > 0 and kinds[n - 1][0] == "pr":
                segs[pos[n - 1]] = FE
        # clock times
        if rep is None:
            if K[0] == "num" and K[1] in (":", ".") and K[2] == "num" and len(V[2]) == 2 \
                    and int(V[0]) <= 24 and (K[1] == ":" or K[3] == "hour"):
                rep, ln = [SATU, V[0] + ":" + V[2]], 4 if K[3] == "hour" else 3
            elif K[0] == "clock":
                rep, ln = [SATU, V[0]], 2 if K[1] == "hour" else 1
            elif K[0] == "num" and K[1] == "hour" and int(V[0]) <= 24 and not (
                    n > 0 and kinds[n - 1] == ("pr", "dur")):
                if K[2] == "num" and len(V[2]) == 2:          # 8 h 25
                    rep, ln = [SATU, V[0] + ":" + V[2]], 3
                else:
                    rep, ln = [SATU, V[0]], 2
            elif K[0] == "numword" and K[1] == "hour" and not (
                    n > 0 and kinds[n - 1] == ("pr", "dur")):   # oco satu (not dur: a duration)
                rep, ln = [SATU, V[0]], 2
            elif K[0] == "edet" and "<f>" in V[0] and n > 0 and kinds[n - 1][0] == "pr":
                # spa a las ocho / a la una: the feminine article stands for horas
                if K[1] == "num" and K[2] in (":", ".") and K[3] == "num" and len(V[3]) == 2:
                    rep, ln = [SATU, V[1] + ":" + V[3]], 4     # a las 8:25
                elif K[1] == "numword" or (K[1] == "num" and int(V[1]) <= 24):
                    rep, ln = [SATU, V[1]], 2
                elif K[1] == "clock":
                    rep, ln = [SATU, V[1]], 2
            elif K[0] == "ordinal" and n > 0 and kinds[n - 1] == ("pr", "je"):
                # epo je la oka (+ kaj duono / kaj kvarono): hours are ordinals with la
                rep, ln = [SATU, V[0]], 1
                if True:
                    nx = [segs[pos[x]] for x in range(n + 1, min(n + 3, len(pos)))]
                    if len(nx) == 2 and lemma(nx[0]) == "ji" and lemma(nx[1]) in ("ofdua", "ofcare"):
                        rep += ["^,<cm>$", "^tigades<num>$" if lemma(nx[1]) == "ofdua"
                                else "^deslima<num>$"]
                        ln = 3
            elif (K[0] == "numword" or (K[0] == "num" and int(V[0]) <= 12)) and n > 0 \
                    and kinds[n - 1][0] == "pr" and kinds[n - 1][1] in ("fe", "cel", "wey"):
                # at eight / um acht: only before a part of the day or after a schedule verb
                nxt = [lemma(segs[pos[x]]) for x in range(n + 1, min(n + 3, len(pos)))]
                verb = lemma(segs[pos[n - 2]]) if n > 1 else None
                ends = n + 1 >= len(pos) or K[1] in (".", ",") or segs[pos[n + 1]].endswith("<sent>$")
                if (len(nxt) == 2 and kinds[n + 1][0] == "pr" and nxt[1] in DAYPARTS) or \
                        (ends and verb in SCHEDULE_VERBS):
                    rep, ln = [SATU, V[0]], 1
            if rep is not None and n > 0 and kinds[n - 1][0] == "pr":
                segs[pos[n - 1]] = FE                        # at/om/um/a/je + time -> fe
            if rep is not None:
                e = n + ln
                if e + 1 < len(pos) and kinds[e][0] == "pr" and lemma(segs[pos[e + 1]]) in DAYPARTS:
                    segs[pos[e]] = FE                        # in the morning -> fe soba
                elif e < len(pos) and lemma(segs[pos[e]]) in EPO_DAYPARTS and segs[pos[e]].startswith("^*"):
                    segs[pos[e]] = FE + " ^" + EPO_DAYPARTS[lemma(segs[pos[e]])] + "<n><nt>$"
        # a bare year after a preposition (in 1990, im Jahr..., en 1990) -> fe nyan 1990, unless a
        # noun follows (in 1990 gevallen: a count)
        if rep is None and K[0] == "num" and year(V[0]) and 1000 <= int(V[0]) <= 2100 \
                and n > 0 and kinds[n - 1][0] == "pr" and not (
                    n + 1 < len(pos) and "<n>" in segs[pos[n + 1]].replace("<n><", "<n>", 1)):
            segs[pos[n - 1]] = FE
            rep, ln = ["^nyan<n><nt>$", V[0]], 1
        if rep is not None:
            ln = span_end(ln)
            if n > 0 and kinds[n - 1][0] == "edet" and rep[0] != SATU:
                k = pos[n - 1]                      # el 12 de noviembre: no article in Globasa
                segs[k] = ""
                if k + 1 < len(segs) and segs[k + 1] in SPACE:
                    segs[k + 1] = ""
            first = n - 1 if n > 0 and kinds[n - 1][0] == "edet" else n
            after = pos[n + ln] if n + ln < len(pos) else None
            nxt_seg = segs[after] if after is not None else ""
            prev_lu = next((segs[pos[x]] for x in range(first - 1, -1, -1)
                            if segs[pos[x]].startswith("^")), None)
            starts = prev_lu is None or prev_lu.endswith("<sent>$")
            if rep[0] != SATU and starts and not re.match(r"\^[^$]*<(vblex|vbser|vbpr)>", nxt_seg) \
                    and lemma(nxt_seg) != "sen":
                # a sentence-initial date is an adverbial (Fe din des dua fe mesi des un, ...),
                # unless a verb follows: then it is the subject (November 12 is a holiday)
                rep = [FE] + rep
            if rep[0] != SATU and first > 0 and "<vblex>" in segs[pos[first - 1]] \
                    and kinds[first - 1][0] != "pr":
                rep = [FE] + rep                    # fra/spa: arriver le 12 -> ata fe din 12
            out_spans.append((n, n + ln - 1, rep))
            n += ln
        else:
            n += 1
    for a, b, rep in reversed(out_spans):
        segs[pos[a]:pos[b] + 1] = [" ".join(rep)]
    return "".join(segs)


# ---- prepositions (Xwexi 03.gramati/03 Function Words; shared by every X->qgb pair) ----
# fe is the preposition of time (at/in/on): a time noun after in/per/fal/supra/wey (in the
# morning, on Monday, por la mañana, in summer) takes fe. A count (in three days) is left alone.
TIME_NOUNS = {"soba", "dyernuru", "axam", "noce", "midinuru", "midinoce", "din", "nyan", "mesi",
              "safta", "saftafini", "satu", "minuto", "sekundo", "desnyan", "cennyan", "momento",
              "mosem", "termomosem", "xuhamosem", "bardimosem", "bijamosem", "kristodin",
              "lunadin", "marihidin", "bududin", "muxtaridin", "zuhuradin", "xanidin", "soladin"}
TIME_PREPS = {"in", "per", "fal", "supra", "wey"}
# about: after verbs of saying, thinking and knowing, Globasa has tem
SPEECH_VERBS = {"pala", "loga", "eskri", "fikir", "doxo", "audi", "jixi", "kone", "swal", "xwexi",
                "diskusi", "kanta", "xiko", "trevo"}
ABOUT_WRONG = {"supra", "de", "per", "wey", "of"}
# with: ton (together with) for people and animals, yon (using) after a verb or pronoun (cut
# it with a knife); otherwise the pair's own choice stays
WITH = {"ton", "yon", "har"}
HUMAN = {"alimyen", "bebe", "bete", "daymatre", "daypatre", "doste", "dotor", "estudiyen",
         "fembete", "femdoste", "femgami", "femixu", "femnini", "femsodar", "femtie", "femwangu",
         "gamibete", "gamisodar", "insan", "ixu", "jara", "manbete", "mangami", "manixu",
         "mannini", "mansodar", "mantie", "manwangu", "matre", "mehman", "nini", "patre",
         "person", "tie", "sodar", "gami", "wangu", "mame", "papa", "yen", "hewan", "myaw",
         "bwaw", "piu", "kawalo", "pexe"}
# phrasal prepositions are fe + noun + de: fe fronta de, fe ruke de, fe comen de ...
PHRASAL_NOUNS = {"fronta", "ruke", "comen", "kapi", "muka", "peda", "oposya", "tayti", "kosa"}
# leaving a place: from is of, not de (viene de la ciudad)
FROM_VERBS = {"ata", "preata", "xorata", "awidi", "xoridi", "exidi", "fley", "dao"}
NP_MOD = re.compile(r"\^[^$]*<(det|adj|num|prn><pos|prn><dem)[>$]")


def prep_line(line):
    """Preposition choices that follow from Globasa grammar, whatever the source language."""
    segs = SEGMENT.findall(line)
    pos = [k for k, x in enumerate(segs) if x.startswith("^")]
    lus = [segs[k] for k in pos]
    lem = [(lemma(x) or "").lower() for x in lus]
    tag = [x.split("<", 2)[1].rstrip(">$") if "<" in x else "" for x in lus]

    def head(i):
        """Index of the head of the noun phrase starting at i, skipping up to 3 modifiers."""
        j = i
        while j < len(lus) and j < i + 3 and NP_MOD.match(lus[j]) and not lus[j].startswith("^*"):
            j += 1
        return j if j < len(lus) else None

    def put(i, new):
        segs[pos[i]] = "^" + new + "<pr>$"

    for i, x in enumerate(lus):
        if tag[i] != "pr":
            continue
        h = head(i + 1)
        if h is None:
            continue
        mods = lus[i + 1:h]
        # time noun -> fe
        if lem[i] in TIME_PREPS and tag[h] == "n" and (lem[h] in TIME_NOUNS or lem[h].startswith("mesi ")) \
                and not any("<num>" in m for m in mods):
            put(i, "fe")
            continue
        # phrasal: in/cel/per fronta de -> fe fronta de; koski de handled below
        if lem[i] in ("in", "cel", "per", "supra", "dur") and h == i + 1 and lem[h] in PHRASAL_NOUNS \
                and h + 1 < len(lus) and lem[h + 1] == "de":
            put(i, "fe")
            continue
        prev = i - 1
        # about
        if lem[i] in ABOUT_WRONG and prev >= 0 and tag[prev].startswith("vb") \
                and lem[prev] in SPEECH_VERBS:
            put(i, "tem")
            continue
        # from
        if lem[i] == "de" and prev >= 0 and lem[prev] in FROM_VERBS:
            put(i, "of")
            continue
        # with
        if lem[i] in WITH:
            hl = lem[h]
            human = (tag[h] in ("np",) or (tag[h] == "prn" and "<nt>" not in lus[h])
                     or (tag[h] == "n" and (hl in HUMAN or hl.endswith("yen"))))
            # (no har rule: after a noun, "with" is mostly the verb's instrument in the gold -
            # filled their burrows with acorns, heart with joy -> yon; the pair's choice stays)
            if human:
                put(i, "ton")
            elif tag[h] == "n" and prev >= 0 and (tag[prev].startswith("vb") or tag[prev] == "prn"):
                put(i, "yon")
    # passive agent: "the agent in passive voice sentences is expressed as the direct object
    # without the need for a preposition" (Xwexi 07, Pingo beyam mi). be-V fal X -> be-V X; a
    # copula + verb with fal (spa fue escrito por el) is the same passive: sen V fal X -> be-V X
    for i, x in enumerate(lus):
        if lem[i] != "fal" or tag[i] != "pr" or i < 1 or tag[i - 1] != "vblex":
            continue
        if i >= 2 and lus[i - 2] == "^be<pfx>$":
            pass
        elif i >= 2 and lem[i - 2] == "sen" and tag[i - 2] == "vbser":
            segs[pos[i - 2]] = "^be<pfx>$"
            k = pos[i - 2] + 1
            while k < pos[i - 1]:                   # be- attaches to the verb: no blank
                segs[k] = ""
                k += 1
        else:
            continue
        k = pos[i]
        segs[k] = ""
        if k + 1 < len(segs) and segs[k + 1] in SPACE:
            segs[k + 1] = ""
    # bis zum / hasta a / jusqu'à: the "to" after finfe or xorfe is part of the same preposition
    for i, x in enumerate(lus):
        if lem[i] in ("cel", "tas") and tag[i] == "pr" and i > 0 and lem[i - 1] in ("finfe", "xorfe"):
            k = pos[i]
            segs[k] = ""
            if k + 1 < len(segs) and segs[k + 1] in SPACE:
                segs[k + 1] = ""
    # el, the direct object marker, "is typically omitted" (Xwexi 03): in SVO output it adds
    # nothing (kijken naar, wachten op -> el)
    for i, x in enumerate(lus):
        if lem[i] == "el" and tag[i] == "pr":
            k = pos[i]
            segs[k] = ""
            if k + 1 < len(segs) and segs[k + 1] in SPACE:
                segs[k + 1] = ""
    # because of: koski de -> kos
    out = "".join(segs)
    return re.sub(r"\^koski<cnjsub>\$ \^de<pr>\$", "^kos<pr>$", out)


def is_blank(seg):
    return seg is None or seg in SPACE or seg == "\n"


def process(line, q, on, perfect=False):
    """Return (line, on, perfect): the line with story mode applied outside quotations and
    the compound perfect resolved."""
    segs = SEGMENT.findall(line)
    content = [s for s in segs if s.strip() and not s.startswith("[")]
    if not content:
        q.paragraph_break()
    q.speech = False
    q.dialogue_line = False
    out = []
    skip_space = False
    first = True   # no lexical unit or visible character yet on this line
    for i, seg in enumerate(segs):
        if seg.startswith("["):
            cmd = STREAMCMD.fullmatch(seg)
            if cmd:
                on = story_on(cmd[1])
                perfect = cprf_perfect(cmd[1], q.cprf_before)
            out.append(seg)
            continue
        if seg in CPRF:
            if perfect and not past_time_in_clause(segs, i):
                seg = CPRF[seg]
            first = False
            out.append(seg)
            continue
        if skip_space:
            skip_space = False
            if seg in SPACE:
                continue
        lem = lemma(seg)
        ch = lem if lem is not None and len(lem) == 1 else (seg if lem is None and len(seg) == 1 else None)
        if ch is not None and (ch in DOUBLE or ch in SINGLE_OPEN or ch in SINGLE_CLOSE
                               or ch in CJK_OPEN or ch in CJK_CLOSE or ch in DASHES):
            prev = segs[i - 1] if i > 0 else None
            nxt = segs[i + 1] if i + 1 < len(segs) else None
            if first and ch in DASHES and q.dashes:
                q.dialogue_line = True
            q.mark(ch, first, is_blank(prev), is_blank(nxt))
        elif on and not q.inside() and seg == NAR_NEG:
            seg = "^no<adv>$"
        elif on and not q.inside() and seg == NAR:
            # drop the blank before the particle if there is one, else the blank after it
            if out and out[-1] in SPACE:
                out.pop()
            else:
                skip_space = True
            first = False
            continue
        if seg.strip():
            first = False
        out.append(seg)
    q.speech = False
    return "".join(out), on, perfect


def main():
    setvar = os.environ.get("AP_SETVAR", "")
    on = story_on(setvar)
    q = Quotes(dashes="dashes" in sys.argv[1:])
    for arg in sys.argv[1:]:
        if arg.startswith("cprf-before="):
            q.cprf_before = int(arg.split("=", 1)[1])
    perfect = cprf_perfect(setvar, q.cprf_before)
    for line in sys.stdin:
        q.line_no += 1
        line = prep_line(datetime_line(line))
        line, on, perfect = process(line, q, on, perfect)
        sys.stdout.write(line)
        sys.stdout.flush()


main()
