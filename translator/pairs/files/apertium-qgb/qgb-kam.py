"""After generation, before the pair's postformat (shared by the X->qgb pairs; copied at build):
the [KAM] superblank that qgb-neural.py puts before a yes/no question becomes "kam " in front
of the sentence's first word (after opening quotes/dashes), unless the sentence already starts
with kam (English do-questions, Spanish ¿…?) [xwexi 09: kam + the declarative sentence].
[NOKAM] (fragment or wh-question) is removed together with a following ¿.
Reads and writes the Apertium stream after the post-generator."""
import re
import sys

MARK = re.compile(r"\[KAM\]((?:\s|\[[^\]]*\]|[\"“«‘'(—–¿¡-])*)(\S*)")

# Globasa pronouns/function words whose sentence-initial capital moves to kam (the postformat
# capitalises kam); any other word (a name) keeps its capital
LOWER_AFTER_KAM = {"mi", "yu", "te", "to", "imi", "uyu", "ete", "oto", "ren", "se", "hin", "den",
                   "moy", "nil", "ali", "un", "eger", "hay", "misu", "yusu", "tesu", "tosu",
                   "imisu", "uyusu", "etesu", "otosu", "sesu", "no", "le", "xa", "nun", "du"}


def insert(m):
    lead, word = m[1], m[2]
    if word.lower().startswith("kam") and (len(word) == 3 or not word[3].isalpha()):
        return lead + word
    # a ¿ later in the same question (Spanish "Mañana, ¿vienes?"): the postformat's ¿…? rule
    # puts kam at the ¿, so this marker would double it
    rest = m.string[m.end():]
    q = rest.find("?")
    if "¿" in (rest[:q] if q >= 0 else rest):
        return lead + word
    if word[:1].isupper() and word.rstrip(",.;:!?").lower() in LOWER_AFTER_KAM:
        word = word[:1].lower() + word[1:]
    return lead + "kam " + word


# [NOKAM]: the parse found a fragment or a wh-question; drop a following ¿ so that the Spanish
# postformat's ¿…? rule adds no kam (Globasa has no ¿ anyway).
NOKAM = re.compile(r"¿?((?:\s|\[[^\]]*\])*)\[NOKAM\]((?:\s|\[[^\]]*\]|[\"“«‘'(—–-])*)¿?")


def process(chunk):
    return NOKAM.sub(lambda m: m[1] + m[2], MARK.sub(insert, chunk))


data = sys.stdin.read()
sys.stdout.write("\0".join(process(chunk) for chunk in data.split("\0")))
