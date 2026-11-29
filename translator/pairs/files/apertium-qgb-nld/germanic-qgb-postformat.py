"""After generation (deu/nld -> qgb); sentence case is qgb-case.py capitalise, the last step of the mode
(German/Dutch sentence starts are often lost in transfer: Der Mann hat ... -> Ixu le oko ...).

A hyphen left glued to the end of a word is dropped: Zaubertrank-Wettbewerb becomes the
Globasa compound iksirkonkurexey, and the hyphen (a blank between the two units) ends up
after it ("iksirkonkurexey- lefe"). A dash used as punctuation has spaces on both sides.
The same file lives in apertium-qgb-deu and apertium-qgb-nld; keep the two copies identical."""
import re
import sys



TRAILING_HYPHEN = re.compile(r"(?<=[^\W\d_])-(?=\s)")


def main():
    text = TRAILING_HYPHEN.sub("", sys.stdin.read())
    sys.stdout.write(text)
    sys.stdout.flush()


main()
