"""After generation (qgb→spa): a question gets ¿ and an exclamation ¡ at its start [Spanish
orthography]; sentence case is qgb-case.py capitalise, the last step of the mode;
no space before punctuation. Reads and writes the Apertium stream after the post-generator."""
import re
import sys

START = r'((?:^|(?<![.…])[.!?](?![.…])["”»]?)(?:\s|\[[^\]]*\])*["“«]?)'


def invert(text):
    """¿…? / ¡…! around each sentence that ends in ? / ! and has no opening mark."""
    def mark(m):
        body, end = m[2], m[3]
        opener = "¿" if end == "?" else "¡"
        if opener in body:
            return m[0]
        lead = re.match(r'(\s*(?:\[[^\]]*\])*\s*["“«]?)', body)[1]
        return m[1] + lead + opener + body[len(lead):] + end
    # a sentence starts at the text start, after . ! ? … and blanks, or at a line start: in the
    # stream a line break is a superblank ([\n]), so the line begins right after its "]"
    return re.sub(r'(^|(?<=[.!?…])\s+|(?<=\n\])|(?<=\n)(?!\]))([^.!?…]+?)([?!])', mark, text)



APOCOPE = {"bueno": "buen", "malo": "mal", "primero": "primer", "tercero": "tercer",
           "alguno": "algún", "ninguno": "ningún", "grande": "gran"}


def apocope(text):
    """bueno/malo/primero … directly before a word (the noun) shorten: un buen padre.
    The qgb-spa rtx puts only these prenominal adjectives in that position."""
    return re.sub(r"\b(" + "|".join(APOCOPE) + r")\s+(?!(?:y|o|e|u|de|que|como|para|en)\b)(?=[^\W\d_])",
                  lambda m: APOCOPE[m[1]] + " ", text)


def process(text):
    text = re.sub(r"[ \t]+(?=[.,;:!?…](?:\s|$|\[|[.,;:!?…\"”»)]))", "", text)
    return invert(apocope(text))


data = sys.stdin.read()
sys.stdout.write("\0".join(process(chunk) for chunk in data.split("\0")))
