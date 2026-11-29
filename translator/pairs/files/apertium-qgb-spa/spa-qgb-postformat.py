"""After generation: Globasa has no inverted question/exclamation marks; a yes/no question
(¿…? with no wh-word) starts with kam [xw 01]; sentence case is qgb-case.py capitalise, the last step of the mode.
Reads and writes the Apertium stream after the post-generator."""
import re
import sys

WH = re.compile(r"\bke(to|te|loka|watu|seba|maner|pul|numer|kwanti|mul|gaya)?\b", re.I)




def question(m):
    body = m[1]
    if WH.search(body) or re.match(r"(?:\s|\[[^\]]*\])*kam\b", body, re.I):  # qgb-kam.py was first
        return body + "?"
    return "kam " + body + "?"



def process(text):
    text = re.sub(r"¿([^¿?]*)\?", question, text)
    text = text.replace("¿", "").replace("¡", "")
    return text


data = sys.stdin.read()
sys.stdout.write("\0".join(process(chunk) for chunk in data.split("\0")))
