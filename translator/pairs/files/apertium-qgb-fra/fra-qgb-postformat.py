"""After generation (fra→qgb): no space before
punctuation (French writes "Quoi ?"; Globasa writes "Keto?"). Adapted from apertium-qgb-spa's
spa-qgb-postformat.py without its ¿/¡ handling and its kam insertion: French yes/no questions
are marked in the source (est-ce que, inversion), and a bare "?" fragment ("... mais ?") must
not get kam. Reads and writes the Apertium stream after the post-generator."""
import re
import sys




def process(text):
    text = re.sub(r"[ \t  ]+(?=[.,;:!?…](?:\s|$|\[|[.,;:!?…\"”»)]))", "", text)
    return text


data = sys.stdin.read()
sys.stdout.write("\0".join(process(chunk) for chunk in data.split("\0")))
