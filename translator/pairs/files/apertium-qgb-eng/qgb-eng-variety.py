"""Last step of the qgb-eng mode: American respelling for AP_SETVAR=eng_variety=US.

The English generator is the British build, so the output is in British
spelling. When the stream variable eng_variety is US (the `apertium` driver
injects [<STREAMCMD:SETVAR:...>] into the stream), each word in
qgb-eng.us-spelling.tsv is respelt (colour -> color, Realised -> Realized),
keeping its capitalisation. Superblanks ([...]) and stream commands pass
through untouched. Any other value, or no variable: the text is unchanged.
Handles null-flushed input (apertium -z): each \\0-terminated chunk is
processed and flushed on its own.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SETVAR = re.compile(r"\[<STREAMCMD:SETVAR:([^>]*)>\]")
BLOCK = re.compile(r"(\[<STREAMCMD:[^>]*>\]|\[[^\]]*\]|\\.)")
WORD = re.compile(r"[A-Za-z]+")

spell = {}
with open(os.path.join(HERE, "qgb-eng.us-spelling.tsv"), encoding="utf-8") as f:
    for line in f:
        if line.startswith("#") or "\t" not in line:
            continue
        gb, us = line.rstrip("\n").split("\t")
        spell[gb] = us

state = {"us": False}


def respell(m):
    w = m.group(0)
    us = spell.get(w.lower())
    if not us:
        return w
    if w.isupper() and len(w) > 1:
        return us.upper()
    if w[0].isupper():
        return us[0].upper() + us[1:]
    return us


def process(text):
    out = []
    for piece in BLOCK.split(text):
        if not piece:
            continue
        m = SETVAR.fullmatch(piece)
        if m:
            vars_ = dict(kv.split("=", 1) if "=" in kv else (kv, "") for kv in m.group(1).split(","))
            state["us"] = vars_.get("eng_variety", "").upper() == "US"
            out.append(piece)
        elif BLOCK.fullmatch(piece):
            out.append(piece)
        else:
            out.append(WORD.sub(respell, piece) if state["us"] else piece)
    return "".join(out)


data = sys.stdin.read()
chunks = data.split("\0")
for i, chunk in enumerate(chunks):
    sys.stdout.write(process(chunk))
    if i < len(chunks) - 1:
        sys.stdout.write("\0")
        sys.stdout.flush()
