"""Local English NLP service for the eng->qgb neural steps (eng-qgb-neural.py).

Run it once, from an environment that has stanza and wn installed:

    ../../venv/bin/python eng-nlp-service.py      # from this directory; http://127.0.0.1:8597
    ENG_NLP_PORT=9000 ../../venv/bin/python eng-nlp-service.py
    ENG_NLP_CPU=1 ...                              # force CPU
    ENG_NLP_WN_DIR=/path/to/wn_data ...            # wn data directory (default ~/.wn_data)

The pipeline steps are plain python3 -I scripts that POST the reconstructed English text here
and pass the stream through unchanged (with a fallback note on stderr) when the service is not
running, so the pair still works without it.

Models: all trained on openly licensed data.
  POS + depparse  stanza combined_electra-large (UD English EWT/GUM/..., CC BY-SA)
  second tagger   stanza gum_electra-large (GUM, CC BY) -- the client prunes only where both agree
  coreference     stanza gum-nospeakers_roberta-large-lora (GUM, CC BY); OntoNotes models avoided
  noun lexnames   Open English WordNet 2024 (oewn:2024, CC BY 4.0)

POST /analyze  {"text": "..."}  ->
  {"words": [{"i", "sent", "start", "end", "text", "lemma", "upos", "xpos", "xpos2", "feats",
              "head", "deprel", "mwt", "lexfiles"?}],
   "coref": [[{"start": word i, "end": word i (exclusive), "head": word i}, ...], ...]}
Word "head" is a global word index (-1 = root). Paragraphs ("\\n\\n") are sentence breaks.
Results are cached by text, so the pos and coref steps of one translation share one analysis.
"""
import json
import os
import sys
import threading
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, HTTPServer

import stanza
import wn

PORT = int(os.environ.get("ENG_NLP_PORT", "8597"))
USE_GPU = os.environ.get("ENG_NLP_CPU") != "1"

MAIN = {"tokenize": "combined", "mwt": "combined", "pos": "combined_electra-large",
        "lemma": "combined_charlm", "depparse": "combined_electra-large",
        "coref": "gum-nospeakers_roberta-large-lora"}
SECOND = {"tokenize": "combined", "pos": "gum_electra-large"}

stanza.download("en", processors=MAIN, package=None, verbose=False)
stanza.download("en", processors=SECOND, package=None, verbose=False)
nlp = stanza.Pipeline("en", processors=MAIN, package=None, use_gpu=USE_GPU, verbose=False)
nlp2 = stanza.Pipeline("en", processors=SECOND, package=None, tokenize_pretokenized=True,
                       use_gpu=USE_GPU, verbose=False)
# ENG_NLP_WN_DIR: wn data directory (the sandbox hides ~/.wn_data; a copy lives on
# /media/paleos/Warehouse2/Language/Claude/wn_data)
if os.environ.get("ENG_NLP_WN_DIR"):
    wn.config.data_directory = os.environ["ENG_NLP_WN_DIR"]
try:
    wordnet = wn.Wordnet("oewn:2024")
except wn.Error:
    wn.download("oewn:2024")
    wordnet = wn.Wordnet("oewn:2024")

LOCK = threading.Lock()                 # single-threaded server (wn sqlite, stanza); kept for safety
CACHE = OrderedDict()
CACHE_SIZE = 256


def lexfiles(lemma):
    return sorted({s.lexfile() for s in wordnet.synsets(lemma, pos="n")})


def analyze_piece(text):
    doc = nlp(text)
    words, offset = [], []
    for si, sent in enumerate(doc.sentences):
        offset.append(len(words))
        for tok in sent.tokens:
            mwt = len(tok.words) > 1
            for w in tok.words:
                words.append({
                    "i": len(words), "sent": si,
                    "start": tok.start_char, "end": tok.end_char,
                    "text": w.text, "lemma": w.lemma or w.text, "upos": w.upos, "xpos": w.xpos,
                    "feats": w.feats or "", "deprel": w.deprel, "mwt": mwt,
                    "head": (offset[si] + w.head - 1) if w.head else -1,
                })
    # second tagger on the same words
    doc2 = nlp2([[w.text for w in s.words] for s in doc.sentences])
    k = 0
    for s in doc2.sentences:
        for w in s.words:
            words[k]["xpos2"] = w.xpos
            k += 1
    for w in words:
        if w["upos"] == "NOUN":
            w["lexfiles"] = lexfiles(w["lemma"].lower())
    chains = []
    for chain in doc.coref or []:
        mentions = []
        for m in chain.mentions:
            start = offset[m.sentence] + m.start_word
            end = offset[m.sentence] + m.end_word
            inside = range(start, end)
            head = next((j for j in inside if words[j]["head"] not in inside), start)
            mentions.append({"start": start, "end": end, "head": head})
        chains.append(mentions)
    return {"words": words, "coref": chains}


# Long inputs: pieces of at most ENG_NLP_MAX_CHARS with overlapping context (qgb_chunks.py), so
# memory stays bounded and chains continue across the cuts.
MAX_CHARS = int(os.environ.get("ENG_NLP_MAX_CHARS", os.environ.get("QGB_NLP_MAX_CHARS", "4000")))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "apertium-qgb"))
import qgb_chunks  # noqa: E402
import qgb_stanza  # noqa: E402

qgb_stanza.fast_depparse()       # stanza's tree decoder in Rust when built (same trees)


def analyze(text, max_chars=None, overlap=True):
    return qgb_chunks.analyze_long(text, analyze_piece, max_chars or MAX_CHARS, overlap,
                                   char_lists=(), word_lists=())


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/analyze":
            self.send_error(404)
            return
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text = body["text"]
        # optional: max_chars / overlap (evaluation of the piecewise analysis)
        key = (text, body.get("max_chars"), body.get("overlap", True))
        with LOCK:
            if key in CACHE:
                CACHE.move_to_end(key)
                result = CACHE[key]
            else:
                result = analyze(text, body.get("max_chars"), body.get("overlap", True))
                CACHE[key] = result
                if len(CACHE) > CACHE_SIZE:
                    CACHE.popitem(last=False)
        data = json.dumps(result).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


print(f"eng-nlp-service on http://127.0.0.1:{PORT} (gpu={USE_GPU})", file=sys.stderr)
HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
