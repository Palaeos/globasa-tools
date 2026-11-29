"""Per-language NLP service for the X->qgb neural steps (qgb-neural.py), one process per
language so only one large encoder is in memory:

    ../../venv/bin/python qgb-nlp-service.py spa     # http://127.0.0.1:8599
    ../../venv/bin/python qgb-nlp-service.py deu     # :8600
    ../../venv/bin/python qgb-nlp-service.py nld     # :8601
    QGB_NLP_PORT=9000 ... to choose another port

English and French have their own services with the same /analyze format
(apertium-qgb-eng/eng-nlp-service.py :8597, apertium-qgb-fra/fra-nlp-service.py :8598).

Models, all openly licensed (large files outside the repo disk, see STORE):
  stanza tokenize/mwt/pos/lemma/depparse (UD treebanks; small charlm models, no transformer)
  stanza coref udcoref_xlm-roberta-lora (CorefUD) -- the one large encoder of the process.
      Dutch has no coref model: the German adapter runs on the Dutch words (zero-shot).
  stanza NER only where the training data is open: German germeval2014 (CC BY 4.0).
      (Spanish/Dutch CoNLL-2002 and English OntoNotes models are not used.)

POST /analyze {"text": "..."} ->
  {"words": [{"i", "sent", "start", "end", "text", "lemma", "upos", "feats", "head", "deprel",
              "mwt"}],                       head = global word index, -1 = root
   "coref": [[{"start", "end", "head"}, ...], ...],
   "entities": [{"start", "end", "type", "text"}]}       character offsets
Paragraphs ("\\n\\n") are sentence breaks. Results are cached by text. Inputs longer than
QGB_NLP_MAX_CHARS (4000) are analysed in pieces cut at paragraph/sentence ends, so memory stays
bounded; each piece is analysed with the last sentences of the previous one, and chains continue
through that overlap (qgb_chunks.py). A request may set "max_chars" and "overlap" (evaluation).
"""
import json
import os
import re
import sys
import threading
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, HTTPServer

LANG = sys.argv[1] if len(sys.argv) > 1 else ""
CODES = {"spa": "es", "deu": "de", "nld": "nl"}
if LANG not in CODES:
    sys.exit("usage: qgb-nlp-service.py spa|deu|nld")
PORTS = {"spa": 8599, "deu": 8600, "nld": 8601}
STORE = os.environ.get("QGB_NLP_STORE", "/media/paleos/Warehouse2/Language/Claude")
os.environ.setdefault("STANZA_RESOURCES_DIR", os.path.join(STORE, "stanza_resources"))
os.environ.setdefault("HF_HOME", os.path.join(STORE, "hf"))
PORT = int(os.environ.get("QGB_NLP_PORT", PORTS[LANG]))

import stanza                            # noqa: E402  (after the cache paths are set)
import torch                             # noqa: E402

torch.set_num_threads(int(os.environ.get("QGB_NLP_THREADS", "4")))
import qgb_stanza                       # noqa: E402  (same directory)

USE_GPU = qgb_stanza.use_gpu("QGB_NLP_CPU")   # QGB_NLP_CPU=1 forces CPU
qgb_stanza.fast_depparse()
code = CODES[LANG]
COREF_CODE = {"nl": "de"}.get(code, code)
NER = {"de": "germeval2014"}.get(code)

proc = {"tokenize": "default", "pos": "default", "lemma": "default", "depparse": "default"}
if code in ("es", "de"):
    proc["mwt"] = "default"
if NER:
    proc["ner"] = NER
if COREF_CODE == code:
    proc["coref"] = "udcoref_xlm-roberta-lora"
stanza.download(code, processors=proc, package=None, verbose=False)
nlp = stanza.Pipeline(code, processors=proc, package=None, use_gpu=USE_GPU, verbose=False)
coref_nlp = None
if COREF_CODE != code:                   # zero-shot: another language's adapter on these words
    cproc = {"tokenize": "default", "coref": "udcoref_xlm-roberta-lora"}
    stanza.download(COREF_CODE, processors=cproc, package=None, verbose=False)
    coref_nlp = stanza.Pipeline(COREF_CODE, processors=cproc, package=None, use_gpu=USE_GPU,
                                tokenize_pretokenized=True, verbose=False)

LOCK = threading.Lock()
CACHE = OrderedDict()
CACHE_SIZE = 64


def chains_of(doc, offset, words):
    """Mentions as global word indices. Spanish (and other pro-drop) models also predict zero
    mentions (an elided subject, an empty node): stanza gives their position as a tuple
    (word, empty index); they are kept as {"zero": [sentence, word, index], "head": the word the
    empty node follows (global index, clipped to the sentence)}."""
    chains = []
    for chain in doc.coref or []:
        mentions = []
        for m in chain.mentions:
            if isinstance(m.start_word, tuple) or isinstance(m.end_word, tuple):
                pos = m.start_word if isinstance(m.start_word, tuple) else m.end_word
                n = len(doc.sentences[m.sentence].words)
                anchor = offset[m.sentence] + max(0, min(int(pos[0]), n) - 1)
                mentions.append({"start": anchor, "end": anchor, "head": anchor,
                                 "zero": [m.sentence, *map(int, pos)]})
                continue
            start = offset[m.sentence] + m.start_word
            end = offset[m.sentence] + m.end_word
            inside = range(start, end)
            head = next((j for j in inside if words[j]["head"] not in inside), start)
            mentions.append({"start": start, "end": end, "head": head})
        chains.append(mentions)
    return chains


MAX_CHARS = int(os.environ.get("QGB_NLP_MAX_CHARS", "4000"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qgb_chunks  # noqa: E402
_SPLIT = re.compile(r"(?<=\n\n)|(?<=[.!?…»”\"])\s+(?=[A-ZÁÉÍÓÚÑÄÖÜ¿¡«“\"(])")


def analyze(text, max_chars=None, overlap=True):
    """Pieces of at most MAX_CHARS with overlapping context (qgb_chunks.py): coreference chains
    continue across the cuts."""
    return qgb_chunks.analyze_long(text, analyze_piece, max_chars or MAX_CHARS, overlap,
                                   char_lists=("entities",), split=_SPLIT)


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
                    "text": w.text, "lemma": w.lemma or w.text, "upos": w.upos,
                    "feats": w.feats or "", "deprel": w.deprel, "mwt": mwt,
                    "head": (offset[si] + w.head - 1) if w.head else -1,
                })
    if coref_nlp is None:
        chains = chains_of(doc, offset, words)
    else:
        doc2 = coref_nlp([[w.text for w in s.words] for s in doc.sentences])
        chains = chains_of(doc2, offset, words)   # same words, same sentence split
    entities = [{"start": e.start_char, "end": e.end_char, "type": e.type, "text": e.text}
                for e in (doc.ents if NER else [])]
    return {"words": words, "coref": chains, "entities": entities}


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


# warm-up: the first analysis initialises the kernels (on GPU ~6 s); do it before serving
analyze_piece({"spa": "La casa es grande.", "deu": "Das Haus ist groß.",
               "nld": "Het huis is groot."}[LANG])
print(f"qgb-nlp-service {LANG} on http://127.0.0.1:{PORT} {qgb_stanza.vram()}", file=sys.stderr, flush=True)
HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
