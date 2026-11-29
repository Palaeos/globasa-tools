"""Local French NLP service for the fra->qgb neural steps (fra-qgb-neural.py).

Run it once, from the repo venv, from this directory:

    ../../venv/bin/python fra-nlp-service.py        # http://127.0.0.1:8598
    FRA_NLP_PORT=9001 ../../venv/bin/python fra-nlp-service.py
    FRA_NLP_INT8=0 ...                              # keep the spaCy encoder in fp32

The pipeline steps are plain python3 -I scripts that POST the reconstructed French text here
and pass the stream through unchanged (with a fallback note on stderr) when the service is not
running, so the pair still works without it.

Models (openly licensed; large files live outside the repo disk, see the paths below):
  noun gender    spaCy fr_dep_news_trf 3.8 (camembert-base, UD French Sequoia), loaded by path;
                 its encoder is int8-quantized at load (same Gender scores on test, 42% of the
                 size). Needs spacy-curated-transformers 0.3.1, curated-transformers 0.1.1,
                 curated-tokenizers 0.0.10 and sentencepiece, installed with --no-deps (the
                 model's protobuf<3.21 pin is not needed; downgrading protobuf breaks stanza).
  names          stanza fr ner wikinergold_charlm (WikiNER, CC BY 4.0): PER entities count
                 as person antecedents (te) in fra-qgb-neural.py coref.
  coreference    stanza fr udcoref_xlm-roberta-lora (CorefUD French) + combined tokenize/mwt/
                 pos/lemma/depparse (UD French treebanks).

POST /analyze  {"text": "..."}  ->
  {"words": [{"i", "sent", "start", "end", "text", "lemma", "upos", "feats", "head",
              "deprel", "mwt"}],                    stanza words; head = global index, -1 root
   "coref": [[{"start", "end", "head"}, ...], ...],  word indices (end exclusive)
   "nouns": [{"start", "end", "text", "pos", "gender"}],  spaCy NOUN/PROPN tokens
   "entities": [{"start", "end", "type", "text"}]}  stanza NER (WikiNER: PER LOC ORG MISC),
                                                   word indices; FRA_NLP_NER=0 leaves it out
Paragraphs ("\\n\\n") are sentence breaks. Texts longer than QGB_NLP_MAX_CHARS (4000) are
analysed in pieces cut at paragraph/sentence ends (bounded memory), each with the last sentences
of the previous piece, so chains continue across the cuts (apertium-qgb/qgb_chunks.py). Results are cached by text, so the gender and coref
steps of one translation share one analysis.
"""
import json
import os
import re
import sys
import threading
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, HTTPServer

STORE = os.environ.get("FRA_NLP_STORE", "/media/paleos/Warehouse2/Language/Claude")
os.environ.setdefault("STANZA_RESOURCES_DIR", os.path.join(STORE, "stanza_resources"))
os.environ.setdefault("HF_HOME", os.path.join(STORE, "hf"))
SPACY_MODEL = os.environ.get("FRA_SPACY_MODEL", os.path.join(
    STORE, "spacy_models/fr_dep_news_trf_whl/fr_dep_news_trf/fr_dep_news_trf-3.8.0"))
PORT = int(os.environ.get("FRA_NLP_PORT", "8598"))
INT8 = os.environ.get("FRA_NLP_INT8", "1") != "0"

import spacy                             # noqa: E402  (after the cache paths are set)
import stanza                            # noqa: E402
import torch                             # noqa: E402

torch.set_num_threads(int(os.environ.get("FRA_NLP_THREADS", "4")))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "apertium-qgb"))
import qgb_stanza                       # noqa: E402

USE_GPU = qgb_stanza.use_gpu("FRA_NLP_CPU")   # stanza only; spaCy stays on CPU (int8)
qgb_stanza.fast_depparse()

nlp_sp = spacy.load(SPACY_MODEL, exclude=["parser", "lemmatizer"])
if INT8:
    for node in nlp_sp.get_pipe("transformer").model.walk():
        for shim in node.shims:
            if isinstance(getattr(shim, "_model", None), torch.nn.Module):
                shim._model = torch.ao.quantization.quantize_dynamic(
                    shim._model, {torch.nn.Linear}, dtype=torch.qint8)

PROC = {"tokenize": "combined", "mwt": "combined", "pos": "combined_charlm",
        "lemma": "combined_nocharlm", "depparse": "combined_charlm",
        "coref": "udcoref_xlm-roberta-lora"}
if os.environ.get("FRA_NLP_NER", "1") != "0":       # person names for coref (WikiNER, CC BY)
    PROC["ner"] = "wikinergold_charlm"
stanza.download("fr", processors=PROC, package=None, verbose=False)
nlp_st = stanza.Pipeline("fr", processors=PROC, package=None, use_gpu=USE_GPU, verbose=False)

LOCK = threading.Lock()
CACHE = OrderedDict()
CACHE_SIZE = 64


def analyze_piece(text):
    doc = nlp_st(text)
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
    nouns = [{"start": t.idx, "end": t.idx + len(t.text), "text": t.text, "pos": t.pos_,
              "gender": ",".join(t.morph.get("Gender"))}
             for t in nlp_sp(text) if t.pos_ in ("NOUN", "PROPN")]
    entities = []
    for ent in getattr(doc, "ents", None) or []:
        inside = [w["i"] for w in words if ent.start_char <= w["start"] < ent.end_char]
        if inside:
            entities.append({"start": inside[0], "end": inside[-1] + 1, "type": ent.type,
                             "text": ent.text, "start_char": ent.start_char,
                             "end_char": ent.end_char})
    return {"words": words, "coref": chains, "nouns": nouns, "entities": entities}


MAX_CHARS = int(os.environ.get("QGB_NLP_MAX_CHARS", "4000"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "apertium-qgb"))
import qgb_chunks  # noqa: E402
_SPLIT = re.compile(r"(?<=\n\n)|(?<=[.!?…»”\"])\s+(?=[A-ZÀÂÇÉÈÊËÎÏÔÙÛÜŒ«“\"(—–-])")


def analyze(text, max_chars=None, overlap=True):
    """stanza + spaCy piecewise with overlapping context (apertium-qgb/qgb_chunks.py): nouns
    carry character offsets, entities word indices; chains continue across the cuts."""
    return qgb_chunks.analyze_long(text, analyze_piece, max_chars or MAX_CHARS, overlap,
                                   char_lists=("nouns",), word_lists=("entities",), split=_SPLIT)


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


analyze_piece("La maison est grande.")    # warm-up before serving (on GPU ~6 s)
print(f"fra-nlp-service on http://127.0.0.1:{PORT} (spaCy int8={INT8}) {qgb_stanza.vram()}",
      file=sys.stderr, flush=True)
HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
