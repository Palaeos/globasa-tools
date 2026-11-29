"""Shared stanza set-up for the X->qgb NLP services (qgb-nlp-service.py, and via sys.path
apertium-qgb-eng/eng-nlp-service.py and apertium-qgb-fra/fra-nlp-service.py).

  use_gpu(cpu_env)   True when CUDA is available, unless the environment variable cpu_env
                     (QGB_NLP_CPU, FRA_NLP_CPU, ...) is "1". Measured 2026-11-26 (spa service,
                     3,060 chars): CPU 4.9 s, RTX 4060 Ti 0.72 s per request.
  fast_depparse()    stanza's depparse decodes every sentence's tree with a Python
                     Chu-Liu-Edmonds (~20% of a GPU request). globasa_fast (rust/globasa_fast,
                     ../../setup.sh --fast) has a literal port that returns the same trees; this
                     swaps it in. Without the extension stanza's own decoder runs, labelled.
  vram()             "peak VRAM x.x GB" for the startup line ("" on CPU).
"""
import os
import sys


def use_gpu(cpu_env):
    import torch
    if os.environ.get(cpu_env) == "1":
        print(f"device: CPU ({cpu_env}=1)", file=sys.stderr, flush=True)
        return False
    if not torch.cuda.is_available():
        print("device: CPU (fallback: no CUDA)", file=sys.stderr, flush=True)
        return False
    print(f"device: {torch.cuda.get_device_name(0)}", file=sys.stderr, flush=True)
    return True


def fast_depparse():
    if os.environ.get("GLOBASA_FAST") == "0":
        print("depparse decoder: stanza's Python (fallback: GLOBASA_FAST=0)", file=sys.stderr, flush=True)
        return False
    try:
        import globasa_fast
    except ImportError:
        print("depparse decoder: stanza's Python (fallback: globasa_fast not built; "
              "./setup.sh --fast)", file=sys.stderr, flush=True)
        return False
    import numpy as np
    from stanza.models.depparse import head_constraints, model

    stanza_decoder = model.chuliu_edmonds_one_root

    def chuliu_edmonds_one_root(scores):
        tree = globasa_fast.chuliu_edmonds_one_root(np.ascontiguousarray(scores, dtype=np.float64))
        return stanza_decoder(scores) if tree is None else tree     # None: NaN scores

    # both modules import the function by name, so both names are replaced
    model.chuliu_edmonds_one_root = chuliu_edmonds_one_root
    head_constraints.chuliu_edmonds_one_root = chuliu_edmonds_one_root
    print("depparse decoder: globasa_fast (Rust)", file=sys.stderr, flush=True)
    return True


def vram():
    import torch
    if not torch.cuda.is_available():
        return ""
    return f"peak VRAM {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB"
