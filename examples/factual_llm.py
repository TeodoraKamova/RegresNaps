"""Factual recall on PopQA: mine SAE feature patterns linked to the gold-answer loss and test them causally.

Needs a GPU and `pip install regresnaps[llm]`. Steps: collect binary SAE features at the last prompt token,
tune the five objectives and mine on the mining rows, calibrate on the held-out rows, then switch each
pattern off on held-out prompts where it fires and compare with a size-matched random control.
"""
import argparse
import json

import numpy as np
import torch
from datasets import load_dataset
from sae_lens import SAE
from transformers import AutoModelForCausalLM, AutoTokenizer

import regresnaps
from regresnaps import targets
from regresnaps.causal import test_pattern
from regresnaps.llm import LanguageModel

PROMPT = "System: Answer with a short phrase.\nQuestion: {}\nAnswer:"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-3-1b-it")
    ap.add_argument("--sae-release", default="gemma-scope-2-1b-it-res")
    ap.add_argument("--layer", type=int, default=22)
    ap.add_argument("--width", default="65k")
    ap.add_argument("--n", type=int, default=2000, help="number of PopQA questions; 0 = all")
    ap.add_argument("--trials", type=int, default=55)
    ap.add_argument("--test-top", type=int, default=20)
    ap.add_argument("--min-fire", type=int, default=0,
                    help="causally test only patterns that fire on at least this many held-out prompts (0 = no filter)")
    ap.add_argument("--out", default="popqa_patterns.json")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(device)
    sae = SAE.from_pretrained(args.sae_release, f"layer_{args.layer}_width_{args.width}_l0_medium", device=device)
    sae = sae[0] if isinstance(sae, tuple) else sae
    lm = LanguageModel(model, tok, sae, args.layer)

    data = load_dataset("akariasai/PopQA", split="test")
    if args.n:
        data = data.select(range(min(args.n, len(data))))
    prompts = [PROMPT.format(r["question"]) for r in data]
    golds = [json.loads(r["possible_answers"]) for r in data]  # every accepted answer (aliases)

    X = lm.features(prompts)
    y = targets.factual(lm, prompts, golds)

    params = {obj: regresnaps.tune(X, y, obj, n_trials=args.trials) for obj in regresnaps.OBJECTIVES}
    patterns = regresnaps.calibrate(X, y, regresnaps.mine(X, y, params))
    print(f"{len(patterns)} patterns")

    held = regresnaps.test_rows(len(prompts))
    Xh = np.asarray(X)[held] > 0
    fires_held = [int(Xh[:, r["features"]].all(1).sum()) for r in patterns]
    eligible = [r for r, k in zip(patterns, fires_held) if k >= args.min_fire]
    print(f"{len(eligible)} of {len(patterns)} patterns fire on >= {args.min_fire} of {int(held.sum())} held-out prompts")
    tested = [dict(r, **test_pattern(lm, prompts, golds, X, r["features"], threshold=0.5))
              for r in eligible[:args.test_top]]
    for r in tested:
        print(f"{r['features']}  fires {r['fires']}  cae {r['cae']:+.2f}  "
              f"breaks {r['break']} vs {r['break_random']}  repairs {r['repair']} vs {r['repair_random']}  "
              f"{r['label'] or 'not causal'}")
    with open(args.out, "w") as f:
        json.dump({"params": params, "patterns": tested}, f, indent=1)


if __name__ == "__main__":
    main()
