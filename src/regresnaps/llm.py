"""Language model + SAE: feature collection, gold-answer loss, greedy answers and pattern ablation."""
import re
from contextlib import contextmanager

import numpy as np
import torch

LEADING_WORDS = {"the", "a", "an", "in", "of", "on", "at", "to", "from", "for", "during", "by", "with", "as"}


class LanguageModel:
    """Wraps a chat model and an SAE attached to the residual stream after `layer`."""

    def __init__(self, model, tokenizer, sae, layer):
        self.model, self.tok, self.sae, self.layer = model.eval(), tokenizer, sae, layer
        self.device = next(model.parameters()).device
        self.W_dec = sae.W_dec.detach()
        self._ablate = None
        self._record = False
        self._last_codes = None
        self._block().register_forward_hook(self._hook)

    def _block(self):
        m = self.model
        for path in ("model.language_model.layers", "language_model.model.layers", "model.layers"):
            obj = m
            try:
                for attr in path.split("."):
                    obj = getattr(obj, attr)
                return obj[self.layer]
            except AttributeError:
                continue
        raise ValueError("could not find the decoder layers of this model")

    def _hook(self, module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        if self._ablate is None and not self._record:
            return output
        codes = self.sae.encode(h.to(torch.float32))
        if self._record:
            self._last_codes = codes[0, -1].detach().float().cpu().numpy()
        if self._ablate is None:
            return output
        f = self._ablate
        h = h - (codes[..., f] @ self.W_dec[f]).to(h.dtype)
        return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h

    @contextmanager
    def ablated(self, features):
        """Zero-ablate the given SAE features at every position: h <- h - sum_f c_f W_f^dec."""
        self._ablate = [int(f) for f in features] if features is not None else None
        try:
            yield
        finally:
            self._ablate = None

    def prompt_ids(self, prompt):
        text = self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                            add_generation_prompt=True)
        return self.tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)

    @torch.no_grad()
    def features(self, prompts):
        """Binary SAE features at the last prompt token, one row per prompt."""
        rows = []
        self._record = True
        try:
            for p in prompts:
                self.model(self.prompt_ids(p))
                rows.append(self._last_codes > 0)
        finally:
            self._record = False
        return np.stack(rows).astype(np.uint8)

    def gold_first_token_ids(self, golds):
        """First tokens of every accepted way to begin the answer: each alias as written, lower-, upper- and
        title-cased, with and without a leading space, and without a leading article or preposition."""
        ids = set()
        for g in golds_list(golds):
            words = g.split()
            bases = {g}
            if len(words) > 1 and words[0].lower() in LEADING_WORDS:
                bases.add(" ".join(words[1:]))
            for b in bases:
                for form in {b, b.lower(), b.upper(), b[0].upper() + b[1:].lower()}:
                    for prefix in ("", " "):
                        t = self.tok.encode(prefix + form, add_special_tokens=False)
                        if t:
                            ids.add(t[0])
        return sorted(ids)

    @torch.no_grad()
    def answer_loss(self, prompt, golds):
        """Gold-answer loss L(p, a) = -log sum over accepted first tokens t of p(t | p).

        golds is one answer or a list of accepted answers (aliases).
        """
        logits = self.model(self.prompt_ids(prompt)).logits[0, -1].float()
        logp = torch.log_softmax(logits, -1)
        ids = torch.tensor(self.gold_first_token_ids(golds), device=logp.device)
        return float(-torch.logsumexp(logp[ids], 0))

    @torch.no_grad()
    def answer(self, prompt, max_new_tokens=8):
        """Greedy answer, first line only."""
        ids = self.prompt_ids(prompt)
        stops = {self.tok.eos_token_id, self.tok.convert_tokens_to_ids("<end_of_turn>")}
        out = []
        for _ in range(max_new_tokens):
            nxt = int(self.model(ids).logits[0, -1].argmax())
            if nxt in stops:
                break
            out.append(nxt)
            ids = torch.cat([ids, torch.tensor([[nxt]], device=self.device)], 1)
        return self.tok.decode(out).strip().split("\n")[0][:40]


def golds_list(golds):
    """One accepted answer or a list of them (e.g. a gold answer and its aliases), as a list of strings."""
    golds = [golds] if isinstance(golds, str) or not hasattr(golds, "__iter__") else golds
    return [str(g).strip() for g in golds if str(g).strip()]


def _matches(answer, gold):
    try:
        g = float(gold.replace(",", ""))
        return any(abs(float(m) - g) < 1e-9 for m in re.findall(r"-?\d+(?:\.\d+)?", str(answer).replace(",", "")))
    except ValueError:
        return re.search(r"\b" + re.escape(gold) + r"\b", str(answer), re.I) is not None


def is_correct(answer, golds):
    """True if the answer contains any accepted answer: numbers must match a number in the answer, text must
    appear as a whole word (case-insensitive)."""
    return any(_matches(answer, g) for g in golds_list(golds))
