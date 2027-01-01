import random

import torch

from gatedvcd.blank import blank_pixel_values
from gatedvcd.chair import Chair
from gatedvcd.combined import MultiBranchHF
from gatedvcd.rewrite import finished_mentions, generate_rewrite, random_detector

from test_llava_tiny import make_inputs, model  # noqa: F401

CHAIR = Chair([["dog"], ["cat", "kitten"], ["car"], ["train"], ["traffic light"], ["fork"], ["person", "man"]])
VOCAB = ["</s>", " a", " dog", " and", " cat", " car", "pet", " fork", "."]
EOS = 0


def flag_words(*words):
    """Detector that recognises words by the token id stored as a fake 'entropy'."""
    ids = {VOCAB.index(" " + w) for w in words}
    return lambda f: (f["entropy"], f["entropy"] in ids)


class ScriptedLM:
    """Next-token preferences depend only on the text so far; checks that rollback keeps state in sync."""
    eos_token_ids = {EOS}

    def __init__(self, prefs):
        self.prefs, self.fed = prefs, []

    def logits(self):
        order = self.prefs.get(self.decode(self.fed), ["</s>"])
        out = torch.full((len(VOCAB),), -20.0)
        for rank, w in enumerate(order):
            out[VOCAB.index(w)] = 5.0 - rank
        return out

    def prefill(self):
        return self.logits(), {}

    def step(self, tok):
        self.fed.append(tok)
        return self.logits(), {}

    def rollback(self, n):
        del self.fed[n:]

    def decode(self, ids):
        return "".join(VOCAB[i] for i in ids if i != EOS).strip()


def run(prefs, detect, monkeypatch, **kw):
    import gatedvcd.rewrite as rw
    monkeypatch.setattr(rw, "step_features", lambda lv, lb, k, tok: {"entropy": tok, "top1_prob": 0.5})
    return generate_rewrite(ScriptedLM(prefs), CHAIR, detect, **kw)


PREFS = {"": [" a"], "a": [" dog"], "a dog": [" and"], "a dog and": [" a"], "a dog and a": [" fork", " cat", " car"],
         "a dog and a fork": ["."], "a dog and a cat": ["."], "a dog and a car": ["."]}


def test_no_flags_is_greedy(monkeypatch):
    r = run(PREFS, flag_words(), monkeypatch)
    assert r.text == "a dog and a fork." and not any(s.changed for s in r.steps)


def test_flagged_word_is_replaced_and_replacement_is_checked(monkeypatch):
    r = run(PREFS, flag_words("fork", "cat"), monkeypatch)
    assert r.text == "a dog and a car."
    assert [(c["obj"], c["flagged"]) for c in r.checks] == [("dog", False), ("fork", True), ("cat", True), ("car", False)]
    assert len(r.steps) == len(r.token_ids)


def test_gives_up_with_least_suspicious_word(monkeypatch):
    r = run(PREFS, flag_words("fork", "cat", "car"), monkeypatch, max_tries=3)
    assert r.text == "a dog and a cat."      # lowest fake risk of the three


def test_repeat_mentions_are_not_scored(monkeypatch):
    prefs = {"": [" dog"], "dog": [" and"], "dog and": [" dog"], "dog and dog": ["."]}
    r = run(prefs, flag_words(), monkeypatch)
    assert len(r.checks) == 1


def test_word_must_be_finished():
    assert finished_mentions(CHAIR, "a car", False) == []            # could become "carpet"
    assert finished_mentions(CHAIR, "a train tr", False) == []       # could become "train track"
    assert [m.obj for m in finished_mentions(CHAIR, "a train on t", False)] == ["train"]
    assert [m.obj for m in finished_mentions(CHAIR, "a car.", False)] == ["car"]
    assert [m.obj for m in finished_mentions(CHAIR, "a car", True)] == ["car"]


class WordTok:
    """Decodes every token to a word, so random tiny-model output contains object names."""
    eos_token_id = 2
    words = ["dog", "cat", "car", "fork", "and", "the"]

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(self.words[i % 6] for i in ids)


@torch.no_grad()
def test_rollback_matches_full_forward(model):  # noqa: F811
    pv = torch.randn(1, 3, 32, 32)
    inp_v, inp_b = make_inputs(pv), make_inputs(blank_pixel_values(pv, "zeros"))
    lm = MultiBranchHF(model, WordTok(), inp_v, {"zeros": inp_b})
    lm.eos_token_ids = {-1}
    r = generate_rewrite(lm, CHAIR, random_detector(0.6, random.Random(1)), max_new_tokens=12)
    assert sum(c["flagged"] for c in r.checks) > 0 and len(r.token_ids) == 12
    # the cached state after all the rollbacks must equal a clean run over the final tokens
    for branch, inp in ((lm.v, inp_v), (lm.b["zeros"], inp_b)):
        cached = branch.step(r.token_ids[-1])
        ids = torch.cat([inp["input_ids"], torch.tensor([r.token_ids])], 1)
        full = model(input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=inp["pixel_values"]).logits[0, -1]
        assert torch.allclose(cached, full, atol=1e-4)


def test_skip_drops_the_sentence_then_ends(monkeypatch):
    prefs = {"": [" a"], "a": [" dog"], "a dog": ["."], "a dog.": [" a", " and"],
             "a dog. a": [" fork", " cat"], "a dog. and": [" a"], "a dog. and a": [" fork", " cat"]}
    for text in ("a dog. a fork", "a dog. a cat", "a dog. and a fork", "a dog. and a cat"):
        prefs[text] = ["."]
    r = run(prefs, flag_words("fork", "cat"), monkeypatch, max_tries=2, give_up="skip")
    assert r.text == "a dog." and r.n_skipped == 2 and r.token_ids[-1] == EOS
    ok = run(prefs, flag_words("fork"), monkeypatch, max_tries=2, give_up="skip")
    assert ok.text == "a dog. a cat." and ok.n_skipped == 0


def test_skip_falls_back_to_keep_in_first_sentence(monkeypatch):
    r = run(PREFS, flag_words("fork", "cat", "car"), monkeypatch, max_tries=3, give_up="skip")
    assert r.text == "a dog and a cat." and r.n_skipped == 0


def test_sentence_breaks_in_markdown():
    from gatedvcd.rewrite import SENTENCE_BREAK
    starts = [m.end() for m in SENTENCE_BREAK.finditer("A cat.\n\n**Left:**\n- a dog.** Then 2.5 cars")]
    assert ["A cat.\n\n**Left:**\n- a dog.** Then 2.5 cars"[i:i + 4] for i in starts] == ["**Le", "- a ", "Then"]
