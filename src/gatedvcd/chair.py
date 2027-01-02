"""CHAIR object-hallucination metric for COCO captions, plus object recall.

Follows Rohrbach et al. (2018), "Object Hallucination in Image Captioning":
an object mentioned in a caption is hallucinated if it is not among the image's
ground-truth objects, which are the union of COCO instance labels and objects
named in the five human captions. Words map to the 80 COCO categories through
the authors' synonym list (downloaded at runtime from their repository).

Differences from the reference code, which only matter when comparing against
published numbers (all methods here use the same scorer):
  * a small rule-based singulariser instead of `pattern.en.singularize`
  * a regex tokenizer instead of `nltk.word_tokenize`
Each mention keeps its character offset, so it can be traced back to the
decoding step that produced it (see `token_step_for_char`).
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass

SYNONYMS_URL = "https://raw.githubusercontent.com/LisaAnne/Hallucination/master/data/synonyms.txt"

_DOUBLE_WORDS = ["motor bike", "motor cycle", "air plane", "traffic light", "street light", "traffic signal",
                 "stop light", "fire hydrant", "stop sign", "parking meter", "suit case", "sports ball",
                 "baseball bat", "baseball glove", "tennis racket", "wine glass", "hot dog", "cell phone",
                 "mobile phone", "teddy bear", "hair drier", "potted plant", "bow tie", "laptop computer",
                 "stove top oven", "home plate", "train track"]
_ANIMALS = ["bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "animal", "cub"]
_VEHICLES = ["jet", "train"]

_IRREGULAR = {"people": "person", "men": "man", "women": "woman", "children": "child", "mice": "mouse",
              "geese": "goose", "teeth": "tooth", "feet": "foot", "knives": "knife", "leaves": "leaf",
              "wolves": "wolf", "shelves": "shelf", "loaves": "loaf", "halves": "half", "skis": "skis",
              "glasses": "glass", "buses": "bus", "dishes": "dish", "benches": "bench", "couches": "couch",
              "sandwiches": "sandwich", "boxes": "box", "foxes": "fox", "ties": "tie", "pies": "pie",
              "species": "species", "series": "series", "sheep": "sheep", "scissors": "scissors",
              "skies": "sky", "remotes": "remote", "oranges": "orange", "vases": "vase", "horses": "horse",
              "giraffes": "giraffe", "bicycles": "bicycle", "motorcycles": "motorcycle", "plates": "plate",
              "kites": "kite", "bikes": "bike", "cakes": "cake", "phones": "phone", "sinks": "sink",
              "umbrellas": "umbrella", "suitcases": "suitcase", "toothbrushes": "toothbrush", "zebras": "zebra"}


def singularize(w: str) -> str:
    if w in _IRREGULAR:
        return _IRREGULAR[w]
    if len(w) <= 3 or w.endswith(("ss", "us", "is")):
        return w
    if w.endswith("ies"):
        return w[:-3] + "y"
    if w.endswith(("ches", "shes", "xes", "sses", "zes")):
        return w[:-2]
    if w.endswith("s"):
        return w[:-1]
    return w


def load_synonyms(path: str | None = None, cache_dir: str = "~/.cache/gatedvcd") -> list[list[str]]:
    if path is None:
        path = os.path.join(os.path.expanduser(cache_dir), "chair_synonyms.txt")
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            urllib.request.urlretrieve(SYNONYMS_URL, path)
    with open(path) as f:
        return [[w.strip() for w in line.strip().split(",") if w.strip()] for line in f if line.strip()]


@dataclass
class Mention:
    word: str       # surface word(s) after singularising, e.g. "dog", "traffic light"
    obj: str        # COCO category, e.g. "dog"
    char: int       # character offset of the mention in the caption


# Words that CHAIR's list maps to an object although captions often use them in another sense.
_COLOURS = r"(?:red|blue|green|yellow|orange|white|black|brown|pink|purple|gr[ae]y|gold(?:en)?|silver|beige|teal)s?"
_COLOUR_LIST = re.compile(rf"\b{_COLOURS}(?:,? (?:and|or|to)|,|/|-) *$", re.I)
_FRUIT_AFTER = re.compile(r"[ -](?:fruits?|slices?|juice|wedges?|segments?|peels?|halves|half|rinds?|trees?)\b", re.I)
_FRUIT_ALONE = re.compile(r"\b(?:an|the|one|single|whole|sliced|peeled|ripe|fresh) $", re.I)
_NOUN_ENDS = re.compile(r"(?: (?:is|are|was|sits|rests|lies|on|in|with|next|beside|near|that|which)\b|[.;:)]|$)", re.I)
_MOTOR = re.compile(r"\b(?:motorcycles?|motor ?bikes?|scooters?)\b", re.I)
_ALWAYS_AMBIGUOUS = {"adult", "mother", "father", "female", "male", "seat", "calf", "foal", "bow", "container", "notebook", "pitcher"}


def other_sense(word: str, text: str, start: int) -> bool:
    """True when the caption uses `word` in a sense that is not (or not clearly) the COCO object.

    Uses only the caption, never the image's labels, so it cannot favour correct mentions."""
    raw = re.match(r"[A-Za-z]+", text[start:]).group()
    before, after = text[max(0, start - 40):start], text[start + len(raw):start + len(raw) + 25]
    if word in _ALWAYS_AMBIGUOUS:
        return True
    if word == "orange":
        if _FRUIT_AFTER.match(after):
            return False
        if _COLOUR_LIST.search(before) or after.startswith("-"):
            return True
        return raw.lower() == "orange" and not (_FRUIT_ALONE.search(before) and _NOUN_ENDS.match(after))
    if word == "bike":
        return bool(_MOTOR.search(text))
    if word == "fork":
        return bool(_MOTOR.search(text) or re.search(r"\b(?:front|suspension|telescopic) $", before, re.I))
    if word == "phone":
        return bool(re.match(r" (?:numbers?|booths?|poles?|lines?)\b", after, re.I))
    if word == "computer":
        return bool(re.match(r" (?:monitors?|mouse|mice|keyboards?|desks?|screens?)\b", after, re.I))
    if word == "bed":
        return bool(re.search(r"\b(?:raised|flower|garden|truck|planting) $", before, re.I) or re.match(r" of\b", after, re.I))
    if word == "bowl":
        return bool(re.search(r"\btoilet(?:'s)? $", before, re.I) or re.search(r"\bskate", text, re.I))
    if word == "truck":
        return bool(re.search(r"\bskateboard", text, re.I) and raw.lower() == "trucks")
    if word == "remote":
        return bool(re.match(r"(?:-| (?:area|location|region|road|landscape|setting))", after, re.I))
    if word == "man":
        return after.startswith("-made")
    if word == "car":
        return before.endswith("-") and after.lower().startswith(" train")
    return False


class Chair:
    def __init__(self, synonyms: list[list[str]], word_sense: bool = False):
        self.word_sense = word_sense  # skip mentions that use an object word in another sense
        self.inverse = {}
        for group in synonyms:
            for s in group:
                self.inverse.setdefault(s, group[0])
        self.double = {d: d for d in _DOUBLE_WORDS}
        for a in _ANIMALS:
            self.double[f"baby {a}"] = a
            self.double[f"adult {a}"] = a
        for v in _VEHICLES:
            self.double[f"passenger {v}"] = v
        self.double.update({"bow tie": "tie", "toilet seat": "toilet", "wine glas": "wine glass"})

    def mentions(self, caption: str) -> list[Mention]:
        toks = [(singularize(m.group().lower()), m.start()) for m in re.finditer(r"[A-Za-z]+", caption)]
        merged, i = [], 0
        while i < len(toks):
            pair = f"{toks[i][0]} {toks[i + 1][0]}" if i + 1 < len(toks) else None
            if pair in self.double:
                merged.append((self.double[pair], toks[i][1]))
                i += 2
            else:
                merged.append(toks[i])
                i += 1
        words = [w for w, _ in merged]
        if "toilet" in words and "seat" in words:
            merged = [(w, c) for w, c in merged if w != "seat"]
        return [Mention(w, self.inverse[w], c) for w, c in merged
                if w in self.inverse and not (self.word_sense and other_sense(w, caption, c))]

    def objects(self, caption: str) -> set[str]:
        return {m.obj for m in self.mentions(caption)}


def load_coco_ground_truth(instances_json: str, captions_json: str, chair: Chair) -> dict[int, set[str]]:
    """image_id -> set of COCO categories, from instance labels and human captions (as CHAIR does)."""
    with open(instances_json) as f:
        inst = json.load(f)
    names = {c["id"]: c["name"] for c in inst["categories"]}
    gt: dict[int, set[str]] = {img["id"]: set() for img in inst["images"]}
    for a in inst["annotations"]:
        gt.setdefault(a["image_id"], set()).add(chair.inverse.get(names[a["category_id"]], names[a["category_id"]]))
    with open(captions_json) as f:
        caps = json.load(f)
    for a in caps["annotations"]:
        gt.setdefault(a["image_id"], set()).update(chair.objects(a["caption"]))
    return gt


def chair_metrics(captions: list[str], gts: list[set[str]], chair: Chair) -> dict:
    """CHAIR-s (share of captions with any hallucinated object), CHAIR-i (share of
    object mentions that are hallucinated), object recall and mean caption length."""
    n_caps = n_hal_caps = n_mentions = n_hal = 0
    recall_hits = recall_total = n_words = 0
    for cap, gt in zip(captions, gts):
        ms = chair.mentions(cap)
        hal = [m for m in ms if m.obj not in gt]
        n_caps += 1
        n_hal_caps += bool(hal)
        n_mentions += len(ms)
        n_hal += len(hal)
        recall_hits += len({m.obj for m in ms} & gt)
        recall_total += len(gt)
        n_words += len(cap.split())
    return {"n": n_caps, "chair_s": n_hal_caps / max(n_caps, 1), "chair_i": n_hal / max(n_mentions, 1),
            "object_recall": recall_hits / max(recall_total, 1), "mentions_per_caption": n_mentions / max(n_caps, 1),
            "words_per_caption": n_words / max(n_caps, 1)}


def token_step_for_char(token_texts: list[str], char: int) -> int:
    """Index of the generated token whose text covers character `char` of the
    joined caption. `token_texts[i]` is decode(ids[:i+1]) (cumulative)."""
    for i, t in enumerate(token_texts):
        if len(t.rstrip()) > char:
            return i
    return len(token_texts) - 1
