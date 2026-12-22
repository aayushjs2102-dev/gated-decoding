"""Which blank gives a visual-evidence signal that flags hallucinated objects?

Generates one plain (greedy) caption per COCO image, and in the same pass runs
one extra branch per blank (e.g. text_only, black, vcd_noise), each with its own
KV cache. For every object word the caption mentions, it records the evidence
log p(word | image) - log p(word | blank) for each blank, plus entropy and
confidence, then reports AUROC for separating hallucinated from real objects.
The captions are identical whatever the blanks, so this costs one decode plus
one cheap single-token pass per blank per step.

    python scripts/evidence_probe.py --coco-dir /kaggle/working/coco --n 200 \
        --blanks text_only black gray vcd_noise --out results/probe200
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from gatedvcd.analysis import auroc  # noqa: E402
from gatedvcd.blank import BLANKS  # noqa: E402
from gatedvcd.chair import Chair, chair_metrics, load_coco_ground_truth, load_synonyms, token_step_for_char  # noqa: E402
from gatedvcd.models import LLAVA_15_7B, _Branch, llava_inputs, load_llava  # noqa: E402

PROMPT = "Please describe this image in detail."


@torch.no_grad()
def probe_one(model, processor, image, blanks, max_new_tokens, seed):
    inputs_v = llava_inputs(model, processor, image, PROMPT)
    real = _Branch(model)
    others = {b: _Branch(model) for b in blanks}
    lv = real.prefill(inputs_v)
    lbs = {b: br.prefill(llava_inputs(model, processor, image, PROMPT, b, seed, inputs_v)) for b, br in others.items()}
    eos = processor.tokenizer.eos_token_id
    ids, steps = [], []
    for _ in range(max_new_tokens):
        lp = torch.log_softmax(lv.float(), -1)
        tok = int(lp.argmax())
        p = lp.exp()
        step = {"top1_prob": float(p[tok]), "entropy": float(-(p * lp).sum()), "evidence": {}, "blank_rank": {}}
        for b, lb in lbs.items():
            lpb = torch.log_softmax(lb.float().to(lp.device), -1)
            step["evidence"][b] = float(lp[tok] - lpb[tok])
            step["blank_rank"][b] = int((lpb > lpb[tok]).sum())  # 0 = blank branch also picks this token
        steps.append(step)
        ids.append(tok)
        if tok == eos:
            break
        lv = real.step(tok)
        lbs = {b: br.step(tok) for b, br in others.items()}
    return ids, steps


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=LLAVA_15_7B)
    ap.add_argument("--coco-dir", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--blanks", nargs="+", default=["text_only", "black", "gray", "vcd_noise"], choices=BLANKS)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--synonyms", default=None)
    ap.add_argument("--out", default="results/probe")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)

    chair = Chair(load_synonyms(args.synonyms))
    ann = os.path.join(args.coco_dir, "annotations")
    gt_all = load_coco_ground_truth(os.path.join(ann, "instances_val2017.json"), os.path.join(ann, "captions_val2017.json"), chair)
    with open(os.path.join(ann, "instances_val2017.json")) as f:
        files = {im["id"]: im["file_name"] for im in json.load(f)["images"]}
    ids_all = sorted(i for i in files if gt_all.get(i))
    img_ids = sorted(random.Random(args.seed).sample(ids_all, min(args.n, len(ids_all))))
    model, processor = load_llava(args.model)
    tok = processor.tokenizer

    records, mentions, t0 = [], [], time.time()
    for i, imid in enumerate(img_ids):
        image = Image.open(os.path.join(args.coco_dir, "val2017", files[imid]))
        ids, steps = probe_one(model, processor, image, args.blanks, args.max_new_tokens, args.seed)
        caption = tok.decode(ids, skip_special_tokens=True).strip()
        cumulative = [tok.decode(ids[: k + 1], skip_special_tokens=True).strip() for k in range(len(ids))]
        ms = []
        for m in chair.mentions(caption):
            k = token_step_for_char(cumulative, m.char)
            ms.append({"word": m.word, "obj": m.obj, "hallucinated": m.obj not in gt_all[imid], "step": k, **steps[k]})
        mentions += ms
        records.append({"image_id": imid, "caption": caption, "mentions": ms, "steps": steps})
        if i % 25 == 0:
            print(f"{i}/{len(img_ids)} {caption[:120]!r}", flush=True)

    with open(os.path.join(args.out, "probe.jsonl"), "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    hal = [m for m in mentions if m["hallucinated"]]
    ok = [m for m in mentions if not m["hallucinated"]]
    rep = {"n_images": len(records), "n_mentions": len(mentions), "n_hallucinated": len(hal),
           "sec_per_image": (time.time() - t0) / len(records),
           "chair": chair_metrics([r["caption"] for r in records], [gt_all[r["image_id"]] for r in records], chair),
           "auroc_entropy": auroc([m["entropy"] for m in hal], [m["entropy"] for m in ok]),
           "auroc_low_confidence": auroc([-m["top1_prob"] for m in hal], [-m["top1_prob"] for m in ok]),
           "per_blank": {}}
    # AUROC > 0.5 for "low evidence" means low evidence flags hallucinations (the proposal's hypothesis);
    # < 0.5 means hallucinated words actually have *higher* evidence.
    for b in args.blanks:
        rep["per_blank"][b] = {
            "auroc_low_evidence": auroc([-m["evidence"][b] for m in hal], [-m["evidence"][b] for m in ok]),
            "mean_evidence_hallucinated": sum(m["evidence"][b] for m in hal) / max(len(hal), 1),
            "mean_evidence_real": sum(m["evidence"][b] for m in ok) / max(len(ok), 1),
            "share_blank_agrees_hallucinated": sum(m["blank_rank"][b] == 0 for m in hal) / max(len(hal), 1),
            "share_blank_agrees_real": sum(m["blank_rank"][b] == 0 for m in ok) / max(len(ok), 1)}
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
