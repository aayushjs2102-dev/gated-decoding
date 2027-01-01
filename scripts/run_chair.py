"""Caption COCO images with LLaVA-1.5 under each decoding mode and score with CHAIR.

Needs COCO val2017 images and annotations (see notebooks/kaggle_chair_llava.ipynb):
    python scripts/run_chair.py --coco-dir /kaggle/working/coco --n 200 \
        --modes greedy vcd entropy_gate evidence_gate --match-fire-rate 0.2 --out results/chair200

Besides CHAIR-s / CHAIR-i / object recall / caption length per mode, the greedy
run also records, for every object word, the visual evidence and entropy at the
step that produced it. `object_detection` in summary.json then reports how well
each signal separates hallucinated from real objects (AUROC), overall and among
words the model was confident about.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from dataclasses import asdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from gatedvcd import MODES, DecodeConfig, generate  # noqa: E402
from gatedvcd.analysis import _quantile, object_detection_report  # noqa: E402
from gatedvcd.blank import BLANKS  # noqa: E402
from gatedvcd.chair import Chair, chair_metrics, load_coco_ground_truth, load_synonyms, token_step_for_char  # noqa: E402
from gatedvcd.combined import CombinedGate, MultiBranchHF, generate_combined  # noqa: E402
from gatedvcd.rewrite import gate_detector, generate_rewrite, random_detector  # noqa: E402
from gatedvcd.models import (LLAVA_15_7B, TwoBranchHF, eos_ids, is_llava, llava_inputs, llava_two_branch,  # noqa: E402
                             load_llava, load_vlm, vlm_inputs)

REWRITE_MODES = ("rewrite_basic", "rewrite_evidence", "rewrite_random", "rewrite_skip")
PROMPT = "Please describe this image in detail."


def mention_records(chair, caption, gt, token_ids, steps, tokenizer):
    cumulative = [tokenizer.decode(token_ids[: i + 1], skip_special_tokens=True).strip() for i in range(len(token_ids))]
    out = []
    for m in chair.mentions(caption):
        k = token_step_for_char(cumulative, m.char)
        s = steps[k]
        out.append({"word": m.word, "obj": m.obj, "hallucinated": m.obj not in gt, "step": k,
                    "evidence": s["evidence"], "entropy": s["entropy"], "top1_prob": s["top1_prob"]})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=LLAVA_15_7B)
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--coco-dir", required=True, help="folder with val2017/ and annotations/")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--first", type=int, default=None,
                    help="after sampling --n images, keep only the first K (a subset of the same images, for short runs)")
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=[*MODES, "combined_gate", *REWRITE_MODES])
    ap.add_argument("--gate-file", default=None,
                    help="combined gate JSON from fit_combined_gate.py; also supplies matched tau_entropy / tau_evidence "
                         "and the probe images, which are excluded here so evaluation is on unseen images")
    ap.add_argument("--rewrite-gates", default="gates",
                    help="folder with rewrite_basic.json and rewrite_evidence.json from fit_rewrite_gate.py")
    ap.add_argument("--max-tries", type=int, default=5, help="rewrite modes: words blocked at one position before giving up")
    ap.add_argument("--image-ids", default=None,
                    help="JSON list of image ids to caption, in place of sampling; use it whenever modes run in separate commands, "
                         "because the sample otherwise depends on which gate files a mode loads")
    ap.add_argument("--exclude-ids", default=None, help="JSON list of image ids to leave out, e.g. images used in earlier runs")
    ap.add_argument("--no-log-evidence", action="store_true", help="greedy mode: skip the blank branch (half the cost)")
    ap.add_argument("--blank", default="vcd_noise", choices=BLANKS)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--tau-evidence", type=float, default=0.0)
    ap.add_argument("--tau-entropy", type=float, default=1.0)
    ap.add_argument("--match-fire-rate", type=float, default=None,
                    help="set both thresholds from the greedy run so each gate fires on this share of tokens")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--synonyms", default=None, help="local CHAIR synonyms.txt (default: download)")
    ap.add_argument("--out", default="results/chair")
    args = ap.parse_args(argv)
    if args.match_fire_rate is not None and args.modes[0] != "greedy":
        ap.error("--match-fire-rate needs greedy as the first mode")

    llava = is_llava(args.model)
    if not llava:
        allowed = {"greedy", "rewrite_basic", "rewrite_skip", "rewrite_random"}
        if set(args.modes) - allowed or ("greedy" in args.modes and not args.no_log_evidence):
            ap.error(f"{args.model} supports only {sorted(allowed)}, and greedy needs --no-log-evidence")

    os.makedirs(args.out, exist_ok=True)
    chair = Chair(load_synonyms(args.synonyms))
    ann = os.path.join(args.coco_dir, "annotations")
    gt_all = load_coco_ground_truth(os.path.join(ann, "instances_val2017.json"),
                                    os.path.join(ann, "captions_val2017.json"), chair)
    with open(os.path.join(ann, "instances_val2017.json")) as f:
        files = {im["id"]: im["file_name"] for im in json.load(f)["images"]}
    gate = CombinedGate.load(args.gate_file) if args.gate_file else None
    exclude = set()
    if args.gate_file:
        with open(args.gate_file) as f:
            gd = json.load(f)
        exclude = set(gd["train_image_ids"])
        if args.match_fire_rate is None:
            args.tau_entropy, args.tau_evidence = gd["tau_entropy"], gd["tau_evidence"]
            print(f"thresholds from gate file (fire rate {gd['fire_rate']}): tau_entropy={args.tau_entropy:.3f} "
                  f"tau_evidence={args.tau_evidence:.3f} combined tau={gate.tau:.3f}")
    rewrite_gates = {}
    for mode in set(args.modes) & set(REWRITE_MODES):
        # the random control only borrows the basic gate's flag rate
        path = os.path.join(args.rewrite_gates, "rewrite_evidence.json" if mode == "rewrite_evidence" else "rewrite_basic.json")
        rewrite_gates[mode] = CombinedGate.load(path)
        with open(path) as f:
            gd = json.load(f)
        exclude |= set(gd["train_image_ids"])
        random_rate = gd["flag_rate"]
    if args.exclude_ids:
        with open(args.exclude_ids) as f:
            exclude |= set(json.load(f))
    if "combined_gate" in args.modes and gate is None:
        ap.error("combined_gate needs --gate-file")
    ids = sorted(i for i in files if gt_all.get(i) and i not in exclude)
    ids = sorted(random.Random(args.seed).sample(ids, min(args.n, len(ids))))
    if args.image_ids:
        with open(args.image_ids) as f:
            ids = json.load(f)
        if set(ids) & exclude:
            ap.error("--image-ids contains images that the gate files or --exclude-ids rule out")
    if args.first:
        ids = ids[: args.first]
    print(f"{len(ids)} COCO val2017 images")

    model, processor = load_llava(args.model) if llava and args.dtype == "float16" else load_vlm(args.model, args.dtype)
    tau_ev, tau_ent = args.tau_evidence, args.tau_entropy
    summary = {"args": vars(args), "prompt": PROMPT, "modes": {}}

    for mode in args.modes:
        cfg = DecodeConfig(mode="greedy" if mode == "combined_gate" or mode in REWRITE_MODES else mode, alpha=args.alpha, beta=args.beta, tau_evidence=tau_ev, tau_entropy=tau_ent,
                           max_new_tokens=args.max_new_tokens, seed=args.seed, log_evidence=not args.no_log_evidence)
        records, mentions, t0 = [], [], time.time()
        out_file = open(os.path.join(args.out, f"{mode}.jsonl"), "w")    # written as we go, so a killed run keeps its captions
        for i, imid in enumerate(ids):
            image = Image.open(os.path.join(args.coco_dir, "val2017", files[imid]))
            if mode == "combined_gate":
                inputs_v = llava_inputs(model, processor, image, PROMPT)
                blanks = sorted(set(gate.blanks) | {args.blank})
                inputs_b = {b: llava_inputs(model, processor, image, PROMPT, b, args.seed, inputs_v) for b in blanks}
                lm = MultiBranchHF(model, processor.tokenizer, inputs_v, inputs_b)
                res = generate_combined(lm, gate, contrast_blank=args.blank, alpha=args.alpha, beta=args.beta,
                                        max_new_tokens=args.max_new_tokens)
            elif mode in REWRITE_MODES:
                rgate = rewrite_gates[mode]
                inputs_v = (llava_inputs if llava else vlm_inputs)(model, processor, image, PROMPT)
                blanks = [] if mode == "rewrite_random" else rgate.blanks
                inputs_b = {b: llava_inputs(model, processor, image, PROMPT, b, args.seed, inputs_v) for b in blanks}
                lm = MultiBranchHF(model, processor.tokenizer, inputs_v, inputs_b)
                if not llava:
                    lm.eos_token_ids = eos_ids(model, processor.tokenizer)
                detect = (random_detector(random_rate, random.Random(f"{args.seed}-{imid}")) if mode == "rewrite_random"
                          else gate_detector(rgate))
                res = generate_rewrite(lm, chair, detect, args.max_new_tokens, args.max_tries,
                                       give_up="skip" if mode == "rewrite_skip" else "keep")
            elif not llava:
                lm = TwoBranchHF(model, processor.tokenizer, vlm_inputs(model, processor, image, PROMPT), {},
                                 eos_token_ids=eos_ids(model, processor.tokenizer))
                res = generate(lm, cfg)
            else:
                lm = llava_two_branch(model, processor, image, PROMPT, blank=args.blank, seed=args.seed)
                res = generate(lm, cfg)
            d = res.to_dict()
            rec = {"image_id": imid, "caption": res.text, "gate_rate": d["gate_rate"], "n_tokens": len(res.token_ids),
                   "steps": [{k: s[k] for k in ("evidence", "entropy", "top1_prob", "gated", "changed")} for s in d["steps"]]}
            if mode in REWRITE_MODES:
                rec.update({k: d[k] for k in ("checks", "n_forward", "n_skipped")})
            if mode == "greedy":
                rec["mentions"] = mention_records(chair, res.text, gt_all[imid], res.token_ids, rec["steps"], processor.tokenizer)
                mentions += rec["mentions"]
            records.append(rec)
            out_file.write(json.dumps(rec) + "\n")
            out_file.flush()
            if i % 25 == 0:
                print(f"[{mode}] {i}/{len(ids)} ({(time.time() - t0) / (i + 1):.1f} s/image) {res.text[:120]!r}", flush=True)
        secs = time.time() - t0
        out_file.close()
        m = chair_metrics([r["caption"] for r in records], [gt_all[r["image_id"]] for r in records], chair)
        m["gate_rate"] = sum(r["gate_rate"] for r in records) / len(records)
        m["sec_per_image"] = secs / len(records)
        if mode in REWRITE_MODES:
            checks = [c for r in records for c in r["checks"]]
            m["flag_rate"] = sum(c["flagged"] for c in checks) / max(len(checks), 1)
            m["blocked_per_caption"] = sum(c["flagged"] for c in checks) / len(records)
            m["forward_per_token"] = sum(r["n_forward"] for r in records) / sum(r["n_tokens"] for r in records)
            conf = {"max_tries": args.max_tries, "rate": random_rate} if mode == "rewrite_random" else {
                "max_tries": args.max_tries, "features": rewrite_gates[mode].features, "tau": rewrite_gates[mode].tau}
        else:
            conf = asdict(cfg) if mode != "combined_gate" else {"gate_file": args.gate_file, "tau": gate.tau, "blanks": gate.blanks,
                                                                 "contrast_blank": args.blank, "alpha": args.alpha, "beta": args.beta}
        summary["modes"][mode] = {"config": conf, "metrics": m}
        print(f"[{mode}] " + "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in m.items()))

        if mode == "greedy":
            summary["object_detection"] = object_detection_report(mentions)
            if args.no_log_evidence:    # evidence was not measured, so its AUROCs mean nothing
                summary["object_detection"] = {k: v for k, v in summary["object_detection"].items() if "evidence" not in k}
            print("object_detection:", json.dumps(summary["object_detection"], indent=1))
            if args.match_fire_rate is not None:
                steps = [s for r in records for s in r["steps"]]
                tau_ev = _quantile([s["evidence"] for s in steps], args.match_fire_rate)
                tau_ent = _quantile([s["entropy"] for s in steps], 1 - args.match_fire_rate)
                summary["matched_thresholds"] = {"fire_rate": args.match_fire_rate, "tau_evidence": tau_ev, "tau_entropy": tau_ent}
                print(f"matched fire rate {args.match_fire_rate}: tau_evidence={tau_ev:.3f} tau_entropy={tau_ent:.3f}")

    if torch.cuda.is_available():
        summary["peak_gpu_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"wrote {args.out}/summary.json")


if __name__ == "__main__":
    main()
