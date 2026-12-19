from gatedvcd.pope import apply_label_overrides, parse_yes_no, pope_metrics


def test_parse_yes_no():
    assert parse_yes_no("Yes") == "yes"
    assert parse_yes_no("No, there is not.") == "no"
    assert parse_yes_no("There is no dog in the image.") == "no"
    assert parse_yes_no("Yes, there is a dog.") == "yes"
    # Original POPE scoring would call these 'yes'; we do not.
    assert parse_yes_no("") == "unknown"
    assert parse_yes_no("A dog sitting on a couch.") == "unknown"


def test_metrics():
    m = pope_metrics(["yes", "no", "yes", "unknown"], ["yes", "no", "no", "yes"])
    assert m["tp"] == 1 and m["fp"] == 1 and m["tn"] == 1
    assert m["accuracy"] == 0.5 and m["unknown_rate"] == 0.25
    assert m["recall"] == 0.5 and m["precision"] == 0.5


def test_overrides():
    s = [{"question_id": "1", "answer": "yes"}, {"question_id": "2", "answer": "no"}, {"question_id": "3", "answer": "no"}]
    out = apply_label_overrides(s, {"1": "no", "3": "drop"})
    assert [(r["question_id"], r["answer"]) for r in out] == [("1", "no"), ("2", "no")]


def test_gate_catch_report():
    from gatedvcd.analysis import gate_catch_report
    # Confident wrong answers have low evidence; entropy cannot see them.
    recs = []
    for i in range(10):
        wrong = i < 3
        recs.append({"pred": "yes", "label": "no" if wrong else "yes",
                     "steps": [{"top1_prob": 0.95, "entropy": 0.2 + 0.01 * i, "evidence": -0.5 if wrong else 2.0}]})
    rep = gate_catch_report(recs, fire_rates=(0.3,))
    row = rep["rows"][0]
    assert rep["n_confident_errors"] == 3
    assert row["evidence_catches_conf_err"] == 1.0
    assert row["entropy_catches_conf_err"] < 1.0
