from gatedvcd.analysis import auroc
from gatedvcd.chair import Chair, chair_metrics, singularize, token_step_for_char

SYN = [["person", "man", "woman", "people", "child"], ["dog", "puppy"], ["traffic light", "stop light"],
       ["toilet"], ["chair", "seat"], ["bus"], ["knife"]]


def test_singularize():
    assert [singularize(w) for w in ["dogs", "people", "buses", "knives", "puppies", "glass", "bus"]] == \
           ["dog", "person", "bus", "knife", "puppy", "glass", "bus"]


def test_mentions_and_double_words():
    c = Chair(SYN)
    ms = c.mentions("Two men walk their puppies past a traffic light and a bus.")
    assert [(m.word, m.obj) for m in ms] == [("man", "person"), ("puppy", "dog"), ("traffic light", "traffic light"), ("bus", "bus")]
    cap = "Two men walk their puppies past a traffic light and a bus."
    assert cap[ms[2].char:].startswith("traffic")


def test_toilet_seat_is_not_chair():
    c = Chair(SYN)
    assert c.objects("A toilet with the seat up.") == {"toilet"}


def test_chair_metrics():
    c = Chair(SYN)
    m = chair_metrics(["A man and a dog.", "A bus."], [{"person"}, {"bus", "person"}], c)
    assert m["chair_s"] == 0.5 and abs(m["chair_i"] - 1 / 3) < 1e-9
    assert m["object_recall"] == 2 / 3


def test_token_step_for_char():
    cum = ["A", "A man", "A man with", "A man with a", "A man with a dog"]
    assert token_step_for_char(cum, 2) == 1
    assert token_step_for_char(cum, 13) == 4


def test_auroc():
    assert auroc([3, 4], [1, 2]) == 1.0
    assert auroc([1], [1]) == 0.5
    assert auroc([1, 2], [3, 4]) == 0.0
    nan = float("nan")
    assert auroc([nan, nan], [nan, 1.0]) != auroc([nan, nan], [nan, 1.0])   # returns NaN instead of looping forever


def test_word_sense_filter():
    syn = [["orange"], ["person", "man", "adult"], ["bicycle", "bike"], ["motorcycle"], ["cell phone", "phone"], ["bowl"], ["toilet"]]
    std, ws = Chair(syn), Chair(syn, word_sense=True)
    kept = lambda c: [m.obj for m in ws.mentions(c)]
    assert [m.obj for m in std.mentions("A man in an orange shirt.")] == ["person", "orange"]
    assert kept("A man in an orange shirt.") == ["person"]
    assert kept("Shirts in reds, blues, oranges, and whites.") == []
    assert kept("There is an orange on the table, orange slices and two oranges.") == ["orange"] * 3
    assert kept("A motorcycle; the bike is black.") == ["motorcycle"]
    assert kept("A bike by a wall.") == ["bicycle"]
    assert kept("A phone number.") == [] and kept("A phone.") == ["cell phone"]
    assert kept("A man-made lake with two adults.") == []
    assert kept("The toilet bowl is white.") == ["toilet"]
