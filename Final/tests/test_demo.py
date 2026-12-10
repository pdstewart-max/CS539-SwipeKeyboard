"""The demo's synthetic swipes and its headless path (the window itself: `swipe demo --self-test`, in test_cli.py)."""
import json

import pytest

from locations import CACHE, CHECKPOINTS, need
from swipe.config import load_config
from swipe.data.layout import qwerty
from swipe.data.swipes import T_IN, resample_points
from swipe.utils.demo import (format_candidates, format_judged, headless, headless_sentence, ideal_swipe, judge,
                             sentence_plan, sentence_words, summarize)


def test_ideal_swipe_runs_through_the_key_centres_at_60_hz():
    layout = qwerty()
    points = ideal_swipe("Hello", layout)
    centre = lambda c: layout.keys[layout.char_to_idx[c] - 1].tolist()

    assert [points[0]["x"], points[0]["y"]] == pytest.approx(centre("h"))
    assert [points[-1]["x"], points[-1]["y"]] == pytest.approx(centre("o"))
    steps = {b["t"] - a["t"] for a, b in zip(points, points[1:])}
    assert steps <= {16, 17}                                    # 1000 / 60 ms, rounded
    # "ll" collapses: the path goes h -> e -> l -> o, so it passes through l's centre once
    assert sum(1 for p in points if [p["x"], p["y"]] == pytest.approx(centre("l"))) == 1

    assert resample_points(points).shape == (2, T_IN)
    assert len(ideal_swipe("a", layout)) >= 2                   # a tap still moves
    with pytest.raises(ValueError):
        ideal_swipe("123", layout)


def test_headless_decodes_the_ideal_swipe(tmp_path, capsys):
    need(CHECKPOINTS / "encoder_best.pt", CACHE / "swipe1_val.pt", CACHE / "swipe1_test.pt")
    config = load_config([f"paths.runs_dir={json.dumps(str(tmp_path / 'runs'))}",
                          f"paths.lexicon_dir={json.dumps(str(tmp_path / 'lexicon'))}"])

    decoded = headless(config, word="hello", use_lm=False)
    words = [c.word for c in decoded.candidates]
    assert len(words) == config["demo"]["decode"]["top_k"] and "hello" in words[:3]

    out = capsys.readouterr().out
    assert "ideal swipe of 'hello'" in out and format_candidates(decoded) in out


def test_sloppy_swipes_are_repeatable_and_ideal_without_sloppiness():
    import random

    layout = qwerty()
    ideal = ideal_swipe("hello", layout)
    assert ideal_swipe("hello", layout, sloppiness=0.0, rng=random.Random(1)) == ideal

    sloppy = ideal_swipe("hello", layout, sloppiness=0.3, rng=random.Random(1))
    assert sloppy == ideal_swipe("hello", layout, sloppiness=0.3, rng=random.Random(1))
    assert sloppy != ideal
    assert all(0 <= p["x"] <= 1 and 0 <= p["y"] <= 1 for p in sloppy)


def test_sentence_words_and_plan():
    assert sentence_words("Don't stop, I said!  42") == [("Don't", "dont"), ("stop", "stop"), ("I", "i"),
                                                         ("said", "said")]
    layout = qwerty()
    plan = sentence_plan("see you soon", layout, 2.383, sloppiness=0.3, seed=4)
    assert [(w, t) for w, t, _ in plan] == [("see", "see"), ("you", "you"), ("soon", "soon")]
    assert plan == sentence_plan("see you soon", layout, 2.383, sloppiness=0.3, seed=4)   # one seeded generator
    assert plan[1][2] != sentence_plan("you", layout, 2.383, sloppiness=0.3, seed=4)[0][2]


def test_judge_compares_the_swipe_alone_with_the_context():
    from swipe.pipeline.pipeline import Candidate, Decoded

    def decoded(*ranked):   # (word, swipe rank), best first by S(w)
        beam = [Candidate(w, w, 0.0, 0.0, 0.0, 0.0, r) for w, r in ranked]
        return Decoded(beam[:2], None, 0.75, "let me know", beam)

    fixed = judge("if", "if", decoded(("if", 2), ("of", 1), ("is", 3)), predicted=["if", "you"])
    assert (fixed.swipe_top, fixed.context_top, fixed.swipe_rank, fixed.context_rank) == ("of", "if", 2, 1)
    assert fixed.effect == "fixed by context" and fixed.predicted_hit

    broken = judge("of", "of", decoded(("if", 2), ("of", 1)))
    assert broken.effect == "broken by context" and not broken.predicted_hit
    missed = judge("ox", "ox", decoded(("if", 1)))
    assert missed.effect == "both wrong" and missed.swipe_rank is None and missed.context_rank is None
    assert "fixed by context" in format_judged(1, fixed) and "2→1" in format_judged(1, fixed)
    assert summarize([fixed, broken], 0.75).startswith("top-1 over 2 words: swipe alone 1/2, with context 1/2")


def test_headless_sentence_swipes_each_word_with_its_context(tmp_path, capsys):
    need(CHECKPOINTS / "encoder_best.pt", CACHE / "swipe1_val.pt", CACHE / "swipe1_test.pt")
    config = load_config([f"paths.runs_dir={json.dumps(str(tmp_path / 'runs'))}",
                          f"paths.lexicon_dir={json.dumps(str(tmp_path / 'lexicon'))}",
                          'demo.sentence.text="see you soon"', "demo.sentence.sloppiness=0.0"])

    judged = headless_sentence(config, use_lm=False)
    assert [j.word for j in judged] == ["see", "you", "soon"]
    assert [j.context for j in judged] == ["", "see", "see you"]
    # without an LM, S(w) is the swipe score: the context cannot change the ranking
    assert all(j.swipe_rank == j.context_rank and j.effect in ("both right", "both wrong") for j in judged)
    assert "top-1 over 3 words" in capsys.readouterr().out
