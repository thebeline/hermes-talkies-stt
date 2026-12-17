from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import pytest

from plugin.transcript import Transcript, tail


@pytest.mark.parametrize(
    ("mode", "events", "visible"),
    [
        (
            "snapshot",
            [("partial", "  AFTER\tEARLY", []), ("partial", "AFTER EARLY NIGHT FALL", []),
             ("endpoint", "AFTER EARLY NIGHTFALL", []), ("partial", "THE YELLOW", []),
             ("final", "THE YELLOW LAMPS", [])],
            ["AFTER EARLY", "AFTER EARLY NIGHT FALL", "AFTER EARLY NIGHTFALL",
             "AFTER EARLY NIGHTFALL THE YELLOW", "AFTER EARLY NIGHTFALL THE YELLOW LAMPS"],
        ),
        (
            "delta",
            # Source-derived: text is sliced at arbitrary token boundaries, while
            # drained words are complete and may be delayed until a subsequent event.
            [("partial", "Af", []), ("partial", "ter early", ["After"]),
             ("endpoint", "night", ["early"]), ("partial", "fall, the", ["nightfall,"]),
             ("partial", "yellow", ["the"]), ("final", "lamps.", ["yellow", "lamps."])],
            ["", "After", "After early", "After early nightfall,", "After early nightfall, the",
             "After early nightfall, the yellow lamps."],
        ),
        (
            "delta",
            [("partial", "some  words", None), ("endpoint", "now", None),
             ("partial", "some", None), ("final", "more", None)],
            ["some words", "some words now", "some words now some", "some words now some more"],
        ),
    ],
)
def test_whole_hypothesis_across_revisions_and_segments(
    mode: Literal["delta", "snapshot"], events: list[tuple[str, str, list[str] | None]], visible: list[str],
) -> None:
    transcript = Transcript(mode)
    for (event_type, text, words), expected in zip(events, visible, strict=True):
        message: dict[str, object] = {"type": event_type, "text": text, "is_final": event_type == "final"}
        if words is not None:
            message["words"] = [{"word": word, "start": 0.0, "end": 0.1, "confidence": 0.9} for word in words]
        transcript.apply(message)
        assert transcript.text == expected
        if mode == "snapshot" or words is None:
            assert transcript.hypothesis == expected


@pytest.mark.parametrize(
    ("hypothesis", "words", "expected"),
    [
        # Short text is unchanged; 0 keeps the whole hypothesis (old behavior).
        ("ONE TWO THREE", 12, "ONE TWO THREE"),
        ("ONE TWO THREE", 3, "ONE TWO THREE"),
        ("ONE TWO", 0, "ONE TWO"),
        ("", 12, ""),
        # Long text keeps only the newest words, prefixed when truncated.
        ("ONE TWO THREE FOUR FIVE", 3, "… THREE FOUR FIVE"),
        ("ONE TWO THREE FOUR", 1, "… FOUR"),
        # Non-default word counts work too.
        ("ONE TWO THREE FOUR FIVE", 5, "ONE TWO THREE FOUR FIVE"),
        ("ONE TWO THREE FOUR FIVE", 4, "… TWO THREE FOUR FIVE"),
    ],
)
def test_tail_returns_newest_words(hypothesis: str, words: int, expected: str) -> None:
    assert tail(hypothesis, words) == expected


def test_empty_final_after_endpoint_keeps_the_committed_text() -> None:
    transcript = Transcript("snapshot")
    transcript.apply({"type": "endpoint", "text": "FIRST UTTERANCE"})
    transcript.apply({"type": "final", "text": ""})
    assert transcript.text == "FIRST UTTERANCE"


def test_recorded_nemotron_partials_include_the_pending_word() -> None:
    recording = Path(__file__).with_name("fixtures") / "nemotron-partials.json"
    expected = [("", "After"), ("After", "After ear"), ("After", "After early"),
                ("After early", "After early nightfall")]
    transcript = Transcript("delta")
    for event, (complete, preview) in zip(json.loads(recording.read_text(encoding="utf-8")), expected, strict=True):
        transcript.apply(event)
        assert transcript.text == complete
        assert transcript.hypothesis == preview

    # A terminal event with no new words must not promote preview-only text.
    transcript.apply({"type": "final", "text": "!", "words": []})
    assert transcript.text == transcript.hypothesis == "After early"


def test_delta_preview_keeps_pending_words_when_punctuation_differs() -> None:
    transcript = Transcript("delta")
    transcript.apply({"type": "partial", "text": "aFTERear", "words": [{"word": "After", "start": 0.64, "end": 0.88}]})
    assert transcript.hypothesis == "After ear"
    transcript.apply({"type": "partial", "text": "lynight", "words": [{"word": "early,", "start": 1.04, "end": 1.36}]})
    assert transcript.hypothesis == "After early, night"
    transcript.apply({"type": "partial", "text": "fall", "words": []})
    assert transcript.hypothesis == "After early, nightfall"
    transcript.apply({"type": "endpoint", "text": ".", "words": [{"word": "nightfall.", "start": 1.52, "end": 1.84}]})
    transcript.apply({"type": "partial", "text": "then", "words": []})
    assert transcript.hypothesis == "After early, nightfall. then"
    transcript.apply({"type": "final", "text": "", "words": [{"word": "then", "start": 2.28, "end": 2.48}]})
    assert transcript.hypothesis == transcript.text == "After early, nightfall. then"
