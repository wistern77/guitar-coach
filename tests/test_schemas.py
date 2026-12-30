"""Round-trip tests for the canonical models in `core.schemas`."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from core.schemas import (
    DiffReport,
    EvaluatedEvent,
    MeasureSummary,
    ReferenceNote,
    ReferenceScore,
    SectionSummary,
    StudentEvent,
)

NOTE_PAYLOAD: dict[str, Any] = {
    "event_id": "ref-001",
    "measure": 3,
    "beat": 2.5,
    "tick": 480,
    "start_ms": 1250.0,
    "duration_ms": 250.0,
    "bpm": 120.0,
    "midi_note": 43,
    "string": 3,
    "fret": 5,
    "chord_group_id": "chord-A",
    "is_palm_mute": True,
    "is_bend": False,
    "bend_semitones": 0.0,
    "is_vibrato": True,
    "section_name": "Main Riff",
}

SCORE_PAYLOAD: dict[str, Any] = {
    "title": "Enter Sandman",
    "artist": "Metallica",
    "default_bpm": 120.0,
    "time_signature": "4/4",
    "tuning_midi": [28, 33, 38, 43, 48, 55],
    "events": [
        NOTE_PAYLOAD,
        {**NOTE_PAYLOAD, "event_id": "ref-002", "measure": 4, "beat": 1.0, "tick": 0},
    ],
}

STUDENT_PAYLOAD: dict[str, Any] = {
    "onset_ms": 1262.5,
    "offset_ms": 1500.0,
    "midi_note": 43,
    "pitch_cents_offset": -18.0,
    "confidence": 0.93,
    "onset_strength": 0.71,
    "is_palm_mute_detected": True,
}

EVALUATED_PAYLOAD: dict[str, Any] = {
    "ref_event_id": "ref-001",
    "measure": 3,
    "status": "LATE",
    "timing_error_ms": 12.5,
    "pitch_error_cents": -18.0,
    "technique_flags": ["palm_mute"],
}

SUMMARY_PAYLOAD: dict[str, Any] = {
    "measure": 3,
    "accuracy_pct": 66.7,
    "fret_accuracy_pct": 100.0,
    "rhythm_accuracy_pct": 50.0,
    "mean_severity": 24.5,
    "mean_timing_error_ms": 12.5,
    "std_timing_error_ms": 4.2,
    "events": [EVALUATED_PAYLOAD],
    "section_name": "Main Riff",
    "focus_callout": (
        "the 5th-fret D5 power chord on the A/D strings, on the 'and' of beat 2 — "
        "dropped the octave string"
    ),
}

SECTION_PAYLOAD: dict[str, Any] = {
    "section_name": "Verse 1",
    "start_measure": 13,
    "end_measure": 16,
    "fret_accuracy_pct": 71.0,
    "rhythm_accuracy_pct": 80.0,
    "mean_severity": 22.5,
    "trouble_pattern": "TRANSITION_SNAG",
}

REPORT_PAYLOAD: dict[str, Any] = {
    "song_title": "Enter Sandman",
    "tempo_scale": 0.8,
    "overall_accuracy_pct": 74.0,
    "mean_timing_drift_ms": 9.0,
    "timing_jitter_ms": 5.5,
    "palm_mute_accuracy_pct": 80.0,
    "bend_accuracy_pct": 0.0,
    "worst_measures": [SUMMARY_PAYLOAD],
    "best_measures": [
        {
            "measure": 4,
            "accuracy_pct": 100.0,
            "fret_accuracy_pct": 100.0,
            "rhythm_accuracy_pct": 100.0,
            "mean_severity": 0.0,
            "mean_timing_error_ms": -3.0,
            "std_timing_error_ms": 0.0,
            "events": [],
            "section_name": None,
            "focus_callout": None,
        }
    ],
    "fret_accuracy_pct": 71.0,
    "rhythm_accuracy_pct": 80.0,
    "effective_pocket_ms": 90.0,
    "tuning_alert": None,
    "detected_habits": ["Rushing into chord changes — 4 chord notes across 3 bars."],
    "tab_snippets": {
        3: "e|-2--|\nB|-3--|\nG|-5--|\nD|------|\nA|------|\nE|------|\n     ^"
    },
    "section_summaries": [SECTION_PAYLOAD],
    "longest_clean_streak": 7,
    "streak_span": "Bar 3 to Bar 6",
}

ALL_MODELS: list[tuple[type, dict[str, Any]]] = [
    (ReferenceNote, NOTE_PAYLOAD),
    (ReferenceScore, SCORE_PAYLOAD),
    (StudentEvent, STUDENT_PAYLOAD),
    (EvaluatedEvent, EVALUATED_PAYLOAD),
    (MeasureSummary, SUMMARY_PAYLOAD),
    (SectionSummary, SECTION_PAYLOAD),
    (DiffReport, REPORT_PAYLOAD),
]


@pytest.mark.parametrize("model, payload", ALL_MODELS)
def test_dict_round_trip(model: type, payload: dict[str, Any]) -> None:
    parsed = model.model_validate(payload)
    assert parsed.model_dump() == payload


def _json_keys(payload: dict[str, Any]) -> dict[str, Any]:
    """JSON object keys are strings, so `dict[int, str]` fields come back keyed by name.

    `tab_snippets` is `dict[int, str]` on the model; the serialized form necessarily
    stringifies those measure numbers. The comparison normalises them rather than
    weakening the round-trip assertion.
    """
    out: dict[str, Any] = {}
    for key, value in payload.items():
        if isinstance(value, dict):
            out[str(key)] = {str(k): v for k, v in value.items()}
        elif isinstance(value, list):
            out[str(key)] = [
                _json_keys(item) if isinstance(item, dict) else item for item in value
            ]
        else:
            out[str(key)] = value
    return out


@pytest.mark.parametrize("model, payload", ALL_MODELS)
def test_json_round_trip(model: type, payload: dict[str, Any]) -> None:
    dumped = model.model_validate(payload).model_dump_json()
    assert model.model_validate_json(dumped) == model.model_validate(payload)
    assert json.loads(dumped) == _json_keys(payload)


@pytest.mark.parametrize("model, payload", ALL_MODELS)
def test_field_names_match_contract(model: type, payload: dict[str, Any]) -> None:
    assert set(model.model_fields) == set(payload)


def test_optional_fields_default() -> None:
    student = StudentEvent(
        onset_ms=100.0, midi_note=43, confidence=1.0, onset_strength=0.5
    )
    assert student.offset_ms is None
    assert student.pitch_cents_offset == 0.0
    assert student.is_palm_mute_detected is False

    note = ReferenceNote(
        event_id="ref-003",
        measure=1,
        beat=1.0,
        tick=0,
        start_ms=0.0,
        duration_ms=100.0,
        bpm=120.0,
        midi_note=28,
        string=6,
        fret=0,
    )
    assert note.chord_group_id is None
    assert note.is_palm_mute is False
    assert note.is_bend is False
    assert note.bend_semitones == 0.0
    assert note.is_vibrato is False
    assert note.section_name is None

    summary = MeasureSummary(
        measure=1, accuracy_pct=100.0, mean_timing_error_ms=0.0, std_timing_error_ms=0.0
    )
    assert summary.fret_accuracy_pct == 100.0
    assert summary.rhythm_accuracy_pct == 100.0
    assert summary.mean_severity == 0.0
    assert summary.section_name is None
    assert summary.focus_callout is None

    section = SectionSummary(section_name="Bars 14–16", start_measure=14, end_measure=16)
    assert section.fret_accuracy_pct == 100.0
    assert section.rhythm_accuracy_pct == 100.0
    assert section.mean_severity == 0.0
    assert section.trouble_pattern == "CLEAN"

    evaluated = EvaluatedEvent(
        measure=1, status="MISSED", timing_error_ms=0.0
    )
    assert evaluated.ref_event_id is None
    assert evaluated.pitch_error_cents == 0.0
    assert evaluated.technique_flags == []


def test_nested_models_preserved_on_round_trip() -> None:
    score = ReferenceScore.model_validate(SCORE_PAYLOAD)
    assert score.note_count() == 2
    assert score.measures() == [3, 4]
    assert isinstance(score.events[0], ReferenceNote)

    report = DiffReport.model_validate_json(DiffReport.model_validate(REPORT_PAYLOAD).model_dump_json())
    assert isinstance(report.worst_measures[0], MeasureSummary)
    assert isinstance(report.worst_measures[0].events[0], EvaluatedEvent)
    assert isinstance(report.best_measures[0], MeasureSummary)
    assert isinstance(report.section_summaries[0], SectionSummary)
    assert report.worst_measures[0].focus_callout == SUMMARY_PAYLOAD["focus_callout"]
    # `tab_snippets` comes back keyed by int, not by the JSON string form.
    assert set(report.tab_snippets) == {3}
    assert report.tab_snippets[3].startswith("e|-2--|")


def test_v15_report_defaults_keep_existing_instantiations_valid() -> None:
    """Every v1.5 field defaults, so a hand-built v1 `DiffReport` still validates."""
    legacy = DiffReport(
        song_title="Legacy Fixture",
        overall_accuracy_pct=0.0,
        mean_timing_drift_ms=0.0,
        timing_jitter_ms=0.0,
        palm_mute_accuracy_pct=100.0,
        bend_accuracy_pct=100.0,
    )
    assert legacy.fret_accuracy_pct == 100.0
    assert legacy.rhythm_accuracy_pct == 100.0
    assert legacy.effective_pocket_ms == 85.0
    assert legacy.tuning_alert is None
    assert legacy.detected_habits == []
    assert legacy.best_measures == []
    assert legacy.tab_snippets == {}
    # v1.6 adds the section rollups and the per-bar callout, both defaulted.
    assert legacy.section_summaries == []
    # v1.8 adds the peak clean streak and its bar span, both defaulted.
    assert legacy.longest_clean_streak == 0
    assert legacy.streak_span is None


def test_v16_fields_default_on_a_v15_instantiation() -> None:
    """A v1.5-era `MeasureSummary` and `DiffReport` still build with no new arguments."""
    summary = MeasureSummary(
        measure=11,
        accuracy_pct=0.0,
        fret_accuracy_pct=50.0,
        rhythm_accuracy_pct=20.0,
        mean_severity=64.0,
        mean_timing_error_ms=-40.0,
        std_timing_error_ms=9.0,
        section_name="Verse 1",
    )
    report = DiffReport(
        song_title="V1.5 Fixture",
        overall_accuracy_pct=20.0,
        mean_timing_drift_ms=-40.0,
        timing_jitter_ms=9.0,
        palm_mute_accuracy_pct=60.0,
        bend_accuracy_pct=80.0,
        worst_measures=[summary],
        effective_pocket_ms=95.0,
        tab_snippets={11: "e|------|\nA|-5----|\n     ^"},
    )
    assert summary.focus_callout is None
    assert report.section_summaries == []


def test_status_literal_is_enforced() -> None:
    with pytest.raises(ValidationError):
        EvaluatedEvent(measure=1, status="ALMOST_HIT", timing_error_ms=0.0)  # type: ignore[arg-type]

    for status in ("HIT", "LATE", "EARLY", "WRONG_PITCH", "MISSED", "EXTRA_NOTE"):
        assert EvaluatedEvent(measure=1, status=status, timing_error_ms=0.0).status == status


def test_v18_streak_fields_round_trip_and_stay_optional() -> None:
    """v1.8's streak fields are defaulted, so a v1.6-era report still builds."""
    report = DiffReport.model_validate(REPORT_PAYLOAD)
    assert report.longest_clean_streak == 7
    assert report.streak_span == "Bar 3 to Bar 6"

    untouched = DiffReport.model_validate(
        {key: value for key, value in REPORT_PAYLOAD.items() if key not in ("longest_clean_streak", "streak_span")}
    )
    assert untouched.longest_clean_streak == 0
    assert untouched.streak_span is None

    single_bar = report.model_copy(update={"longest_clean_streak": 4, "streak_span": "Bar 3"})
    assert single_bar.streak_span == "Bar 3"
    assert DiffReport.model_validate_json(single_bar.model_dump_json()) == single_bar


@pytest.mark.parametrize(
    "model, payload, field",
    [
        (ReferenceNote, {**NOTE_PAYLOAD, "midi_note": 27}, "midi_note"),
        (ReferenceNote, {**NOTE_PAYLOAD, "fret": -1}, "fret"),
        (ReferenceNote, {**NOTE_PAYLOAD, "bpm": 0.0}, "bpm"),
        (ReferenceNote, {**NOTE_PAYLOAD, "tick": -1}, "tick"),
        (StudentEvent, {**STUDENT_PAYLOAD, "confidence": 1.5}, "confidence"),
        (MeasureSummary, {**SUMMARY_PAYLOAD, "accuracy_pct": 120.0}, "accuracy_pct"),
        (MeasureSummary, {**SUMMARY_PAYLOAD, "fret_accuracy_pct": -1.0}, "fret_accuracy_pct"),
        (MeasureSummary, {**SUMMARY_PAYLOAD, "rhythm_accuracy_pct": 101.0}, "rhythm_accuracy_pct"),
        (MeasureSummary, {**SUMMARY_PAYLOAD, "mean_severity": -0.5}, "mean_severity"),
        (DiffReport, {**REPORT_PAYLOAD, "tempo_scale": 0.0}, "tempo_scale"),
        (DiffReport, {**REPORT_PAYLOAD, "effective_pocket_ms": -1.0}, "effective_pocket_ms"),
        (DiffReport, {**REPORT_PAYLOAD, "detected_habits": "not a list"}, "detected_habits"),
        (DiffReport, {**REPORT_PAYLOAD, "section_summaries": "not a list"}, "section_summaries"),
        (DiffReport, {**REPORT_PAYLOAD, "longest_clean_streak": -1}, "longest_clean_streak"),
        (DiffReport, {**REPORT_PAYLOAD, "longest_clean_streak": 4.5}, "longest_clean_streak"),
        (DiffReport, {**REPORT_PAYLOAD, "streak_span": 3}, "streak_span"),
        (SectionSummary, {**SECTION_PAYLOAD, "start_measure": 0}, "start_measure"),
        (SectionSummary, {**SECTION_PAYLOAD, "end_measure": 0}, "end_measure"),
        (SectionSummary, {**SECTION_PAYLOAD, "end_measure": -3}, "end_measure"),
        (SectionSummary, {**SECTION_PAYLOAD, "fret_accuracy_pct": 101.0}, "fret_accuracy_pct"),
        (SectionSummary, {**SECTION_PAYLOAD, "rhythm_accuracy_pct": -0.5}, "rhythm_accuracy_pct"),
        (SectionSummary, {**SECTION_PAYLOAD, "mean_severity": -1.0}, "mean_severity"),
        (SectionSummary, {**SECTION_PAYLOAD, "trouble_pattern": "SNAG"}, "trouble_pattern"),
        (MeasureSummary, {**SUMMARY_PAYLOAD, "focus_callout": 12}, "focus_callout"),
    ],
)
def test_constraint_violations_raise(model: type, payload: dict[str, Any], field: str) -> None:
    with pytest.raises(ValidationError) as excinfo:
        model.model_validate(payload)
    assert field in str(excinfo.value)


@pytest.mark.parametrize(
    "pattern",
    ["CLEAN", "TRANSITION_SNAG", "WHOLE_SECTION"],
)
def test_section_trouble_pattern_literal_is_enforced(pattern: str) -> None:
    section = SectionSummary(
        section_name="Verse 1", start_measure=13, end_measure=20, trouble_pattern=pattern
    )
    assert section.trouble_pattern == pattern


@pytest.mark.parametrize(
    "model, payload, extra",
    [
        (StudentEvent, STUDENT_PAYLOAD, "sustain_ms"),
        (ReferenceNote, NOTE_PAYLOAD, "section"),
        (MeasureSummary, SUMMARY_PAYLOAD, "worst"),
        (MeasureSummary, SUMMARY_PAYLOAD, "beat_position"),
        (SectionSummary, SECTION_PAYLOAD, "bars"),
        (DiffReport, REPORT_PAYLOAD, "snippet"),
        (DiffReport, REPORT_PAYLOAD, "sections"),
        (DiffReport, REPORT_PAYLOAD, "clean_streak"),
        (DiffReport, REPORT_PAYLOAD, "streak_measures"),
    ],
)
def test_extra_fields_are_rejected(model: type, payload: dict[str, Any], extra: str) -> None:
    """`extra="forbid"` still holds on every model, including the v1.5 and v1.6 additions."""
    with pytest.raises(ValidationError) as excinfo:
        model.model_validate({**payload, extra: "nope"})
    assert extra in str(excinfo.value)
