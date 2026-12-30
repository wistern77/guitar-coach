"""Unit tests for `core.evaluator` (Stage 3).

Fixtures are built directly from `core.schemas` models, so the tests exercise
the diff logic without touching the tab parser or the transcription backend.
`StudentEvent.onset_ms` is constrained to `>= 0` by the schema, so rushing
notes are expressed by shifting the reference timeline forward rather than by
emitting a negative onset.
"""

from __future__ import annotations

import math

import pytest

from core.evaluator import (
    BEND_TOLERANCE_CENTS,
    DEFAULT_HIT_WINDOW_MS,
    HIT_BAND_MS,
    MISSING_PALM_MUTE_FLAG,
    OVER_BENT_FLAG,
    PALM_MUTE_MIN_SUSTAIN_MS,
    UNDER_BENT_FLAG,
    BEST_MEASURE_LIMIT,
    WORST_MEASURE_LIMIT,
    CHORD_TIE_MS,
    HABIT_LIMIT,
    SEVERITY_BAND_EDGE,
    SEVERITY_EXTRA_NOTE,
    SEVERITY_MISSED,
    SEVERITY_PITCH_AT_TOLERANCE,
    SEVERITY_TECHNIQUE_FLAG,
    SEVERITY_TIMING_CEILING,
    SEVERITY_WRONG_PITCH,
    SEVERITY_TOLERANCE_MAX,
    BEST_WIN_MAX_SEVERITY,
    CHORD_PARTIAL_MIN_HITS,
    OCTAVE_EQUIVALENCE_SEMITONES,
    PHRASE_MIN_RESCUE_NOTES,
    PHRASE_SHIFT_RESCUE_WINDOW_MS,
    SINGLE_NOTE_RESCUE_WINDOW_MS,
    CHORD_FIFTH_RESCUE_SEMITONES,
    CHORD_FIFTH_PITCH_ERROR_CENTS,
    RETRIGGER_WINDOW_MS,
    PPQ,
    SECTION_SNAG_MIN_BARS,
    SECTION_TROUBLE_SEVERITY,
    SPAN_MIN_SEVERITY,
    TAB_SLOT_WIDTH,
    TAB_STRING_LABELS,
    SessionEvaluator,
    note_severity,
    render_measure_tab_snippet,
    _beat_phrase,
    _beat_span,
    _trouble_span,
)
from core.schemas import (
    DiffReport,
    EvaluatedEvent,
    MeasureSummary,
    ReferenceNote,
    ReferenceScore,
    StudentEvent,
)


def _score(events: list[ReferenceNote], *, title: str = "Test Song") -> ReferenceScore:
    return ReferenceScore(
        title=title,
        artist="Tester",
        default_bpm=120.0,
        time_signature="4/4",
        tuning_midi=[40, 45, 50, 55, 59, 64],
        events=events,
    )


def _note(
    measure: int,
    start_ms: float,
    midi: int,
    *,
    string: int = 1,
    fret: int | None = None,
    tick: int = 0,
    duration_ms: float = 100.0,
    bpm: float = 120.0,
    is_palm_mute: bool = False,
    is_bend: bool = False,
    bend_semitones: float = 0.0,
    chord_group_id: str | None = None,
    section_name: str | None = None,
) -> ReferenceNote:
    return ReferenceNote(
        event_id=f"ref-{measure}-{tick}-{string}-{midi}",
        measure=measure,
        beat=tick / 960.0,
        tick=tick,
        start_ms=start_ms,
        duration_ms=duration_ms,
        bpm=bpm,
        midi_note=midi,
        string=string,
        fret=max(0, midi - 40) if fret is None else fret,
        chord_group_id=chord_group_id,
        is_palm_mute=is_palm_mute,
        is_bend=is_bend,
        bend_semitones=bend_semitones,
        section_name=section_name,
    )


def _event(
    onset_ms: float,
    midi: int,
    *,
    cents: float = 0.0,
    palm: bool = False,
    sustain_ms: float = 100.0,
    onset_only: bool = False,
) -> StudentEvent:
    # Stage 2 reports `offset_ms` as absolute recording time, so the note end is
    # the onset plus its sustain. `onset_only=True` models the v2 live front end,
    # which emits onsets without a note end.
    return StudentEvent(
        onset_ms=onset_ms,
        offset_ms=None if onset_only else onset_ms + sustain_ms,
        midi_note=midi,
        pitch_cents_offset=cents,
        confidence=0.8,
        onset_strength=0.9,
        is_palm_mute_detected=palm,
    )


@pytest.fixture
def four_note_score() -> ReferenceScore:
    """Four quarter notes, 500 ms apart, starting at song time 500 ms."""
    return _score(
        [
            _note(1, 500.0, 40, string=6),
            _note(1, 1000.0, 45, string=5),
            _note(2, 1500.0, 50, string=4),
            _note(2, 2000.0, 55, string=3),
        ]
    )


class TestConstruction:
    def test_rejects_non_positive_tempo_scale(self, four_note_score: ReferenceScore) -> None:
        with pytest.raises(ValueError, match="tempo_scale"):
            SessionEvaluator(four_note_score, tempo_scale=0.0)
        with pytest.raises(ValueError, match="tempo_scale"):
            SessionEvaluator(four_note_score, tempo_scale=-1.0)

    def test_rejects_negative_hit_window(self, four_note_score: ReferenceScore) -> None:
        with pytest.raises(ValueError, match="hit_window_ms"):
            SessionEvaluator(four_note_score, hit_window_ms=-1.0)

    def test_rejects_zero_hit_window(self, four_note_score: ReferenceScore) -> None:
        with pytest.raises(ValueError, match="hit_window_ms"):
            SessionEvaluator(four_note_score, hit_window_ms=0.0)

    def test_rejects_hit_band_wider_than_the_match_window(
        self, four_note_score: ReferenceScore
    ) -> None:
        """A band nobody can reach would score everything `HIT` inside a narrow window."""
        with pytest.raises(ValueError, match="hit_band_ms must be <= hit_window_ms"):
            SessionEvaluator(four_note_score, hit_window_ms=60.0, hit_band_ms=85.0)
        # A band at the window edge is allowed: the tier is still usable.
        evaluator = SessionEvaluator(four_note_score, hit_window_ms=120.0, hit_band_ms=120.0)
        assert evaluator.hit_band_ms == evaluator.hit_window_ms == 120.0

    def test_rejects_non_positive_hit_band(self, four_note_score: ReferenceScore) -> None:
        with pytest.raises(ValueError, match="hit_band_ms"):
            SessionEvaluator(four_note_score, hit_band_ms=0.0)
        with pytest.raises(ValueError, match="hit_band_ms"):
            SessionEvaluator(four_note_score, hit_band_ms=-10.0)

    def test_rejects_non_positive_bend_tolerance(self, four_note_score: ReferenceScore) -> None:
        with pytest.raises(ValueError, match="bend_tolerance_cents"):
            SessionEvaluator(four_note_score, bend_tolerance_cents=0.0)
        with pytest.raises(ValueError, match="bend_tolerance_cents"):
            SessionEvaluator(four_note_score, bend_tolerance_cents=-1.0)

    def test_defaults(self, four_note_score: ReferenceScore) -> None:
        """The module default is the everyday `normal` tier."""
        evaluator = SessionEvaluator(four_note_score)
        assert evaluator.tempo_scale == 1.0
        assert evaluator.hit_window_ms == DEFAULT_HIT_WINDOW_MS == 160.0
        assert evaluator.hit_band_ms == HIT_BAND_MS == 85.0
        assert evaluator.bend_tolerance_cents == BEND_TOLERANCE_CENTS == 40.0
        assert evaluator.start_offset_ms == 0.0
        assert evaluator.evaluated_events == []


class TestPerfectTiming:
    def test_all_notes_hit(self, four_note_score: ReferenceScore) -> None:
        evaluator = SessionEvaluator(four_note_score)
        statuses = [
            evaluator.process_event(_event(start, midi)).status
            for start, midi in zip([500.0, 1000.0, 1500.0, 2000.0], [40, 45, 50, 55])
        ]
        assert statuses == ["HIT", "HIT", "HIT", "HIT"]

        report = evaluator.generate_report()
        assert report.overall_accuracy_pct == 100.0
        assert report.mean_timing_drift_ms == 0.0
        assert report.timing_jitter_ms == 0.0
        assert report.song_title == "Test Song"
        assert report.tempo_scale == 1.0
        # v1.5: a dead-on take has no focus spot. Severity is 0.0 everywhere, so the
        # progressive sweep stops at the tightest tolerance and reports nothing worst.
        assert report.worst_measures == []
        assert report.tab_snippets == {}
        assert len(report.best_measures) == 2
        assert all(m.accuracy_pct == 100.0 for m in report.best_measures)

    def test_band_edges_are_hits(self, four_note_score: ReferenceScore) -> None:
        evaluator = SessionEvaluator(four_note_score)
        early_edge = evaluator.process_event(_event(500.0 - HIT_BAND_MS, 40))
        late_edge = evaluator.process_event(_event(1000.0 + HIT_BAND_MS, 45))
        assert early_edge.status == "HIT"
        assert late_edge.status == "HIT"
        assert early_edge.timing_error_ms == pytest.approx(-HIT_BAND_MS)
        assert late_edge.timing_error_ms == pytest.approx(HIT_BAND_MS)


class TestTimingClassification:
    def test_rushing_90ms_is_early(self, four_note_score: ReferenceScore) -> None:
        evaluator = SessionEvaluator(four_note_score)
        verdict = evaluator.process_event(_event(410.0, 40))
        assert verdict.status == "EARLY"
        assert verdict.timing_error_ms == pytest.approx(-90.0)
        assert verdict.ref_event_id == "ref-1-0-6-40"
        assert verdict.measure == 1

    def test_dragging_90ms_is_late(self, four_note_score: ReferenceScore) -> None:
        evaluator = SessionEvaluator(four_note_score)
        evaluator.process_event(_event(500.0, 40))
        verdict = evaluator.process_event(_event(1090.0, 45))
        assert verdict.status == "LATE"
        assert verdict.timing_error_ms == pytest.approx(90.0)

    def test_offsets_within_the_85ms_normal_band_are_hits(
        self, four_note_score: ReferenceScore
    ) -> None:
        """`basic-pitch` quantizes on an 11.6 ms grid and rings on onset.

        Live BOSS ME-80 calibration: measurement jitter of ~15-20 ms rides on top
        of human timing, so the everyday tier forgives up to 85 ms. A tighter take
        at 20-50 ms off the beat still scores as a HIT.
        """
        evaluator = SessionEvaluator(four_note_score)
        statuses = [
            evaluator.process_event(_event(start + offset, midi)).status
            for start, offset, midi in zip(
                [500.0, 1000.0, 1500.0, 2000.0], [20.0, -20.0, 80.0, -80.0], [40, 45, 50, 55]
            )
        ]
        assert statuses == ["HIT", "HIT", "HIT", "HIT"]
        assert HIT_BAND_MS == 85.0

    def test_jitter_and_mean_drift(self, four_note_score: ReferenceScore) -> None:
        evaluator = SessionEvaluator(four_note_score)
        for start, offset, midi in zip(
            [500.0, 1000.0, 1500.0, 2000.0], [-90.0, 90.0, -90.0, 90.0], [40, 45, 50, 55]
        ):
            evaluator.process_event(_event(start + offset, midi))
        report = evaluator.generate_report()
        assert report.mean_timing_drift_ms == pytest.approx(0.0)
        assert report.timing_jitter_ms == pytest.approx(90.0)
        assert report.overall_accuracy_pct == 0.0

    def test_outside_window_is_extra_note(self, four_note_score: ReferenceScore) -> None:
        # A narrow window needs a band inside it, per the tier validation.
        evaluator = SessionEvaluator(four_note_score, hit_window_ms=50.0, hit_band_ms=35.0)
        verdict = evaluator.process_event(_event(800.0, 40))
        assert verdict.status == "EXTRA_NOTE"
        assert verdict.ref_event_id is None
        assert verdict.timing_error_ms == 0.0
        assert verdict.measure == 1  # measure of the nearest preceding note


class TestPitch:
    def test_wrong_pitch(self, four_note_score: ReferenceScore) -> None:
        evaluator = SessionEvaluator(four_note_score)
        verdict = evaluator.process_event(_event(500.0, 43))
        assert verdict.status == "WRONG_PITCH"
        assert verdict.pitch_error_cents == pytest.approx(300.0)

    def test_wrong_pitch_keeps_timing_error(self, four_note_score: ReferenceScore) -> None:
        evaluator = SessionEvaluator(four_note_score)
        verdict = evaluator.process_event(_event(440.0, 43))
        assert verdict.status == "WRONG_PITCH"
        assert verdict.timing_error_ms == pytest.approx(-60.0)

    def test_vibrato_offset_is_recorded_but_still_a_hit(
        self, four_note_score: ReferenceScore
    ) -> None:
        evaluator = SessionEvaluator(four_note_score)
        verdict = evaluator.process_event(_event(500.0, 40, cents=15.0))
        assert verdict.status == "HIT"
        assert verdict.pitch_error_cents == pytest.approx(15.0)
        assert verdict.technique_flags == []

    def test_chord_notes_match_distinct_references(self) -> None:
        score = _score(
            [
                _note(1, 1000.0, 40, string=6, chord_group_id="m1_t0"),
                _note(1, 1000.0, 59, string=1, chord_group_id="m1_t0"),
            ]
        )
        evaluator = SessionEvaluator(score)
        low = evaluator.process_event(_event(1000.0, 40))
        high = evaluator.process_event(_event(1000.0, 59))
        assert low.ref_event_id == "ref-1-0-6-40"
        assert high.ref_event_id == "ref-1-0-1-59"
        assert low.status == high.status == "HIT"

    def test_chord_pitch_tie_break(self) -> None:
        score = _score(
            [
                _note(1, 1000.0, 40, string=6, chord_group_id="m1_t0"),
                _note(1, 1000.0, 59, string=1, chord_group_id="m1_t0"),
            ]
        )
        evaluator = SessionEvaluator(score)
        first = evaluator.process_event(_event(1000.0, 59))
        assert first.ref_event_id == "ref-1-0-1-59"
        assert first.status == "HIT"


class TestBend:
    def test_flat_bend_is_under_bent(self) -> None:
        score = _score([_note(1, 0.0, 40, string=6, is_bend=True, bend_semitones=2.0)])
        evaluator = SessionEvaluator(score)
        verdict = evaluator.process_event(_event(0.0, 40, cents=0.0))
        assert verdict.status == "HIT"
        assert verdict.technique_flags == [UNDER_BENT_FLAG]
        assert verdict.pitch_error_cents == pytest.approx(-200.0)

    def test_partial_bend_within_tolerance(self) -> None:
        score = _score([_note(1, 0.0, 40, string=6, is_bend=True, bend_semitones=2.0)])
        evaluator = SessionEvaluator(score)
        verdict = evaluator.process_event(
            _event(0.0, 40, cents=200.0 - BEND_TOLERANCE_CENTS)
        )
        assert verdict.status == "HIT"
        assert verdict.technique_flags == []

    def test_over_bent(self) -> None:
        score = _score([_note(1, 0.0, 40, string=6, is_bend=True, bend_semitones=2.0)])
        evaluator = SessionEvaluator(score)
        verdict = evaluator.process_event(_event(0.0, 40, cents=260.0))
        assert verdict.status == "HIT"
        assert verdict.technique_flags == [OVER_BENT_FLAG]
        assert verdict.pitch_error_cents == pytest.approx(60.0)

    def test_bend_explains_base_pitch_difference(self) -> None:
        # The front end may report the bent pitch as `midi_note` with a zero
        # contour offset; the bend explains it, so no WRONG_PITCH and no flag.
        score = _score([_note(1, 0.0, 40, string=6, is_bend=True, bend_semitones=2.0)])
        evaluator = SessionEvaluator(score)
        verdict = evaluator.process_event(_event(0.0, 42, cents=0.0))
        assert verdict.status == "HIT"
        assert verdict.pitch_error_cents == pytest.approx(0.0)
        assert verdict.technique_flags == []

    def test_bend_accuracy_percentage(self) -> None:
        score = _score(
            [
                _note(1, 0.0, 40, string=6, is_bend=True, bend_semitones=2.0),
                _note(1, 500.0, 45, string=5, is_bend=True, bend_semitones=1.0),
            ]
        )
        evaluator = SessionEvaluator(score)
        # 200 cents against a 200-cent target is clean; 55 against 100 is 45 cents
        # short, outside the 40-cent `normal` tolerance.
        evaluator.process_event(_event(0.0, 40, cents=200.0))
        evaluator.process_event(_event(500.0, 45, cents=55.0))
        report = evaluator.generate_report()
        assert report.bend_accuracy_pct == pytest.approx(50.0)

    def test_no_bends_reports_full_bend_accuracy(self, four_note_score: ReferenceScore) -> None:
        evaluator = SessionEvaluator(four_note_score)
        evaluator.process_event(_event(500.0, 40))
        report = evaluator.generate_report()
        assert report.bend_accuracy_pct == 100.0


class TestPalmMute:
    def test_missing_palm_mute_flag(self) -> None:
        score = _score([_note(1, 0.0, 40, string=6, is_palm_mute=True)])
        evaluator = SessionEvaluator(score)
        verdict = evaluator.process_event(_event(0.0, 40, palm=False))
        assert verdict.status == "HIT"
        assert verdict.technique_flags == [MISSING_PALM_MUTE_FLAG]

    def test_palm_mute_detected_is_clean(self) -> None:
        score = _score([_note(1, 0.0, 40, string=6, is_palm_mute=True)])
        evaluator = SessionEvaluator(score)
        verdict = evaluator.process_event(_event(0.0, 40, palm=True))
        assert verdict.technique_flags == []

    def test_mute_accuracy_percentage(self) -> None:
        score = _score(
            [
                _note(1, 0.0, 40, string=6, is_palm_mute=True),
                _note(1, 500.0, 45, string=5, is_palm_mute=True),
                _note(2, 1000.0, 50, string=4),
            ]
        )
        evaluator = SessionEvaluator(score)
        evaluator.process_event(_event(0.0, 40, palm=True))
        evaluator.process_event(_event(500.0, 45, palm=False))
        evaluator.process_event(_event(1000.0, 50, palm=False))
        report = evaluator.generate_report()
        assert report.palm_mute_accuracy_pct == pytest.approx(50.0)
        # A timing HIT with a missing technique still counts as inaccurate overall.
        assert report.overall_accuracy_pct == pytest.approx(200.0 / 3.0)

    def test_no_palm_mutes_reports_full_accuracy(
        self, four_note_score: ReferenceScore
    ) -> None:
        evaluator = SessionEvaluator(four_note_score)
        evaluator.process_event(_event(500.0, 40))
        report = evaluator.generate_report()
        assert report.palm_mute_accuracy_pct == 100.0

    def test_fast_chug_is_exempt_from_the_mute_penalty(self) -> None:
        # Stage 2 measures mute decay over the first 60 ms, so a 50 ms muted
        # 16th note can never report `is_palm_mute_detected=True`.
        score = _score([_note(1, 0.0, 40, string=6, is_palm_mute=True)])
        evaluator = SessionEvaluator(score)
        verdict = evaluator.process_event(_event(0.0, 40, palm=False, sustain_ms=50.0))
        assert verdict.status == "HIT"
        assert verdict.technique_flags == []
        assert evaluator.generate_report().palm_mute_accuracy_pct == 100.0

    def test_mute_sustain_boundary_is_penalised(self) -> None:
        score = _score([_note(1, 0.0, 40, string=6, is_palm_mute=True)])
        evaluator = SessionEvaluator(score)
        verdict = evaluator.process_event(
            _event(0.0, 40, palm=False, sustain_ms=PALM_MUTE_MIN_SUSTAIN_MS)
        )
        assert verdict.technique_flags == [MISSING_PALM_MUTE_FLAG]

    def test_onset_only_events_stay_penalised(self) -> None:
        # `offset_ms=None` means "still ringing", not "too short to measure".
        score = _score([_note(1, 0.0, 40, string=6, is_palm_mute=True)])
        evaluator = SessionEvaluator(score)
        verdict = evaluator.process_event(_event(0.0, 40, palm=False, onset_only=True))
        assert verdict.technique_flags == [MISSING_PALM_MUTE_FLAG]

    def test_detected_mute_on_a_short_note_is_clean(self) -> None:
        score = _score([_note(1, 0.0, 40, string=6, is_palm_mute=True)])
        evaluator = SessionEvaluator(score)
        verdict = evaluator.process_event(_event(0.0, 40, palm=True, sustain_ms=20.0))
        assert verdict.technique_flags == []

    def test_chugs_do_not_degrade_overall_accuracy(self) -> None:
        score = _score(
            [
                _note(1, 500.0 + i * 75.0, 40, string=6, is_palm_mute=True)
                for i in range(4)
            ]
        )
        evaluator = SessionEvaluator(score)
        for i in range(4):
            evaluator.process_event(_event(500.0 + i * 75.0, 40, palm=False, sustain_ms=50.0))
        assert evaluator.generate_report().overall_accuracy_pct == 100.0


class TestTempoScale:
    def test_double_speed_compresses_reference_onsets(self) -> None:
        score = _score([_note(1, 1000.0, 40, string=6), _note(1, 2000.0, 45, string=5)])
        evaluator = SessionEvaluator(score, tempo_scale=2.0)
        assert evaluator.process_event(_event(500.0, 40)).status == "HIT"
        assert evaluator.process_event(_event(1000.0, 45)).status == "HIT"

    def test_half_speed_stretches_reference_onsets(self) -> None:
        score = _score([_note(1, 1000.0, 40, string=6)])
        evaluator = SessionEvaluator(score, tempo_scale=0.5)
        assert evaluator.process_event(_event(2000.0, 40)).status == "HIT"
        assert evaluator.start_offset_ms == 0.0
        assert evaluator.align_count_in(2000.0) == pytest.approx(2000.0 - 2000.0)

    def test_report_carries_tempo_scale(self) -> None:
        score = _score([_note(1, 1000.0, 40, string=6)])
        evaluator = SessionEvaluator(score, tempo_scale=2.0)
        evaluator.process_event(_event(500.0, 40))
        assert evaluator.generate_report().tempo_scale == 2.0


class TestCountInAlignment:
    def test_silence_before_first_pick_is_removed(self) -> None:
        score = _score([_note(1, 0.0, 40, string=6), _note(1, 500.0, 45, string=5)])
        evaluator = SessionEvaluator(score)
        assert evaluator.align_count_in(2000.0) == pytest.approx(2000.0)
        assert evaluator.process_event(_event(2000.0, 40)).status == "HIT"
        assert evaluator.process_event(_event(2500.0, 45)).status == "HIT"

    def test_count_in_shift_applies_to_flushed_misses(self) -> None:
        score = _score([_note(1, 0.0, 40, string=6), _note(1, 500.0, 45, string=5)])
        evaluator = SessionEvaluator(score)
        evaluator.align_count_in(2000.0)
        evaluator.process_event(_event(2000.0, 40))
        missed = evaluator.flush_missed_until(2621.0)
        assert [ev.status for ev in missed] == ["MISSED"]
        assert missed[0].ref_event_id == "ref-1-0-5-45"

    def test_empty_reference_score_has_no_offset(self) -> None:
        evaluator = SessionEvaluator(_score([]))
        assert evaluator.align_count_in(1500.0) == 0.0
        verdict = evaluator.process_event(_event(1500.0, 40))
        assert verdict.status == "EXTRA_NOTE"
        assert verdict.measure == 1


class TestMissedNotes:
    def test_unplayed_note_becomes_missed_after_window(
        self, four_note_score: ReferenceScore
    ) -> None:
        evaluator = SessionEvaluator(four_note_score, hit_window_ms=120.0)
        evaluator.process_event(_event(500.0, 40))
        missed = evaluator.flush_missed_until(1121.0)
        assert [ev.status for ev in missed] == ["MISSED"]
        assert missed[0].ref_event_id == "ref-1-0-5-45"
        assert missed[0].timing_error_ms == 0.0
        assert missed[0].pitch_error_cents == 0.0

    def test_note_inside_window_is_not_missed(self, four_note_score: ReferenceScore) -> None:
        evaluator = SessionEvaluator(four_note_score, hit_window_ms=120.0)
        evaluator.process_event(_event(500.0, 40))
        assert evaluator.flush_missed_until(1050.0) == []

    def test_flush_is_idempotent(self, four_note_score: ReferenceScore) -> None:
        evaluator = SessionEvaluator(four_note_score)
        assert len(evaluator.flush_missed_until(5000.0)) == 4
        assert evaluator.flush_missed_until(5000.0) == []

    def test_late_hit_after_flush_is_extra_not_revived(
        self, four_note_score: ReferenceScore
    ) -> None:
        evaluator = SessionEvaluator(four_note_score, hit_window_ms=120.0)
        evaluator.process_event(_event(500.0, 40))
        # The note at 1000 ms is provably missed once song time passes 1120 ms.
        evaluator.flush_missed_until(1121.0)
        verdict = evaluator.process_event(_event(1120.0, 45))
        assert verdict.status == "EXTRA_NOTE"

    def test_report_marks_unplayed_notes_missed(self, four_note_score: ReferenceScore) -> None:
        evaluator = SessionEvaluator(four_note_score)
        evaluator.process_event(_event(500.0, 40))
        report = evaluator.generate_report()
        assert report.overall_accuracy_pct == 25.0
        statuses = {ev.status for ev in evaluator.evaluated_events}
        assert statuses == {"HIT", "MISSED"}


class TestReportSafety:
    def test_no_played_notes_is_safe(self, four_note_score: ReferenceScore) -> None:
        evaluator = SessionEvaluator(four_note_score)
        report = evaluator.generate_report()
        assert report.overall_accuracy_pct == 0.0
        assert report.mean_timing_drift_ms == 0.0
        assert report.timing_jitter_ms == 0.0
        assert report.palm_mute_accuracy_pct == 100.0
        assert report.bend_accuracy_pct == 100.0
        assert len(report.worst_measures) == 2
        assert all(m.accuracy_pct == 0.0 for m in report.worst_measures)
        assert all(m.mean_timing_error_ms == 0.0 for m in report.worst_measures)

    def test_empty_reference_score_is_safe(self) -> None:
        evaluator = SessionEvaluator(_score([]))
        report = evaluator.generate_report()
        assert report.overall_accuracy_pct == 0.0
        assert report.mean_timing_drift_ms == 0.0
        assert report.timing_jitter_ms == 0.0
        assert report.worst_measures == []

    def test_single_event_jitter_is_zero(self, four_note_score: ReferenceScore) -> None:
        evaluator = SessionEvaluator(four_note_score)
        evaluator.process_event(_event(510.0, 40))
        report = evaluator.generate_report()
        assert report.timing_jitter_ms == 0.0
        assert report.mean_timing_drift_ms == pytest.approx(10.0)

    def test_percentages_stay_in_bounds(self, four_note_score: ReferenceScore) -> None:
        evaluator = SessionEvaluator(four_note_score)
        evaluator.process_event(_event(500.0, 40))
        evaluator.process_event(_event(500.0, 41))
        evaluator.process_event(_event(500.0, 42))
        report = evaluator.generate_report()
        assert 0.0 <= report.overall_accuracy_pct <= 100.0
        assert all(0.0 <= m.accuracy_pct <= 100.0 for m in report.worst_measures)
        assert report.timing_jitter_ms >= 0.0
        assert report.worst_measures[0].std_timing_error_ms >= 0.0

    def test_worst_measures_are_ranked(self) -> None:
        events = [_note(m, (m - 1) * 500.0 + 500.0, 40, string=6) for m in range(1, 8)]
        score = _score(events)
        evaluator = SessionEvaluator(score)
        for measure in range(1, 8):
            start = (measure - 1) * 500.0 + 500.0
            offset = -90.0 if measure <= 3 else 0.0
            evaluator.process_event(_event(start + offset, 40))
        report = evaluator.generate_report()
        assert len(report.worst_measures) == WORST_MEASURE_LIMIT == 3
        assert [m.measure for m in report.worst_measures] == [1, 2, 3]
        assert report.worst_measures[0].accuracy_pct == 0.0
        # The four clean bars are wins, not focus spots.
        assert {m.measure for m in report.best_measures} == {4, 5, 6}
        assert report.worst_measures[0].mean_severity > report.best_measures[0].mean_severity

    def test_measure_summary_fields(self, four_note_score: ReferenceScore) -> None:
        evaluator = SessionEvaluator(four_note_score)
        evaluator.process_event(_event(500.0, 40))
        evaluator.process_event(_event(1090.0, 45))
        report = evaluator.generate_report()
        summary = next(m for m in report.worst_measures if m.measure == 1)
        assert isinstance(summary, MeasureSummary)
        assert summary.accuracy_pct == 50.0
        assert summary.mean_timing_error_ms == pytest.approx(45.0)
        assert summary.std_timing_error_ms == pytest.approx(45.0)
        assert all(isinstance(ev, EvaluatedEvent) for ev in summary.events)


class TestPerMeasureStats:
    """Regression: per-measure drift/jitter must come from that measure's own events.

    Found on the live BOSS ME-80 take, where measure-level figures had to be
    checked against the global `DiffReport` drift/jitter so the coach could not
    blame a bar for a song-wide average.
    """

    def test_two_measures_with_different_drifts_report_different_stats(self) -> None:
        score = _score(
            [
                _note(1, 500.0, 40, string=6),
                _note(1, 750.0, 45, string=5),
                _note(2, 1000.0, 40, string=6),
                _note(2, 1250.0, 45, string=5),
                _note(3, 1500.0, 40, string=6),
            ]
        )
        evaluator = SessionEvaluator(score)
        # Measure 1 drags (+40, +60); measure 2 rushes (-25, -50); measure 3 is never played.
        evaluator.process_event(_event(540.0, 40))
        evaluator.process_event(_event(810.0, 45))
        evaluator.process_event(_event(975.0, 40))
        evaluator.process_event(_event(1200.0, 45))
        report = evaluator.generate_report()

        by_measure = {summary.measure: summary for summary in report.worst_measures}
        assert by_measure[1].mean_timing_error_ms == pytest.approx(50.0)
        assert by_measure[1].std_timing_error_ms == pytest.approx(10.0)
        assert by_measure[2].mean_timing_error_ms == pytest.approx(-37.5)
        assert by_measure[2].std_timing_error_ms == pytest.approx(12.5)
        assert by_measure[1].mean_timing_error_ms != by_measure[2].mean_timing_error_ms
        assert by_measure[1].std_timing_error_ms != by_measure[2].std_timing_error_ms

        # Neither bar's figures are the session figures.
        assert report.mean_timing_drift_ms == pytest.approx(6.25)
        assert report.timing_jitter_ms > 12.5

    def test_unjudged_verdicts_do_not_dilute_measure_stats(self) -> None:
        score = _score(
            [
                _note(1, 500.0, 40, string=6),
                _note(1, 750.0, 45, string=5),
                _note(2, 1500.0, 50, string=4),
            ]
        )
        evaluator = SessionEvaluator(score)
        evaluator.process_event(_event(590.0, 40))
        evaluator.process_event(_event(800.0, 41))
        evaluator.process_event(_event(900.0, 42))
        report = evaluator.generate_report()
        summary = next(m for m in report.worst_measures if m.measure == 1)

        statuses = {ev.status for ev in summary.events}
        assert statuses == {"LATE", "WRONG_PITCH", "EXTRA_NOTE"}
        # Only the two matched notes carry measurements: mean of 90 and 50.
        assert summary.mean_timing_error_ms == pytest.approx(70.0)
        assert summary.std_timing_error_ms == pytest.approx(20.0)
        assert summary.accuracy_pct == 0.0
        # Measure 2 holds only a MISSED verdict, so its stats stay zero.
        missed = next(m for m in report.worst_measures if m.measure == 2)
        assert missed.mean_timing_error_ms == 0.0
        assert missed.std_timing_error_ms == 0.0


class TestCausality:
    def test_event_is_verdicted_without_future_events(self) -> None:
        score = _score([_note(1, 500.0, 40, string=6), _note(1, 1500.0, 45, string=5)])
        evaluator = SessionEvaluator(score)
        verdict = evaluator.process_event(_event(500.0, 40))
        assert verdict.status == "HIT"
        # Only the first note has been judged; the second is untouched.
        assert len(evaluator.evaluated_events) == 1

    def test_no_future_note_is_consumed_twice(self) -> None:
        score = _score([_note(1, 500.0, 40, string=6), _note(1, 1500.0, 45, string=5)])
        evaluator = SessionEvaluator(score, hit_window_ms=120.0)
        verdict = evaluator.process_event(_event(1620.0, 45))
        assert verdict.ref_event_id == "ref-1-0-5-45"
        assert verdict.status == "LATE"
        assert evaluator.process_event(_event(1650.0, 45)).status == "EXTRA_NOTE"

    def test_offset_ms_none_is_tolerated(self, four_note_score: ReferenceScore) -> None:
        evaluator = SessionEvaluator(four_note_score)
        verdict = evaluator.process_event(_event(500.0, 40, onset_only=True))
        assert verdict.status == "HIT"


class TestReportRobustness:
    def test_report_is_idempotent(self, four_note_score: ReferenceScore) -> None:
        evaluator = SessionEvaluator(four_note_score)
        evaluator.process_event(_event(500.0, 40))
        first = evaluator.generate_report()
        second = evaluator.generate_report()
        assert first == second
        assert len(evaluator.evaluated_events) == 4

    def test_flush_before_report_does_not_double_count(self, four_note_score: ReferenceScore) -> None:
        evaluator = SessionEvaluator(four_note_score)
        evaluator.process_event(_event(500.0, 40))
        evaluator.flush_missed_until(2200.0)
        report = evaluator.generate_report()
        assert report.overall_accuracy_pct == 25.0
        assert sum(1 for ev in evaluator.evaluated_events if ev.status == "MISSED") == 3

    def test_long_alternate_picking_session(self) -> None:
        # 2000 notes at 200 BPM 16ths (75 ms apart): matching must stay causal
        # and must not mislabel a run of muted chugs.
        events = [_note(i // 8 + 1, 100.0 + i * 75.0, 40 + (i % 3), string=6, is_palm_mute=True)
                  for i in range(2000)]
        score = _score(events)
        # 75 ms apart, so the match window stays tight; the band fits inside it.
        evaluator = SessionEvaluator(score, hit_window_ms=40.0, hit_band_ms=35.0)
        for i, ref in enumerate(events):
            evaluator.process_event(
                _event(ref.start_ms + (5.0 if i % 2 else -5.0), ref.midi_note,
                       palm=True, sustain_ms=50.0)
            )
        report = evaluator.generate_report()
        assert report.overall_accuracy_pct == 100.0
        assert report.palm_mute_accuracy_pct == 100.0
        assert report.mean_timing_drift_ms == pytest.approx(0.0)
        assert report.timing_jitter_ms == pytest.approx(5.0)
        assert len(report.worst_measures) <= WORST_MEASURE_LIMIT

class TestReportModel:
    def test_diff_report_round_trips(self, four_note_score: ReferenceScore) -> None:
        evaluator = SessionEvaluator(four_note_score)
        evaluator.process_event(_event(500.0, 40))
        report = evaluator.generate_report()
        restored = DiffReport.model_validate_json(report.model_dump_json())
        assert restored == report
        assert all(isinstance(m, MeasureSummary) for m in restored.worst_measures)
        assert all(
            isinstance(ev, EvaluatedEvent)
            for m in restored.worst_measures
            for ev in m.events
        )

    def test_drift_is_signed(self, four_note_score: ReferenceScore) -> None:
        evaluator = SessionEvaluator(four_note_score)
        for start, offset, midi in zip(
            [500.0, 1000.0, 1500.0, 2000.0], [-50.0, -50.0, -30.0, -30.0], [40, 45, 50, 55]
        ):
            evaluator.process_event(_event(start + offset, midi))
        report = evaluator.generate_report()
        assert report.mean_timing_drift_ms == pytest.approx(-40.0)
        assert math.isclose(report.timing_jitter_ms, 10.0)


class TestSimultaneousChords:
    """Chord groups share a timestamp, so pitch must decide which note is consumed."""

    def test_three_note_chord_matches_all_three(self) -> None:
        score = _score(
            [
                _note(1, 1000.0, 40, string=6, chord_group_id="m1_t0"),
                _note(1, 1000.0, 47, string=4, chord_group_id="m1_t0"),
                _note(1, 1000.0, 55, string=2, chord_group_id="m1_t0"),
            ]
        )
        evaluator = SessionEvaluator(score)
        # Arrival order is transcriber-dependent (sorted by (onset, midi)), and a
        # power chord picked low-to-high may arrive in any order.
        string_by_midi = {55: 2, 40: 6, 47: 4}
        for midi in (55, 40, 47):
            verdict = evaluator.process_event(_event(1000.0, midi))
            assert verdict.status == "HIT"
            assert verdict.ref_event_id == f"ref-1-0-{string_by_midi[midi]}-{midi}"
        assert evaluator.generate_report().overall_accuracy_pct == 100.0
        assert evaluator.generate_report().mean_timing_drift_ms == 0.0

    def test_chord_stray_note_is_extra(self) -> None:
        score = _score(
            [
                _note(1, 1000.0, 40, string=6, chord_group_id="m1_t0"),
                _note(1, 1000.0, 55, string=2, chord_group_id="m1_t0"),
            ]
        )
        evaluator = SessionEvaluator(score)
        evaluator.process_event(_event(1000.0, 40))
        evaluator.process_event(_event(1000.0, 55))
        stray = evaluator.process_event(_event(1000.0, 52))
        assert stray.status == "EXTRA_NOTE"
        assert stray.ref_event_id is None
        assert stray.measure == 1

    def test_chord_slight_offset_keeps_pitch_tie_break(self) -> None:
        score = _score(
            [
                _note(1, 1000.0, 40, string=6, chord_group_id="m1_t0"),
                _note(1, 1002.0, 55, string=2, chord_group_id="m1_t0"),
            ]
        )
        evaluator = SessionEvaluator(score)
        first = evaluator.process_event(_event(1003.0, 40))
        assert first.ref_event_id == "ref-1-0-6-40"
        assert first.status == "HIT"
        second = evaluator.process_event(_event(1003.0, 55))
        assert second.ref_event_id == "ref-1-0-2-55"
        assert second.status == "HIT"


    def test_pitch_preference_does_not_steal_a_later_note(self) -> None:
        # 40 at 1000 ms and 45 at 1120 ms are farther apart than CHORD_TIE_MS, so
        # an early 45 must not consume the 45 that belongs to the next beat.
        score = _score([_note(1, 1000.0, 40, string=6), _note(1, 1120.0, 45, string=5)])
        evaluator = SessionEvaluator(score)
        assert DEFAULT_HIT_WINDOW_MS > CHORD_TIE_MS
        first = evaluator.process_event(_event(1040.0, 45))
        assert first.ref_event_id == "ref-1-0-6-40"
        assert first.status == "WRONG_PITCH"
        assert first.timing_error_ms == pytest.approx(40.0)
        second = evaluator.process_event(_event(1120.0, 45))
        assert second.ref_event_id == "ref-1-0-5-45"
        assert second.status == "HIT"

class TestReferenceImmutability:
    def test_tempo_scale_does_not_mutate_the_reference_score(self) -> None:
        score = _score([_note(1, 1000.0, 40, string=6), _note(2, 2000.0, 45, string=5)])
        before = [ref.model_dump() for ref in score.events]
        evaluator = SessionEvaluator(score, tempo_scale=2.0)
        evaluator.align_count_in(500.0)
        for onset, midi in [(250.0, 40), (1000.0, 45)]:
            evaluator.process_event(_event(onset, midi))
        evaluator.generate_report()
        assert [ref.model_dump() for ref in score.events] == before
        assert score.events[0].start_ms == 1000.0
        assert score.events[1].start_ms == 2000.0

    def test_scaled_onsets_are_derived_per_note(self) -> None:
        score = _score([_note(1, 1000.0, 40, string=6), _note(2, 2000.0, 45, string=5)])
        for scale, expected in [(1.0, [1000.0, 2000.0]), (2.0, [500.0, 1000.0]), (0.5, [2000.0, 4000.0])]:
            evaluator = SessionEvaluator(score, tempo_scale=scale)
            assert evaluator._sorted_starts == expected  # noqa: SLF001


class TestCountInEdgeCases:
    def test_negative_offset_when_pick_precedes_measure_one(self) -> None:
        score = _score([_note(1, 1000.0, 40, string=6), _note(1, 1500.0, 45, string=5)])
        evaluator = SessionEvaluator(score)
        assert evaluator.align_count_in(900.0) == pytest.approx(-100.0)
        assert evaluator.song_time_ms(900.0) == pytest.approx(1000.0)
        assert evaluator.process_event(_event(900.0, 40)).status == "HIT"
        assert evaluator.process_event(_event(1400.0, 45)).status == "HIT"

    def test_early_pick_before_song_start_is_extra_not_negative_match(self) -> None:
        score = _score([_note(1, 1000.0, 40, string=6)])
        evaluator = SessionEvaluator(score, hit_window_ms=120.0)
        evaluator.align_count_in(900.0)
        verdict = evaluator.process_event(_event(700.0, 40))
        assert verdict.status == "EXTRA_NOTE"
        assert verdict.measure == 1

    def test_realignment_uses_tempo_scaled_first_note(self) -> None:
        score = _score([_note(1, 2000.0, 40, string=6)])
        evaluator = SessionEvaluator(score, tempo_scale=2.0)
        assert evaluator.align_count_in(1500.0) == pytest.approx(1500.0 - 1000.0)
        assert evaluator.process_event(_event(1500.0, 40)).status == "HIT"


class TestStreamingCompatibility:
    """The v2 feed must be able to call these methods one event at a time."""

    def test_streamed_verdicts_equal_batch_verdicts(self) -> None:
        score = _score(
            [
                _note(1, 0.0, 40, string=6, is_palm_mute=True),
                _note(1, 500.0, 45, string=5),
                _note(2, 1000.0, 50, string=4, is_bend=True, bend_semitones=1.5),
                _note(2, 1500.0, 55, string=3),
            ]
        )
        student = [
            _event(0.0, 40, palm=False, sustain_ms=200.0),
            _event(540.0, 45),
            _event(980.0, 50, cents=150.0),
            _event(2400.0, 52),
        ]

        batch = SessionEvaluator(score)
        batch.align_count_in(0.0)
        for event in student:
            batch.process_event(event)
        batch_report = batch.generate_report()

        live = SessionEvaluator(score)
        live.align_count_in(0.0)
        streamed: list[EvaluatedEvent] = []
        for event in student:
            streamed.append(live.process_event(event))
            # A live feed flushes as the clock advances, never at the end only.
            streamed.extend(live.flush_missed_until(event.onset_ms))
        live_report = live.generate_report()

        assert [ev.model_dump() for ev in streamed] == [
            ev.model_dump() for ev in live.evaluated_events
        ]
        assert live_report == batch_report

    def test_process_event_consumes_nothing_beyond_the_window(self) -> None:
        score = _score([_note(1, 0.0, 40, string=6), _note(1, 1000.0, 45, string=5)])
        evaluator = SessionEvaluator(score, hit_window_ms=120.0)
        evaluator.process_event(_event(0.0, 40))
        # The note at 1000 ms must still be unmatched: no lookahead happened.
        assert evaluator._matched == [True, False]  # noqa: SLF001

    def test_last_song_ms_tracks_events_and_flushes(self) -> None:
        score = _score([_note(1, 0.0, 40, string=6), _note(1, 500.0, 45, string=5)])
        evaluator = SessionEvaluator(score)
        evaluator.align_count_in(1000.0)
        assert evaluator.last_song_ms == 0.0
        evaluator.process_event(_event(1000.0, 40))
        assert evaluator.last_song_ms == pytest.approx(0.0)
        assert evaluator.last_song_ms == pytest.approx(0.0)
        # `flush_missed_until` takes song time, not raw recording time. With the
        # 160 ms `normal` window the note at 500 ms is only provably missed past 660 ms.
        evaluator.flush_missed_until(661.0)
        assert evaluator.last_song_ms == pytest.approx(661.0)
        # Progress bookkeeping must not change the verdicts.
        assert [ev.status for ev in evaluator.evaluated_events] == ["HIT", "MISSED"]

    def test_report_without_any_played_note_is_zero_division_safe(self) -> None:
        score = _score([_note(1, 0.0, 40, string=6, is_bend=True, bend_semitones=1.0)])
        evaluator = SessionEvaluator(score)
        report = evaluator.generate_report()
        assert report.overall_accuracy_pct == 0.0
        assert report.mean_timing_drift_ms == 0.0
        assert report.timing_jitter_ms == 0.0
        assert report.bend_accuracy_pct == 100.0
        assert report.palm_mute_accuracy_pct == 100.0

    def test_only_extra_notes_is_zero_division_safe(self) -> None:
        score = _score([_note(1, 0.0, 40, string=6, is_palm_mute=True)])
        evaluator = SessionEvaluator(score, hit_window_ms=10.0, hit_band_ms=10.0)
        evaluator.process_event(_event(500.0, 41))
        report = evaluator.generate_report()
        assert report.overall_accuracy_pct == 0.0
        assert report.mean_timing_drift_ms == 0.0
        assert report.timing_jitter_ms == 0.0
        assert report.palm_mute_accuracy_pct == 100.0


class TestBestMeasures:
    """Positive feedback: the cleanest bars are surfaced beside the worst ones.

    The fixture is eight bars of two quarter notes each, played with deliberately
    different quality per bar so ranking, tie-breaking and exclusion are all
    observable in one report.
    """

    #: Bar n occupies song times 500*(2n-1) and 500*(2n).
    BAR_STARTS: dict[int, tuple[float, float]] = {
        measure: (500.0 * (2 * measure - 1), 500.0 * (2 * measure))
        for measure in range(1, 9)
    }

    def _score(self) -> ReferenceScore:
        events: list[ReferenceNote] = []
        for measure, (first, second) in self.BAR_STARTS.items():
            events.append(_note(measure, first, 40 + measure))
            events.append(_note(measure, second, 45 + measure))
        return _score(events)

    def _report(self) -> DiffReport:
        score = self._score()
        evaluator = SessionEvaluator(score)
        # (measure, offset, midi) in onset order. Bar 7 is never attempted; bar 4
        # plays its first note only; bar 6 plays the wrong fretted note.
        plan = [
            (1, 12.0, 41), (1, 12.0, 46),
            (2, 2.0, 42), (2, 2.0, 47),
            (3, 50.0, 43), (3, 50.0, 48),
            (4, 0.0, 44),
            (5, -60.0, 45), (5, -60.0, 50),
            (6, 0.0, 48), (6, 0.0, 53),
            (8, 30.0, 48), (8, 30.0, 53),
        ]
        for measure, offset, midi in plan:
            start = self.BAR_STARTS[measure][0 if midi < 45 + measure else 1]
            evaluator.process_event(_event(start + offset, midi))
        return evaluator.generate_report()

    def test_top_three_cleanest_bars_are_ranked_by_accuracy(self) -> None:
        report = self._report()
        assert len(report.best_measures) == BEST_MEASURE_LIMIT == 3
        assert [m.measure for m in report.best_measures] == [2, 1, 8]
        assert all(m.accuracy_pct == 100.0 for m in report.best_measures)

    def test_accuracy_ties_break_on_tightest_mean_timing(self) -> None:
        report = self._report()
        # Bars 1, 2, 3, 8 are all 100% accurate; the tighter pulse ranks first.
        assert [m.mean_timing_error_ms for m in report.best_measures] == [
            pytest.approx(2.0),
            pytest.approx(12.0),
            pytest.approx(30.0),
        ]

    def test_best_measures_never_overlap_worst_measures(self) -> None:
        report = self._report()
        best = {m.measure for m in report.best_measures}
        worst = {m.measure for m in report.worst_measures}
        assert best & worst == set()

    def test_bars_without_judged_notes_are_not_best(self) -> None:
        """Bar 7 is entirely MISSED, so it cannot be reported as well played."""
        report = self._report()
        assert 7 not in {m.measure for m in report.best_measures}
        assert all(
            any(ev.ref_event_id is not None and ev.status != "MISSED" for ev in m.events)
            for m in report.best_measures
        )

    def test_short_take_lists_a_bar_as_best_or_worst_not_both(self) -> None:
        """A bar is named as a win or a focus spot, never both."""
        evaluator = SessionEvaluator(
            _score([_note(1, 0.0, 40), _note(2, 500.0, 45)])
        )
        evaluator.process_event(_event(0.0, 40))
        evaluator.process_event(_event(500.0, 45))
        report = evaluator.generate_report()
        assert report.overall_accuracy_pct == 100.0
        # Both bars are dead-on, so nothing is a focus spot and both are wins.
        assert report.worst_measures == []
        assert [m.measure for m in report.best_measures] == [1, 2]

    def test_all_clean_take_caps_best_at_the_limit(self) -> None:
        events = [_note(m, 500.0 * m, 40 + m) for m in range(1, 9)]
        evaluator = SessionEvaluator(_score(events))
        for ref in events:
            evaluator.process_event(_event(ref.start_ms, ref.midi_note))
        report = evaluator.generate_report()
        # An all-clean take surfaces no focus spot; the best block still caps at 3.
        assert report.worst_measures == []
        assert len(report.best_measures) == BEST_MEASURE_LIMIT
        assert {m.measure for m in report.best_measures} == {1, 2, 3}

    def test_zero_percent_bar_with_low_severity_is_not_a_win(self) -> None:
        """A 0% accurate bar must never be presented as a win, even at low severity.

        A bar of palm-muted chugs played open lands at ~28 trouble (inside the
        severity cap) but zero accurate notes: it is merely less bad than a miss,
        not clean. With three genuinely worst bars above it, the accuracy floor is
        the only thing keeping it out of the praise block.
        """
        score = _score(
            [
                _note(1, 0.0, 40),
                _note(2, 500.0, 45),
                _note(3, 1000.0, 50),
                _note(4, 1500.0, 40, tick=0, is_palm_mute=True),
                _note(4, 2000.0, 45, tick=480, is_palm_mute=True),
                _note(5, 2500.0, 55),
            ]
        )
        evaluator = SessionEvaluator(score)
        # Bars 1-3 land a fret off (WRONG_PITCH, severity clamped to 100); bar 4 is
        # dead-on in pitch and 22 ms off in time (inside the normal band) but never
        # muted, so every verdict is a flagged HIT; bar 5 is clean.
        evaluator.process_event(_event(0.0, 41))
        evaluator.process_event(_event(500.0, 46))
        evaluator.process_event(_event(1000.0, 51))
        evaluator.process_event(_event(1522.0, 40))
        evaluator.process_event(_event(2022.0, 45))
        evaluator.process_event(_event(2500.0, 55))
        report = evaluator.generate_report()

        bar4 = next(m for m in evaluator._measure_summaries() if m.measure == 4)  # noqa: SLF001
        assert bar4.accuracy_pct == 0.0
        assert bar4.mean_severity <= BEST_WIN_MAX_SEVERITY
        assert MISSING_PALM_MUTE_FLAG in bar4.events[0].technique_flags
        assert report.palm_mute_accuracy_pct == 0.0

        assert [m.measure for m in report.worst_measures] == [1, 2, 3]
        assert 4 not in {m.measure for m in report.best_measures}
        assert [m.measure for m in report.best_measures] == [5]

    def test_best_and_worst_stay_disjoint_after_fallback_slot_filling(self) -> None:
        """Slot-filling the worst block cannot re-admit those bars as wins.

        Only one bar fails the tightest tolerance, so the remaining worst slots are
        filled from bars carrying *some* trouble. Those filled bars are still 100%
        accurate with severity under the win cap, so they would be best candidates
        unless the exclusion set is taken from the final worst list.
        """
        score = _score(
            [
                _note(1, 0.0, 40),
                _note(2, 500.0, 45),
                _note(3, 1000.0, 50),
                _note(4, 1500.0, 55),
            ]
        )
        evaluator = SessionEvaluator(score)
        for onset, midi in ((0.0, 40), (510.0, 45), (1014.0, 50), (1520.0, 55)):
            evaluator.process_event(_event(onset, midi))
        report = evaluator.generate_report()

        assert len(report.worst_measures) == WORST_MEASURE_LIMIT
        assert [m.measure for m in report.worst_measures] == [4, 3, 2]
        assert [m.measure for m in report.best_measures] == [1]
        assert {m.measure for m in report.best_measures} & {
            m.measure for m in report.worst_measures
        } == set()

    def test_diff_report_without_best_measures_defaults_empty(self) -> None:
        report = DiffReport(
            song_title="Legacy Fixture",
            overall_accuracy_pct=0.0,
            mean_timing_drift_ms=0.0,
            timing_jitter_ms=0.0,
            palm_mute_accuracy_pct=100.0,
            bend_accuracy_pct=100.0,
        )
        assert report.best_measures == []

    def test_best_measures_round_trip_as_typed_models(self) -> None:
        report = self._report()
        restored = DiffReport.model_validate_json(report.model_dump_json())
        assert restored == report
        assert all(isinstance(m, MeasureSummary) for m in restored.best_measures)


class TestDifficultyTiers:
    """Progressive difficulty: the same engine judged with relaxed / normal / strict bands.

    The tiers move only the bands, so one fixture is scored three ways; a note
    that is a clean first-pass hit must still read as rushing when the player is
    holding a perfected section.
    """

    #: (hit_band_ms, hit_window_ms, bend_tolerance_cents) per tier, as `cli.py` defines
    #: them after the `ai_good.wav` calibration (133.4 ms pocket, 111 pitch-matched notes).
    TIERS: dict[str, tuple[float, float, float]] = {
        "relaxed": (165.0, 260.0, 85.0),
        "normal": (95.0, 180.0, 50.0),
        "strict": (55.0, 120.0, 25.0),
    }

    def _evaluator(self, tier: str, notes: list[ReferenceNote]) -> SessionEvaluator:
        band, window, tolerance = self.TIERS[tier]
        return SessionEvaluator(
            _score(notes), hit_window_ms=window, hit_band_ms=band, bend_tolerance_cents=tolerance
        )

    def test_every_tier_constructs_cleanly(self, four_note_score: ReferenceScore) -> None:
        for tier, (band, window, tolerance) in self.TIERS.items():
            evaluator = SessionEvaluator(
                four_note_score,
                hit_window_ms=window,
                hit_band_ms=band,
                bend_tolerance_cents=tolerance,
            )
            assert evaluator.hit_band_ms == band
            assert evaluator.hit_window_ms == window
            assert evaluator.bend_tolerance_cents == tolerance

    def test_a_100ms_offset_is_a_hit_only_when_relaxed(self) -> None:
        score = [_note(1, 500.0, 40, string=6)]
        verdicts = {
            tier: self._evaluator(tier, score).process_event(_event(400.0, 40))
            for tier in self.TIERS
        }
        assert verdicts["relaxed"].status == "HIT"
        assert verdicts["normal"].status == "EARLY"
        assert verdicts["strict"].status == "EARLY"
        assert all(ev.timing_error_ms == pytest.approx(-100.0) for ev in verdicts.values())

    def test_a_55_cent_bend_shortfall_is_a_hit_only_when_relaxed(self) -> None:
        """Target 200 cents, student 145 cents: 55 cents undershot."""
        score = [_note(1, 0.0, 40, string=6, is_bend=True, bend_semitones=2.0)]
        verdicts = {
            tier: self._evaluator(tier, score).process_event(_event(0.0, 40, cents=145.0))
            for tier in self.TIERS
        }
        assert verdicts["relaxed"].status == "HIT"
        assert verdicts["relaxed"].technique_flags == []
        assert verdicts["normal"].status == "HIT"
        assert verdicts["normal"].technique_flags == [UNDER_BENT_FLAG]
        assert verdicts["strict"].technique_flags == [UNDER_BENT_FLAG]
        assert all(
            ev.pitch_error_cents == pytest.approx(-55.0) for ev in verdicts.values()
        )

    def test_relaxed_and_normal_score_a_first_pass_take_differently(self) -> None:
        notes = [_note(1, 500.0 * (i + 1), 40 + i, string=6) for i in range(4)]
        student = [_event(ref.start_ms + 100.0, ref.midi_note) for ref in notes]

        relaxed = self._evaluator("relaxed", notes)
        for event in student:
            relaxed.process_event(event)
        relaxed_report = relaxed.generate_report()

        normal = self._evaluator("normal", notes)
        for event in student:
            normal.process_event(event)
        normal_report = normal.generate_report()

        assert relaxed_report.overall_accuracy_pct == 100.0
        assert normal_report.overall_accuracy_pct == 0.0
        # The raw offsets are identical: only the verdict changed.
        assert relaxed_report.mean_timing_drift_ms == pytest.approx(100.0)
        assert normal_report.mean_timing_drift_ms == pytest.approx(100.0)

    def test_65ms_is_a_hit_on_normal_and_early_on_strict(self) -> None:
        score = [_note(1, 500.0, 40, string=6)]
        normal = self._evaluator("normal", score).process_event(_event(435.0, 40))
        strict = self._evaluator("strict", score).process_event(_event(435.0, 40))
        assert normal.status == "HIT"
        assert strict.status == "EARLY"
        assert strict.timing_error_ms == pytest.approx(-65.0)

    def test_relaxed_window_reaches_a_note_the_normal_window_misses(self) -> None:
        """The window, not just the band, widens: 210 ms off is matchable when relaxed."""
        score = [_note(1, 500.0, 40, string=6)]
        normal = self._evaluator("normal", score).process_event(_event(290.0, 40))
        relaxed = self._evaluator("relaxed", score).process_event(_event(290.0, 40))
        assert normal.status == "EXTRA_NOTE"
        assert relaxed.status == "EARLY"
        assert relaxed.ref_event_id == "ref-1-0-6-40"


class TestPartialChordCredit:
    """`chord_partial_credit`: a power chord the transcriber lost a string of is played.

    Live BOSS ME-80 finding: a 3-string `root + 5th + octave` shape often
    transcribes as two pitches because the fretted octave is buried in the
    fundamental's ring. Once two strings land, the third verdict stays visible for
    coaching but stops costing accuracy; a chord that lands one note is still graded
    in full, and `--strict` never credits anything.
    """

    @staticmethod
    def _power_chord() -> list[ReferenceNote]:
        return [
            _note(1, 500.0, 40, string=6, chord_group_id="m1_t0"),
            _note(1, 500.0, 47, string=4, chord_group_id="m1_t0"),
            _note(1, 500.0, 52, string=2, chord_group_id="m1_t0"),
        ]

    def _session(
        self, notes: list[ReferenceNote], landed: tuple[int, ...], *, credit: bool
    ) -> SessionEvaluator:
        evaluator = SessionEvaluator(_score(notes), chord_partial_credit=credit)
        for midi in landed:
            verdict = evaluator.process_event(_event(500.0, midi))
            assert verdict.status == "HIT"
        return evaluator

    def test_two_of_three_strings_score_the_chord_full(self) -> None:
        evaluator = self._session(self._power_chord(), (40, 47), credit=True)
        report = evaluator.generate_report()
        assert report.overall_accuracy_pct == 100.0
        assert [s.accuracy_pct for s in evaluator._measure_summaries()] == [100.0]  # noqa: SLF001

    def test_without_credit_the_dropped_octave_is_a_miss(self) -> None:
        evaluator = self._session(self._power_chord(), (40, 47), credit=False)
        report = evaluator.generate_report()
        assert report.overall_accuracy_pct == pytest.approx(66.7, abs=0.4)
        assert [s.accuracy_pct for s in evaluator._measure_summaries()] == [  # noqa: SLF001
            pytest.approx(66.7, abs=0.4)
        ]

    def test_the_credit_needs_two_landed_strings(self) -> None:
        assert CHORD_PARTIAL_MIN_HITS == 2
        report = self._session(self._power_chord(), (40,), credit=True).generate_report()
        assert report.overall_accuracy_pct == pytest.approx(33.3, abs=0.4)

    def test_the_forgiven_miss_stays_a_visible_verdict(self) -> None:
        evaluator = self._session(self._power_chord(), (40, 47), credit=True)
        evaluator.generate_report()  # the terminal flush emits the MISSED verdict
        statuses = {ev.ref_event_id: ev.status for ev in evaluator.evaluated_events}
        assert statuses == {
            "ref-1-0-6-40": "HIT",
            "ref-1-0-4-47": "HIT",
            "ref-1-0-2-52": "MISSED",
        }

    def test_a_solo_note_is_never_credited(self) -> None:
        """Notes outside a chord group are individual notes, not dropped strings."""
        notes = [_note(1, 500.0, 40, string=6), _note(1, 1000.0, 45, string=5)]
        report = self._session(notes, (40,), credit=True).generate_report()
        assert report.overall_accuracy_pct == pytest.approx(50.0)

    def test_credit_applies_per_chord_group(self) -> None:
        """Two chords in one bar: the completed one is credited, the abandoned one is not."""
        notes = [
            _note(1, 500.0, 40, string=6, chord_group_id="m1_t0"),
            _note(1, 500.0, 47, string=4, chord_group_id="m1_t0"),
            _note(1, 500.0, 52, string=2, chord_group_id="m1_t0"),
            _note(1, 1000.0, 40, string=6, tick=960, chord_group_id="m1_t960"),
            _note(1, 1000.0, 47, string=4, tick=960, chord_group_id="m1_t960"),
            _note(1, 1000.0, 52, string=2, tick=960, chord_group_id="m1_t960"),
        ]
        evaluator = SessionEvaluator(_score(notes), chord_partial_credit=True)
        for midi, onset in [(40, 500.0), (47, 500.0), (40, 1000.0)]:
            evaluator.process_event(_event(onset, midi))
        report = evaluator.generate_report()
        # Group 1: 2 hits, 1 forgiven -> 2 of 2. Group 2: 1 hit, 2 misses -> 1 of 3.
        assert report.overall_accuracy_pct == pytest.approx(100.0 * 3 / 5)

    def test_reported_accuracy_is_idempotent_under_credit(self) -> None:
        evaluator = self._session(self._power_chord(), (40, 47), credit=True)
        first = evaluator.generate_report()
        second = evaluator.generate_report()
        assert first == second
        assert second.overall_accuracy_pct == 100.0

    def test_one_landed_string_of_a_two_note_chord_is_credited_at_min_hits_one(self) -> None:
        """Songsterr stores `root + 5th` as a 2-note group; a strum often yields one pitch.

        `--relaxed` sets `chord_partial_min_hits=1` for exactly this: one landed
        string of a chord the player strummed is a transcription gap, not an
        abandoned chord.
        """
        chord = [
            _note(1, 500.0, 40, string=6, chord_group_id="m1_t0"),
            _note(1, 500.0, 47, string=4, chord_group_id="m1_t0"),
        ]
        evaluator = SessionEvaluator(
            _score(chord), chord_partial_credit=True, chord_partial_min_hits=1
        )
        assert evaluator.chord_partial_min_hits == 1
        assert evaluator.process_event(_event(500.0, 40)).status == "HIT"
        report = evaluator.generate_report()
        assert report.overall_accuracy_pct == 100.0
        assert [summary.accuracy_pct for summary in evaluator._measure_summaries()] == [100.0]  # noqa: SLF001

    def test_min_hits_two_scores_the_same_strum_as_half_a_chord(self) -> None:
        chord = [
            _note(1, 500.0, 40, string=6, chord_group_id="m1_t0"),
            _note(1, 500.0, 47, string=4, chord_group_id="m1_t0"),
        ]
        evaluator = SessionEvaluator(_score(chord), chord_partial_credit=True)
        assert evaluator.chord_partial_min_hits == CHORD_PARTIAL_MIN_HITS == 2
        evaluator.process_event(_event(500.0, 40))
        assert evaluator.generate_report().overall_accuracy_pct == pytest.approx(50.0)

    def test_rejects_chord_partial_min_hits_below_one(self, four_note_score: ReferenceScore) -> None:
        with pytest.raises(ValueError, match="chord_partial_min_hits must be >= 1"):
            SessionEvaluator(four_note_score, chord_partial_min_hits=0)


class TestTechniqueForgiveness:
    """`forgive_technique_in_clean_score`: a flagged `HIT` counts, and is still coached.

    The flag decides what a verdict *costs*, never what it is: `OVER_BENT` and
    `MISSING_PALM_MUTE` stay on the `EvaluatedEvent`, stay in the bend and palm-mute
    gauges, and stay in `detected_habits`, so `--relaxed` reports a first-pass take as
    learned shapes while the drill still names the technique.
    """

    #: Two over-shot bends and two palm-muted notes that rang open, one per bar.
    @staticmethod
    def _flagged_take() -> tuple[list[ReferenceNote], list[StudentEvent]]:
        notes = [
            _note(1, 0.0, 40, string=6, is_bend=True, bend_semitones=2.0),
            _note(2, 500.0, 45, string=5, is_bend=True, bend_semitones=2.0),
            _note(3, 1000.0, 50, string=4, is_palm_mute=True),
            _note(4, 1500.0, 55, string=3, is_palm_mute=True),
        ]
        student = [
            _event(0.0, 40, cents=280.0),  # target 200 cents: 80 cents overshot
            _event(500.0, 45, cents=280.0),
            _event(1000.0, 50),
            _event(1500.0, 55),
        ]
        return notes, student

    def _session(self, *, forgive: bool) -> SessionEvaluator:
        notes, student = self._flagged_take()
        evaluator = SessionEvaluator(
            _score(notes), forgive_technique_in_clean_score=forgive
        )
        for event in student:
            evaluator.process_event(event)
        return evaluator

    def test_a_technique_flag_costs_accuracy_by_default(self) -> None:
        report = self._session(forgive=False).generate_report()
        assert report.overall_accuracy_pct == 0.0
        assert [summary.accuracy_pct for summary in report.best_measures] == []

    def test_forgiven_technique_keeps_every_hit_in_the_clean_score(self) -> None:
        evaluator = self._session(forgive=True)
        report = evaluator.generate_report()
        assert report.overall_accuracy_pct == 100.0
        assert all(s.accuracy_pct == 100.0 for s in evaluator._measure_summaries())  # noqa: SLF001

    def test_flags_are_recorded_on_the_verdicts_either_way(self) -> None:
        for forgive in (True, False):
            verdicts = self._session(forgive=forgive).evaluated_events
            assert [ev.status for ev in verdicts] == ["HIT"] * 4
            assert [ev.technique_flags for ev in verdicts] == [
                [OVER_BENT_FLAG],
                [OVER_BENT_FLAG],
                [MISSING_PALM_MUTE_FLAG],
                [MISSING_PALM_MUTE_FLAG],
            ]

    def test_gauges_and_habits_are_untouched_by_forgiveness(self) -> None:
        forgiven = self._session(forgive=True).generate_report()
        unforgiven = self._session(forgive=False).generate_report()
        assert forgiven.bend_accuracy_pct == unforgiven.bend_accuracy_pct == 0.0
        assert forgiven.palm_mute_accuracy_pct == unforgiven.palm_mute_accuracy_pct == 0.0
        # The bends miss the target pitch, so the fret gauge still reads half.
        assert forgiven.fret_accuracy_pct == 50.0
        assert any("Bends overshoot" in habit for habit in forgiven.detected_habits)
        assert any("Palm mutes not landing" in habit for habit in forgiven.detected_habits)

    def test_forgiveness_does_not_excuse_a_rushed_or_dragged_note(self) -> None:
        """The switch forgives technique flags only; timing bands still decide."""
        notes = [_note(1, 500.0, 40, string=6, is_palm_mute=True)]
        evaluator = SessionEvaluator(
            _score(notes), hit_band_ms=55.0, forgive_technique_in_clean_score=True
        )
        verdict = evaluator.process_event(_event(400.0, 40))
        assert verdict.status == "EARLY"
        assert verdict.technique_flags == [MISSING_PALM_MUTE_FLAG]
        assert evaluator.generate_report().overall_accuracy_pct == 0.0


class TestOctaveEquivalence:
    """`allow_octave_equivalence`: dry DI octave-harmonic locks on low power-chord roots.

    A strummed low E or A can make `basic-pitch` read the octave harmonic instead of
    the fundamental. The pitch class is right and the voicing is a transcription
    artefact, so `--relaxed` accepts it as a hit; `normal` and `strict` still call it
    `WRONG_PITCH`. The raw deviation is always recorded, so severity, drift and the
    focus bars keep showing the octave even when the score forgives it.
    """

    @staticmethod
    def _single_root() -> list[ReferenceNote]:
        return [_note(1, 500.0, 40, string=6)]

    def _verdict(self, midi: int, *, enable: bool) -> EvaluatedEvent:
        evaluator = SessionEvaluator(
            _score(self._single_root()), hit_band_ms=95.0, allow_octave_equivalence=enable
        )
        return evaluator.process_event(_event(500.0, midi))

    def test_an_octave_above_the_root_is_a_hit_only_when_enabled(self) -> None:
        assert OCTAVE_EQUIVALENCE_SEMITONES == 12
        enabled = self._verdict(52, enable=True)
        disabled = self._verdict(52, enable=False)
        assert enabled.status == "HIT"
        assert disabled.status == "WRONG_PITCH"
        assert enabled.ref_event_id == disabled.ref_event_id == "ref-1-0-6-40"
        # The octave is recorded either way: forgiving the verdict never erases it.
        assert enabled.pitch_error_cents == pytest.approx(1200.0)
        assert disabled.pitch_error_cents == pytest.approx(1200.0)

    def test_an_octave_below_the_root_is_equivalent_too(self) -> None:
        enabled = self._verdict(28, enable=True)
        assert enabled.status == "HIT"
        assert enabled.pitch_error_cents == pytest.approx(-1200.0)
        assert self._verdict(28, enable=False).status == "WRONG_PITCH"

    def test_thirteen_semitones_is_not_an_octave(self) -> None:
        """Only the exact octave counts; a fret-plus-octave slip is still a wrong note."""
        assert self._verdict(53, enable=True).status == "WRONG_PITCH"
        assert self._verdict(39, enable=True).status == "WRONG_PITCH"

    def test_octave_equivalence_decides_a_chord_tie_break(self) -> None:
        """One onset beside a 2-note chord must land on the octave, not the 5th."""
        notes = [
            _note(1, 1000.0, 40, string=6, chord_group_id="m1_t0"),
            _note(1, 1000.0, 45, string=5, chord_group_id="m1_t0"),
        ]
        enabled = SessionEvaluator(
            _score(notes), hit_band_ms=95.0, allow_octave_equivalence=True
        )
        verdict = enabled.process_event(_event(1000.0, 52))
        assert verdict.status == "HIT"
        assert verdict.ref_event_id == "ref-1-0-6-40"

        disabled = SessionEvaluator(_score(notes), hit_band_ms=95.0)
        assert disabled.process_event(_event(1000.0, 52)).status == "WRONG_PITCH"

    def test_a_forgiven_octave_still_surfaces_as_trouble(self) -> None:
        evaluator = SessionEvaluator(
            _score(self._single_root()), hit_band_ms=95.0, allow_octave_equivalence=True
        )
        evaluator.process_event(_event(500.0, 52))
        report = evaluator.generate_report()
        assert report.overall_accuracy_pct == 100.0
        assert report.rhythm_accuracy_pct == 100.0
        # The 1200-cent deviation keeps the bar out of the win block and into the
        # focus spots, so the coach still sees the octave voicing.
        assert report.best_measures == []
        assert [summary.measure for summary in report.worst_measures] == [1]
        assert report.worst_measures[0].mean_severity > 0.0

    def test_default_off_keeps_every_existing_verdict(self) -> None:
        evaluator = SessionEvaluator(_score(self._single_root()))
        assert evaluator.allow_octave_equivalence is False
        assert evaluator.chord_partial_min_hits == CHORD_PARTIAL_MIN_HITS
        assert evaluator.process_event(_event(500.0, 52)).status == "WRONG_PITCH"


class TestNoteSeverity:
    """Continuous trouble scoring (v1.5): bars rank on severity, not on binary accuracy."""

    def test_dead_on_note_scores_zero(self) -> None:
        verdict = EvaluatedEvent(ref_event_id="ref-1-0-6-40", measure=1, status="HIT", timing_error_ms=0.0)
        assert note_severity(verdict) == 0.0

    def test_band_edge_is_the_edge_penalty(self) -> None:
        verdict = EvaluatedEvent(ref_event_id="ref-1-0-6-40", measure=1, status="HIT", timing_error_ms=HIT_BAND_MS)
        assert note_severity(verdict) == pytest.approx(SEVERITY_BAND_EDGE)

    def test_offsets_grow_severity_smoothly_inside_the_band(self) -> None:
        severities = [
            note_severity(
                EvaluatedEvent(ref_event_id="ref-1-0-6-40", measure=1, status="HIT", timing_error_ms=ms)
            )
            for ms in (0.0, 20.0, 40.0, HIT_BAND_MS)
        ]
        assert severities == sorted(severities)
        assert severities[-1] - severities[0] == pytest.approx(SEVERITY_BAND_EDGE)

    def test_rushing_beyond_the_band_adds_per_millisecond(self) -> None:
        inside = note_severity(
            EvaluatedEvent(ref_event_id="ref-1-0-6-40", measure=1, status="HIT", timing_error_ms=50.0)
        )
        beyond = note_severity(
            EvaluatedEvent(ref_event_id="ref-1-0-6-40", measure=1, status="EARLY", timing_error_ms=-150.0)
        )
        assert beyond > inside
        assert beyond == pytest.approx(SEVERITY_TIMING_CEILING)

    def test_pitch_error_adds_severity_even_when_timing_is_clean(self) -> None:
        clean = note_severity(
            EvaluatedEvent(ref_event_id="ref-1-0-6-40", measure=1, status="HIT", timing_error_ms=0.0)
        )
        detuned = note_severity(
            EvaluatedEvent(
                ref_event_id="ref-1-0-6-40", measure=1, status="HIT", timing_error_ms=0.0, pitch_error_cents=-30.0
            )
        )
        assert detuned > clean
        assert detuned == pytest.approx(SEVERITY_PITCH_AT_TOLERANCE * 30.0 / BEND_TOLERANCE_CENTS)

    def test_wrong_pitch_outweighs_a_timing_slip(self) -> None:
        late = note_severity(
            EvaluatedEvent(ref_event_id="ref-1-0-6-40", measure=1, status="LATE", timing_error_ms=120.0)
        )
        wrong = note_severity(
            EvaluatedEvent(
                ref_event_id="ref-1-0-6-40", measure=1, status="WRONG_PITCH", timing_error_ms=0.0, pitch_error_cents=-300.0
            )
        )
        assert wrong > late
        assert wrong >= SEVERITY_WRONG_PITCH

    def test_technique_flags_add_a_fixed_penalty(self) -> None:
        base = note_severity(
            EvaluatedEvent(ref_event_id="ref-1-0-6-40", measure=1, status="HIT", timing_error_ms=0.0)
        )
        bent = note_severity(
            EvaluatedEvent(
                ref_event_id="ref-1-0-6-40",
                measure=1,
                status="HIT",
                timing_error_ms=0.0,
                technique_flags=[UNDER_BENT_FLAG],
            )
        )
        both = note_severity(
            EvaluatedEvent(
                ref_event_id="ref-1-0-6-40",
                measure=1,
                status="HIT",
                timing_error_ms=0.0,
                technique_flags=[UNDER_BENT_FLAG, MISSING_PALM_MUTE_FLAG],
            )
        )
        assert bent - base == pytest.approx(SEVERITY_TECHNIQUE_FLAG)
        assert both - base == pytest.approx(2 * SEVERITY_TECHNIQUE_FLAG)

    def test_missed_is_heaviest_and_extra_is_midweight(self) -> None:
        missed = note_severity(
            EvaluatedEvent(ref_event_id="ref-1-0-6-40", measure=1, status="MISSED", timing_error_ms=0.0)
        )
        extra = note_severity(EvaluatedEvent(measure=1, status="EXTRA_NOTE", timing_error_ms=0.0))
        assert missed == SEVERITY_MISSED
        assert extra == SEVERITY_EXTRA_NOTE
        assert missed > extra

    def test_severity_is_clamped_to_a_hundred(self) -> None:
        monstrous = EvaluatedEvent(
            ref_event_id="ref-1-0-6-40",
            measure=1,
            status="WRONG_PITCH",
            timing_error_ms=-10_000.0,
            pitch_error_cents=-1900.0,
            technique_flags=[MISSING_PALM_MUTE_FLAG],
        )
        assert note_severity(monstrous) == SEVERITY_MISSED

    def test_severity_follows_the_session_band(self) -> None:
        """The same 65 ms offset is gentler when the band is wider."""
        verdict = EvaluatedEvent(ref_event_id="ref-1-0-6-40", measure=1, status="HIT", timing_error_ms=65.0)
        normal = note_severity(verdict, hit_band_ms=85.0, bend_tolerance_cents=40.0)
        strict = note_severity(verdict, hit_band_ms=55.0, bend_tolerance_cents=25.0)
        assert strict > normal


class TestProgressiveWorstThree:
    """The tolerance sweep: loose first, tightened until three played bars qualify."""

    def _take(self, offsets: dict[int, float]) -> DiffReport:
        """Ten bars, one quarter note each; unlisted bars are played dead-on."""
        events = [_note(m, 500.0 * m, 40 + m, string=6) for m in range(1, 11)]
        evaluator = SessionEvaluator(_score(events))
        for measure in range(1, 11):
            evaluator.process_event(_event(500.0 * measure + offsets.get(measure, 0.0), 40 + measure))
        return evaluator.generate_report()

    def test_rough_take_selects_the_three_weakest_bars(self) -> None:
        report = self._take({1: 200.0, 2: 200.0, 3: 120.0, 4: 120.0, 5: 30.0, 6: 30.0})
        assert len(report.worst_measures) == WORST_MEASURE_LIMIT
        assert [m.measure for m in report.worst_measures] == [1, 2, 3]
        assert [m.mean_severity for m in report.worst_measures] == sorted(
            (m.mean_severity for m in report.worst_measures), reverse=True
        )

    def test_near_perfect_take_still_surfaces_three_weakest_bars(self) -> None:
        report = self._take({1: 20.0, 2: 20.0, 3: 20.0})
        assert [m.measure for m in report.worst_measures] == [1, 2, 3]
        assert all(0.0 < m.mean_severity <= SEVERITY_TOLERANCE_MAX for m in report.worst_measures)
        # Every note still landed inside the band, so the clean score is 100% while
        # the sweep still names the three bars that drifted most.
        assert report.overall_accuracy_pct == pytest.approx(100.0)

    def test_perfect_take_gets_no_focus_spot(self) -> None:
        report = self._take({})
        assert report.worst_measures == []
        assert report.tab_snippets == {}
        assert len(report.best_measures) == BEST_MEASURE_LIMIT

    def test_zero_percent_ties_break_on_severity_not_file_order(self) -> None:
        """Two bars score 0% accuracy: a wrong fret beats a merely late one."""
        score = _score(
            [
                _note(1, 0.0, 40, string=6),
                _note(1, 250.0, 45, string=5),
                _note(2, 500.0, 50, string=4),
                _note(2, 750.0, 55, string=3),
            ]
        )
        evaluator = SessionEvaluator(score)
        # Bar 1: right timing, wrong frets. Bar 2: right frets, 120 ms late.
        evaluator.process_event(_event(0.0, 42))
        evaluator.process_event(_event(250.0, 47))
        evaluator.process_event(_event(620.0, 50))
        evaluator.process_event(_event(870.0, 55))
        report = evaluator.generate_report()
        assert [m.accuracy_pct for m in report.worst_measures[:2]] == [0.0, 0.0]
        assert [m.measure for m in report.worst_measures[:2]] == [1, 2]
        assert report.worst_measures[0].mean_severity > report.worst_measures[1].mean_severity

    def test_unattempted_bars_still_qualify_as_worst(self) -> None:
        """Bars never played carry the heaviest severity, whatever the tolerance."""
        score = _score([_note(1, 0.0, 40), _note(2, 500.0, 45), _note(3, 1000.0, 50)])
        evaluator = SessionEvaluator(score)
        evaluator.process_event(_event(0.0, 40))
        report = evaluator.generate_report()
        assert {m.measure for m in report.worst_measures} == {2, 3}
        assert all(m.mean_severity == SEVERITY_MISSED for m in report.worst_measures)

    def test_a_rough_take_reports_no_fake_wins(self) -> None:
        """Bars that merely survived the sweep must not be praised as clean."""
        report = self._take({measure: 120.0 for measure in range(1, 11)})
        assert len(report.worst_measures) == WORST_MEASURE_LIMIT
        assert all(m.mean_severity > BEST_WIN_MAX_SEVERITY for m in report.worst_measures)
        assert report.best_measures == []

    def test_severity_ties_break_on_pitch_magnitude(self) -> None:
        """Severity clamps at 100, so several badly fretted bars tie; the pitch size decides."""
        events = [_note(m, 500.0 * m, 40 + m, string=6) for m in range(1, 5)]
        evaluator = SessionEvaluator(_score(events))
        evaluator.align_to_offset(0.0)
        # Bar 1 is five frets wrong, bar 2 two, bar 3 one; bar 4 is clean.
        for measure, shift in zip((1, 2, 3), (5, 2, 1)):
            evaluator.process_event(_event(500.0 * measure, 40 + measure + shift))
        evaluator.process_event(_event(500.0 * 4, 44))
        report = evaluator.generate_report()
        assert [m.measure for m in report.worst_measures] == [1, 2, 3]
        assert all(m.mean_severity == SEVERITY_MISSED for m in report.worst_measures)
        assert [m.fret_accuracy_pct for m in report.worst_measures] == [0.0, 0.0, 0.0]

    def test_best_and_worst_stay_disjoint_under_the_sweep(self) -> None:
        report = self._take({1: 200.0, 2: 120.0, 3: 20.0})
        worst = {m.measure for m in report.worst_measures}
        best = {m.measure for m in report.best_measures}
        assert worst & best == set()
        assert worst == {1, 2, 3}
        assert min(m.mean_severity for m in report.best_measures) < max(
            m.mean_severity for m in report.worst_measures
        )


class TestFretRhythmSplit:
    """Right notes, late pulse: the binary 0% cliff is replaced by two gauges."""

    def test_correct_notes_played_late_keep_full_fret_accuracy(self) -> None:
        score = _score([_note(1, 0.0, 40, string=6), _note(1, 250.0, 45, string=5)])
        evaluator = SessionEvaluator(score)
        evaluator.process_event(_event(100.0, 40))
        evaluator.process_event(_event(350.0, 45))
        report = evaluator.generate_report()
        summary = report.worst_measures[0]
        assert summary.accuracy_pct == 0.0
        assert summary.fret_accuracy_pct == 100.0
        assert summary.rhythm_accuracy_pct == 0.0
        assert report.fret_accuracy_pct == 100.0
        assert report.rhythm_accuracy_pct == 0.0

    def test_wrong_notes_with_good_timing_keep_full_rhythm_accuracy(self) -> None:
        score = _score([_note(1, 0.0, 40, string=6), _note(1, 250.0, 45, string=5)])
        evaluator = SessionEvaluator(score)
        evaluator.process_event(_event(0.0, 42))
        evaluator.process_event(_event(250.0, 47))
        report = evaluator.generate_report()
        summary = report.worst_measures[0]
        assert summary.rhythm_accuracy_pct == 100.0
        assert summary.fret_accuracy_pct == 0.0
        assert report.rhythm_accuracy_pct == 100.0
        assert report.fret_accuracy_pct == 0.0

    def test_empty_session_gauges_are_zero_not_division_error(self, four_note_score: ReferenceScore) -> None:
        report = SessionEvaluator(four_note_score).generate_report()
        assert report.fret_accuracy_pct == 0.0
        assert report.rhythm_accuracy_pct == 0.0
        assert report.effective_pocket_ms == pytest.approx(HIT_BAND_MS)

    def test_gauges_stay_in_bounds(self) -> None:
        score = _score([_note(m, 500.0 * m, 40 + m, string=6) for m in range(1, 6)])
        evaluator = SessionEvaluator(score)
        for measure, offset in zip(range(1, 6), [-140.0, 0.0, 90.0, 40.0, -20.0]):
            evaluator.process_event(_event(500.0 * measure + offset, 40 + measure + (1 if measure == 2 else 0)))
        report = evaluator.generate_report()
        assert 0.0 <= report.fret_accuracy_pct <= 100.0
        assert 0.0 <= report.rhythm_accuracy_pct <= 100.0
        assert all(0.0 <= m.mean_severity <= 100.0 for m in report.worst_measures)


class TestEffectivePocket:
    """`effective_pocket_ms`: the tightest window this player actually held."""

    def test_tightest_window_holding_eighty_percent_is_chosen(self) -> None:
        score = _score([_note(1, 500.0 * i, 40, string=6) for i in range(1, 7)])
        evaluator = SessionEvaluator(score)
        for i, offset in enumerate([0.0, 0.0, 10.0, 10.0, 10.0, 90.0]):
            evaluator.process_event(_event(500.0 * (i + 1) + offset, 40))
        report = evaluator.generate_report()
        assert report.effective_pocket_ms == pytest.approx(10.0)

    def test_one_bad_note_widens_the_pocket(self) -> None:
        score = _score([_note(1, 500.0 * i, 40, string=6) for i in range(1, 5)])
        evaluator = SessionEvaluator(score)
        for i, offset in enumerate([0.0, 2.0, 4.0, 120.0]):
            evaluator.process_event(_event(500.0 * (i + 1) + offset, 40))
        report = evaluator.generate_report()
        assert report.effective_pocket_ms == pytest.approx(120.0)

    def test_pocket_ignores_zero_offsets_when_some_notes_drift(self) -> None:
        """27 dead-on notes out of 30 is 90%, but +/-0 ms is not a usable pocket."""
        score = _score([_note(m, 500.0 * m, 40, string=6) for m in range(1, 31)])
        evaluator = SessionEvaluator(score)
        for index, offset in enumerate([0.0] * 27 + [12.0, 18.0, 30.0]):
            evaluator.process_event(_event(500.0 * (index + 1) + offset, 40))
        report = evaluator.generate_report()
        assert report.effective_pocket_ms == pytest.approx(12.0)

    def test_perfect_take_needs_no_pocket_at_all(self) -> None:
        score = _score([_note(1, 500.0 * i, 40, string=6) for i in range(1, 5)])
        evaluator = SessionEvaluator(score)
        for i in range(1, 5):
            evaluator.process_event(_event(500.0 * i, 40))
        assert evaluator.generate_report().effective_pocket_ms == pytest.approx(0.0)


class TestDetectedHabits:
    """Cross-bar patterns, so the coach names a mechanic rather than three bars."""

    def _report(self, events: list[ReferenceNote], student: list[StudentEvent]) -> DiffReport:
        evaluator = SessionEvaluator(_score(events))
        for event in student:
            evaluator.process_event(event)
        return evaluator.generate_report()

    def test_no_pattern_recurring_across_bars_produces_no_habit(self) -> None:
        """One late note in one bar is a spot problem, not a habit."""
        score = _score([_note(1, 0.0, 40, string=6), _note(2, 500.0, 45, string=5)])
        report = self._report(score.events, [_event(0.0, 40), _event(600.0, 45)])
        assert report.detected_habits == []

    def test_rushing_chords_across_two_bars_are_named(self) -> None:
        score = _score([_note(1, 0.0, 40, string=6, chord_group_id="m1_t0"), _note(2, 500.0, 40, string=6, chord_group_id="m2_t0")])
        # Anchor at measure 1 so negative onsets stay legal, then rush both chords.
        score = score.model_copy(update={"events": [note.model_copy(update={"start_ms": note.start_ms + 1000.0}) for note in score.events]})
        evaluator = SessionEvaluator(score)
        evaluator.align_count_in(1000.0)
        evaluator.process_event(_event(880.0, 40))
        evaluator.process_event(_event(1380.0, 40))
        report = evaluator.generate_report()
        assert any("Rushing into chord changes" in habit for habit in report.detected_habits)

    def test_single_bar_rush_is_not_a_habit(self) -> None:
        score = _score([_note(1, 0.0, 40, string=6, chord_group_id="m1_t0"), _note(1, 250.0, 47, string=4, chord_group_id="m1_t0")])
        score = score.model_copy(
            update={"events": [note.model_copy(update={"start_ms": note.start_ms + 1000.0}) for note in score.events]}
        )
        report = self._report(score.events, [_event(910.0, 40), _event(1160.0, 47)])
        assert not any("Rushing into chord changes" in habit for habit in report.detected_habits)

    def test_bend_undershoot_across_bars_is_detected(self) -> None:
        score = _score(
            [
                _note(1, 0.0, 40, string=6, is_bend=True, bend_semitones=2.0),
                _note(2, 500.0, 40, string=6, is_bend=True, bend_semitones=2.0),
            ]
        )
        report = self._report(score.events, [_event(0.0, 40, cents=90.0), _event(500.0, 40, cents=90.0)])
        assert any("Bends undershoot" in habit for habit in report.detected_habits)

    def test_string_bleed_across_bars_is_detected(self) -> None:
        score = _score([_note(1, 0.0, 40, string=6), _note(2, 500.0, 45, string=5)])
        report = self._report(
            score.events,
            [_event(0.0, 40), _event(30.0, 52), _event(500.0, 45), _event(530.0, 57)],
        )
        assert any("Unmuted string bleed" in habit for habit in report.detected_habits)

    def test_missing_palm_mute_across_bars_is_detected(self) -> None:
        score = _score(
            [
                _note(1, 0.0, 40, string=6, is_palm_mute=True),
                _note(2, 500.0, 40, string=6, is_palm_mute=True),
            ]
        )
        report = self._report(score.events, [_event(0.0, 40, palm=False), _event(500.0, 40, palm=False)])
        assert any("Palm mutes not landing" in habit for habit in report.detected_habits)

    def test_habits_are_capped_and_ordered_by_frequency(self) -> None:
        score = _score(
            [
                _note(1, 0.0, 40, string=6, is_palm_mute=True),
                _note(1, 250.0, 45, string=5, is_palm_mute=True),
                _note(2, 500.0, 40, string=6, is_palm_mute=True),
                _note(2, 750.0, 45, string=5, is_bend=True, bend_semitones=2.0),
            ]
        )
        report = self._report(
            score.events,
            [
                _event(0.0, 40, palm=False),
                _event(250.0, 45, palm=False),
                _event(500.0, 40, palm=False),
                _event(750.0, 40, cents=90.0),
            ],
        )
        assert len(report.detected_habits) <= HABIT_LIMIT
        assert report.detected_habits[0].startswith("Palm mutes not landing")


class TestTuningAlert:
    """Pre-flight tuning check: a uniform ~1 fret bias across judged notes."""

    def _report(self, pairs: list[tuple[float, int, int]]) -> DiffReport:
        score = _score([_note(index // 2 + 1, 500.0 * index, 40 + index, string=6) for index in range(len(pairs))])
        evaluator = SessionEvaluator(score)
        for index, (offset, midi, cents) in enumerate(pairs):
            evaluator.process_event(_event(500.0 * index + offset, midi, cents=cents))
        return evaluator.generate_report()

    def test_uniform_one_fret_flat_is_flagged(self) -> None:
        # Every played note lands one semitone below its reference.
        report = self._report([(0.0, 39, 0.0), (0.0, 40, 0.0), (0.0, 41, 0.0), (0.0, 42, 0.0)])
        assert report.tuning_alert is not None
        assert "out of tune" in report.tuning_alert
        assert "flat" in report.tuning_alert
        assert "1 fret" in report.tuning_alert

    def test_uniform_sharp_bias_is_flagged_with_direction(self) -> None:
        report = self._report([(0.0, 41, 0.0), (0.0, 42, 0.0), (0.0, 43, 0.0)])
        assert report.tuning_alert is not None
        assert "sharp" in report.tuning_alert

    def test_ragged_pitch_is_not_a_tuning_alert(self) -> None:
        # Same ballpark pitches, wildly different offsets: fretting, not tuning.
        report = self._report([(0.0, 39, 0.0), (0.0, 41, -30.0), (0.0, 43, 60.0)])
        assert report.tuning_alert is None

    def test_small_bias_is_reported_as_in_tune(self) -> None:
        report = self._report([(0.0, 40, -8.0), (0.0, 45, -6.0), (0.0, 50, -4.0)])
        assert report.tuning_alert is None

    def test_too_few_notes_cannot_establish_a_bias(self) -> None:
        report = self._report([(0.0, 39, 0.0), (0.0, 40, 0.0)])
        assert report.tuning_alert is None

    def test_bend_references_do_not_create_an_alert(self) -> None:
        score = _score(
            [
                _note(1, 0.0, 40, string=6, is_bend=True, bend_semitones=2.0),
                _note(2, 500.0, 40, string=6, is_bend=True, bend_semitones=2.0),
                _note(3, 1000.0, 40, string=6, is_bend=True, bend_semitones=2.0),
            ]
        )
        evaluator = SessionEvaluator(score)
        for index in range(3):
            evaluator.process_event(_event(500.0 * index, 40, cents=100.0))
        assert evaluator.generate_report().tuning_alert is None


class TestTabSnippets:
    """ASCII tab shapes for the focus bars, with a pointer at the trouble note."""

    def test_snippet_lists_six_strings_in_tab_order(self) -> None:
        notes = [
            _note(1, 0.0, 42, string=4, tick=0),
            _note(1, 250.0, 45, string=5, tick=480),
        ]
        snippet = render_measure_tab_snippet(notes)
        rows = snippet.splitlines()
        assert [row[0] for row in rows if row and row[1] == "|"] == list(TAB_STRING_LABELS)

    def test_chord_notes_share_one_slot(self) -> None:
        notes = [
            _note(1, 0.0, 40, string=6, fret=3, tick=0),
            _note(1, 1.0, 45, string=5, fret=5, tick=0),
            _note(1, 480.0, 47, string=4, fret=2, tick=480),
        ]
        snippet = render_measure_tab_snippet(notes)
        # Chord notes at tick 0 share one slot; the later note opens a second.
        assert snippet.splitlines()[5] == "E|-3----|------|"
        assert snippet.splitlines()[4] == "A|-5----|------|"
        assert snippet.splitlines()[3] == "D|------|-2----|"

    def test_bend_and_palm_mute_are_marked(self) -> None:
        notes = [
            _note(1, 0.0, 40, string=6, fret=3, tick=0, is_bend=True, bend_semitones=2.0),
            _note(1, 480.0, 45, string=5, fret=5, tick=480, is_palm_mute=True),
        ]
        snippet = render_measure_tab_snippet(notes)
        assert "3b2" in snippet
        assert "[5]" in snippet

    def test_pointer_marks_the_highest_severity_note(self) -> None:
        notes = [
            _note(1, 0.0, 40, string=6, fret=3, tick=0),
            _note(1, 480.0, 45, string=5, fret=5, tick=480),
        ]
        trouble = notes[1]
        snippet = render_measure_tab_snippet(notes, trouble)
        pointer = snippet.splitlines()[-1]
        assert pointer.strip() == "^"
        assert pointer.index("^") == 2 + 1 * (TAB_SLOT_WIDTH + 1) + 1

    def test_report_snippets_cover_every_focus_bar(self) -> None:
        score = _score(
            [
                _note(1, 0.0, 40, string=6),
                _note(2, 500.0, 45, string=5),
                _note(3, 1000.0, 50, string=4),
            ]
        )
        evaluator = SessionEvaluator(score)
        evaluator.process_event(_event(0.0, 42))
        evaluator.process_event(_event(500.0, 47))
        evaluator.process_event(_event(1000.0, 52))
        report = evaluator.generate_report()
        assert set(report.tab_snippets) == {measure.measure for measure in report.worst_measures}
        for snippet in report.tab_snippets.values():
            assert "^" in snippet
            assert snippet.startswith("e|")

    def test_long_labels_widen_the_slot_and_keep_the_pointer_aligned(self) -> None:
        """A fret 24 and a fractional bend must not push the ^ off its column."""
        notes = [
            _note(1, 0.0, 64, string=1, fret=24, tick=0),
            _note(1, 480.0, 40, string=6, fret=22, tick=480, is_bend=True, bend_semitones=1.5),
        ]
        snippet = render_measure_tab_snippet(notes, notes[1])
        rows = [line for line in snippet.splitlines() if line[1:2] == "|"]
        assert len({len(row) for row in rows}) == 1  # every row the same width
        pointer = snippet.splitlines()[-1]
        low_e = next(index for index, line in enumerate(rows) if line.startswith("E|"))
        assert pointer.index("^") == rows[low_e].index("-22b1.5") + 1

    def test_more_than_six_strings_get_extra_rows_instead_of_an_index_error(self) -> None:
        notes = [
            _note(1, 0.0, 28, string=7, fret=0, tick=0),
            _note(1, 480.0, 43, string=6, fret=3, tick=480),
        ]
        snippet = render_measure_tab_snippet(notes, notes[0])
        rows = [line for line in snippet.splitlines() if line[1:2] == "|"]
        assert [row[0] for row in rows] == list(TAB_STRING_LABELS) + ["7"]
        assert rows[-1] == "7|-0----|------|"

    def test_drop_tuning_renders_the_lower_open_string(self) -> None:
        notes = [
            _note(1, 0.0, 28, string=6, fret=0, tick=0),
            _note(1, 480.0, 33, string=5, fret=0, tick=480),
            _note(1, 960.0, 29, string=6, fret=1, tick=960),
        ]
        snippet = render_measure_tab_snippet(notes, notes[2])
        assert snippet.splitlines()[5] == "E|-0----|------|-1----|"
        assert snippet.splitlines()[-1].strip() == "^"

    def test_audio_reference_without_shapes_renders_nothing(self) -> None:
        assert render_measure_tab_snippet([]) == ""


class TestSectionRollups:
    """v1.6: contiguous bars roll up into sections a learner can loop or transition-drill."""

    def _take(self, notes: list[ReferenceNote], offsets: dict[int, float]) -> DiffReport:
        evaluator = SessionEvaluator(_score(notes))
        for note in notes:
            evaluator.process_event(
                _event(note.start_ms + offsets.get(note.measure, 0.0), note.midi_note)
            )
        return evaluator.generate_report()

    def _bars(
        self, measures: range, section: str | None, *, start: float = 0.0
    ) -> list[ReferenceNote]:
        return [
            _note(measure, start + 500.0 * measure, 40 + measure, string=6, section_name=section)
            for measure in measures
        ]

    def test_named_sections_roll_up_in_song_order(self) -> None:
        notes = self._bars(range(1, 4), "Intro") + self._bars(range(4, 7), "Verse 1")
        report = self._take(notes, {4: 120.0, 5: 120.0, 6: 120.0})
        assert [section.section_name for section in report.section_summaries] == [
            "Intro",
            "Verse 1",
        ]
        assert [(s.start_measure, s.end_measure) for s in report.section_summaries] == [
            (1, 3),
            (4, 6),
        ]
        assert report.section_summaries[0].trouble_pattern == "CLEAN"
        assert report.section_summaries[1].trouble_pattern == "WHOLE_SECTION"
        assert report.section_summaries[0].mean_severity == 0.0
        assert report.section_summaries[1].mean_severity > SECTION_TROUBLE_SEVERITY

    def test_a_clean_section_keeps_its_gauges(self) -> None:
        notes = self._bars(range(1, 4), "Intro")
        report = self._take(notes, {})
        section = report.section_summaries[0]
        assert section.fret_accuracy_pct == 100.0
        assert section.rhythm_accuracy_pct == 100.0
        assert section.trouble_pattern == "CLEAN"

    def test_only_the_first_bar_struggling_is_a_transition_snag(self) -> None:
        notes = self._bars(range(1, 5), "Chorus")
        report = self._take(notes, {1: 120.0})
        section = report.section_summaries[0]
        assert (section.start_measure, section.end_measure) == (1, 4)
        assert section.trouble_pattern == "TRANSITION_SNAG"

    def test_only_the_last_bar_struggling_is_a_transition_snag(self) -> None:
        notes = self._bars(range(1, 5), "Chorus")
        report = self._take(notes, {4: 120.0})
        assert report.section_summaries[0].trouble_pattern == "TRANSITION_SNAG"

    def test_a_snag_needs_room_to_be_distinguished_from_a_bad_riff(self) -> None:
        """Two bars cannot tell "the join went wrong" from "the whole riff went wrong"."""
        notes = self._bars(range(1, 3), "Bridge")
        report = self._take(notes, {1: 120.0})
        assert len(notes) == SECTION_SNAG_MIN_BARS - 1
        assert report.section_summaries[0].trouble_pattern == "WHOLE_SECTION"

    def test_trouble_in_the_middle_of_a_section_is_a_whole_section(self) -> None:
        notes = self._bars(range(1, 5), "Chorus")
        report = self._take(notes, {2: 120.0})
        assert report.section_summaries[0].trouble_pattern == "WHOLE_SECTION"

    def test_unnamed_bars_fall_back_to_a_bar_range(self) -> None:
        """With no section name, only the struggling stretch gets a rollup."""
        notes = self._bars(range(1, 7), None)
        report = self._take(notes, {4: 120.0, 5: 120.0, 6: 120.0})
        assert [section.section_name for section in report.section_summaries] == ["Bars 4–6"]
        assert (report.section_summaries[0].start_measure, report.section_summaries[0].end_measure) == (4, 6)
        assert report.section_summaries[0].trouble_pattern == "WHOLE_SECTION"

    def test_a_single_unnamed_trouble_bar_is_named_by_its_number(self) -> None:
        notes = self._bars(range(1, 3), None)
        report = self._take(notes, {2: 120.0})
        assert [section.section_name for section in report.section_summaries] == ["Bar 2"]

    def test_a_clean_unnamed_stretch_produces_no_rollup(self) -> None:
        notes = self._bars(range(1, 4), None)
        report = self._take(notes, {})
        assert report.section_summaries == []

    def test_a_name_change_or_a_gap_starts_a_new_rollup(self) -> None:
        notes = self._bars(range(1, 3), "Verse 1") + [
            _note(3, 1500.0, 43, string=6),
            _note(4, 2000.0, 44, string=6, section_name="Verse 1"),
        ]
        report = self._take(notes, {})
        assert [
            (s.section_name, s.start_measure, s.end_measure) for s in report.section_summaries
        ] == [("Verse 1", 1, 2), ("Verse 1", 4, 4)]

    def test_never_played_bars_are_whole_section_trouble(self) -> None:
        notes = self._bars(range(1, 4), "Intro")
        evaluator = SessionEvaluator(_score(notes))
        evaluator.process_event(_event(500.0, 41))
        report = evaluator.generate_report()
        assert report.section_summaries[0].trouble_pattern == "WHOLE_SECTION"
        assert report.section_summaries[0].mean_severity > 0.0

    def test_empty_session_produces_no_rollups(self) -> None:
        evaluator = SessionEvaluator(_score([]))
        assert evaluator.generate_report().section_summaries == []

    def test_report_is_idempotent_under_rollups(self) -> None:
        notes = self._bars(range(1, 4), "Intro")
        evaluator = SessionEvaluator(_score(notes))
        for note in notes:
            evaluator.process_event(_event(note.start_ms + 120.0, note.midi_note))
        first = evaluator.generate_report()
        second = evaluator.generate_report()
        assert first.section_summaries == second.section_summaries
        assert first.worst_measures == second.worst_measures


class TestNoteBeatCallouts:
    """v1.6: each focus bar names the exact note/chord/phrase, its beat, and what happened."""

    def _report(self, notes: list[ReferenceNote], played: list[tuple[float, int]]) -> DiffReport:
        """Play `(onset_ms, midi)` against `notes`; a mismatched pitch is a wrong note."""
        evaluator = SessionEvaluator(_score(notes))
        for onset, midi in played:
            evaluator.process_event(_event(onset, midi))
        return evaluator.generate_report()

    def test_single_note_names_fret_string_pitch_and_beat(self) -> None:
        notes = [_note(1, 250.0, 50, string=5, fret=5, tick=960)]
        report = self._report(notes, [(370.0, 50)])
        assert report.worst_measures[0].focus_callout == (
            "the 5th-fret D on the A string, on beat 2 — dragged by 120.0 ms"
        )

    def test_the_and_of_a_beat_is_named(self) -> None:
        notes = [_note(1, 0.0, 47, string=5, fret=7, tick=480)]
        report = self._report(notes, [(120.0, 47)])
        callout = report.worst_measures[0].focus_callout
        assert "the 7th-fret B on the A string" in callout
        assert "on the 'and' of beat 1" in callout

    def test_beat_four_position_is_named(self) -> None:
        notes = [_note(1, 1500.0, 52, string=4, fret=9, tick=2880)]
        report = self._report(notes, [(1620.0, 52)])
        assert "the 9th-fret E on the D string, on beat 4" in report.worst_measures[0].focus_callout

    def test_open_string_is_worded_as_open(self) -> None:
        notes = [_note(1, 0.0, 40, string=6, fret=0, tick=0)]
        report = self._report(notes, [(120.0, 40)])
        assert "the open E on the E string" in report.worst_measures[0].focus_callout

    def test_bend_callout_names_the_bend_and_its_shortfall(self) -> None:
        notes = [_note(1, 0.0, 47, string=5, fret=7, tick=960, is_bend=True, bend_semitones=2.0)]
        # 150 cents of bend against a 200-cent target undershoots by 50 cents beyond
        # the tier tolerance, so the callout quotes the deviation from the target.
        report = self._report(notes, [(0.0, 47)])
        callout = report.worst_measures[0].focus_callout
        assert "the 7th-fret bend on the A string" in callout
        assert "on beat 2" in callout

    def test_bend_shortfall_beyond_tolerance_is_named_in_cents(self) -> None:
        notes = [_note(1, 0.0, 47, string=5, fret=7, tick=960, is_bend=True, bend_semitones=2.0)]
        evaluator = SessionEvaluator(_score(notes))
        evaluator.process_event(_event(0.0, 47, cents=-150.0))
        report = evaluator.generate_report()
        assert "undershot the bend by 350.0 cents" in report.worst_measures[0].focus_callout

    def test_power_chord_names_the_shape_and_the_dropped_octave(self) -> None:
        notes = [
            _note(1, 0.0, 43, string=6, fret=3, tick=0, chord_group_id="m1_t0"),
            _note(1, 0.0, 50, string=5, fret=5, tick=0, chord_group_id="m1_t0"),
            _note(1, 0.0, 55, string=4, fret=7, tick=0, chord_group_id="m1_t0"),
        ]
        report = self._report(notes, [(0.0, 43), (0.0, 50)])
        assert report.worst_measures[0].focus_callout == (
            "the 3rd-fret G5 power chord on the E/A/D strings, on beat 1 — dropped the octave string"
        )

    def test_a_wholly_missed_chord_reads_as_a_chord_that_never_landed(self) -> None:
        notes = [
            _note(1, 0.0, 43, string=6, fret=3, tick=960, chord_group_id="m1_t960"),
            _note(1, 0.0, 50, string=5, fret=5, tick=960, chord_group_id="m1_t960"),
        ]
        report = self._report(notes, [])
        callout = report.worst_measures[0].focus_callout
        assert "the 3rd-fret G5 power chord on the E/A strings" in callout
        assert "on beat 2" in callout
        assert "the chord never landed" in callout

    def test_a_run_of_notes_is_described_as_a_phrase_with_a_beat_span(self) -> None:
        notes = [
            _note(1, 0.0, 45, string=4, fret=5, tick=0),
            _note(1, 250.0, 44, string=4, fret=4, tick=480),
            _note(1, 500.0, 43, string=4, fret=3, tick=960),
        ]
        report = self._report(notes, [(note.start_ms + 120.0, note.midi_note) for note in notes])
        assert report.worst_measures[0].focus_callout == (
            "the descending 5-4-3 run on the D string, across beats 1–2 — dragged the run by 120.0 ms"
        )

    def test_an_ascending_run_is_named_as_ascending(self) -> None:
        notes = [
            _note(1, 0.0, 43, string=4, fret=3, tick=0),
            _note(1, 250.0, 44, string=4, fret=4, tick=480),
            _note(1, 500.0, 45, string=4, fret=5, tick=960),
        ]
        report = self._report(notes, [(note.start_ms + 120.0, note.midi_note) for note in notes])
        assert "the ascending 3-4-5 run on the D string" in report.worst_measures[0].focus_callout

    def test_a_partly_missed_run_names_the_notes_that_never_played(self) -> None:
        notes = [
            _note(1, 0.0, 45, string=4, fret=5, tick=0),
            _note(1, 250.0, 44, string=4, fret=4, tick=480),
            _note(1, 500.0, 43, string=4, fret=3, tick=960),
        ]
        report = self._report(notes, [(120.0, 45), (370.0, 44)])
        callout = report.worst_measures[0].focus_callout
        assert "the descending 5-4-3 run on the D string" in callout
        assert "1 note never played" in callout

    def test_wrong_pitch_callout_translates_cents_into_frets(self) -> None:
        notes = [_note(1, 0.0, 43, string=4, fret=3, tick=0)]
        report = self._report(notes, [(0.0, 41)])
        callout = report.worst_measures[0].focus_callout
        assert "the 3rd-fret G on the D string" in callout
        assert "stopped about 2 frets flat" in callout

    def test_extra_notes_never_appear_in_a_callout(self) -> None:
        """An `EXTRA_NOTE` carries no reference, so it cannot name a fret or beat."""
        notes = [_note(1, 0.0, 43, string=4, fret=3, tick=0)]
        evaluator = SessionEvaluator(_score(notes))
        evaluator.process_event(_event(0.0, 43))
        evaluator.process_event(_event(2000.0, 60))
        report = evaluator.generate_report()
        assert len(report.worst_measures) == 1
        assert report.worst_measures[0].mean_severity > 0.0
        assert report.worst_measures[0].focus_callout is None

    def test_a_clean_take_reports_no_callout(self) -> None:
        notes = [_note(1, 0.0, 40, string=6, fret=0, tick=0)]
        report = self._report(notes, [(0.0, 40)])
        assert report.worst_measures == []

    def test_callout_and_rollups_survive_the_json_round_trip(self) -> None:
        notes = [_note(1, 0.0, 50, string=5, fret=5, tick=480)]
        report = self._report(notes, [(120.0, 50)])
        rebuilt = DiffReport.model_validate_json(report.model_dump_json())
        assert rebuilt.worst_measures[0].focus_callout == report.worst_measures[0].focus_callout
        assert rebuilt.section_summaries == report.section_summaries


class TestMultiNoteTabSpan:
    """v1.6: `^` spans every troubled beat slot, and stays one caret for one note."""

    def _notes(self) -> list[ReferenceNote]:
        return [
            _note(1, 0.0, 45, string=4, fret=5, tick=0),
            _note(1, 250.0, 44, string=4, fret=4, tick=480),
            _note(1, 500.0, 43, string=4, fret=3, tick=960),
        ]

    def test_a_single_troubled_slot_keeps_one_caret(self) -> None:
        notes = self._notes()
        snippet = render_measure_tab_snippet(notes, notes[1])
        pointer = snippet.splitlines()[-1]
        assert pointer.count("^") == 1
        assert pointer.index("^") == 2 + 1 * (TAB_SLOT_WIDTH + 1) + 1

    def test_consecutive_troubled_slots_span_as_one_run(self) -> None:
        notes = self._notes()
        snippet = render_measure_tab_snippet(notes, notes[2], trouble_notes=notes)
        pointer = snippet.splitlines()[-1]
        assert pointer.count("^") > 1
        assert pointer.index("^") == 2 + 0 * (TAB_SLOT_WIDTH + 1) + 1
        assert pointer.rstrip().endswith("^")
        # The span reaches the fret label of the last troubled slot.
        row = snippet.splitlines()[3]
        assert pointer.index("^") + pointer.count("^") - 1 == row.index("-3") + 1

    def test_span_reaches_only_the_troubled_columns(self) -> None:
        notes = self._notes()
        snippet = render_measure_tab_snippet(notes, notes[0], trouble_notes=[notes[0], notes[1]])
        pointer = snippet.splitlines()[-1]
        first = 2 + 0 * (TAB_SLOT_WIDTH + 1) + 1
        last = 2 + 1 * (TAB_SLOT_WIDTH + 1) + 1
        assert pointer.count("^") == last - first + 1

    def test_report_spans_a_rushed_run(self) -> None:
        notes = self._notes()
        evaluator = SessionEvaluator(_score(notes))
        for note in notes:
            evaluator.process_event(_event(note.start_ms + 120.0, note.midi_note))
        report = evaluator.generate_report()
        snippet = report.tab_snippets[report.worst_measures[0].measure]
        assert snippet.splitlines()[-1].count("^") > 1

    def test_a_lone_bad_note_in_an_otherwise_clean_bar_keeps_one_caret(self) -> None:
        notes = self._notes()
        evaluator = SessionEvaluator(_score(notes))
        evaluator.process_event(_event(0.0, 45))
        evaluator.process_event(_event(250.0, 44))
        evaluator.process_event(_event(620.0, 43))
        report = evaluator.generate_report()
        snippet = report.tab_snippets[report.worst_measures[0].measure]
        assert snippet.splitlines()[-1].count("^") == 1

    def test_notes_below_the_span_threshold_do_not_join(self) -> None:
        """A note inside the clean band is not trouble worth spanning to."""
        notes = self._notes()
        summary = MeasureSummary(
            measure=1,
            accuracy_pct=100.0,
            mean_severity=10.0,
            mean_timing_error_ms=20.0,
            std_timing_error_ms=0.0,
            events=[
                EvaluatedEvent(
                    ref_event_id=notes[0].event_id, measure=1, status="HIT", timing_error_ms=2.0
                ),
                EvaluatedEvent(
                    ref_event_id=notes[1].event_id, measure=1, status="HIT", timing_error_ms=40.0
                ),
            ],
        )
        refs = {note.event_id: note for note in notes}
        span = _trouble_span(summary, refs, primary=notes[1])
        assert span == [notes[1]]
        assert note_severity(summary.events[0], HIT_BAND_MS, BEND_TOLERANCE_CENTS) <= SPAN_MIN_SEVERITY
        assert note_severity(summary.events[1], HIT_BAND_MS, BEND_TOLERANCE_CENTS) > SPAN_MIN_SEVERITY

    def test_beat_positions_match_the_ppq_grid(self) -> None:
        assert PPQ == 960
        assert _beat_phrase(0) == "on beat 1"
        assert _beat_phrase(480) == "on the 'and' of beat 1"
        assert _beat_phrase(960) == "on beat 2"
        assert _beat_phrase(1920) == "on beat 3"
        assert _beat_phrase(2880) == "on beat 4"
        assert _beat_phrase(240) == "on the 'e' of beat 1"
        assert _beat_phrase(720) == "on the 'a' of beat 1"
        assert _beat_phrase(1200) == "on the 'e' of beat 2"
        assert _beat_phrase(320) == "partway through beat 1"
        assert _beat_span(0, 960) == "across beats 1–2"
        assert _beat_span(480, 1200) == "across beats 1–2"
        assert _beat_span(960, 1440) == "on beat 2"


class TestAudioReferencePlaceholderFingering:
    """Stage 5 audio references store `string=1, fret=0`; a callout must not invent fingering."""

    def _audio_note(self, measure: int, start_ms: float, midi: int, tick: int = 0) -> ReferenceNote:
        return ReferenceNote(
            event_id=f"ref-{measure}-{tick}-1-{midi}",
            measure=measure,
            beat=tick / 960.0,
            tick=tick,
            start_ms=start_ms,
            duration_ms=250.0,
            bpm=120.0,
            midi_note=midi,
            string=1,
            fret=0,
        )

    def test_placeholder_bar_names_pitch_and_beat_without_a_fret_claim(self) -> None:
        notes = [self._audio_note(1, 0.0, 45)]
        evaluator = SessionEvaluator(_score(notes))
        evaluator.process_event(_event(140.0, 45))
        callout = evaluator.generate_report().worst_measures[0].focus_callout
        assert callout == "the A, on beat 1 — dragged by 140.0 ms"
        assert "-fret" not in callout
        assert "string" not in callout

    def test_placeholder_run_is_described_by_pitch_not_frets(self) -> None:
        notes = [
            self._audio_note(1, 0.0, 45, tick=0),
            self._audio_note(1, 250.0, 44, tick=480),
            self._audio_note(1, 500.0, 43, tick=960),
        ]
        evaluator = SessionEvaluator(_score(notes))
        for note in notes:
            evaluator.process_event(_event(note.start_ms + 120.0, note.midi_note))
        callout = evaluator.generate_report().worst_measures[0].focus_callout
        assert callout == "the descending A-G#-G run, across beats 1–2 — dragged the run by 120.0 ms"
        assert "0-0-0" not in callout

    def test_placeholder_chord_shape_is_not_claimed(self) -> None:
        notes = [
            self._audio_note(1, 0.0, 43, tick=0),
            self._audio_note(1, 0.0, 50, tick=0),
        ]
        notes = [note.model_copy(update={"chord_group_id": "m1_t0"}) for note in notes]
        evaluator = SessionEvaluator(_score(notes))
        report = evaluator.generate_report()
        callout = report.worst_measures[0].focus_callout
        assert "power chord" not in callout
        assert "on beat 1" in callout

    def test_genuine_open_string_riff_keeps_its_fingering(self) -> None:
        notes = [
            _note(1, 0.0, 40, string=6, fret=0, tick=0),
            _note(1, 250.0, 45, string=5, fret=0, tick=480),
            _note(1, 500.0, 40, string=6, fret=0, tick=960),
        ]
        evaluator = SessionEvaluator(_score(notes))
        for note in notes:
            evaluator.process_event(_event(note.start_ms + 120.0, note.midi_note))
        callout = evaluator.generate_report().worst_measures[0].focus_callout
        assert "on the E string" in callout
        assert "open" in callout


class TestPostPassRescuePairing:
    """v1.7: a late riff entry or a dry-DI chord 5th is one timing error, not two penalties.

    `process_event` stays strictly causal, so the repair never appears during streaming:
    these fixtures assert the causal verdicts first, then the rescued report.
    """

    @staticmethod
    def _sixteenth_run(shift_ms: float) -> tuple[ReferenceScore, list[StudentEvent]]:
        """Four 16th notes 250 ms apart (60 BPM), entered uniformly `shift_ms` off."""
        # The run sits at 1000 ms so an early entry still has a non-negative onset:
        # `StudentEvent.onset_ms` is constrained to >= 0 by the schema (Stage 0).
        notes = [
            _note(1, 1000.0 + 250.0 * index, 40 + index, string=6 - index, tick=120 * index)
            for index in range(4)
        ]
        student = [
            _event(1000.0 + 250.0 * index + shift_ms, 40 + index) for index in range(4)
        ]
        return _score(notes), student

    @staticmethod
    def _tier() -> dict[str, float]:
        """A window narrower than the shift, so the run really does stream as extras."""
        return {"hit_window_ms": 60.0, "hit_band_ms": 55.0}

    def test_late_phrase_becomes_four_late_verdicts(self) -> None:
        score, student = self._sixteenth_run(320.0)
        evaluator = SessionEvaluator(score, **self._tier())
        assert [evaluator.process_event(event).status for event in student] == [
            "EXTRA_NOTE"
            for _ in range(4)
        ]
        report = evaluator.generate_report()
        verdicts = evaluator.evaluated_events
        assert [ev.status for ev in verdicts] == ["LATE"] * 4
        assert [ev.timing_error_ms for ev in verdicts] == pytest.approx([320.0] * 4)
        assert all(ev.ref_event_id is not None for ev in verdicts)
        assert all(ev.pitch_error_cents == 0.0 for ev in verdicts)
        assert sum(1 for ev in verdicts if ev.status == "MISSED") == 0
        assert sum(1 for ev in verdicts if ev.status == "EXTRA_NOTE") == 0
        assert report.mean_timing_drift_ms == pytest.approx(320.0)
        # The run is judged once, so it never reaches the extra-note habit either.
        assert report.detected_habits == []

    def test_early_phrase_becomes_four_early_verdicts(self) -> None:
        score, student = self._sixteenth_run(-320.0)
        evaluator = SessionEvaluator(score, **self._tier())
        assert [evaluator.process_event(event).status for event in student] == [
            "EXTRA_NOTE"
            for _ in range(4)
        ]
        evaluator.generate_report()
        verdicts = evaluator.evaluated_events
        assert [ev.status for ev in verdicts] == ["EARLY"] * 4
        assert [ev.timing_error_ms for ev in verdicts] == pytest.approx([-320.0] * 4)

    def test_phrase_rescue_needs_more_than_one_pitch_match(self) -> None:
        """One note 320 ms out is a stray pick, not a phrase that shifted together."""
        notes = [_note(1, 250.0 * index, 40 + index, string=6 - index, tick=120 * index) for index in range(4)]
        score = _score(notes)
        evaluator = SessionEvaluator(score, **self._tier())
        assert evaluator.process_event(_event(570.0, 40)).status == "EXTRA_NOTE"
        evaluator.generate_report()
        assert "ref-1-0-6-40" in {ev.ref_event_id for ev in evaluator.evaluated_events}
        assert any(ev.status == "EXTRA_NOTE" for ev in evaluator.evaluated_events)

    def test_phrase_shifted_past_the_rescue_window_is_left_alone(self) -> None:
        """Beyond `PHRASE_SHIFT_RESCUE_WINDOW_MS` the block is not the same riff entry."""
        assert PHRASE_SHIFT_RESCUE_WINDOW_MS == 600.0
        # +20 ms past the window keeps the block's own spacing clear of the tab's
        # slots, so nothing matches during streaming and nothing matches in the rescue.
        score, student = self._sixteenth_run(PHRASE_SHIFT_RESCUE_WINDOW_MS + 20.0)
        evaluator = SessionEvaluator(score, **self._tier())
        for event in student:
            assert evaluator.process_event(event).status == "EXTRA_NOTE"
        evaluator.generate_report()
        assert {ev.status for ev in evaluator.evaluated_events} == {"MISSED", "EXTRA_NOTE"}
        assert len(evaluator.evaluated_events) == 8

    def test_phrase_shift_only_locks_notes_that_pitch_match(self) -> None:
        """A run of different pitches cannot claim one offset against the tab's run."""
        score = _score(
            [
                _note(1, 0.0, 40, string=6, tick=0),
                _note(1, 250.0, 45, string=5, tick=480),
            ]
        )
        evaluator = SessionEvaluator(score, hit_window_ms=60.0, hit_band_ms=55.0)
        assert evaluator.process_event(_event(320.0, 52)).status == "EXTRA_NOTE"
        assert evaluator.process_event(_event(570.0, 57)).status == "EXTRA_NOTE"
        evaluator.generate_report()
        assert {ev.status for ev in evaluator.evaluated_events} == {"MISSED", "EXTRA_NOTE"}

    def test_single_note_rescued_within_the_window(self) -> None:
        score = _score([_note(1, 1000.0, 40, string=6)])
        evaluator = SessionEvaluator(score)
        assert evaluator.process_event(_event(1400.0, 40)).status == "EXTRA_NOTE"
        report = evaluator.generate_report()
        assert [ev.status for ev in evaluator.evaluated_events] == ["LATE"]
        assert evaluator.evaluated_events[0].timing_error_ms == pytest.approx(400.0)
        assert report.mean_timing_drift_ms == pytest.approx(400.0)
        assert report.overall_accuracy_pct == 0.0  # rescued, but still dragging

    def test_single_note_beyond_the_rescue_window_is_left_alone(self) -> None:
        score = _score([_note(1, 1000.0, 40, string=6)])
        evaluator = SessionEvaluator(score)
        assert evaluator.process_event(_event(1000.0 + SINGLE_NOTE_RESCUE_WINDOW_MS + 20.0, 40)).status == "EXTRA_NOTE"
        evaluator.generate_report()
        assert {ev.status for ev in evaluator.evaluated_events} == {"MISSED", "EXTRA_NOTE"}
        assert len(evaluator.evaluated_events) == 2

    def test_same_pitch_pairing_is_nearest_first_and_one_to_one(self) -> None:
        score = _score(
            [_note(1, 1000.0, 40, string=6), _note(1, 1500.0, 40, string=6, tick=480)]
        )
        evaluator = SessionEvaluator(score)
        assert evaluator.process_event(_event(1250.0, 40)).status == "EXTRA_NOTE"
        report = evaluator.generate_report()
        verdicts = evaluator.evaluated_events
        # The extra is equidistant from both misses, so it lands on exactly one of them
        # (reference order breaks the tie) and the other stays a genuine miss.
        assert len(verdicts) == 2
        assert verdicts[0].status == "LATE"
        assert verdicts[0].ref_event_id == "ref-1-0-6-40"
        assert verdicts[0].timing_error_ms == pytest.approx(250.0)
        assert verdicts[1].status == "MISSED"
        assert report.overall_accuracy_pct == pytest.approx(0.0)

    def test_octave_rescue_only_when_octave_equivalence_is_on(self) -> None:
        score = _score([_note(1, 1000.0, 40, string=6)])
        strict = SessionEvaluator(score)
        strict.process_event(_event(1300.0, 40 + OCTAVE_EQUIVALENCE_SEMITONES))
        strict.generate_report()
        assert {ev.status for ev in strict.evaluated_events} == {"MISSED", "EXTRA_NOTE"}

        forgiving = SessionEvaluator(score, allow_octave_equivalence=True)
        forgiving.process_event(_event(1300.0, 40 + OCTAVE_EQUIVALENCE_SEMITONES))
        forgiving.generate_report()
        assert [ev.status for ev in forgiving.evaluated_events] == ["LATE"]
        assert forgiving.evaluated_events[0].pitch_error_cents == pytest.approx(1200.0)

    def test_power_chord_fifth_rescues_the_missed_root(self) -> None:
        """Dry DI: `basic-pitch` tracked the 5th of a power chord, not the root.

        The chord is one strum, so the tab's root and the transcribed 5th are the same
        physical event — grading them as `MISSED` plus `EXTRA_NOTE` double-penalises it.
        """
        notes = [
            _note(1, 1000.0, 40, string=6, tick=0, chord_group_id="m1_t0"),
            _note(1, 1000.0, 52, string=2, tick=0, chord_group_id="m1_t0"),
        ]
        evaluator = SessionEvaluator(_score(notes), hit_window_ms=120.0, hit_band_ms=85.0)
        assert evaluator.process_event(_event(1180.0, 40 + CHORD_FIFTH_RESCUE_SEMITONES)).status == "EXTRA_NOTE"
        evaluator.generate_report()
        verdicts = evaluator.evaluated_events
        assert {ev.status for ev in verdicts} == {"LATE", "MISSED"}
        rescued = next(ev for ev in verdicts if ev.status == "LATE")
        assert rescued.ref_event_id == "ref-1-0-6-40"
        assert rescued.timing_error_ms == pytest.approx(180.0)
        assert rescued.pitch_error_cents == pytest.approx(CHORD_FIFTH_PITCH_ERROR_CENTS)

    def test_fifth_rescue_pitch_error_is_forgiven_by_chord_credit(self) -> None:
        notes = [
            _note(1, 1000.0, 40, string=6, tick=0, chord_group_id="m1_t0"),
            _note(1, 1000.0, 52, string=2, tick=0, chord_group_id="m1_t0"),
        ]
        evaluator = SessionEvaluator(
            _score(notes), hit_window_ms=120.0, hit_band_ms=85.0, chord_partial_credit=True
        )
        evaluator.process_event(_event(1180.0, 47))
        evaluator.generate_report()
        rescued = next(ev for ev in evaluator.evaluated_events if ev.status == "LATE")
        assert rescued.pitch_error_cents == 0.0

    def test_fifth_rescue_pitch_error_is_forgiven_by_octave_equivalence(self) -> None:
        notes = [
            _note(1, 1000.0, 40, string=6, tick=0, chord_group_id="m1_t0"),
            _note(1, 1000.0, 52, string=2, tick=0, chord_group_id="m1_t0"),
        ]
        evaluator = SessionEvaluator(
            _score(notes), hit_window_ms=120.0, hit_band_ms=85.0, allow_octave_equivalence=True
        )
        evaluator.process_event(_event(1180.0, 47))
        evaluator.generate_report()
        rescued = next(ev for ev in evaluator.evaluated_events if ev.status == "LATE")
        assert rescued.pitch_error_cents == 0.0

    def test_fifth_rescue_skips_a_fifth_already_landed_on_the_chord(self) -> None:
        """The 5th belongs to the shape once another member has matched it, so a second
        copy of that pitch is a genuine stray, not the chord's own rescue."""
        notes = [
            _note(1, 1000.0, 40, string=6, tick=0, chord_group_id="m1_t0"),
            _note(1, 1000.0, 47, string=5, tick=0, chord_group_id="m1_t0"),
        ]
        evaluator = SessionEvaluator(_score(notes), hit_window_ms=120.0, hit_band_ms=85.0)
        assert evaluator.process_event(_event(1000.0, 47)).status == "HIT"
        assert evaluator.process_event(_event(1180.0, 47)).status == "EXTRA_NOTE"
        evaluator.generate_report()
        assert {ev.status for ev in evaluator.evaluated_events} == {
            "HIT",
            "MISSED",
            "EXTRA_NOTE",
        }

    def test_fifth_rule_never_applies_outside_a_chord_group(self) -> None:
        score = _score([_note(1, 1000.0, 40, string=6)])
        evaluator = SessionEvaluator(score, hit_window_ms=120.0, hit_band_ms=85.0)
        assert evaluator.process_event(_event(1180.0, 47)).status == "EXTRA_NOTE"
        evaluator.generate_report()
        assert {ev.status for ev in evaluator.evaluated_events} == {"MISSED", "EXTRA_NOTE"}

    def test_rescue_is_idempotent(self) -> None:
        score, student = self._sixteenth_run(320.0)
        evaluator = SessionEvaluator(score, **self._tier())
        for event in student:
            evaluator.process_event(event)
        first = evaluator.generate_report()
        second = evaluator.generate_report()
        assert first == second
        assert len(evaluator.evaluated_events) == PHRASE_MIN_RESCUE_NOTES + 2
        assert len(evaluator.evaluated_events) == 4

    def test_streamed_feed_gets_the_same_rescue_as_a_batch(self) -> None:
        """The repair is terminal, so a live feed that flushes each tick still gets it.

        `process_event` never looks ahead; only `generate_report()` re-pairs, which is
        exactly what a v2 WebSocket session needs after the take closes.
        """
        score, student = self._sixteenth_run(320.0)
        batch = SessionEvaluator(score, **self._tier())
        for event in student:
            batch.process_event(event)
        batch_report = batch.generate_report()

        live = SessionEvaluator(score, **self._tier())
        for event in student:
            live.process_event(event)
            live.flush_missed_until(event.onset_ms)
        live_report = live.generate_report()

        assert live_report == batch_report
        assert [ev.status for ev in live.evaluated_events] == ["LATE"] * 4

    def test_rescued_verdicts_survive_the_json_round_trip(self) -> None:
        score, student = self._sixteenth_run(320.0)
        evaluator = SessionEvaluator(score, **self._tier())
        for event in student:
            evaluator.process_event(event)
        report = evaluator.generate_report()
        rebuilt = DiffReport.model_validate_json(report.model_dump_json())
        assert rebuilt.worst_measures[0].events == report.worst_measures[0].events
        assert rebuilt.mean_timing_drift_ms == pytest.approx(320.0)


class TestExtraNoteClassification:
    """Pass C: surviving extra notes split into re-triggers and true string bleed."""

    def _report(self, student: list[StudentEvent]) -> DiffReport:
        score = _score([_note(1, 0.0, 40, string=6), _note(2, 500.0, 45, string=5)])
        evaluator = SessionEvaluator(score)
        for event in student:
            evaluator.process_event(event)
        return evaluator.generate_report()

    def test_same_pitch_repeat_within_160ms_is_a_re_trigger(self) -> None:
        report = self._report(
            [_event(0.0, 40), _event(90.0, 40), _event(500.0, 45), _event(590.0, 45)]
        )
        assert any(
            habit.startswith("Double-struck notes or vibrato re-triggers")
            and "2 extra triggers across 2 bars" in habit
            for habit in report.detected_habits
        )
        assert not any("Unmuted string bleed" in habit for habit in report.detected_habits)

    def test_different_pitch_extras_are_string_bleed(self) -> None:
        report = self._report(
            [_event(0.0, 40), _event(40.0, 52), _event(500.0, 45), _event(540.0, 57)]
        )
        assert any(
            habit.startswith("Unmuted string bleed")
            and "2 extra notes the tab does not contain, across 2 bars" in habit
            for habit in report.detected_habits
        )
        assert not any("Double-struck" in habit for habit in report.detected_habits)

    def test_the_two_habits_are_reported_separately(self) -> None:
        report = self._report(
            [
                _event(0.0, 40),
                _event(90.0, 40),
                _event(40.0, 52),
                _event(500.0, 45),
                _event(590.0, 45),
                _event(540.0, 57),
            ]
        )
        retrigger = next(
            habit for habit in report.detected_habits if habit.startswith("Double-struck")
        )
        bleed = next(
            habit for habit in report.detected_habits if habit.startswith("Unmuted")
        )
        assert "2 extra triggers across 2 bars" in retrigger
        assert "2 extra notes the tab does not contain, across 2 bars" in bleed

    def test_repeat_beyond_the_retrigger_window_is_bleed(self) -> None:
        """A same-pitch extra further than `RETRIGGER_WINDOW_MS` is not a re-strike."""
        assert RETRIGGER_WINDOW_MS == 160.0
        report = self._report(
            [
                _event(0.0, 40),
                _event(RETRIGGER_WINDOW_MS + 50.0, 40),
                _event(500.0, 45),
                _event(RETRIGGER_WINDOW_MS + 50.0 + 500.0, 45),
            ]
        )
        assert not any("Double-struck" in habit for habit in report.detected_habits)
        assert any("Unmuted string bleed" in habit for habit in report.detected_habits)

    def test_single_bar_repeats_are_not_a_cross_bar_habit(self) -> None:
        report = self._report([_event(0.0, 40), _event(60.0, 40), _event(80.0, 40)])
        assert report.detected_habits == []

    def test_rescued_phrase_leaves_no_extra_note_habit(self) -> None:
        score, student = TestPostPassRescuePairing._sixteenth_run(320.0)
        evaluator = SessionEvaluator(score, **TestPostPassRescuePairing._tier())
        for event in student:
            evaluator.process_event(event)
        report = evaluator.generate_report()
        assert report.detected_habits == []


class TestLongestCleanStreak:
    """v1.8: `longest_clean_streak` and `streak_span` measure the take's best run.

    The run walks the *reference* timeline, so a note the player never attempted
    breaks it wherever the tab put it — not wherever its verdict happened to be
    emitted. Extra notes the tab does not contain sit outside the sequence and never
    break it. Anything the session does not score clean (`MISSED`, `WRONG_PITCH`,
    `EARLY`, `LATE`, or an un-forgiven technique flag) resets the count.
    """

    @staticmethod
    def _run(
        notes: list[ReferenceNote],
        student: list[StudentEvent],
        **tier: object,
    ) -> DiffReport:
        evaluator = SessionEvaluator(_score(notes), **tier)  # type: ignore[arg-type]
        for event in student:
            evaluator.process_event(event)
        return evaluator.generate_report()

    @staticmethod
    def _four_across_two_bars() -> tuple[list[ReferenceNote], list[StudentEvent]]:
        notes = [
            _note(1, 0.0, 40, string=6),
            _note(1, 500.0, 45, string=5),
            _note(2, 1000.0, 50, string=4),
            _note(2, 1500.0, 55, string=3),
        ]
        student = [_event(0.0, 40), _event(500.0, 45), _event(1000.0, 50), _event(1500.0, 55)]
        return notes, student

    def test_a_full_clean_take_names_the_bars_it_covered(self) -> None:
        notes, student = self._four_across_two_bars()
        report = self._run(notes, student)
        assert report.longest_clean_streak == 4
        assert report.streak_span == "Bar 1 to Bar 2"

    def test_a_run_inside_one_measure_names_one_bar(self) -> None:
        notes = [
            _note(1, 0.0, 40, string=6, tick=0),
            _note(1, 250.0, 45, string=5, tick=480),
            _note(1, 500.0, 50, string=4, tick=960),
            _note(1, 750.0, 55, string=3, tick=1440),
        ]
        student = [_event(0.0, 40), _event(250.0, 45), _event(500.0, 50), _event(750.0, 55)]
        report = self._run(notes, student)
        assert report.longest_clean_streak == 4
        assert report.streak_span == "Bar 1"

    def test_a_short_run_reports_no_span(self) -> None:
        notes, student = self._four_across_two_bars()
        student[-1] = _event(1500.0 + HIT_BAND_MS + 40.0, 55)  # dragged past the band
        report = self._run(notes, student)
        assert report.longest_clean_streak == 3
        assert report.streak_span is None

    def test_a_missed_note_breaks_the_run_in_reference_order(self) -> None:
        """Bar 3's flushed `MISSED` is emitted last but must break the run in place."""
        notes = [
            _note(1, 0.0, 40, string=6),
            _note(2, 500.0, 45, string=5),
            _note(3, 1000.0, 50, string=4),
            _note(4, 1500.0, 55, string=3),
            _note(5, 2000.0, 59, string=2),
            _note(6, 2500.0, 64, string=1),
            _note(7, 3000.0, 67, string=1),
        ]
        student = [
            _event(0.0, 40),
            _event(500.0, 45),
            # bar 3's note never played; the take resumes on bar 4
            _event(1500.0, 55),
            _event(2000.0, 59),
            _event(2500.0, 64),
            _event(3000.0, 67),
        ]
        report = self._run(notes, student)
        assert [ev.status for ev in report.worst_measures[0].events if ev.measure == 3] == ["MISSED"]
        assert report.longest_clean_streak == 4
        assert report.streak_span == "Bar 4 to Bar 7"

    def test_extra_notes_between_landed_notes_do_not_break_the_run(self) -> None:
        notes, student = self._four_across_two_bars()
        bleed = _event(750.0, 52)  # 250 ms from either neighbour: no reference to match
        report = self._run(notes, [*student[:2], bleed, *student[2:]])
        # The bleed lands inside bar 1 but carries no reference, so it sits between
        # two landed notes without interrupting them.
        assert [ev.status for ev in report.worst_measures[0].events] == [
            "HIT",
            "HIT",
            "EXTRA_NOTE",
        ]
        assert report.longest_clean_streak == 4
        assert report.streak_span == "Bar 1 to Bar 2"

    def test_early_late_wrong_pitch_and_missed_all_reset_the_run(self) -> None:
        pitches = [40, 45, 50, 55, 59, 64, 67]
        notes = [
            _note(1, 500.0 + index * 250.0, pitch, string=max(1, 6 - index))
            for index, pitch in enumerate(pitches)
        ]
        student = [
            _event(500.0, 40),  # clean
            _event(750.0, 45),  # clean
            _event(1000.0 + HIT_BAND_MS + 40.0, 50),  # LATE
            _event(1250.0, 55),  # clean
            _event(1500.0, 41),  # WRONG_PITCH
            _event(1750.0, 64),  # clean
            # bar 1's seventh note is never played
        ]
        report = self._run(notes, student)
        statuses = sorted({ev.status for ev in report.worst_measures[0].events})
        assert statuses == ["HIT", "LATE", "MISSED", "WRONG_PITCH"]
        assert report.longest_clean_streak == 2
        assert report.streak_span is None

    def test_an_unforgiven_technique_flag_costs_the_streak(self) -> None:
        notes = [
            _note(1, 0.0, 40, string=6, is_palm_mute=True),
            _note(1, 250.0, 45, string=5, is_palm_mute=True),
            _note(2, 500.0, 50, string=4),
            _note(2, 750.0, 55, string=3),
        ]
        student = [_event(0.0, 40), _event(250.0, 45), _event(500.0, 50), _event(750.0, 55)]

        strict = self._run(notes, student)
        assert strict.longest_clean_streak == 2
        assert strict.streak_span is None

        relaxed = self._run(notes, student, forgive_technique_in_clean_score=True)
        assert relaxed.longest_clean_streak == 4
        assert relaxed.streak_span == "Bar 1 to Bar 2"

    def test_an_empty_session_reports_no_streak(self) -> None:
        report = self._run([], [])
        assert report.longest_clean_streak == 0
        assert report.streak_span is None

    def test_generate_report_stays_idempotent_with_the_streak(self) -> None:
        notes, student = self._four_across_two_bars()
        evaluator = SessionEvaluator(_score(notes))
        for event in student:
            evaluator.process_event(event)
        first = evaluator.generate_report()
        second = evaluator.generate_report()
        assert first == second
        assert second.longest_clean_streak == first.longest_clean_streak == 4

    def test_streak_fields_survive_the_json_round_trip(self) -> None:
        notes, student = self._four_across_two_bars()
        report = self._run(notes, student)
        assert DiffReport.model_validate_json(report.model_dump_json()) == report
