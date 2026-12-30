"""Canonical data contracts shared by every stage of v1 and reused by v2.

Design notes:
- Musical time (`measure`, `beat`, `tick`) and wall-clock time (`start_ms`,
  `duration_ms`, `bpm`) are both stored on ``ReferenceNote`` so v2 can rescale
  tempo without re-deriving timings.
- ``StudentEvent`` is the single output contract of the transcriber: swapping
  `basic-pitch` for a real-time DSP front end in v2 must not change
  `evaluator.py` or `coach.py`.
- Models are validated but not over-constrained: audio pitch offsets and
  timing errors are legitimately negative.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

# Standard guitar tablature convention: MIDI notes span E1 (28) .. high C (108);
# the MIDI spec ceiling is 121.
MIN_MIDI_NOTE = 28
MAX_MIDI_NOTE = 121

EventStatus = Literal[
    "HIT",
    "LATE",
    "EARLY",
    "WRONG_PITCH",
    "MISSED",
    "EXTRA_NOTE",
]


class ReferenceNote(BaseModel):
    """One note/chord event from a reference tab, in both time domains."""

    model_config = ConfigDict(extra="forbid")

    event_id: str
    measure: int = Field(ge=1)
    beat: float = Field(ge=0.0)
    tick: int = Field(ge=0, description="Position within the measure at 960 PPQ.")
    start_ms: float = Field(ge=0.0)
    duration_ms: float = Field(ge=0.0)
    bpm: float = Field(gt=0.0)
    midi_note: int = Field(ge=MIN_MIDI_NOTE, le=MAX_MIDI_NOTE)
    string: int = Field(ge=1, description="Tab string number, 1 = highest pitch.")
    fret: int = Field(ge=0, description="0 = open string.")
    chord_group_id: Optional[str] = None
    is_palm_mute: bool = False
    is_bend: bool = False
    bend_semitones: float = Field(default=0.0, ge=0.0)
    is_vibrato: bool = False
    #: Songsterr `<MasterBar><Section><Text>` / Guitar Pro 5 marker title, carried
    #: forward onto every note until a new section marker appears. `None` means the
    #: file names no section, so advice falls back to the bare bar number.
    section_name: Optional[str] = None


class ReferenceScore(BaseModel):
    """Parsed reference tab for a whole song."""

    model_config = ConfigDict(extra="forbid")

    title: str
    artist: str
    default_bpm: float = Field(gt=0.0)
    time_signature: str = Field(description="e.g. '4/4', '7/8'.")
    tuning_midi: list[int] = Field(
        description="MIDI open-string pitch, lowest string first (e.g. [28, 33, 38, 43, 48, 55])."
    )
    events: list[ReferenceNote] = Field(default_factory=list)

    def note_count(self) -> int:
        return len(self.events)

    def measures(self) -> list[int]:
        """Distinct measure numbers in ascending order."""
        return sorted({event.measure for event in self.events})


class StudentEvent(BaseModel):
    """Transcribed event from the student's dry DI audio.

    Produced by `core/di_transcriber.py` and consumed by `core/evaluator.py`.
    """

    model_config = ConfigDict(extra="forbid")

    onset_ms: float = Field(ge=0.0)
    offset_ms: Optional[float] = Field(
        default=None,
        description="Note end; None when the front end reports onsets only.",
    )
    midi_note: int = Field(ge=MIN_MIDI_NOTE, le=MAX_MIDI_NOTE)
    pitch_cents_offset: float = Field(
        default=0.0, description="Signed deviation from `midi_note`, in cents."
    )
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    onset_strength: float = Field(default=0.0, ge=0.0)
    is_palm_mute_detected: bool = False


class EvaluatedEvent(BaseModel):
    """Causal verdict for one reference note against the student's playing."""

    model_config = ConfigDict(extra="forbid")

    ref_event_id: Optional[str] = None
    measure: int = Field(ge=1)
    status: EventStatus
    timing_error_ms: float = Field(
        description="Student onset minus reference onset; negative = early."
    )
    pitch_error_cents: float = Field(
        default=0.0, description="Signed pitch deviation; 0 for MISSED."
    )
    technique_flags: list[str] = Field(default_factory=list)


class SectionSummary(BaseModel):
    """Rollup of one contiguous song section, for section-level practice advice.

    A learner practises *sections*, not individual bars: a whole riff worth looping
    and a single snag at a section boundary need different drills. Every field is
    defaulted so hand-built v1/v1.5 reports stay valid.
    """

    model_config = ConfigDict(extra="forbid")

    #: Reference section name (e.g. ``"Verse 1"``). When the file names no section
    #: the rollup falls back to the bar range, e.g. ``"Bars 14–16"``.
    section_name: str
    start_measure: int = Field(ge=1)
    end_measure: int = Field(ge=1)
    #: Mean of the bars' fret-vs-rhythm gauges across the section.
    fret_accuracy_pct: float = Field(default=100.0, ge=0.0, le=100.0)
    rhythm_accuracy_pct: float = Field(default=100.0, ge=0.0, le=100.0)
    #: Mean trouble score of the bars in the section (0.0 = dead-on, 100 = never played).
    mean_severity: float = Field(default=0.0, ge=0.0)
    #: `CLEAN` = every bar inside the win threshold; `TRANSITION_SNAG` = only the
    #: first or last bar of a 3+ bar section struggles, so the join is the problem;
    #: `WHOLE_SECTION` = trouble spread across the section, worth looping whole.
    trouble_pattern: Literal["CLEAN", "TRANSITION_SNAG", "WHOLE_SECTION"] = "CLEAN"


class MeasureSummary(BaseModel):
    """Per-measure aggregation of evaluated events."""

    model_config = ConfigDict(extra="forbid")

    measure: int = Field(ge=1)
    accuracy_pct: float = Field(ge=0.0, le=100.0)
    #: Share of judged notes whose pitch/bend target was right, ignoring timing.
    #: Splitting fret from rhythm is what removes the binary 0% cliff: hitting the
    #: right notes slightly late still reads as "notes correct, pulse late".
    fret_accuracy_pct: float = Field(default=100.0, ge=0.0, le=100.0)
    #: Share of judged notes landing inside the session's clean timing band.
    rhythm_accuracy_pct: float = Field(default=100.0, ge=0.0, le=100.0)
    #: Continuous trouble score for the bar (0.0 = dead-on, 100.0 = never played).
    #: The progressive worst-measure sweep ranks bars on this, not on accuracy.
    mean_severity: float = Field(default=0.0, ge=0.0)
    mean_timing_error_ms: float
    std_timing_error_ms: float = Field(ge=0.0)
    events: list[EvaluatedEvent] = Field(default_factory=list)
    #: Section the bar belongs to, from the reference's `section_name`.
    section_name: Optional[str] = None
    #: Plain-English description of *what* went wrong in this bar: the exact note,
    #: chord shape or phrase, its string/fret, and the beat position it landed on
    #: (e.g. `"the 5th-fret D5 power chord on the A/D strings, on beat 1 — dropped
    #: the D string"`). `None` when the bar carries no trouble or the reference has
    #: no shapes to name (an audio-derived reference).
    focus_callout: Optional[str] = None


class DiffReport(BaseModel):
    """Session-level report handed to the coach stage (and to the CLI)."""

    model_config = ConfigDict(extra="forbid")

    song_title: str
    tempo_scale: float = Field(default=1.0, gt=0.0)
    overall_accuracy_pct: float = Field(ge=0.0, le=100.0)
    mean_timing_drift_ms: float
    timing_jitter_ms: float = Field(ge=0.0)
    palm_mute_accuracy_pct: float = Field(ge=0.0, le=100.0)
    bend_accuracy_pct: float = Field(ge=0.0, le=100.0)
    worst_measures: list[MeasureSummary] = Field(default_factory=list)
    #: Cleanest measures, surfaced as positive reinforcement alongside the
    #: problems. Defaulted so existing instantiations stay valid.
    best_measures: list[MeasureSummary] = Field(default_factory=list)
    #: Song-wide fret-vs-rhythm split, mirroring `MeasureSummary`.
    fret_accuracy_pct: float = Field(default=100.0, ge=0.0, le=100.0)
    rhythm_accuracy_pct: float = Field(default=100.0, ge=0.0, le=100.0)
    #: Tightest timing window (ms) at which the player still held >= 80% of the
    #: judged notes inside it — "how big a pocket this take actually needs".
    effective_pocket_ms: float = Field(default=85.0, ge=0.0)
    #: Set when every judged note sits consistently ~1 semitone off pitch.
    tuning_alert: Optional[str] = None
    #: Cross-bar recurring patterns (rushing into chord changes, flat bends,
    #: unmuted string bleed), phrased for a learner rather than as verdict codes.
    detected_habits: list[str] = Field(default_factory=list)
    #: 6-line ASCII tab snippet per focus bar, with a `^` pointer under the
    #: trouble note. Keys are measure numbers.
    tab_snippets: dict[int, str] = Field(default_factory=dict)
    #: Contiguous section rollups in song order, so the coach can say "loop Verse 1
    #: (bars 13–20)" or "just practise the join into the chorus". Defaulted so every
    #: existing `DiffReport(...)` instantiation stays valid.
    section_summaries: list[SectionSummary] = Field(default_factory=list)
    #: Longest run of reference notes played back-to-back that the session scored as
    #: clean, in playback order. Extra notes the tab does not contain sit outside the
    #: reference timeline and never break the run; a missed, wrong-pitch, early or
    #: late note (or an un-forgiven technique flag) does. Defaulted so every existing
    #: `DiffReport(...)` instantiation stays valid.
    longest_clean_streak: int = Field(default=0, ge=0)
    #: Bar range covering that run, e.g. `"Bar 13 to Bar 16"`, or `"Bar 13"` when it
    #: sits inside one measure. `None` when the run is too short to name a span.
    streak_span: Optional[str] = None
