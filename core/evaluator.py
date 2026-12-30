"""Stage 3: causally diff a student's `StudentEvent` stream against a reference tab.

`SessionEvaluator` is a **stateful streaming engine**, not a batch diff. Each
`process_event` call sees only reference notes that are already reachable from
the current onset (never a future note beyond `+hit_window_ms`), so the same
class can drive the v1 offline run and a v2 real-time WebSocket feed without
changing its contract.

Pipeline
--------

1. **Count-in alignment.** `align_count_in(first_onset_ms)` stores a single
   global offset so DAW recording silence (count-in, tuning noise, a late
   first pick) lands on measure 1: `start_offset_ms = first_onset_ms -
   first_ref.start_ms / tempo_scale`. Every student onset is then compared in
   song time as `onset_ms - start_offset_ms`.
2. **Matching.** The nearest *unmatched* reference note within
   `+/-hit_window_ms` of the adjusted onset is consumed (ties resolved by
   pitch, then by reference order), so chords and fast alternate picking —
   several `StudentEvent`s sharing one onset — map onto several reference notes
   instead of colliding onto the first one.
3. **Verdicts.** Timing bands give `EARLY` / `LATE` / `HIT`; a pitch mismatch
   that an active bend does not explain gives `WRONG_PITCH`; bends outside the
   tolerance get `UNDER_BENT` / `OVER_BENT` technique flags; a reference palm
   mute the student did not mute gets `MISSING_PALM_MUTE`.
4. **Misses.** `flush_missed_until(current_song_ms)` marks reference notes
   older than `current_song_ms - hit_window_ms` as `MISSED`. `generate_report`
   closes the session by marking everything still unmatched.
5. **Rescue pairing (v1.7, terminal only).** After the terminal flush and before
   any metric is computed, `generate_report` re-pairs leftover `MISSED` notes with
   leftover `EXTRA_NOTE` events: a rigid phrase shift, a single late/early note, or
   a power chord whose 5th the transcriber tracked instead of the root. This is a
   deterministic post-pass on the closed session, so `process_event` stays strictly
   causal and never looks ahead.

Assumptions (documented, not guessed silently)
---------------------------------------------

* Reference events arrive in playback order with globally non-decreasing
  `start_ms` (Stage 1 guarantees this); the evaluator sorts defensively anyway.
* `tempo_scale` multiplies reference *timing* only (`start_ms / tempo_scale`).
  Musical fields (`tick`, `beat`, `measure`) are never rescaled, per the
  Stage 0/1 integration notes.
* `pitch_cents_offset` is the transcriber's peak deviation from the reported
  `midi_note` (Stage 2), so the student's deviation from the reference is
  `(event.midi_note - ref.midi_note) * 100 + event.pitch_cents_offset`.
* A bend reference tolerates any pitch difference on the base note: the bend
  explains it. Magnitude errors are reported as technique flags rather than
  `WRONG_PITCH`, exactly as specified.
* Timing bands use inclusive boundaries on `HIT` (`-hit_band_ms..+hit_band_ms`) so a
  note measured at exactly the band edge is not classified as rushing or dragging.
  The band is per session (the difficulty tier), not a module constant: `cli.py`
  passes `165 / 95 / 55 ms` for relaxed / normal / strict.
* `offset_ms=None` means "still ringing" (v2 live front end); sustain is never
  inferred from it, so a `None` offset is treated as onset-only, not a
  zero-length note. It is *not* treated as "too short to mute", so a mute
  penalty still applies when the front end reports onset-only events.
* `MISSING_PALM_MUTE` requires a reference mute, a negative acoustic detection,
  and a sustain of at least `PALM_MUTE_MIN_SUSTAIN_MS` (Stage 2 measures the
  decay over the first 60 ms and never flags shorter notes), so fast muted 16th
  chugs are not penalised as false negatives.
* Percentages are computed, not stored. Empty sessions (0 reference notes, 0
  played notes, 0 bends, 0 palm mutes) return `0.0` for drift/jitter counts and
  `100.0` for vacuous technique accuracies, never `ZeroDivisionError`.
* Two scoring switches decide what a verdict *costs*, never what it is:
  `forgive_technique_in_clean_score` lets a `HIT` count toward accuracy while its
  `OVER_BENT`/`UNDER_BENT`/`MISSING_PALM_MUTE` flag stays on the event and in
  `detected_habits`, and `chord_partial_credit` drops a chord group's remaining
  `MISSED` notes from the accuracy denominator once `chord_partial_min_hits` of
  that group landed. `allow_octave_equivalence` additionally accepts a note
  played exactly one octave from the reference pitch as a pitch match rather than
  `WRONG_PITCH`. All three default to off, so `--strict` and every existing caller
  grade exactly as before.
"""

from __future__ import annotations

import bisect
import math
from typing import Callable, Iterable, Literal, Optional, Sequence

from core.schemas import (
    DiffReport,
    EvaluatedEvent,
    MeasureSummary,
    ReferenceNote,
    ReferenceScore,
    SectionSummary,
    StudentEvent,
)

#: Default timing band: `timing_error_ms` in [-hit_band_ms, +hit_band_ms] is a HIT.
#: This is the engine's conservative fallback (fixtures, tests, a v2 live feed that
#: names no tier); `cli.py`'s `normal` tier is deliberately a little wider, at 95 ms.
#: Live BOSS ME-80 calibration showed `basic-pitch` reports pitch on an 11.6 ms
#: contour grid and rings a few frames around each onset, adding ~15-20 ms of
#: measurement jitter on top of human timing, so any usable band sits above that
#: floor; `strict` (55 ms) is the tightest setting the transcriber can honestly
#: support, and anything narrower is measuring the grid rather than the player.
HIT_BAND_MS: float = 85.0
#: Default tolerance between the student's bend deviation and the reference bend
#: target. Engine fallback; `cli.py`'s tier table sets the three live values.
BEND_TOLERANCE_CENTS: float = 40.0
#: Default onset distance for a match. Engine fallback; must be at least
#: `HIT_BAND_MS`, since a band wider than the window could never be reached.
DEFAULT_HIT_WINDOW_MS: float = 160.0
#: Maximum number of measures surfaced as `worst_measures`. v1.5 cut this from 5
#: to 3: a learner can work on three focus bars in a 10-minute drill, and the
#: report's "Top 3 Focus Spots" section is built around exactly that number.
WORST_MEASURE_LIMIT: int = 3
#: Maximum number of measures surfaced as `best_measures`. The coaching report
#: names the cleanest bars as well as the problem ones, so a take that played
#: something well gets told about it.
BEST_MEASURE_LIMIT: int = 3
#: Candidates this close to the nearest one are treated as simultaneous, so
#: pitch (not distance) decides the match: chords share one student onset but
#: occupy several reference notes, and the transcriber may split a chord across
#: a couple of contour frames (~11.6 ms each).
CHORD_TIE_MS: float = 30.0
#: Landed `HIT`s a chord group needs before its remaining `MISSED` notes stop
#: costing accuracy (`chord_partial_credit`). Two of a 3-string power chord is the
#: live BOSS ME-80 case: `basic-pitch` loses the fretted octave string on dry DI,
#: so the third note is a transcription gap rather than a note never played.
#: `cli.py` lowers this to `1` on `--relaxed`, where the Songsterr Iron Man lead
#: track stores 2-note `root + 5th` groups and the transcriber frequently reports
#: only one pitch of the strum.
CHORD_PARTIAL_MIN_HITS: int = 2
#: Pitch interval `--relaxed` accepts as the same note played an octave apart. On a
#: dry DI low E/A power chord `basic-pitch` often locks onto the octave harmonic of
#: the fundamental, which is the right pitch class with the wrong voicing; calling it
#: `WRONG_PITCH` punishes a first-pass learner for a transcription artefact.
OCTAVE_EQUIVALENCE_SEMITONES: int = 12

# ---------------------------------------------------------------------------
# Continuous note severity (v1.5)
# ---------------------------------------------------------------------------
#: Where the progressive worst-measure sweep starts: a tolerance so loose that
#: almost nothing fails, walked down until `WORST_MEASURE_LIMIT` bars qualify.
SEVERITY_TOLERANCE_MAX: float = 80.0
#: Where the sweep stops. Below this a bar is genuinely clean, not merely the
#: weakest of a near-perfect take.
SEVERITY_TOLERANCE_MIN: float = 5.0
#: Step the sweep walks down per iteration.
SEVERITY_TOLERANCE_STEP: float = 2.5

#: Severity of a reference note the student never played — the heaviest verdict.
SEVERITY_MISSED: float = 100.0
#: Base severity of a note played at the wrong pitch; timing adds on top.
SEVERITY_WRONG_PITCH: float = 80.0
#: Severity of a note the tab does not contain (string bleed, stray pick).
SEVERITY_EXTRA_NOTE: float = 40.0
#: Timing severity of a note sitting exactly on the clean band edge.
SEVERITY_BAND_EDGE: float = 30.0
#: Timing severity added per ms beyond the clean band.
SEVERITY_MS_OUTSIDE_BAND: float = 1.0
#: Ceiling on the timing contribution, so a late note never outweighs a miss.
SEVERITY_TIMING_CEILING: float = 70.0
#: Pitch severity of a note sitting exactly on the bend/detune tolerance.
SEVERITY_PITCH_AT_TOLERANCE: float = 25.0
#: Pitch severity added per cent beyond the tolerance.
SEVERITY_CENTS_OUTSIDE_TOLERANCE: float = 0.2
#: Ceiling on the pitch contribution, below `SEVERITY_WRONG_PITCH`.
SEVERITY_PITCH_CEILING: float = 60.0
#: Severity added per technique failure flag (`UNDER_BENT`, `OVER_BENT`,
#: `MISSING_PALM_MUTE`).
SEVERITY_TECHNIQUE_FLAG: float = 20.0

#: Accuracy share required at a candidate pocket window.
POCKET_ACCURACY_PCT: float = 80.0

#: Pre-flight tuning detection: a uniform shift of roughly one semitone across
#: the take. The mean must land within this many cents of +/-100 to count.
TUNING_BIAS_CENTS: float = 100.0
TUNING_BIAS_TOLERANCE_CENTS: float = 25.0
#: Maximum spread of the biased errors; a ragged pitch is a fretting problem,
#: not an out-of-tune guitar.
TUNING_CONSISTENCY_CENTS: float = 35.0
#: Fewer judged notes than this cannot establish a song-wide bias.
TUNING_MIN_NOTES: int = 3
#: A habit is *cross-bar*: it must recur in at least this many measures.
HABIT_MIN_MEASURES: int = 2
#: Habits surfaced per take, most frequent first.
HABIT_LIMIT: int = 4
#: A bar only counts as a *win* when its trouble score is at or below this, i.e. its
#: notes are roughly inside the clean band with the right pitch and no technique
#: failure. Without the cap a rough take would present its least-bad bars as praise.
BEST_WIN_MAX_SEVERITY: float = SEVERITY_BAND_EDGE
#: Accuracy a bar must reach before it can be presented as a win. Severity alone is
#: not enough: a bar of palm-muted chugs played open lands at ~28 trouble but 0.0%
#: accurate, and the coach would praise it as a clean bar. The floor is deliberately
#: above half so a bar that only half landed is never called a win.
BEST_WIN_MIN_ACCURACY_PCT: float = 50.0

#: ASCII tab rows, tab string numbering 1..6 (1 = highest pitch).
TAB_STRING_LABELS: tuple[str, ...] = ("e", "B", "G", "D", "A", "E")
#: Width of one beat slot in an ASCII tab snippet.
TAB_SLOT_WIDTH: int = 6

# ---------------------------------------------------------------------------
# Section-level rollups (v1.6)
# ---------------------------------------------------------------------------
#: Pulses per quarter note. `ReferenceNote.tick` is within-measure at 960 PPQ
#: (Stage 1/5), so beat maths derives from it and never rescales with `tempo_scale`.
PPQ: int = 960
#: Trouble score above which a bar counts as *struggling* inside a section rollup.
#: Deliberately above `BEST_WIN_MAX_SEVERITY`: a bar between the two is neither a
#: win nor trouble, so it can sit in a section's middle without making a snag.
SECTION_TROUBLE_SEVERITY: float = 35.0
#: Bars a section needs before boundary-only trouble can read as a transition snag.
#: Two bars cannot tell "the join went wrong" from "the whole riff went wrong".
SECTION_SNAG_MIN_BARS: int = 3
#: Trouble score above which a note joins the multi-column `^` span in a tab snippet.
#: Below it the note is inside the clean band and the pointer stays on one column.
SPAN_MIN_SEVERITY: float = SEVERITY_TOLERANCE_MIN
#: Notes on one string, on consecutive beat slots, before the trouble is narrated as
#: a run/phrase rather than as one note.
PHRASE_MIN_NOTES: int = 3

# ---------------------------------------------------------------------------
# Post-pass rescue pairing (v1.7)
# ---------------------------------------------------------------------------
#: Distance a leftover `EXTRA_NOTE` may sit from a flushed `MISSED` note when a whole
#: phrase is slid as a rigid block. Live `basic-pitch` takes show a riff entered late
#: leaving *both* a miss and an extra for the same note, so the rescue deliberately
#: reaches past the causal match window — which is only legal after the session closes.
PHRASE_SHIFT_RESCUE_WINDOW_MS: float = 600.0
#: Extra notes this close together are read as one phrase rather than several strays.
#: A 16th run at tab tempo is far tighter than this; it only needs to stop an unmuted
#: open string from joining a riff entry.
PHRASE_CLUSTER_GAP_MS: float = 350.0
#: Notes a candidate phrase must lock onto before a rigid shift is trusted. One note
#: shifted by hundreds of ms is a stray, a run shifted together is a late entry.
PHRASE_MIN_RESCUE_NOTES: int = 2
#: Relative spacing a phrase slot must hold against its reference slot once the block
#: is slid. Loose enough for the ~11.6 ms contour grid plus human unevenness, tight
#: enough that a differently-shaped run cannot claim the same offset.
PHRASE_RELATIVE_SPACING_MS: float = 60.0
#: Distance for a lone leftover extra to be re-paired with a lone flushed miss.
SINGLE_NOTE_RESCUE_WINDOW_MS: float = 500.0
#: Semitones above a chord root that a dry DI power chord tends to report. Rock and
#: metal chugs are `root + 5th`, and `basic-pitch` often locks onto the 5th alone,
#: leaving the tab's root `MISSED` and the 5th `EXTRA_NOTE` — double-penalised.
CHORD_FIFTH_RESCUE_SEMITONES: int = 7
#: Pitch error a rescued chord 5th carries when the session grants neither octave
#: equivalence nor partial-chord credit: the interval is real, so it stays visible.
CHORD_FIFTH_PITCH_ERROR_CENTS: float = 700.0
#: An extra re-striking a note already judged in the same bar within this window is a
#: double pick or a vibrato re-trigger, not string bleed.
RETRIGGER_WINDOW_MS: float = 160.0
#: Notes a clean run must hold before the report names the bar range it covers. Four
#: notes is a phrase, not a coincidence: below that the streak is a number with no
#: musical span worth quoting to the player.
CLEAN_STREAK_SPAN_MIN_NOTES: int = 4

#: Sharpen names by MIDI pitch class; octave-free on purpose, since the fret and
#: string in the callout already identify the note.
_PITCH_CLASS_NAMES: tuple[str, ...] = (
    "C",
    "C#",
    "D",
    "D#",
    "E",
    "F",
    "F#",
    "G",
    "G#",
    "A",
    "A#",
    "B",
)

#: Flag appended when a reference palm mute was played without audible muting.
MISSING_PALM_MUTE_FLAG: str = "MISSING_PALM_MUTE"
#: Flags appended when a reference bend lands outside `BEND_TOLERANCE_CENTS`.
UNDER_BENT_FLAG: str = "UNDER_BENT"
OVER_BENT_FLAG: str = "OVER_BENT"

#: Stage 2 only measures palm-mute decay over the first 60 ms after the onset, so
#: a note sustaining less than this can never report `is_palm_mute_detected=True`
#: even when the player is muting. Flagging such notes would penalise fast 16th
#: chugs (120 BPM -> 75 ms, 200 BPM -> 60 ms, 240 BPM -> 50 ms) as false negatives.
PALM_MUTE_MIN_SUSTAIN_MS: float = 60.0

#: Technique flags that make a timing HIT inaccurate even when the note matched.
_TECHNIQUE_FAILURE_FLAGS: frozenset[str] = frozenset(
    {MISSING_PALM_MUTE_FLAG, UNDER_BENT_FLAG, OVER_BENT_FLAG}
)


class SessionEvaluator:
    """Stateful, strictly causal reference-vs-student event matcher.

    Args:
        reference: Parsed reference score; `events` are the notes to match.
        tempo_scale: Student tempo relative to the tab tempo. `2.0` means the
            student played twice as fast, so every reference onset is halved
            (`start_ms / tempo_scale`); `0.5` means half the tab tempo.
        hit_window_ms: Maximum onset distance for a match, in song time. Must be
            positive and at least `hit_band_ms`, since a band wider than the
            window could never be judged; the Stage 2 note that DI onset accuracy
            is about +/-15 ms means any band under that measures quantization.
        hit_band_ms: Timing band for `HIT` vs `EARLY`/`LATE`. Defaults to
            :data:`HIT_BAND_MS` (the `normal` tier); `cli.py` passes the tier
            values so `--relaxed` and `--strict` share this engine unchanged.
        bend_tolerance_cents: Bend magnitude tolerance for `UNDER_BENT`/
            `OVER_BENT`. Defaults to :data:`BEND_TOLERANCE_CENTS`.
        forgive_technique_in_clean_score: Count a `HIT` toward
            `overall_accuracy_pct` and a measure's `accuracy_pct` even when it
            carries `OVER_BENT`, `UNDER_BENT` or `MISSING_PALM_MUTE`. The flags
            are still recorded on the verdict and still surfaced in
            `detected_habits`, `bend_accuracy_pct` and `palm_mute_accuracy_pct`,
            so the coach keeps naming the technique while the score stops
            punishing it. Defaults to `False` (`--strict`).
        chord_partial_credit: Exclude the remaining `MISSED` notes of a
            `chord_group_id` from the accuracy denominator once
            `chord_partial_min_hits` notes in that group scored `HIT`. A 3-string
            power chord whose octave string the transcriber dropped reads as a
            played chord rather than two hits plus a miss. Defaults to `False`.
        chord_partial_min_hits: How many landed `HIT`s a chord group needs to earn
            that credit. Must be >= 1; defaults to :data:`CHORD_PARTIAL_MIN_HITS`
            (2), which `--normal` and `--strict` use. `--relaxed` passes 1 because a
            strummed 2-note `root + 5th` group often transcribes as a single pitch.
        allow_octave_equivalence: Treat a student note exactly
            :data:`OCTAVE_EQUIVALENCE_SEMITONES` semitones from the reference pitch
            as a pitch match instead of `WRONG_PITCH`. The raw deviation is still
            recorded in `pitch_error_cents`, so severity and drift stay honest; only
            the verdict and the accuracy cost change. Defaults to `False`.
    """

    def __init__(
        self,
        reference: ReferenceScore,
        tempo_scale: float = 1.0,
        hit_window_ms: float = DEFAULT_HIT_WINDOW_MS,
        hit_band_ms: float = HIT_BAND_MS,
        bend_tolerance_cents: float = BEND_TOLERANCE_CENTS,
        forgive_technique_in_clean_score: bool = False,
        chord_partial_credit: bool = False,
        chord_partial_min_hits: int = CHORD_PARTIAL_MIN_HITS,
        allow_octave_equivalence: bool = False,
    ) -> None:
        if tempo_scale <= 0.0:
            raise ValueError(f"tempo_scale must be > 0, got {tempo_scale}")
        if hit_window_ms <= 0.0:
            raise ValueError(f"hit_window_ms must be > 0, got {hit_window_ms}")
        if hit_band_ms <= 0.0:
            raise ValueError(f"hit_band_ms must be > 0, got {hit_band_ms}")
        if hit_band_ms > hit_window_ms:
            raise ValueError(
                f"hit_band_ms must be <= hit_window_ms ({hit_window_ms}), got {hit_band_ms}"
            )
        if bend_tolerance_cents <= 0.0:
            raise ValueError(
                f"bend_tolerance_cents must be > 0, got {bend_tolerance_cents}"
            )
        if chord_partial_min_hits < 1:
            raise ValueError(
                f"chord_partial_min_hits must be >= 1, got {chord_partial_min_hits}"
            )

        self.reference = reference
        self.tempo_scale = tempo_scale
        self.hit_window_ms = hit_window_ms
        self.hit_band_ms = hit_band_ms
        self.bend_tolerance_cents = bend_tolerance_cents
        self.forgive_technique_in_clean_score = forgive_technique_in_clean_score
        self.chord_partial_credit = chord_partial_credit
        self.chord_partial_min_hits = chord_partial_min_hits
        self.allow_octave_equivalence = allow_octave_equivalence

        self._refs: list[ReferenceNote] = list(reference.events)
        self._scaled_start: list[float] = [
            ref.start_ms / tempo_scale for ref in self._refs
        ]
        # Reference notes are searched by onset time, so keep a sorted view of
        # the indices; ties keep the original order for deterministic matching.
        self._order: list[int] = sorted(
            range(len(self._refs)), key=lambda i: (self._scaled_start[i], i)
        )
        self._sorted_starts: list[float] = [self._scaled_start[i] for i in self._order]
        self._matched: list[bool] = [False] * len(self._refs)
        # `event_id` is unique within a score (Stage 1), so report aggregation
        # can look reference notes up instead of rescanning the list per verdict.
        self._refs_by_id: dict[str, ReferenceNote] = {
            ref.event_id: ref for ref in self._refs
        }
        # Rescue pairing needs the reference's *scaled* onset and its index in the
        # private arrays, so keep the id→index join next to the id→note join.
        self._ref_index_by_id: dict[str, int] = {
            ref.event_id: index for index, ref in enumerate(self._refs)
        }
        # Per-measure reference data: section names for the coaching report and
        # the note shapes the ASCII tab snippets are drawn from.
        self._notes_by_measure: dict[int, list[ReferenceNote]] = {}
        self._section_by_measure: dict[int, str] = {}
        for ref in self._refs:
            self._notes_by_measure.setdefault(ref.measure, []).append(ref)
            if ref.section_name and ref.measure not in self._section_by_measure:
                self._section_by_measure[ref.measure] = ref.section_name

        self._evaluated: list[EvaluatedEvent] = []
        # The student note behind each verdict, in song time. `EvaluatedEvent` stores
        # no pitch or onset, so the v1.7 rescue pairing and the extra-note
        # classification read this parallel log rather than gaining schema fields.
        # `None` marks a flushed `MISSED` verdict, which has no student note behind it.
        self._verdict_sources: list[Optional[tuple[float, StudentEvent]]] = []
        self._start_offset_ms: float = 0.0
        self._last_song_ms: float = 0.0

    @property
    def start_offset_ms(self) -> float:
        """Global count-in offset subtracted from raw student onsets."""
        return self._start_offset_ms

    @property
    def evaluated_events(self) -> list[EvaluatedEvent]:
        """Verdicts emitted so far, in emission order."""
        return list(self._evaluated)

    @property
    def last_song_ms(self) -> float:
        """Song time of the most recent event or flush.

        Exposed so a live v2 feed can show progress and drive the UI clock
        without re-deriving the offset; it is never used to judge an event.
        """
        return self._last_song_ms

    def song_time_ms(self, onset_ms: float) -> float:
        """Map a raw recording onset into reference song time."""
        return onset_ms - self._start_offset_ms

    def align_count_in(self, first_onset_ms: float) -> float:
        """Align the recording's first audible onset with measure 1.

        Returns the stored offset. Silence before the first pick (count-in,
        interface noise) therefore does not shift every later note, and the
        offset is applied to all subsequent events. Calling it again re-aligns
        the session (last call wins), which is useful when a warm-up take is
        discarded.
        """
        if self._refs:
            first = min(self._sorted_starts)
            self._start_offset_ms = first_onset_ms - first
        else:
            # Nothing to align to: keep song time equal to recording time so
            # every student event is reported as EXTRA_NOTE rather than matched.
            self._start_offset_ms = 0.0
        return self._start_offset_ms

    def align_to_offset(self, offset_ms: float) -> float:
        """Set the recording→song offset directly, bypassing the first-note rule.

        `align_count_in` assumes the chosen onset is measure 1's first note. When
        the CLI has already derived an offset by cross-correlating the student's
        pitch pattern against the reference (`cli._find_best_anchor_offset`), that
        offset *is* the alignment and must not be recomputed from one onset. Same
        last-call-wins semantics as `align_count_in`.
        """
        self._start_offset_ms = float(offset_ms)
        return self._start_offset_ms

    def process_event(self, event: StudentEvent) -> EvaluatedEvent:
        """Match one student onset against the nearest unmatched reference note.

        Only reference notes whose onset is within `+/-hit_window_ms` of this
        event are considered, so the decision never depends on later events.
        """
        song_ms = self.song_time_ms(event.onset_ms)
        self._last_song_ms = max(self._last_song_ms, song_ms)

        ref_index = self._nearest_unmatched(song_ms, event)
        if ref_index is None:
            verdict = EvaluatedEvent(
                ref_event_id=None,
                measure=self._measure_at_song_ms(song_ms),
                status="EXTRA_NOTE",
                timing_error_ms=0.0,
                pitch_error_cents=0.0,
                technique_flags=[],
            )
            self._evaluated.append(verdict)
            self._verdict_sources.append((song_ms, event))
            return verdict

        ref = self._refs[ref_index]
        self._matched[ref_index] = True

        timing_error_ms = song_ms - self._scaled_start[ref_index]
        expected_cents = ref.bend_semitones * 100.0
        pitch_error_cents = (
            (event.midi_note - ref.midi_note) * 100.0 + event.pitch_cents_offset
        ) - expected_cents

        if timing_error_ms < -self.hit_band_ms:
            status: str = "EARLY"
        elif timing_error_ms > self.hit_band_ms:
            status = "LATE"
        else:
            status = "HIT"

        technique_flags: list[str] = []
        if ref.is_bend:
            # A bend explains any base-pitch difference; magnitude is judged separately.
            if pitch_error_cents < -self.bend_tolerance_cents:
                technique_flags.append(UNDER_BENT_FLAG)
            elif pitch_error_cents > self.bend_tolerance_cents:
                technique_flags.append(OVER_BENT_FLAG)
        elif not self._pitch_matches(ref, event):
            status = "WRONG_PITCH"

        if self._palm_mute_missing(ref, event):
            technique_flags.append(MISSING_PALM_MUTE_FLAG)

        verdict = EvaluatedEvent(
            ref_event_id=ref.event_id,
            measure=ref.measure,
            status=status,  # type: ignore[arg-type]
            timing_error_ms=timing_error_ms,
            pitch_error_cents=pitch_error_cents,
            technique_flags=technique_flags,
        )
        self._evaluated.append(verdict)
        self._verdict_sources.append((song_ms, event))
        return verdict

    def flush_missed_until(self, current_song_ms: float) -> list[EvaluatedEvent]:
        """Mark reference notes older than `current_song_ms - hit_window_ms` MISSED.

        The window keeps a note eligible for a late student hit until it is
        provably too far away. Emitted verdicts are appended to the session log
        and never re-emitted, so repeated flushes are idempotent.
        """
        self._last_song_ms = max(self._last_song_ms, current_song_ms)
        return self._flush_older_than(current_song_ms - self.hit_window_ms)

    def generate_report(self) -> DiffReport:
        """Close the session and aggregate the diff into a `DiffReport`.

        Any reference note still unmatched after the last processed event is
        reported as `MISSED`, so a report never silently drops unplayed notes.
        """
        self._flush_older_than(math.inf)
        # v1.7: re-pair leftover misses with leftover extras before any metric is
        # derived, so a late riff entry or a dry-DI power chord's 5th stops counting
        # as both a missed note and an extra note.
        self._rescue_unmatched_pairs()

        ref_total = len(self._refs)
        judged = [ev for ev in self._evaluated if _is_judged(ev)]
        timings = [ev.timing_error_ms for ev in judged]

        # Chord notes forgiven by `chord_partial_credit` leave the denominator: they
        # were never counted as hits, so dropping them is what turns a 2-of-3 power
        # chord into 100% instead of 66.7%.
        forgiven = self._forgiven_chord_misses()
        graded_total = ref_total - len(forgiven)

        accurate = sum(1 for ev in judged if self._counts_as_clean(ev))

        bend_refs = [ev for ev in judged if self._is_bend_ref(ev.ref_event_id)]
        bend_ok = sum(
            1
            for ev in bend_refs
            if not (UNDER_BENT_FLAG in ev.technique_flags or OVER_BENT_FLAG in ev.technique_flags)
        )
        mute_refs = [ev for ev in judged if self._is_palm_mute_ref(ev.ref_event_id)]
        mute_ok = sum(1 for ev in mute_refs if MISSING_PALM_MUTE_FLAG not in ev.technique_flags)

        summaries = self._measure_summaries(forgiven)
        # `worst` first: the best block excludes exactly the bars it named,
        # including any added by the fallback slot-filling, so the two blocks are
        # strictly disjoint and a bar is never both praised and criticised.
        # Each focus bar also carries a plain-English callout naming the exact note,
        # chord or phrase and the beat it landed on; copies keep the shared summary
        # objects untouched, so `generate_report()` stays idempotent.
        worst = [
            summary.model_copy(
                update={"focus_callout": self._describe_measure_trouble(summary)}
            )
            for summary in _worst_summaries(summaries, WORST_MEASURE_LIMIT)
        ]
        best = _best_summaries(summaries, {summary.measure for summary in worst})

        # v1.8: the longest run of notes that all landed, derived from the repaired
        # verdict list so a late entry rescued above does not leave a hole in it.
        longest_clean_streak, streak_span = self._longest_clean_streak()

        return DiffReport(
            song_title=self.reference.title,
            tempo_scale=self.tempo_scale,
            overall_accuracy_pct=(_pct(accurate, graded_total) if graded_total else 0.0),
            mean_timing_drift_ms=_mean(timings),
            timing_jitter_ms=_std(timings),
            palm_mute_accuracy_pct=_pct(mute_ok, len(mute_refs)) if mute_refs else 100.0,
            bend_accuracy_pct=_pct(bend_ok, len(bend_refs)) if bend_refs else 100.0,
            fret_accuracy_pct=_pct(
                sum(1 for ev in judged if _pitch_is_right(ev)), len(judged)
            ),
            rhythm_accuracy_pct=_pct(
                sum(1 for ev in judged if abs(ev.timing_error_ms) <= self.hit_band_ms),
                len(judged),
            ),
            effective_pocket_ms=_effective_pocket_ms(
                timings, self.hit_band_ms, POCKET_ACCURACY_PCT
            ),
            tuning_alert=self._tuning_alert(judged),
            detected_habits=self._detected_habits(judged),
            worst_measures=worst,
            best_measures=best,
            tab_snippets={
                summary.measure: self._snippet_for(summary) for summary in worst
            },
            section_summaries=_section_summaries(summaries),
            longest_clean_streak=longest_clean_streak,
            streak_span=streak_span,
        )

    def _snippet_for(self, summary: MeasureSummary) -> str:
        """ASCII tab for one focus bar, with `^` spanning every elevated-trouble slot.

        The single highest-severity note still gets a pointer on its own column when
        it is the only trouble in the bar; several troubled slots draw one contiguous
        span, which is what a missed run or a rushed phrase actually looks like.
        """
        primary = _trouble_note(
            summary, self._refs_by_id, self.hit_band_ms, self.bend_tolerance_cents
        )
        return render_measure_tab_snippet(
            self._notes_by_measure.get(summary.measure, []),
            primary,
            trouble_notes=_trouble_span(
                summary,
                self._refs_by_id,
                self.hit_band_ms,
                self.bend_tolerance_cents,
                primary=primary,
            ),
        )

    # ---------------------------------------------------------------- internals

    def _nearest_unmatched(
        self, song_ms: float, event: StudentEvent
    ) -> Optional[int]:
        """Unmatched reference note closest to `song_ms` within the hit window.

        Distance decides first, so a note never steals a reference onset that
        belongs to a different beat. Candidates that are near-tied in distance
        (`<= CHORD_TIE_MS` apart from the closest one) are then ranked by pitch,
        which is what a chord needs: the transcriber reports one onset for a
        chord, while the reference stores one note per string at that onset.
        """
        low = bisect.bisect_left(self._sorted_starts, song_ms - self.hit_window_ms)
        high = bisect.bisect_right(self._sorted_starts, song_ms + self.hit_window_ms)
        candidates = [
            (index, abs(song_ms - self._scaled_start[index]))
            for index in (self._order[slot] for slot in range(low, high))
            if not self._matched[index]
        ]
        if not candidates:
            return None
        closest = min(distance for _, distance in candidates)
        return min(
            candidates,
            key=lambda pair: (
                0
                if pair[1] <= closest + CHORD_TIE_MS
                and self._pitch_matches(self._refs[pair[0]], event)
                else 1,
                pair[1],
                pair[0],
            ),
        )[0]

    def _pitch_matches(self, ref: ReferenceNote, event: StudentEvent) -> bool:
        """Whether a candidate note plausibly carries the reference pitch.

        A bend reference always counts as a match: the bend explains a base
        pitch difference, and its magnitude is judged separately by
        `BEND_TOLERANCE_CENTS`. With `allow_octave_equivalence` the same pitch
        class an octave up or down also counts, because a dry DI power chord can
        make `basic-pitch` lock onto the octave harmonic of the root — a voicing
        artefact, not a wrong fretted note.
        """
        if ref.is_bend or event.midi_note == ref.midi_note:
            return True
        return (
            self.allow_octave_equivalence
            and abs(event.midi_note - ref.midi_note) == OCTAVE_EQUIVALENCE_SEMITONES
        )

    def _palm_mute_missing(self, ref: ReferenceNote, event: StudentEvent) -> bool:
        """Whether a reference palm mute was audibly unmuted by the student.

        The flag needs all three conditions: the reference asks for a mute, the
        front end measured no mute, and the note actually sustained long enough
        for Stage 2's 60 ms decay measurement to be meaningful. An
        `offset_ms=None` event (onset-only, the v2 live path) reports unknown
        sustain rather than zero sustain, so it stays penalisable.
        """
        if not ref.is_palm_mute or event.is_palm_mute_detected:
            return False
        if event.offset_ms is None:
            return True
        return event.offset_ms - event.onset_ms >= PALM_MUTE_MIN_SUSTAIN_MS

    def _flush_older_than(self, cutoff_ms: float) -> list[EvaluatedEvent]:
        emitted: list[EvaluatedEvent] = []
        for index, ref in enumerate(self._refs):
            if self._matched[index] or self._scaled_start[index] >= cutoff_ms:
                continue
            self._matched[index] = True
            verdict = EvaluatedEvent(
                ref_event_id=ref.event_id,
                measure=ref.measure,
                status="MISSED",
                timing_error_ms=0.0,
                pitch_error_cents=0.0,
                technique_flags=[],
            )
            self._evaluated.append(verdict)
            self._verdict_sources.append(None)
            emitted.append(verdict)
        return emitted

    # ------------------------------------------------------------- rescue pass

    def _rescue_unmatched_pairs(self) -> None:
        """Re-pair flushed `MISSED` notes with leftover `EXTRA_NOTE` verdicts (v1.7).

        Three deterministic passes, run after the terminal flush and before any metric
        is derived:

        **A. Rigid phrase shift.** Contiguous leftover extras (within
        :data:`PHRASE_CLUSTER_GAP_MS`) form a candidate student phrase. Sliding the whole
        block against nearby flushed misses at one offset is what a late or early riff
        entry actually looks like; an offset locking `>= PHRASE_MIN_RESCUE_NOTES`
        one-to-one pitch matches becomes real `EARLY`/`LATE` verdicts.
        **B. Single note, then the power-chord 5th.** A leftover extra within
        :data:`SINGLE_NOTE_RESCUE_WINDOW_MS` of a leftover miss at a matching pitch is one
        late/early note, not a miss *plus* an extra. A chord member whose only surviving
        pitch is :data:`CHORD_FIFTH_RESCUE_SEMITONES` semitones above the reference rescues
        that entry as a played chord note instead of a double penalty.
        **C.** Anything still unmatched stays a true extra note, which
        :meth:`_detected_habits` then classifies as a re-trigger or string bleed.

        Idempotent: a rescued pair stops being `MISSED`/`EXTRA_NOTE`, so a second
        `generate_report()` reproduces the first exactly.
        """
        extras = [
            (index, source)
            for index, source in enumerate(self._verdict_sources)
            if self._evaluated[index].status == "EXTRA_NOTE" and source is not None
        ]
        missed = [
            (index, self._ref_index_by_id[event.ref_event_id])
            for index, event in enumerate(self._evaluated)
            if event.status == "MISSED"
            and event.ref_event_id is not None
            and event.ref_event_id in self._ref_index_by_id
        ]
        if not extras or not missed:
            return

        used_extra: set[int] = set()
        used_ref: set[int] = set()
        rescued: dict[int, tuple[EvaluatedEvent, tuple[float, StudentEvent]]] = {}
        chord_pitches = self._matched_chord_pitches()

        for cluster in self._phrase_clusters(extras):
            for extra_index, missed_index, ref_index in self._phrase_shift_pairs(
                cluster, missed, used_ref
            ):
                source = self._verdict_sources[extra_index]
                if source is None:
                    continue
                rescued[missed_index] = (
                    self._rescue_verdict(ref_index, source[1], source[0]),
                    source,
                )
                used_extra.add(extra_index)
                used_ref.add(ref_index)
                self._record_rescued_chord_pitch(chord_pitches, ref_index, source[1])

        for extra_index, missed_index, ref_index in self._single_note_pairs(
            extras, missed, used_extra, used_ref
        ):
            source = self._verdict_sources[extra_index]
            if source is None:
                continue
            rescued[missed_index] = (
                self._rescue_verdict(ref_index, source[1], source[0]),
                source,
            )
            used_extra.add(extra_index)
            used_ref.add(ref_index)
            self._record_rescued_chord_pitch(chord_pitches, ref_index, source[1])

        for extra_index, missed_index, ref_index in self._chord_fifth_pairs(
            extras, missed, used_extra, used_ref, chord_pitches
        ):
            source = self._verdict_sources[extra_index]
            if source is None:
                continue
            rescued[missed_index] = (
                self._chord_fifth_verdict(ref_index, source[1], source[0]),
                source,
            )
            used_extra.add(extra_index)
            used_ref.add(ref_index)
            self._record_rescued_chord_pitch(chord_pitches, ref_index, source[1])

        kept_events: list[EvaluatedEvent] = []
        kept_sources: list[Optional[tuple[float, StudentEvent]]] = []
        for index, event in enumerate(self._evaluated):
            if index in used_extra:
                continue
            if index in rescued:
                verdict, source = rescued[index]
                kept_events.append(verdict)
                kept_sources.append(source)
            else:
                kept_events.append(event)
                kept_sources.append(self._verdict_sources[index])
        self._evaluated = kept_events
        self._verdict_sources = kept_sources

    def _phrase_clusters(
        self, extras: list[tuple[int, tuple[float, StudentEvent]]]
    ) -> list[list[tuple[int, tuple[float, StudentEvent]]]]:
        """Contiguous leftover extras close enough to be one played phrase."""
        ordered = sorted(extras, key=lambda item: (item[1][0], item[0]))
        clusters: list[list[tuple[int, tuple[float, StudentEvent]]]] = []
        current: list[tuple[int, tuple[float, StudentEvent]]] = []
        for item in ordered:
            if current and item[1][0] - current[-1][1][0] > PHRASE_CLUSTER_GAP_MS:
                clusters.append(current)
                current = []
            current.append(item)
        if current:
            clusters.append(current)
        return [cluster for cluster in clusters if len(cluster) >= PHRASE_MIN_RESCUE_NOTES]

    def _phrase_shift_pairs(
        self,
        cluster: list[tuple[int, tuple[float, StudentEvent]]],
        missed: list[tuple[int, int]],
        used_ref: set[int],
    ) -> list[tuple[int, int, int]]:
        """Offsets that slide this whole phrase onto flushed misses, one-to-one.

        Candidate offsets come from every phrase note against every nearby flushed miss.
        The winner locks the most pitch matches, ties broken on the smallest mean timing
        error, so a genuinely late entry beats an accidental partial overlap. Each
        reference is consumed once, exactly as `process_event` does, and relative spacing
        inside the block must hold within `PHRASE_RELATIVE_SPACING_MS`.
        """
        offsets = sorted(
            {
                song - self._scaled_start[ref_index]
                for _extra_index, (song, _event) in cluster
                for _missed_index, ref_index in missed
                if ref_index not in used_ref
                and abs(song - self._scaled_start[ref_index])
                <= PHRASE_SHIFT_RESCUE_WINDOW_MS
            }
        )
        best: Optional[tuple[int, float, list[tuple[int, int, int]]]] = None
        for offset in offsets:
            taken = set(used_ref)
            pairs: list[tuple[int, int, int]] = []
            errors: list[float] = []
            for extra_index, (song, event) in cluster:
                target = song - offset
                nearest = min(
                    (
                        (
                            abs(target - self._scaled_start[ref_index]),
                            missed_index,
                            ref_index,
                        )
                        for missed_index, ref_index in missed
                        if ref_index not in taken
                        and abs(target - self._scaled_start[ref_index])
                        <= PHRASE_RELATIVE_SPACING_MS
                        and self._pitch_matches(self._refs[ref_index], event)
                    ),
                    key=lambda pair: (pair[0], pair[2], pair[1]),
                    default=None,
                )
                if nearest is None:
                    continue
                taken.add(nearest[2])
                pairs.append((extra_index, nearest[1], nearest[2]))
                errors.append(song - self._scaled_start[nearest[2]])
            if len(pairs) < PHRASE_MIN_RESCUE_NOTES:
                continue
            ranked = (len(pairs), _mean([abs(value) for value in errors]))
            if best is None or ranked < best[:2]:
                best = (len(pairs), ranked[1], pairs)
        return best[2] if best is not None else []

    def _single_note_pairs(
        self,
        extras: list[tuple[int, tuple[float, StudentEvent]]],
        missed: list[tuple[int, int]],
        used_extra: set[int],
        used_ref: set[int],
    ) -> list[tuple[int, int, int]]:
        """Nearest one-to-one same-pitch extra/miss pairs inside the rescue window."""
        candidates: list[tuple[float, int, int, int]] = []
        for extra_index, (song, event) in extras:
            if extra_index in used_extra:
                continue
            for missed_index, ref_index in missed:
                if ref_index in used_ref:
                    continue
                distance = abs(song - self._scaled_start[ref_index])
                if distance > SINGLE_NOTE_RESCUE_WINDOW_MS:
                    continue
                if not self._pitch_matches(self._refs[ref_index], event):
                    continue
                candidates.append((distance, extra_index, missed_index, ref_index))
        candidates.sort(key=lambda item: (item[0], item[1], item[2]))
        pairs: list[tuple[int, int, int]] = []
        for _distance, extra_index, missed_index, ref_index in candidates:
            if extra_index in used_extra or ref_index in used_ref:
                continue
            used_extra.add(extra_index)
            used_ref.add(ref_index)
            pairs.append((extra_index, missed_index, ref_index))
        return pairs

    def _chord_fifth_pairs(
        self,
        extras: list[tuple[int, tuple[float, StudentEvent]]],
        missed: list[tuple[int, int]],
        used_extra: set[int],
        used_ref: set[int],
        chord_pitches: dict[str, set[int]],
    ) -> list[tuple[int, int, int]]:
        """Chord members whose only surviving pitch is the 5th above the reference.

        On a dry DI power chord `basic-pitch` frequently tracks the 5th and loses the
        root, so the tab's root reads `MISSED` while its 5th reads `EXTRA_NOTE`. The
        reach is the session's match window widened to the single-note rescue window:
        the causal matcher can only leave a chord member unmatched once the 5th arrived
        past `hit_window_ms`, so a bare `hit_window_ms` bound would never fire. A 5th
        already landed on another member of the same shape is a genuine stray, not the
        chord's own 5th, so it is left alone.
        """
        window = max(self.hit_window_ms, SINGLE_NOTE_RESCUE_WINDOW_MS)
        pairs: list[tuple[int, int, int]] = []
        for missed_index, ref_index in missed:
            if ref_index in used_ref:
                continue
            ref = self._refs[ref_index]
            group = ref.chord_group_id
            if group is None:
                continue
            fifth = ref.midi_note + CHORD_FIFTH_RESCUE_SEMITONES
            if fifth in chord_pitches.get(group, ()):
                continue
            nearest = min(
                (
                    (abs(song - self._scaled_start[ref_index]), extra_index)
                    for extra_index, (song, event) in extras
                    if extra_index not in used_extra
                    and event.midi_note == fifth
                    and abs(song - self._scaled_start[ref_index]) <= window
                ),
                key=lambda pair: (pair[0], pair[1]),
                default=None,
            )
            if nearest is None:
                continue
            used_extra.add(nearest[1])
            used_ref.add(ref_index)
            pairs.append((nearest[1], missed_index, ref_index))
        return pairs

    def _matched_chord_pitches(self) -> dict[str, set[int]]:
        """Student pitches already judged against each chord group."""
        pitches: dict[str, set[int]] = {}
        for index, event in enumerate(self._evaluated):
            if event.status in ("MISSED", "EXTRA_NOTE"):
                continue
            group = self._chord_group_of(event.ref_event_id)
            source = self._verdict_sources[index]
            if group is not None and source is not None:
                pitches.setdefault(group, set()).add(source[1].midi_note)
        return pitches

    def _record_rescued_chord_pitch(
        self, chord_pitches: dict[str, set[int]], ref_index: int, event: StudentEvent
    ) -> None:
        """Keep the 5th guard in step with rescues applied earlier in this pass."""
        group = self._refs[ref_index].chord_group_id
        if group is not None:
            chord_pitches.setdefault(group, set()).add(event.midi_note)

    def _rescue_verdict(
        self, ref_index: int, event: StudentEvent, song_ms: float
    ) -> EvaluatedEvent:
        """The verdict a matched pair would have produced had it been judged in order.

        Pitch already matches (`_pitch_matches` decided the pairing), so status comes from
        timing alone — never `WRONG_PITCH` — and the real `timing_error_ms` and
        `pitch_error_cents` are recorded exactly as `process_event` would.
        """
        ref = self._refs[ref_index]
        timing_error_ms = song_ms - self._scaled_start[ref_index]
        pitch_error_cents = (
            (event.midi_note - ref.midi_note) * 100.0 + event.pitch_cents_offset
        ) - ref.bend_semitones * 100.0
        status: str = (
            "EARLY"
            if timing_error_ms < -self.hit_band_ms
            else "LATE" if timing_error_ms > self.hit_band_ms else "HIT"
        )
        technique_flags: list[str] = []
        if ref.is_bend:
            if pitch_error_cents < -self.bend_tolerance_cents:
                technique_flags.append(UNDER_BENT_FLAG)
            elif pitch_error_cents > self.bend_tolerance_cents:
                technique_flags.append(OVER_BENT_FLAG)
        if self._palm_mute_missing(ref, event):
            technique_flags.append(MISSING_PALM_MUTE_FLAG)
        return EvaluatedEvent(
            ref_event_id=ref.event_id,
            measure=ref.measure,
            status=status,  # type: ignore[arg-type]
            timing_error_ms=timing_error_ms,
            pitch_error_cents=pitch_error_cents,
            technique_flags=technique_flags,
        )

    def _chord_fifth_verdict(
        self, ref_index: int, event: StudentEvent, song_ms: float
    ) -> EvaluatedEvent:
        """A chord entry played as its 5th, rescued onto the reference note itself.

        Timing decides `HIT`/`EARLY`/`LATE` as a strum would. The pitch figure is
        forgivable when the session already accepts octave voicings or partial chord
        credit (the shape landed, only one pitch survived); otherwise it stays at
        `CHORD_FIFTH_PITCH_ERROR_CENTS` so severity keeps showing the 5th was fretted a
        whole interval above the tab's note.
        """
        ref = self._refs[ref_index]
        timing_error_ms = song_ms - self._scaled_start[ref_index]
        status: str = (
            "EARLY"
            if timing_error_ms < -self.hit_band_ms
            else "LATE" if timing_error_ms > self.hit_band_ms else "HIT"
        )
        pitch_error_cents = (
            0.0
            if (self.allow_octave_equivalence or self.chord_partial_credit)
            else CHORD_FIFTH_PITCH_ERROR_CENTS
        )
        technique_flags: list[str] = []
        if self._palm_mute_missing(ref, event):
            technique_flags.append(MISSING_PALM_MUTE_FLAG)
        return EvaluatedEvent(
            ref_event_id=ref.event_id,
            measure=ref.measure,
            status=status,  # type: ignore[arg-type]
            timing_error_ms=timing_error_ms,
            pitch_error_cents=pitch_error_cents,
            technique_flags=technique_flags,
        )

    def _measure_at_song_ms(self, song_ms: float) -> int:
        """Measure a stray note is attributed to: the nearest preceding reference note.

        This is informational labelling only (an `EXTRA_NOTE` consumes nothing and
        records no timing error), so reading the reference timeline ahead is not a
        lookahead into the student's playing.
        """
        if not self._refs:
            return 1
        slot = bisect.bisect_right(self._sorted_starts, song_ms)
        if slot == 0:
            return self._refs[self._order[0]].measure
        return self._refs[self._order[slot - 1]].measure

    def _is_bend_ref(self, event_id: Optional[str]) -> bool:
        ref = self._ref_by_id(event_id)
        return ref is not None and ref.is_bend

    def _is_palm_mute_ref(self, event_id: Optional[str]) -> bool:
        ref = self._ref_by_id(event_id)
        return ref is not None and ref.is_palm_mute

    def _ref_by_id(self, event_id: Optional[str]) -> Optional[ReferenceNote]:
        if event_id is None:
            return None
        return self._refs_by_id.get(event_id)

    def _measure_summaries(self, forgiven: Optional[set[str]] = None) -> list[MeasureSummary]:
        """Aggregate every measure the session produced a verdict for.

        `forgiven` is the set of chord-group `event_id`s the caller already decided
        not to penalise; callers that omit it recompute it from the session's own
        `chord_partial_credit` setting.
        """
        if forgiven is None:
            forgiven = self._forgiven_chord_misses()
        forgiven_by_measure: dict[int, int] = {}
        for event_id in forgiven:
            ref = self._ref_by_id(event_id)
            if ref is not None:
                forgiven_by_measure[ref.measure] = forgiven_by_measure.get(ref.measure, 0) + 1

        grouped: dict[int, list[EvaluatedEvent]] = {}
        for ev in self._evaluated:
            grouped.setdefault(ev.measure, []).append(ev)
        ref_counts = self._reference_measure_counts()
        summaries: list[MeasureSummary] = []
        for measure, events in grouped.items():
            denominator = ref_counts.get(measure, len(events)) or len(events)
            denominator -= forgiven_by_measure.get(measure, 0)
            # The credit needs two hits inside the same bar, so a forgiven note can
            # never empty one; keep the floor so a hand-built session cannot divide
            # by zero.
            denominator = max(denominator, 1)
            accurate = sum(1 for ev in events if self._counts_as_clean(ev))
            timings = [ev.timing_error_ms for ev in events if _is_judged(ev)]
            judged = [ev for ev in events if _is_judged(ev)]
            summaries.append(
                MeasureSummary(
                    measure=measure,
                    accuracy_pct=_pct(accurate, denominator),
                    #: Fret vs rhythm separately: a bar whose notes are all right
                    #: but slightly late scores 100% fretted and a lower rhythm
                    #: figure, instead of the old binary 0%.
                    fret_accuracy_pct=_pct(
                        sum(1 for ev in judged if _pitch_is_right(ev)), len(judged)
                    ),
                    rhythm_accuracy_pct=_pct(
                        sum(1 for ev in judged if abs(ev.timing_error_ms) <= self.hit_band_ms),
                        len(judged),
                    ),
                    mean_severity=_mean(
                        [note_severity(ev, self.hit_band_ms, self.bend_tolerance_cents) for ev in events]
                    ),
                    mean_timing_error_ms=_mean(timings),
                    std_timing_error_ms=_std(timings),
                    events=events,
                    section_name=self._section_by_measure.get(measure),
                )
            )
        return summaries

    def _reference_measure_counts(self) -> dict[int, int]:
        counts: dict[int, int] = {}
        for ref in self._refs:
            counts[ref.measure] = counts.get(ref.measure, 0) + 1
        return counts

    def _tuning_alert(self, judged: list[EvaluatedEvent]) -> Optional[str]:
        """Flag a uniform ~1 semitone pitch bias across the whole take.

        A guitar tuned a fret flat reads as every judged note landing roughly 100
        cents low, so the alert needs *consistency* (small spread), a shared sign,
        and enough notes to be song-wide rather than one bad bar. Ragged pitch or
        a single extreme error is a fretting problem, not an out-of-tune guitar.
        Bend references are excluded: a bend legitimately explains pitch offsets.
        A detuned guitar makes *every* matched note read one fret off, so
        `WRONG_PITCH` verdicts are exactly what this check is looking for.
        """
        deviations = [
            ev.pitch_error_cents for ev in judged if not self._is_bend_ref(ev.ref_event_id)
        ]
        if len(deviations) < TUNING_MIN_NOTES:
            return None
        mean = _mean(deviations)
        if mean == 0.0:
            return None
        if abs(abs(mean) - TUNING_BIAS_CENTS) > TUNING_BIAS_TOLERANCE_CENTS:
            return None
        if _std(deviations) > TUNING_CONSISTENCY_CENTS:
            return None
        direction = "flat" if mean < 0.0 else "sharp"
        frets = round(abs(mean) / 100.0)
        plural = "s" if frets != 1 else ""
        return (
            f"Guitar looks out of tune: {len(deviations)} judged notes sit a consistent "
            f"{abs(mean):.1f} cents {direction} (about {frets} fret{plural} {direction}). "
            f"Tune up before practising this riff."
        )

    def _detected_habits(self, judged: list[EvaluatedEvent]) -> list[str]:
        """Cross-bar recurring patterns, phrased for a learner.

        A habit is only reported when it repeats across at least
        `HABIT_MIN_MEASURES` bars: one bad bar is a spot problem, while the same
        failure in several bars is body mechanics worth drilling. Most frequent
        first, capped at `HABIT_LIMIT` so the report stays readable. Extra notes are
        split into re-triggers and string bleed by `_classify_extra_notes`, because a
        double pick and an unmuted open string need different fixes.
        """
        chord_refs = [ev for ev in judged if self._is_chord_ref(ev.ref_event_id)]
        buckets: list[tuple[int, int, str]] = []

        def add(events: list[EvaluatedEvent], phrase: Callable[[int, int], str]) -> None:
            bars = len({ev.measure for ev in events})
            if bars >= HABIT_MIN_MEASURES:
                buckets.append((len(events), bars, phrase(len(events), bars)))

        rushing_chords = [ev for ev in chord_refs if ev.status == "EARLY"]
        add(
            rushing_chords,
            lambda count, bars: (
                f"Rushing into chord changes — {count} chord notes played ahead of the "
                f"beat across {bars} bars."
            ),
        )
        add(
            [ev for ev in judged if UNDER_BENT_FLAG in ev.technique_flags],
            lambda count, bars: (
                f"Bends undershoot — {count} bends never reached the tab's target pitch "
                f"across {bars} bars."
            ),
        )
        add(
            [ev for ev in judged if OVER_BENT_FLAG in ev.technique_flags],
            lambda count, bars: (
                f"Bends overshoot — {count} bends pushed past the target and released "
                f"uncontrolled across {bars} bars."
            ),
        )
        retriggered, bleed = self._classify_extra_notes()
        add(
            retriggered,
            lambda count, bars: (
                f"Double-struck notes or vibrato re-triggers — {count} extra triggers "
                f"across {bars} bars."
            ),
        )
        add(
            bleed,
            lambda count, bars: (
                f"Unmuted string bleed — {count} extra notes the tab does not contain, "
                f"across {bars} bars."
            ),
        )
        add(
            [ev for ev in judged if MISSING_PALM_MUTE_FLAG in ev.technique_flags],
            lambda count, bars: (
                f"Palm mutes not landing — {count} notes the tab asked to mute rang open "
                f"across {bars} bars."
            ),
        )
        dragging = [ev for ev in judged if ev.status == "LATE"]
        rushing = [ev for ev in judged if ev.status == "EARLY"]
        # Only name song-wide dragging when the take is not already dominated by
        # rushing, so section 2 does not contradict itself.
        if not (len(rushing) >= HABIT_MIN_MEASURES and len({ev.measure for ev in rushing}) >= HABIT_MIN_MEASURES):
            add(
                dragging,
                lambda count, bars: (
                    f"Dragging behind the beat — {count} notes late across {bars} bars."
                ),
            )

        buckets.sort(key=lambda item: (-item[0], -item[1]))
        return [text for _count, _bars, text in buckets[:HABIT_LIMIT]]

    def _classify_extra_notes(self) -> tuple[list[EvaluatedEvent], list[EvaluatedEvent]]:
        """Split surviving extras into re-triggers and true string bleed (v1.7 Pass C).

        Rescue pairing already took the extras that belong to a missed note. What is left
        is either the *same pitch struck again* within `RETRIGGER_WINDOW_MS` of a note
        already judged in that bar — a double pick, or vibrato wide enough that the
        transcriber re-reads it as a new onset — or pitch the tab never asked for: an
        open string ringing under gain, a stray fret, or noise as a finger lifts. Those
        need opposite fixes, so they are never lumped into one habit line.
        """
        judged_by_measure: dict[int, list[tuple[float, int]]] = {}
        for index, event in enumerate(self._evaluated):
            source = self._verdict_sources[index]
            if source is None or not _is_judged(event):
                continue
            judged_by_measure.setdefault(event.measure, []).append(
                (source[0], source[1].midi_note)
            )

        retriggered: list[EvaluatedEvent] = []
        bleed: list[EvaluatedEvent] = []
        for index, event in enumerate(self._evaluated):
            if event.status != "EXTRA_NOTE":
                continue
            source = self._verdict_sources[index]
            if source is not None and any(
                abs(source[0] - onset) <= RETRIGGER_WINDOW_MS
                and midi == source[1].midi_note
                for onset, midi in judged_by_measure.get(event.measure, ())
            ):
                retriggered.append(event)
            else:
                bleed.append(event)
        return retriggered, bleed

    def _counts_as_clean(self, event: EvaluatedEvent) -> bool:
        """Whether a verdict contributes to `overall_accuracy_pct` and a bar's `accuracy_pct`.

        A `HIT` is clean, and a technique flag costs it unless the session forgives
        technique (`--relaxed`). Nothing else changes: the flag stays on the
        `EvaluatedEvent`, so `detected_habits`, `bend_accuracy_pct` and
        `palm_mute_accuracy_pct` keep reporting it and the coach still drills it.
        """
        if event.status != "HIT":
            return False
        if self.forgive_technique_in_clean_score:
            return True
        return not _TECHNIQUE_FAILURE_FLAGS.intersection(event.technique_flags)

    def _longest_clean_streak(self) -> tuple[int, Optional[str]]:
        """Longest run of reference notes played back-to-back that scored clean.

        Walks the reference timeline in playback order, so a note the player never
        attempted breaks the run wherever the tab placed it rather than wherever its
        verdict happened to be emitted. `EXTRA_NOTE` verdicts carry no `ref_event_id`
        and are skipped: string bleed sits outside the reference sequence, so it cannot
        interrupt a run of notes that all landed. Anything else — a miss, a wrong fret,
        an early or dragged note, or a technique flag the tier does not forgive — resets
        it.

        Returns the longest count and the bar range it covers, `None` when the run is
        shorter than :data:`CLEAN_STREAK_SPAN_MIN_NOTES`. Ties keep the earliest run,
        which is deterministic and the one the player reached first.
        """
        aligned: list[tuple[int, EvaluatedEvent]] = []
        for event in self._evaluated:
            if event.ref_event_id is None:
                continue
            ref_index = self._ref_index_by_id.get(event.ref_event_id)
            if ref_index is not None:
                aligned.append((ref_index, event))
        aligned.sort(key=lambda pair: pair[0])

        best_count = 0
        best_start_measure: Optional[int] = None
        best_end_measure: Optional[int] = None
        run_count = 0
        run_start_measure: Optional[int] = None

        for _, event in aligned:
            if self._counts_as_clean(event):
                run_count += 1
                if run_start_measure is None:
                    run_start_measure = event.measure
                if run_count > best_count:
                    best_count = run_count
                    best_start_measure = run_start_measure
                    best_end_measure = event.measure
            else:
                run_count = 0
                run_start_measure = None

        if best_count >= CLEAN_STREAK_SPAN_MIN_NOTES and (
            best_start_measure is not None and best_end_measure is not None
        ):
            if best_start_measure == best_end_measure:
                span = f"Bar {best_start_measure}"
            else:
                span = f"Bar {best_start_measure} to Bar {best_end_measure}"
            return best_count, span
        return best_count, None

    def _forgiven_chord_misses(self) -> set[str]:
        """`MISSED` chord notes `chord_partial_credit` takes out of the denominator.

        Rock and metal power chords are 3-string shapes (`root + 5th + octave`), and
        on a dry DI rig `basic-pitch` frequently reports only two of those pitches:
        the fretted octave string is buried in the fundamental's own ring. Once two
        notes of the group landed, the remaining miss is a transcription gap rather
        than a note the player skipped, so it stops costing accuracy. A group landing
        fewer than `CHORD_PARTIAL_MIN_HITS` notes is graded in full: that is a chord
        the player genuinely did not complete.
        """
        if not self.chord_partial_credit:
            return set()
        hits_by_group: dict[str, int] = {}
        for ev in self._evaluated:
            if ev.status != "HIT":
                continue
            group = self._chord_group_of(ev.ref_event_id)
            if group is not None:
                hits_by_group[group] = hits_by_group.get(group, 0) + 1
        forgiven: set[str] = set()
        for ev in self._evaluated:
            if ev.status != "MISSED":
                continue
            group = self._chord_group_of(ev.ref_event_id)
            if group is not None and hits_by_group.get(group, 0) >= self.chord_partial_min_hits:
                forgiven.add(ev.ref_event_id)
        return forgiven

    def _is_chord_ref(self, event_id: Optional[str]) -> bool:
        ref = self._ref_by_id(event_id)
        return ref is not None and ref.chord_group_id is not None

    def _chord_group_of(self, event_id: Optional[str]) -> Optional[str]:
        ref = self._ref_by_id(event_id)
        return ref.chord_group_id if ref is not None else None

    def _describe_measure_trouble(self, summary: MeasureSummary) -> Optional[str]:
        """Plain-English callout for one focus bar: shape, beat position, what happened.

        Three parts, in the order a player reads them:
        1. the exact fret/string/pitch (or chord shape, or a run of frets on one string);
        2. the beat position inside the bar, derived from within-measure `tick` at 960 PPQ;
        3. what went wrong, in guitar terms ("rushed the entry", "stopped about 1 fret
           flat", "dropped the octave string").

        `None` when the bar holds no trouble at all, or when the only trouble is an
        `EXTRA_NOTE` verdict (it carries no reference, so nothing can be named). A
        Stage 5 audio-derived reference stores placeholder `string=1, fret=0`, so its
        callout names the pitch and beat only rather than inventing a fret and string.
        """
        trouble = _trouble_events(
            summary, self._refs_by_id, self.hit_band_ms, self.bend_tolerance_cents
        )
        if not trouble:
            return None

        bar_notes = self._notes_by_measure.get(summary.measure, [])
        fingering = _has_fingering(bar_notes)
        phrase = _phrase_callout(trouble, fingering)
        if phrase is not None:
            return phrase

        _severity, event, ref = max(trouble, key=lambda item: item[0])
        chord = _chord_callout(ref, bar_notes, summary, self.hit_band_ms, fingering)
        if chord is not None:
            return chord

        others = len(trouble) - 1
        tail = f" (+{others} more note{'s' if others != 1 else ''} off in this bar)" if others else ""
        return f"the {_fret_position(ref, fingering)}, {_beat_phrase(ref.tick)} — {_action_phrase(event, self.hit_band_ms)}{tail}"


def _is_judged(event: EvaluatedEvent) -> bool:
    """Whether an event carries a real timing/pitch measurement.

    `MISSED` and `EXTRA_NOTE` verdicts store `0.0` errors, so including them in
    the drift and jitter statistics would silently pull both toward zero.
    """
    return event.ref_event_id is not None and event.status != "MISSED"


def _pitch_is_right(event: EvaluatedEvent) -> bool:
    """Whether the note landed on the reference pitch/bend target.

    Timing is deliberately ignored: a note that is right but late still counts
    here, which is what separates `fret_accuracy_pct` from `rhythm_accuracy_pct`.
    """
    return event.status != "WRONG_PITCH" and not (
        UNDER_BENT_FLAG in event.technique_flags or OVER_BENT_FLAG in event.technique_flags
    )


def note_severity(
    event: EvaluatedEvent,
    hit_band_ms: float = HIT_BAND_MS,
    bend_tolerance_cents: float = BEND_TOLERANCE_CENTS,
) -> float:
    """Continuous trouble score for one verdict, `0.0` = dead-on, `100.0` = worst.

    Accuracy is binary — a note one ms past the band and a note never played both
    score 0%, so ranking bars by accuracy makes a rough take collapse into an
    arbitrary tie. Severity scales smoothly with `abs(timing_error_ms)` and
    `abs(pitch_error_cents)` relative to the session's own band and bend tolerance,
    adds a fixed penalty per technique flag, and reserves the heaviest scores for
    `WRONG_PITCH` and `MISSED`. Clamped to `[0, 100]`.
    """
    if event.status == "MISSED":
        return SEVERITY_MISSED
    if event.status == "EXTRA_NOTE":
        return SEVERITY_EXTRA_NOTE

    severity = 0.0
    abs_ms = abs(event.timing_error_ms)
    if abs_ms > hit_band_ms:
        severity += SEVERITY_BAND_EDGE + (abs_ms - hit_band_ms) * SEVERITY_MS_OUTSIDE_BAND
    else:
        severity += SEVERITY_BAND_EDGE * abs_ms / hit_band_ms
    severity = min(severity, SEVERITY_TIMING_CEILING)

    abs_cents = abs(event.pitch_error_cents)
    if abs_cents > bend_tolerance_cents:
        severity += SEVERITY_PITCH_AT_TOLERANCE + (
            abs_cents - bend_tolerance_cents
        ) * SEVERITY_CENTS_OUTSIDE_TOLERANCE
    else:
        severity += SEVERITY_PITCH_AT_TOLERANCE * abs_cents / bend_tolerance_cents
    severity = min(severity, SEVERITY_PITCH_CEILING + SEVERITY_BAND_EDGE)

    if event.status == "WRONG_PITCH":
        severity += SEVERITY_WRONG_PITCH
    severity += SEVERITY_TECHNIQUE_FLAG * len(
        _TECHNIQUE_FAILURE_FLAGS.intersection(event.technique_flags)
    )
    return max(0.0, min(SEVERITY_MISSED, severity))


def _effective_pocket_ms(
    timings: list[float],
    hit_band_ms: float = HIT_BAND_MS,
    target_pct: float = POCKET_ACCURACY_PCT,
) -> float:
    """Tightest timing window at which the player held `target_pct` of judged notes.

    The answer a learner actually wants: "you can play this inside +/-N ms". A take
    with no judged notes reports the session's own band, since there is nothing to
    measure. When no candidate window reaches the target, the widest observed offset
    is returned, which is the honest floor rather than an impossible pocket.
    """
    if not timings:
        return float(hit_band_ms)
    abs_errors = sorted(abs(value) for value in timings)
    total = len(abs_errors)
    if abs_errors[-1] == 0.0:
        return 0.0  # every note dead-on: the take genuinely needs no pocket at all
    for window in sorted(value for value in set(abs_errors) if value > 0.0):
        inside = bisect.bisect_right(abs_errors, window)
        if _pct(inside, total) >= target_pct:
            return float(window)
    return float(abs_errors[-1])


def _worst_summaries(
    summaries: list[MeasureSummary], limit: int = WORST_MEASURE_LIMIT
) -> list[MeasureSummary]:
    """Progressive tolerance sweep: the weakest bars that genuinely deserve focus.

    A loose threshold (which almost nothing fails) is walked down until at least
    `limit` *played* measures exceed it, so a rough take gets its real trouble bars
    and a near-perfect take does not report dead-on bars as problems. Measures the
    player never attempted always qualify — they are the heaviest severity there
    is — and bars that are genuinely clean (severity at or below the tightest
    tolerance) are left out rather than padded to the limit.

    Ranking is by `mean_severity` descending, then accuracy ascending, then the size
    of the pitch error, then the size of the drift, then measure number. Severity is
    clamped at 100, so several badly fretted bars can tie; the secondary keys keep
    the ordering about *what* went wrong rather than about file order.
    """
    played = [summary for summary in summaries if _is_played(summary)]
    threshold = SEVERITY_TOLERANCE_MAX
    while True:
        failing = [summary for summary in played if summary.mean_severity > threshold]
        if len(failing) >= limit or threshold <= SEVERITY_TOLERANCE_MIN:
            break
        threshold -= SEVERITY_TOLERANCE_STEP

    selected = [summary for summary in summaries if summary.mean_severity > threshold]
    if len(selected) < limit:
        # Fewer qualifying bars than the limit: a short take, or a take whose
        # remaining bars are clean. Fill from bars that carry *some* trouble.
        chosen = {summary.measure for summary in selected}
        selected += [
            summary
            for summary in summaries
            if summary.measure not in chosen
            and _is_played(summary)
            and summary.mean_severity > 0.0
        ]
    return sorted(
        selected,
        key=lambda s: (
            -s.mean_severity,
            s.accuracy_pct,
            -_mean_abs_pitch_error(s),
            -abs(s.mean_timing_error_ms),
            s.measure,
        ),
    )[:limit]


def _mean_abs_pitch_error(summary: MeasureSummary) -> float:
    """Mean |pitch error| over a bar's judged notes, used to break severity ties."""
    deviations = [abs(ev.pitch_error_cents) for ev in summary.events if _is_judged(ev)]
    return _mean(deviations)


def _is_played(summary: MeasureSummary) -> bool:
    """Whether the student attempted this bar at all (any judged verdict)."""
    return any(_is_judged(ev) for ev in summary.events)


def _pitch_name(midi_note: int) -> str:
    """Note letter for a MIDI pitch, without the octave.

    The callout already names the string and fret, which pin the octave down; a
    bare letter is what a guitarist reads ("the 5th-fret D on the A string").
    """
    return _PITCH_CLASS_NAMES[midi_note % 12]


def _string_label(string: int) -> str:
    """Tab string name: `e B G D A E` for 1..6, then the number for extended ranges."""
    if 1 <= string <= len(TAB_STRING_LABELS):
        return TAB_STRING_LABELS[string - 1]
    return str(string)


def _ordinal_fret(fret: int) -> str:
    """`5th-fret`, `1st-fret`, `2nd-fret` ... ; an open string is worded separately."""
    if fret == 0:
        return "open"
    remainder = fret % 100
    if remainder in (11, 12, 13):
        suffix = "th"
    elif fret % 10 == 1:
        suffix = "st"
    elif fret % 10 == 2:
        suffix = "nd"
    elif fret % 10 == 3:
        suffix = "rd"
    else:
        suffix = "th"
    return f"{fret}{suffix}-fret"


def _has_fingering(bar_notes: Sequence[ReferenceNote]) -> bool:
    """Whether the bar's reference notes carry real fingering, not Stage 5 placeholders.

    An audio-derived reference stores `string=1, fret=0` on every note (Stage 5
    integration note: audio MIDI has no fingering), so naming a fret and a string there
    would be an invented claim. Only that placeholder signature — *every* note on the
    highest string at fret 0 — suppresses the fingering wording; a genuine riff built
    entirely of open strings keeps its shape.
    """
    if not bar_notes:
        return True
    return any(note.string > 1 or note.fret > 0 for note in bar_notes)


def _fret_position(ref: ReferenceNote, has_fingering: bool = True) -> str:
    """Where the finger sits: `the 7th-fret bend on the A string`, `the open E on the E string`.

    With no fingering data the pitch alone is named (`the A`), so the callout stays
    honest about what the reference actually knows.
    """
    if not has_fingering:
        return f"{_pitch_name(ref.midi_note)}"
    if ref.is_bend:
        return f"{_ordinal_fret(ref.fret)} bend on the {_string_label(ref.string)} string"
    if ref.fret == 0:
        return f"open {_pitch_name(ref.midi_note)} on the {_string_label(ref.string)} string"
    return f"{_ordinal_fret(ref.fret)} {_pitch_name(ref.midi_note)} on the {_string_label(ref.string)} string"


def _beat_phrase(tick: int, ppq: int = PPQ) -> str:
    """Beat position inside the bar, derived from within-measure ticks at 960 PPQ.

    `tick 0` is beat 1, `480` the 'and' of beat 1, `1920` beat 3. Off-grid ticks
    (tuplets) are worded as partway through the beat rather than pretending to be
    a 16th subdivision.
    """
    beat = tick // ppq
    offset = tick % ppq
    if offset == 0:
        return f"on beat {beat + 1}"
    if offset == ppq // 2:
        return f"on the 'and' of beat {beat + 1}"
    if offset == ppq // 4:
        return f"on the 'e' of beat {beat + 1}"
    if offset == (3 * ppq) // 4:
        return f"on the 'a' of beat {beat + 1}"
    return f"partway through beat {beat + 1}"


def _beat_span(first_tick: int, last_tick: int, ppq: int = PPQ) -> str:
    """Beat range a phrase covers, e.g. `across beats 1–2`."""
    first_beat = first_tick // ppq
    last_beat = last_tick // ppq
    if first_beat == last_beat:
        return _beat_phrase(first_tick, ppq)
    return f"across beats {first_beat + 1}–{last_beat + 1}"


def _pitch_gap_phrase(cents: float) -> str:
    """Pitch shortfall or overshoot in frets, the unit a guitarist can act on."""
    magnitude = abs(cents)
    direction = "flat" if cents < 0.0 else "sharp"
    frets = round(magnitude / 100.0)
    if frets < 1:
        return f"a shade {direction}"
    return f"about {frets} fret{'s' if frets != 1 else ''} {direction}"


def _fmt_ms(value: float) -> str:
    return f"{round(abs(value), 1):.1f}"


def _section_summaries(summaries: list[MeasureSummary]) -> list[SectionSummary]:
    """Roll contiguous bars up into song sections, in playback order.

    Bars sharing a `section_name` and running consecutively form one section, clean or
    not, because the name is the practice unit the player already knows. When the
    reference names nothing (an audio-derived score, or bars before the first marker),
    only contiguous *struggling* bars are rolled up and named by their bar range
    (`"Bars 14–16"`); an unnamed stretch that went well has nothing to advise on, and
    listing it would bury the sections that need work.

    `trouble_pattern` separates the three things a learner can act on: a clean
    section, a snag only at its boundary (practise the transition), and trouble
    spread across it (loop the whole section).
    """
    ordered = sorted(summaries, key=lambda summary: summary.measure)
    groups: list[list[MeasureSummary]] = []
    current: list[MeasureSummary] = []
    for summary in ordered:
        named = summary.section_name is not None
        struggling = summary.mean_severity > SECTION_TROUBLE_SEVERITY
        if not named and not struggling:
            if current:
                groups.append(current)
                current = []
            continue
        if current and (
            summary.measure != current[-1].measure + 1
            or summary.section_name != current[0].section_name
        ):
            groups.append(current)
            current = []
        current.append(summary)
    if current:
        groups.append(current)

    rollups: list[SectionSummary] = []
    for group in groups:
        start = group[0].measure
        end = group[-1].measure
        name = group[0].section_name or (
            f"Bars {start}–{end}" if start != end else f"Bar {start}"
        )
        struggling = [
            summary for summary in group if summary.mean_severity > SECTION_TROUBLE_SEVERITY
        ]
        middle_clean = all(
            summary.mean_severity <= BEST_WIN_MAX_SEVERITY for summary in group[1:-1]
        )
        boundary_only = all(
            summary is group[0] or summary is group[-1] for summary in struggling
        )
        if not struggling:
            pattern: Literal["CLEAN", "TRANSITION_SNAG", "WHOLE_SECTION"] = "CLEAN"
        elif len(group) >= SECTION_SNAG_MIN_BARS and middle_clean and boundary_only:
            pattern = "TRANSITION_SNAG"
        else:
            pattern = "WHOLE_SECTION"
        rollups.append(
            SectionSummary(
                section_name=name,
                start_measure=start,
                end_measure=end,
                fret_accuracy_pct=_mean([summary.fret_accuracy_pct for summary in group]),
                rhythm_accuracy_pct=_mean([summary.rhythm_accuracy_pct for summary in group]),
                mean_severity=_mean([summary.mean_severity for summary in group]),
                trouble_pattern=pattern,
            )
        )
    return rollups


def _trouble_events(
    summary: MeasureSummary,
    refs_by_id: dict[str, ReferenceNote],
    hit_band_ms: float,
    bend_tolerance_cents: float,
) -> list[tuple[float, EvaluatedEvent, ReferenceNote]]:
    """Verdicts in a bar that carry trouble, paired with their reference note.

    `EXTRA_NOTE` verdicts carry no reference, so they cannot be pointed at; severity
    is measured on the session's own band and bend tolerance, exactly as the sweep
    ranks bars.
    """
    trouble: list[tuple[float, EvaluatedEvent, ReferenceNote]] = []
    for event in summary.events:
        ref = refs_by_id.get(event.ref_event_id) if event.ref_event_id is not None else None
        if ref is None:
            continue
        severity = note_severity(event, hit_band_ms, bend_tolerance_cents)
        if severity > 0.0:
            trouble.append((severity, event, ref))
    return trouble


def _trouble_span(
    summary: MeasureSummary,
    refs_by_id: dict[str, ReferenceNote],
    hit_band_ms: float = HIT_BAND_MS,
    bend_tolerance_cents: float = BEND_TOLERANCE_CENTS,
    primary: Optional[ReferenceNote] = None,
) -> list[ReferenceNote]:
    """Reference notes whose trouble the `^` marker should span across.

    A missed phrase or a rushed run fails several beat slots at once, so marking one
    column hides half the problem. Notes inside the clean band (`severity at or below
    `SPAN_MIN_SEVERITY`) are left out, so a bar with one genuine trouble note still
    gets a single pointer.
    """
    trouble = _trouble_events(
        summary, refs_by_id, hit_band_ms, bend_tolerance_cents
    )
    spanned = [ref for severity, _event, ref in trouble if severity > SPAN_MIN_SEVERITY]
    if primary is not None and not any(ref is primary for ref in spanned):
        spanned.append(primary)
    return spanned


def _action_phrase(event: EvaluatedEvent, hit_band_ms: float) -> str:
    """What happened to one note, in guitar terms rather than a verdict code."""
    parts: list[str] = []
    if event.status == "MISSED":
        parts.append("never played")
    elif event.status == "EARLY":
        parts.append(f"rushed the entry by {_fmt_ms(event.timing_error_ms)} ms")
    elif event.status == "LATE":
        parts.append(f"dragged by {_fmt_ms(event.timing_error_ms)} ms")
    elif abs(event.timing_error_ms) > 0.0:
        parts.append(f"landed {_fmt_ms(event.timing_error_ms)} ms off the beat")
    if event.status == "WRONG_PITCH":
        parts.append(f"stopped {_pitch_gap_phrase(event.pitch_error_cents)}")
    if UNDER_BENT_FLAG in event.technique_flags:
        parts.append(f"undershot the bend by {_fmt_ms(event.pitch_error_cents)} cents")
    if OVER_BENT_FLAG in event.technique_flags:
        parts.append(f"overshot the bend by {_fmt_ms(event.pitch_error_cents)} cents")
    if MISSING_PALM_MUTE_FLAG in event.technique_flags:
        parts.append("rang open with no palm mute")
    if not parts:
        parts.append("came in slightly off")
    return ", ".join(parts)


def _phrase_callout(
    trouble: list[tuple[float, EvaluatedEvent, ReferenceNote]],
    has_fingering: bool = True,
) -> Optional[str]:
    """`the descending 5-4-5-4 run on the D string, across beats 1–2 — rushed by ...`.

    A run is recognised when at least `PHRASE_MIN_NOTES` troubled notes sit on one
    string in consecutive beat slots of the bar. Naming the fret sequence is what
    tells the player which shape broke, and the beat span says where in the bar. With
    no fingering data the sequence is named by pitch instead of frets.
    """
    slots = sorted({ref.tick for _severity, _event, ref in trouble})
    by_string: dict[int, list[tuple[int, ReferenceNote, EvaluatedEvent]]] = {}
    for _severity, event, ref in trouble:
        by_string.setdefault(ref.string, []).append((ref.tick, ref, event))

    for string, items in by_string.items():
        ticks = sorted({tick for tick, _ref, _event in items})
        if len(ticks) < PHRASE_MIN_NOTES:
            continue
        indices = [slots.index(tick) for tick in ticks]
        if indices != list(range(indices[0], indices[-1] + 1)):
            continue
        notes = [next(ref for t, ref, _event in items if t == tick) for tick in ticks]
        events = [
            next(event for t, _ref, event in items if t == tick) for tick in ticks
        ]
        if has_fingering:
            sequence = "-".join(str(note.fret) for note in notes)
            first, last = notes[0].fret, notes[-1].fret
            location = f" on the {_string_label(string)} string"
        else:
            sequence = "-".join(_pitch_name(note.midi_note) for note in notes)
            first, last = notes[0].midi_note, notes[-1].midi_note
            location = ""
        if first == last:
            shape = f"repeating {sequence} chug"
        elif last < first:
            shape = f"descending {sequence} run"
        else:
            shape = f"ascending {sequence} run"
        missed = sum(1 for event in events if event.status == "MISSED")
        wrong = sum(1 for event in events if event.status == "WRONG_PITCH")
        early = sum(1 for event in events if event.status == "EARLY")
        late = sum(1 for event in events if event.status == "LATE")
        details: list[str] = []
        if missed:
            details.append(
                f"{missed} {'note' if missed == 1 else 'notes'} never played"
            )
        if wrong:
            details.append(
                f"{wrong} fretted wrong" if has_fingering else f"{wrong} played at the wrong pitch"
            )
        if early and late:
            details.append("placement uneven across the run")
        elif early:
            details.append(
                f"rushed the run by {_fmt_ms(_mean([event.timing_error_ms for event in events if event.status == 'EARLY']))} ms"
            )
        elif late:
            details.append(
                f"dragged the run by {_fmt_ms(_mean([event.timing_error_ms for event in events if event.status == 'LATE']))} ms"
            )
        elif missed < len(events):
            details.append(
                f"landed up to {_fmt_ms(max(abs(event.timing_error_ms) for event in events))} ms off the beat"
            )
        if any(UNDER_BENT_FLAG in event.technique_flags for event in events):
            details.append("bends undershot")
        if any(OVER_BENT_FLAG in event.technique_flags for event in events):
            details.append("bends overshot")
        if any(MISSING_PALM_MUTE_FLAG in event.technique_flags for event in events):
            details.append("no palm mute")
        return (
            f"the {shape}{location}, "
            f"{_beat_span(ticks[0], ticks[-1])} — {', '.join(details)}"
        )
    return None


def _chord_callout(
    ref: ReferenceNote,
    bar_notes: Sequence[ReferenceNote],
    summary: MeasureSummary,
    hit_band_ms: float,
    has_fingering: bool = True,
) -> Optional[str]:
    """`the 5th-fret D5 power chord on the A/D strings, on beat 1 — dropped the octave string`.

    A chord is narrated as one shape (Stage 3's integration note: several verdicts
    share one strum), so the root's fret plus the chord name is what a fretting hand
    needs. A member the player never played is named by its string, which is exactly
    the string a dry DI take tends to drop. With no fingering data the shape is not
    known, so nothing is claimed and the caller falls back to a pitch-only description.
    """
    if not has_fingering:
        return None
    group = ref.chord_group_id
    if group is None:
        return None
    members = sorted(
        (note for note in bar_notes if note.chord_group_id == group),
        key=lambda note: (-note.string, note.tick),
    )
    if len(members) < 2:
        return None
    root = min(members, key=lambda note: note.midi_note)
    strings = "/".join(_string_label(note.string) for note in members)
    shape = (
        f"the {_ordinal_fret(root.fret)} {_pitch_name(root.midi_note)}5 power chord "
        f"on the {strings} strings"
    )

    member_ids = {note.event_id for note in members}
    member_events = [event for event in summary.events if event.ref_event_id in member_ids]
    missed = [event for event in member_events if event.status == "MISSED"]
    missed_ids = {event.ref_event_id for event in missed}
    details: list[str] = []
    if missed and len(missed) < len(members):
        dropped = [note for note in members if note.event_id in missed_ids]
        if any(
            note.midi_note - root.midi_note == OCTAVE_EQUIVALENCE_SEMITONES
            for note in dropped
        ):
            details.append("dropped the octave string")
        else:
            names = "/".join(_string_label(note.string) for note in dropped)
            details.append(f"dropped the {names} string")
    elif missed:
        details.append("the chord never landed")

    judged = [event for event in member_events if _is_judged(event)]
    if judged:
        early = sum(1 for event in judged if event.status == "EARLY")
        late = sum(1 for event in judged if event.status == "LATE")
        mean_ms = _mean([event.timing_error_ms for event in judged])
        if early and late:
            details.append("placement uneven across the strum")
        elif mean_ms < -hit_band_ms:
            details.append(f"rushed the strum by {_fmt_ms(mean_ms)} ms")
        elif mean_ms > hit_band_ms:
            details.append(f"dragged the strum by {_fmt_ms(mean_ms)} ms")
        elif any(abs(event.timing_error_ms) > 0.0 for event in judged):
            details.append(
                f"landed up to {_fmt_ms(max(abs(event.timing_error_ms) for event in judged))} ms off the beat"
            )
    if any(UNDER_BENT_FLAG in event.technique_flags for event in member_events):
        details.append("bends undershot")
    if any(OVER_BENT_FLAG in event.technique_flags for event in member_events):
        details.append("bends overshot")
    if any(MISSING_PALM_MUTE_FLAG in event.technique_flags for event in member_events):
        details.append("no palm mute")
    if not details:
        details.append("came in slightly off")
    return f"{shape}, {_beat_phrase(root.tick)} — {', '.join(details)}"



def _trouble_note(
    summary: MeasureSummary,
    refs_by_id: dict[str, ReferenceNote],
    hit_band_ms: float = HIT_BAND_MS,
    bend_tolerance_cents: float = BEND_TOLERANCE_CENTS,
) -> Optional[ReferenceNote]:
    """Reference note behind the highest-severity verdict in a bar.

    That is the note the `^` pointer marks: the miss, wrong pitch, or badly timed
    note the learner should look at first. `EXTRA_NOTE` verdicts carry no reference,
    so they cannot point at anything.
    """
    best: Optional[tuple[float, ReferenceNote]] = None
    for ev in summary.events:
        ref = refs_by_id.get(ev.ref_event_id) if ev.ref_event_id is not None else None
        if ref is None:
            continue
        severity = note_severity(ev, hit_band_ms, bend_tolerance_cents)
        if best is None or severity > best[0]:
            best = (severity, ref)
    return best[1] if best is not None else None


def render_measure_tab_snippet(
    notes: Sequence[ReferenceNote],
    trouble_note: Optional[ReferenceNote] = None,
    trouble_notes: Optional[Sequence[ReferenceNote]] = None,
) -> str:
    """Compact ASCII tab block for one measure, with a `^` trouble pointer.

    Rows are tab string numbering 1..N, labelled `e B G D A E` (1 = highest pitch);
    a reference with more strings than the six standard ones gets extra numeric rows
    below them rather than being dropped or raising an index error. Notes sharing a
    `tick` land in the same slot, so a chord reads as one vertical shape. Frets are
    printed as numbers; a bend target is appended as `b<n>` and a palm-muted note is
    bracketed as `[n]`. Slot width grows to fit the widest label, so a wide fret or a
    fractional bend cannot push the pointer off its column. Returns `""` when the bar
    carries no reference notes (an audio-derived reference has no shapes to draw).

    `trouble_note` points at one column (the bar's worst note). `trouble_notes` adds
    every other slot carrying elevated trouble, so a missed or rushed phrase draws one
    contiguous `^^^^^` span across the affected columns instead of a lone `^` implying
    that a single note failed.
    """
    if not notes:
        return ""

    slots: dict[int, list[ReferenceNote]] = {}
    for note in sorted(notes, key=lambda item: (item.tick, item.string)):
        slots.setdefault(note.tick, []).append(note)
    tick_order = sorted(slots)

    def column_of(note: Optional[ReferenceNote]) -> Optional[int]:
        if note is None or note.tick not in tick_order:
            return None
        return tick_order.index(note.tick)

    columns = {
        column
        for column in (
            [column_of(trouble_note)] + [column_of(note) for note in trouble_notes or ()]
        )
        if column is not None
    }

    labels = list(TAB_STRING_LABELS)
    highest_string = max(note.string for note in notes)
    labels.extend(str(number) for number in range(len(TAB_STRING_LABELS) + 1, highest_string + 1))

    rows = [[_slot_text(slots[tick], index + 1) for tick in tick_order] for index in range(len(labels))]
    # One dash of lead-in, so the widest label still fits inside the slot.
    width = max(TAB_SLOT_WIDTH, max(len(cell) for cells in rows for cell in cells) + 1)

    lines: list[str] = []
    for label, cells in zip(labels, rows):
        lines.append(
            f"{label}|{'|'.join(f'-{cell}'.ljust(width, '-') if cell else '-' * width for cell in cells)}|"
        )

    if columns:
        # The pointer sits over the fret label inside each slot. A span fills every
        # column between the first and last troubled slot inclusively, so a phrase
        # reads as one contiguous `^^^^^` rather than a single `^`.
        first = 2 + min(columns) * (width + 1) + 1
        last = 2 + max(columns) * (width + 1) + 1
        lines.append(" " * first + "^" * (last - first + 1))
    return "\n".join(lines)


def _slot_text(notes: list[ReferenceNote], string_number: int) -> str:
    """Unpadded fret label for one string in one beat slot (`""` when nothing sounds)."""
    note = next((item for item in notes if item.string == string_number), None)
    if note is None:
        return ""
    label = str(note.fret)
    if note.is_bend:
        label = f"{label}b{note.bend_semitones:g}"
    if note.is_palm_mute:
        label = f"[{label}]"
    return label


def _tab_slot(notes: list[ReferenceNote], string_number: int, width: int = TAB_SLOT_WIDTH) -> str:
    """One beat slot padded to `width` with dashes, for callers that want a fixed grid."""
    return f"-{_slot_text(notes, string_number)}".ljust(width, "-")


def _best_summaries(
    summaries: list[MeasureSummary], excluded: Iterable[int]
) -> list[MeasureSummary]:
    """The cleanest measures, ranked for positive feedback in the coaching report.

    `excluded` is the set of measure numbers already surfaced as `worst_measures`.
    It is passed as numbers rather than summaries so the caller hands over the
    *final* worst list, including bars pulled in by the fallback slot-filling:
    `worst_measures` ranks the whole set of measures and therefore keeps perfect
    bars on a clean take, so on a short 2-3 bar take every measure would otherwise
    show up twice, told both as the best and the worst thing in the take.

    A measure is a candidate only when it holds judged notes, so a bar the
    player never attempted (every verdict `MISSED`, hence zero timing
    measurements and `accuracy_pct = 0.0`) cannot appear as "best played".

    Two gates decide a win, because severity alone is not enough on a rough take:
    the trouble score must stay at or below `BEST_WIN_MAX_SEVERITY`, *and* the bar
    must reach `BEST_WIN_MIN_ACCURACY_PCT`. A bar of palm-muted chugs played open
    scores ~28 trouble with zero accurate notes — merely less bad, not clean — and
    the severity cap alone would present it as a win.
    """
    excluded_measures = set(excluded)
    candidates = [
        summary
        for summary in summaries
        if summary.measure not in excluded_measures
        and any(_is_judged(ev) for ev in summary.events)
        and summary.mean_severity <= BEST_WIN_MAX_SEVERITY
        and summary.accuracy_pct >= BEST_WIN_MIN_ACCURACY_PCT
    ]
    return sorted(
        candidates,
        key=lambda s: (
            s.mean_severity,
            -s.accuracy_pct,
            abs(s.mean_timing_error_ms),
            s.measure,
        ),
    )[:BEST_MEASURE_LIMIT]


def _pct(numerator: int, denominator: int) -> float:
    """Percentage clamped to [0, 100], with 0 for an empty denominator."""
    if denominator <= 0:
        return 0.0
    return max(0.0, min(100.0, 100.0 * numerator / denominator))


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def _std(values: list[float]) -> float:
    """Population standard deviation; 0.0 for fewer than two samples."""
    if len(values) < 2:
        return 0.0
    mean = _mean(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))
