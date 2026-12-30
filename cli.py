"""Stage 4 + Stage 5 — thin Typer/Rich wrapper over the pure core (`cli.py`).

Entry point declared in `pyproject.toml` as ``guitar-coach = "cli:app"``.

All business logic lives in `core/`; this module only parses arguments, calls
the core stages in order, and renders the result. The presentation-only
behaviours here are silencing `basic-pitch` / `audio-separator` /
`muscriptor-large` stdout chatter unless `--verbose` is passed, owning the temp
work directory used by `--from-audio`, and driving the step status spinners.

`analyze` takes the reference from either a tab file (`--tab`, Stage 1) or a song
recording (`--from-audio`, Stage 5); both feed the same
`SessionEvaluator` -> `generate_coaching_report` pipeline.

Two session-shaping behaviours live here because they are recording concerns, not
engine concerns:

* `--start-measure` trims the reference to the bar the player actually started
  from (practising a riff, not the whole song) and rebases its timings so that
  bar's first note sits at 0 ms.
* `--end-measure`, or the automatic trailing trim, drops the bars *after* the
  recording ends: a 45-second practice take of a 149-bar song would otherwise
  score ~115 unplayed measures as `MISSED` and report 0% accuracy.
* The count-in anchor is chosen by pitch-pattern cross-correlation rather than
  blindly on `events[0]`: a slow behind-the-nut intro bend is split into several
  staircase MIDI notes, so the first transcribed event is not the riff's downbeat
  and anchoring on it shifts every later note. Candidate offsets are scored by how
  many notes across the take pitch-match the reference; when nothing matches, the
  weak-leading-blip onset rule takes over.

Progressive difficulty (`--relaxed`, default `normal`, `--strict`) moves only the
judging bands: a first-pass run forgives placement, a perfected section demands it.
The tier also reaches the coach prompt, so the drill's tempo matches how forgiving
the verdicts were instead of describing a forgiving run as a precision problem.

Progress tracking: every saved log ends with a `<!-- telemetry: ... -->` comment, and
`analyze` reads the earlier logs of the same song slug from `practice_logs/` so the
coach gets a plain-English delta ("+14.0% fret accuracy", "Personal Best!"). Parsing
is regex-based on key=value pairs, so it never depends on the report's shape.
"""

from __future__ import annotations

import bisect
import contextlib
import io
import re
import shutil
import tempfile
from collections.abc import Iterator, Sequence
from datetime import datetime
from pathlib import Path
from typing import NamedTuple, Optional

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table

from core.coach import DEFAULT_MODEL, DEFAULT_TIMEOUT, CoachServiceError, generate_coaching_report
from core.di_transcriber import DiTranscriptionError, transcribe_di
from core.evaluator import SessionEvaluator
from core.fallback_pipeline import (
    DEFAULT_DEVICE,
    FallbackPipelineError,
    extract_reference_from_audio,
)
from core.schemas import DiffReport, ReferenceNote, ReferenceScore, StudentEvent
from core.tab_parser import TabParseError, list_tracks, parse_tab

app = typer.Typer(
    add_completion=False,
    help="Offline rock/metal guitar practice coach: tab vs dry DI take, then a drill.",
)
console = Console()

#: Directory for timestamped practice logs when `--out` is not given.
LOG_DIR: Path = Path("practice_logs")

#: Deterministic progress record written at the bottom of every saved log. An HTML
#: comment so the Markdown stays clean, and key=value pairs so parsing needs no
#: model of the report shape. `--out` files carry it too.
TELEMETRY_COMMENT_RE: re.Pattern[str] = re.compile(
    r"<!--\s*telemetry:\s*(?P<body>[^>]*)-->"
)


class PreviousTake(NamedTuple):
    """Numbers recovered from an earlier saved log of the same song."""

    fret_accuracy_pct: float
    rhythm_accuracy_pct: float
    overall_accuracy_pct: float
    tempo_scale: float
    effective_pocket_ms: float


def _telemetry_comment(report: DiffReport) -> str:
    """The `<!-- telemetry: ... -->` line for one take."""
    body = (
        f"fret={report.fret_accuracy_pct:.1f} "
        f"rhythm={report.rhythm_accuracy_pct:.1f} "
        f"overall={report.overall_accuracy_pct:.1f} "
        f"tempo_scale={report.tempo_scale:.2f} "
        f"pocket={report.effective_pocket_ms:.1f}"
    )
    return f"<!-- telemetry: {body} -->"


def _parse_telemetry(text: str) -> Optional[PreviousTake]:
    """Read the telemetry comment from a saved log, or `None` if it is absent/malformed."""
    match = TELEMETRY_COMMENT_RE.search(text)
    if match is None:
        return None
    values: dict[str, float] = {}
    for token in match.group("body").split():
        key, _, raw = token.partition("=")
        try:
            values[key] = float(raw)
        except ValueError:
            return None
    if {"fret", "rhythm", "overall"} - set(values):
        return None
    return PreviousTake(
        fret_accuracy_pct=values["fret"],
        rhythm_accuracy_pct=values["rhythm"],
        overall_accuracy_pct=values["overall"],
        tempo_scale=values.get("tempo_scale", 1.0),
        effective_pocket_ms=values.get("pocket", 0.0),
    )


def _previous_takes(slug: str, log_dir: Path = LOG_DIR) -> list[PreviousTake]:
    """Every parsable earlier take of the same song slug, oldest first.

    File names end in a `YYYYMMDD-HHMMSS` stamp, so lexical order is chronological.
    Logs from other songs, logs without a telemetry comment, and an absent
    directory all yield nothing: a first take simply has no progress to report.
    """
    if not log_dir.is_dir():
        return []
    takes: list[tuple[str, PreviousTake]] = []
    for path in sorted(log_dir.glob("*.md")):
        if not path.name.startswith(f"{slug}-"):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        parsed = _parse_telemetry(text)
        if parsed is not None:
            takes.append((path.name, parsed))
    return [parsed for _name, parsed in sorted(takes, key=lambda item: item[0])]


def _progress_delta(report: DiffReport, log_dir: Path = LOG_DIR) -> Optional[str]:
    """Plain-English progress against the previous take of this song.

    Fret accuracy is the headline because it separates 'the shape is learned' from
    'the pulse is late'. `Personal Best` is earned against *every* earlier take, not
    just the last one, so a bounce back up after a bad run does not claim a record.
    """
    takes = _previous_takes(_slug(report.song_title), log_dir)
    if not takes:
        return None
    last = takes[-1]
    best = PreviousTake(
        fret_accuracy_pct=max(take.fret_accuracy_pct for take in takes),
        rhythm_accuracy_pct=max(take.rhythm_accuracy_pct for take in takes),
        overall_accuracy_pct=max(take.overall_accuracy_pct for take in takes),
        tempo_scale=last.tempo_scale,
        effective_pocket_ms=min(take.effective_pocket_ms for take in takes),
    )
    fret_delta = report.fret_accuracy_pct - last.fret_accuracy_pct
    rhythm_delta = report.rhythm_accuracy_pct - last.rhythm_accuracy_pct
    parts = [
        f"{fret_delta:+.1f}% fret accuracy",
        f"{rhythm_delta:+.1f}% rhythm accuracy",
    ]
    if fret_delta < 0.0:
        parts.append("worse than your last take")
    elif fret_delta > 0.0:
        parts.append("better than your last take")
    else:
        parts.append("level with your last take")
    if report.fret_accuracy_pct > best.fret_accuracy_pct and report.overall_accuracy_pct >= best.overall_accuracy_pct:
        parts.insert(0, "Personal Best!")
    return " ".join(parts)

#: Below this, a leading onset is considered incidental noise rather than playing.
#: Stage 2 reports `onset_strength` from the pitch contour's peak amplitude, and a
#: string touch or pick scrape typically lands under 0.35.
PRE_ROLL_MIN_STRENGTH: float = 0.35
#: A note shorter than this is a scrape/blip, not a fretted note the player meant.
PRE_ROLL_MIN_DURATION_MS: float = 50.0
#: How far ahead of a weak leading blip to look for the real first note. A scrape
#: immediately before the riff is discarded; a weak but isolated onset (sparse
#: playing with nothing following) stays the anchor.
PRE_ROLL_LOOKAHEAD_MS: float = 500.0
#: A soft attack can still be a played note: a slow behind-the-nut bend on the
#: low E ramps up over hundreds of ms, so `basic-pitch` reports a low onset
#: probability while the note itself is confident. `confidence >= 0.35` is the
#: same gate Stage 2 uses for sustained notes.
PRE_ROLL_MIN_CONFIDENCE: float = 0.35
#: Grace period after the last audible note of the take. Reference measures that
#: start beyond it were never attempted, so grading them would report a practice
#: take of one riff as a 0% run through the whole song.
TRAILING_UNPLAYED_MARGIN_MS: float = 2000.0


class DifficultyTier(NamedTuple):
    """Judging thresholds for one difficulty tier of the same session engine.

    A tier moves the bands and, at the forgiving tiers, what a verdict *costs*:
    anchoring, chord matching, tail trimming and the coaching contract stay
    identical, so a relaxed first pass and a strict run of the same riff are
    comparable rather than two different pipelines.
    """

    label: str
    hit_band_ms: float
    hit_window_ms: float
    bend_tolerance_cents: float
    #: Count a `HIT` toward the clean score even when it carries `OVER_BENT`,
    #: `UNDER_BENT` or `MISSING_PALM_MUTE`. The flags stay on the verdict and in
    #: `detected_habits`, so the coach still drills them; they just stop costing.
    forgive_technique_in_clean_score: bool = False
    #: Credit a chord group whose remaining strings the transcriber never reported
    #: (a 3-string power chord whose octave disappears on dry DI) instead of
    #: scoring them as missed notes.
    chord_partial_credit: bool = False
    #: How many landed notes a chord group needs to earn that credit. `--relaxed`
    #: drops it to 1: the Songsterr Iron Man lead track stores 2-note
    #: `root + 5th` groups and `basic-pitch` frequently reports one pitch of the
    #: strum, so "one string landed" is a transcription gap, not an abandoned chord.
    chord_partial_min_hits: int = 2
    #: Accept a note played exactly one octave from the reference pitch as a pitch
    #: match instead of `WRONG_PITCH`. Dry DI low E/A power chords make
    #: `basic-pitch` lock onto the octave harmonic of the root.
    allow_octave_equivalence: bool = False


#: First-pass learning: the shape counts, exact placement does not. Live BOSS ME-80
#: calibration (`ai_good.wav`) held a 133.4 ms timing pocket across 111 pitch-matched
#: notes — musical playing that the old 120 ms band scored as rushing — so the band
#: sits above that pocket, and a flagged bend or a dropped chord octave coaches
#: without costing the score.
RELAXED_TIER: DifficultyTier = DifficultyTier(
    "relaxed", 165.0, 260.0, 85.0, True, True, 1, True
)
#: Everyday practice. Slightly wider than the engine's own defaults (85 / 160 / 40),
#: which stay as the conservative fallback for fixtures and a v2 feed that names no
#: tier; `analyze` always passes this tier explicitly.
NORMAL_TIER: DifficultyTier = DifficultyTier(
    "normal", 95.0, 180.0, 50.0, False, True, 2, False
)
#: Perfected section: the tightest band `basic-pitch` can honestly support, given
#: its ~11.6 ms contour grid plus filter ringing (~15-20 ms) on top of human timing.
#: Nothing is forgiven here — a missed chord string and a short bend are defects.
STRICT_TIER: DifficultyTier = DifficultyTier(
    "strict", 55.0, 120.0, 25.0, False, False, 2, False
)

#: Onsets at least this strong are trusted as candidates for the pitch-pattern
#: anchor. Below it a blip may be ring rather than playing.
ANCHOR_PATTERN_MIN_STRENGTH: float = 0.40
#: How many student onsets and reference notes seed the candidate offsets. The
#: riff's opening bars identify the alignment; later notes only verify it.
ANCHOR_PATTERN_EVENT_LIMIT: int = 12
ANCHOR_PATTERN_REF_LIMIT: int = 12
#: Default pitch-matched reference window for the anchor search: the `normal`
#: tier's `hit_window_ms`, so scoring uses the same window the matcher will later
#: judge with. `--strict`/`--relaxed` pass their own window through.
ANCHOR_PATTERN_MATCH_WINDOW_MS: float = NORMAL_TIER.hit_window_ms
#: Offsets matching fewer notes than this are rejected; the onset-only anchor is
#: better than a coincidence that lines nothing up.
ANCHOR_PATTERN_MIN_MATCHES: int = 2


class Alignment(NamedTuple):
    """Recording→song offset, the onset it implies, and the events worth judging."""

    offset_ms: Optional[float]
    anchor_ms: Optional[float]
    played: list[StudentEvent]
    pattern_matches: int


def _fail(message: str) -> None:
    """Print a rich error and exit with code 1."""
    console.print(f"[bold red]Error:[/bold red] {message}")
    raise typer.Exit(code=1)


@contextlib.contextmanager
def _step(message: str, verbose: bool) -> Iterator[None]:
    """Run one pipeline stage behind a status spinner.

    On a quiet run the stage shows a live spinner and then a ticked line, so the
    user sees progress without `basic-pitch`'s chatter. With `--verbose` only a
    plain line precedes the stage, leaving the underlying library output visible.
    """
    if verbose:
        console.print(f"[dim]{message}[/dim]")
        yield
        return
    with console.status(message):
        yield
    console.print(f"[dim]\u2714 {message}[/dim]")


def _slug(title: str) -> str:
    """File-name-safe form of a song title."""
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return slug[:48] or "take"


def _log_path(song_title: str, out: Optional[Path]) -> Path:
    """Timestamped log path, honouring an explicit `--out`."""
    if out is not None:
        return out
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return LOG_DIR / f"{_slug(song_title)}-{stamp}.md"


def _write_log(markdown: str, report: DiffReport, out: Optional[Path]) -> Path:
    """Save the coaching Markdown plus the deterministic telemetry comment.

    The comment is what the next take of the same song reads back to compute a
    progress delta, so it is written for `--out` paths as well as the timestamped
    logs in `practice_logs/`.
    """
    path = _log_path(report.song_title, out)
    if path.parent != Path(""):
        path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(markdown + "\n\n" + _telemetry_comment(report) + "\n", encoding="utf-8")
    return path


def _transcribe(di_path: Path, verbose: bool) -> list[StudentEvent]:
    """Run Stage 2, redirecting `basic-pitch`'s stdout chatter unless verbose."""
    if verbose:
        return transcribe_di(di_path)
    with contextlib.redirect_stdout(io.StringIO()):
        return transcribe_di(di_path)


def _reference_from_tab(tab: Path, track: int, verbose: bool) -> ReferenceScore:
    """Run Stage 1, rejecting a percussion track before any audio is read."""
    try:
        score = parse_tab(tab, track_index=track)
    except TabParseError as exc:
        _fail(str(exc))
        return

    # A drum track has no pitches to diff; fail early with a readable message.
    try:
        selected = {entry["index"]: entry for entry in list_tracks(tab)}
    except TabParseError:
        selected = {}
    if selected.get(track, {}).get("is_percussion"):
        _fail(
            f"track {track} is a percussion track ('{selected[track]['name']}'); "
            "choose a guitar track"
        )
        return

    if verbose:
        console.print(f"[dim]Parsed {score.note_count()} reference notes from '{score.title}'.[/dim]")
    return score


def _extract_reference(
    audio_path: Path, work_dir: Path, device: str, verbose: bool
) -> ReferenceScore:
    """Run Stage 5, redirecting separator/transcriber chatter unless verbose."""
    if verbose:
        return extract_reference_from_audio(audio_path, work_dir, device=device)
    with contextlib.redirect_stdout(io.StringIO()):
        return extract_reference_from_audio(audio_path, work_dir, device=device)


def _trim_to_start_measure(
    score: ReferenceScore, start_measure: int
) -> ReferenceScore:
    """Drop earlier measures and rebase timings so `start_measure` begins at 0 ms.

    A player warming up on one riff records only that section; comparing it
    against the full song's timeline would score the riff's first note as
    thousands of ms late. Musical fields (`measure`, `beat`, `tick`) stay as the
    tab states them so the coaching report still names real measure numbers.
    """
    kept = [event for event in score.events if event.measure >= start_measure]
    if not kept:
        return score.model_copy(update={"events": []})
    origin = min(event.start_ms for event in kept)
    rebased = [
        event.model_copy(update={"start_ms": event.start_ms - origin}) for event in kept
    ]
    return score.model_copy(update={"events": rebased})


def _trim_to_end_measure(score: ReferenceScore, end_measure: int) -> ReferenceScore:
    """Drop measures after `end_measure`.

    The mirror of `--start-measure` for a take that stops mid-song: bars past the
    player's last note are never attempted, so they must not be graded. Measure
    numbers of the kept notes stay as the tab states them.
    """
    return score.model_copy(
        update={"events": [event for event in score.events if event.measure <= end_measure]}
    )


def _play_horizon_ms(
    events: list[StudentEvent],
    anchor: Optional[float],
    tempo_scale: float,
    margin_ms: float = TRAILING_UNPLAYED_MARGIN_MS,
) -> Optional[float]:
    """Rebased reference `start_ms` beyond which the take cannot have reached.

    The evaluator maps a recording onset `r` to song time `r - anchor` and compares
    it against `start_ms / tempo_scale`, so the reference position corresponding to
    the take's last audible note is `(last_r - anchor + margin) * tempo_scale`. The
    margin absorbs a held final note, an untranscribed decay tail, and the ~15 ms
    DI onset error. Returns `None` for a silent take, where nothing may be trimmed.
    """
    if not events:
        return None
    last_ms = max(
        event.offset_ms if event.offset_ms is not None else event.onset_ms for event in events
    )
    return (last_ms - (anchor or 0.0) + margin_ms) * tempo_scale


def _trim_unplayed_tail(score: ReferenceScore, horizon_ms: Optional[float]) -> ReferenceScore:
    """Drop trailing measures whose *first* note sits past the take's horizon.

    Whole measures are removed, never part of one: a bar the player started stays
    fully graded so its misses and rushes remain visible, while bars that begin
    after the recording ends are unattempted and would otherwise be mass `MISSED`.
    """
    if horizon_ms is None:
        return score
    first_start: dict[int, float] = {}
    for event in score.events:
        current = first_start.get(event.measure)
        if current is None or event.start_ms < current:
            first_start[event.measure] = event.start_ms
    attempted = [
        measure for measure, start_ms in first_start.items() if start_ms <= horizon_ms
    ]
    if not attempted:
        return score
    last_attempted = max(attempted)
    if last_attempted == max(first_start):
        return score
    return score.model_copy(
        update={"events": [event for event in score.events if event.measure <= last_attempted]}
    )


def _trim_to_played_span(
    score: ReferenceScore,
    events: list[StudentEvent],
    anchor: Optional[float],
    tempo_scale: float,
    end_measure: Optional[int],
    verbose: bool,
) -> ReferenceScore:
    """Grade only the measures the take actually attempted.

    An explicit `--end-measure` wins; otherwise the horizon is derived from the
    last audible note, so a partial practice take needs no extra flag.
    """
    before = len(score.measures())
    if end_measure is not None:
        trimmed = _trim_to_end_measure(score, end_measure)
    else:
        trimmed = _trim_unplayed_tail(score, _play_horizon_ms(events, anchor, tempo_scale))
    if verbose and len(trimmed.measures()) < before:
        dropped = before - len(trimmed.measures())
        console.print(
            f"[dim]Reference trimmed to {len(trimmed.measures())} measures "
            f"({dropped} unplayed trailing measure(s) dropped).[/dim]"
        )
    return trimmed


def _is_real_onset(event: StudentEvent) -> bool:
    """Whether an onset looks like intended playing rather than a stray touch.

    A real note needs *either* a loud attack (`onset_strength`) or a confident
    pitch (`confidence`), plus a sustain when the front end reported a note end.
    Stage 2 reports `onset_strength` from the onset-probability peak, and a
    behind-the-nut bend or a gently pulled low E has a soft attack, so strength
    alone would skip it and anchor measure 1 on the main riff instead. A scrape
    or string touch is weak on both counts and stays rejected.

    `offset_ms=None` means the front end reported onset-only (a note still
    ringing), so its duration is unknown and it is judged on attack alone.
    """
    if event.onset_strength < PRE_ROLL_MIN_STRENGTH and event.confidence < PRE_ROLL_MIN_CONFIDENCE:
        return False
    if event.offset_ms is None:
        return True
    return event.offset_ms - event.onset_ms >= PRE_ROLL_MIN_DURATION_MS


def _anchor_onset_ms(events: list[StudentEvent]) -> Optional[float]:
    """Recording time of the onset that measure 1 should be anchored to.

    Weak leading events are skipped only when a real note follows them within
    `PRE_ROLL_LOOKAHEAD_MS`, so a pick scrape just before the riff cannot drag
    the whole session off by hundreds of ms. A slow behind-the-nut bend is kept
    even with a soft attack because its `confidence` is high. A weak onset with
    nothing following it is still the best available anchor, and if every event
    is weak the first one wins (the previous behaviour).
    """
    for index, event in enumerate(events):
        if _is_real_onset(event):
            return event.onset_ms
        stronger_follows = any(
            _is_real_onset(later)
            and later.onset_ms - event.onset_ms <= PRE_ROLL_LOOKAHEAD_MS
            for later in events[index + 1 :]
        )
        if not stronger_follows:
            return event.onset_ms
    return events[0].onset_ms if events else None


def _anchored_events(
    events: list[StudentEvent],
) -> tuple[Optional[float], list[StudentEvent]]:
    """Count-in anchor plus the events worth judging.

    Weak blips *before* the anchor are dropped: a stray string touch is not
    playing, and judging it would emit an `EXTRA_NOTE` verdict that sends the
    coach chasing a phantom technique problem. Events at or after the anchor are
    always judged, weak or not.
    """
    anchor = _anchor_onset_ms(events)
    if anchor is None:
        return None, []
    return anchor, [event for event in events if event.onset_ms >= anchor]


def _pattern_pitch_matches(ref: ReferenceNote, event: StudentEvent) -> bool:
    """Whether a student note could carry this reference note's pitch.

    Mirrors `SessionEvaluator._pitch_matches`: a reference bend explains any base
    pitch difference, so a staircase of split bend notes still lines up with it.
    """
    return ref.is_bend or event.midi_note == ref.midi_note


def _score_anchor_offset(
    offset_ms: float,
    events: Sequence[StudentEvent],
    scaled_starts: Sequence[float],
    refs: Sequence[tuple[float, ReferenceNote]],
    window_ms: float = ANCHOR_PATTERN_MATCH_WINDOW_MS,
) -> tuple[int, float]:
    """Notes that pitch-match a *distinct* reference within the hit window.

    Returns `(matches, total_abs_timing_error_ms)`. Matching is one-to-one and in
    onset order, exactly like `SessionEvaluator`: each reference note is consumed
    once. Without that, a reference bend — which explains any pitch difference —
    matches every split note of a staircase bend at the window edge and drags the
    whole timeline a frame or two off.
    """
    matches = 0
    error_ms = 0.0
    consumed = [False] * len(refs)
    for event in events:
        song_ms = event.onset_ms - offset_ms
        low = bisect.bisect_left(scaled_starts, song_ms - window_ms)
        high = bisect.bisect_right(scaled_starts, song_ms + window_ms)
        best: Optional[tuple[float, int]] = None
        for slot in range(low, high):
            if consumed[slot]:
                continue
            start, ref = refs[slot]
            if not _pattern_pitch_matches(ref, event):
                continue
            distance = abs(song_ms - start)
            if best is None or distance < best[0]:
                best = (distance, slot)
        if best is not None:
            consumed[best[1]] = True
            matches += 1
            error_ms += best[0]
    return matches, error_ms


def _find_best_anchor_offset(
    events: list[StudentEvent],
    score: ReferenceScore,
    tempo_scale: float,
    window_ms: float = ANCHOR_PATTERN_MATCH_WINDOW_MS,
) -> Optional[tuple[float, int]]:
    """Pitch-pattern alignment: candidate offsets scored across the whole take.

    Anchoring on `events[0]` fails on real DI takes: the Iron Man intro's slow
    behind-the-nut bend is split into several staircase notes, so the first event
    is not the riff's downbeat, and a rushed or late start moves the whole
    timeline. Instead each strong early onset is tried against each early
    reference note, and every candidate offset is scored by how many notes over
    the *whole* take pitch-match a reference within `window_ms`.
    The best match count wins; ties break toward the smallest total timing error.

    Returns `(offset_ms, matches)`, or `None` when nothing identifies an alignment
    (silent take, empty reference, or no confident onset), leaving the caller to
    fall back to the onset-only anchor.
    """
    if not events or not score.events:
        return None

    refs = sorted(score.events, key=lambda ref: (ref.start_ms / tempo_scale, ref.start_ms))
    scaled_starts = [ref.start_ms / tempo_scale for ref in refs]
    scored_refs = list(zip(scaled_starts, refs))

    candidates = [event for event in events if event.onset_strength >= ANCHOR_PATTERN_MIN_STRENGTH]
    if not candidates:
        return None

    best: Optional[tuple[float, int]] = None
    best_error = 0.0
    seen: set[float] = set()
    for event in candidates[:ANCHOR_PATTERN_EVENT_LIMIT]:
        for ref in refs[:ANCHOR_PATTERN_REF_LIMIT]:
            offset = event.onset_ms - ref.start_ms / tempo_scale
            if offset in seen:
                continue
            seen.add(offset)
            matches, error_ms = _score_anchor_offset(
                offset, events, scaled_starts, scored_refs, window_ms
            )
            if matches < ANCHOR_PATTERN_MIN_MATCHES:
                continue
            if best is None or matches > best[1] or (matches == best[1] and error_ms < best_error):
                best = (offset, matches)
                best_error = error_ms
    return best


def _session_alignment(
    events: list[StudentEvent],
    score: ReferenceScore,
    tempo_scale: float,
    hit_window_ms: float = ANCHOR_PATTERN_MATCH_WINDOW_MS,
) -> Alignment:
    """Offset, anchor onset, and the judged events for one take.

    The pitch-pattern search runs first; when it finds nothing (sparse playing,
    no confident onsets, or an empty audio reference) the session falls back to
    the onset-only anchor, which still ignores a weak leading blip. The anchor
    implied by a pattern offset is the recording time of the reference's first
    note under that offset, so the trailing-measure horizon sees a real onset.
    `hit_window_ms` is the tier's match window, so the search correlates with the
    same distance the evaluator will later judge against.
    """
    anchor = _anchor_onset_ms(events)
    if anchor is None:
        return Alignment(None, None, [], 0)
    if not score.events:
        # Nothing to align against: song time equals recording time so every note
        # is an EXTRA_NOTE, exactly as `align_count_in` behaves on an empty score.
        return Alignment(0.0, anchor, [event for event in events if event.onset_ms >= anchor], 0)

    first_scaled = min(ref.start_ms / tempo_scale for ref in score.events)
    pattern = _find_best_anchor_offset(events, score, tempo_scale, hit_window_ms)
    if pattern is not None:
        offset, matches = pattern
        anchor = offset + first_scaled
    else:
        offset = anchor - first_scaled
        matches = 0
    return Alignment(offset, anchor, [event for event in events if event.onset_ms >= anchor], matches)


def _evaluate(
    score: ReferenceScore,
    events: list[StudentEvent],
    tempo_scale: float,
    tier: DifficultyTier = NORMAL_TIER,
) -> DiffReport:
    """Run Stage 3 causally: align once, then feed events in order.

    The tier supplies the clean band, the match window and the bend tolerance; the
    anchor search uses the same window so alignment and judging agree.
    """
    evaluator = SessionEvaluator(
        score,
        tempo_scale=tempo_scale,
        hit_window_ms=tier.hit_window_ms,
        hit_band_ms=tier.hit_band_ms,
        bend_tolerance_cents=tier.bend_tolerance_cents,
        forgive_technique_in_clean_score=tier.forgive_technique_in_clean_score,
        chord_partial_credit=tier.chord_partial_credit,
        chord_partial_min_hits=tier.chord_partial_min_hits,
        allow_octave_equivalence=tier.allow_octave_equivalence,
    )
    alignment = _session_alignment(events, score, tempo_scale, tier.hit_window_ms)
    if alignment.offset_ms is not None:
        evaluator.align_to_offset(alignment.offset_ms)
        for event in alignment.played:
            evaluator.process_event(event)
    # Terminal call: flushes every reference note the student never played.
    return evaluator.generate_report()


@app.command()
def tracks(
    tab_file: Path = typer.Argument(
        ...,
        exists=True,
        readable=True,
        help="Tab file (.gp3/.gp4/.gp5/.gp/.gpx) to describe.",
    ),
) -> None:
    """List the tracks in a tab file with instrument, tuning and measure count."""
    try:
        entries = list_tracks(tab_file)
    except TabParseError as exc:
        _fail(str(exc))
        return

    table = Table(title=f"Tracks in {tab_file.name}", header_style="bold magenta")
    table.add_column("Index", justify="right")
    table.add_column("Name")
    table.add_column("Instrument")
    table.add_column("Tuning (MIDI, low→high)")
    table.add_column("Measures", justify="right")
    table.add_column("Percussion")

    for entry in entries:
        tuning = ", ".join(str(midi) for midi in entry["tuning_midi"])
        table.add_row(
            str(entry["index"]),
            entry["name"],
            entry["instrument"],
            tuning,
            str(entry["measure_count"]),
            "[yellow]yes[/yellow]" if entry["is_percussion"] else "no",
        )

    console.print(table)
    if any(entry["is_percussion"] for entry in entries):
        console.print("[dim]Percussion tracks are skipped by `analyze`.[/dim]")


@app.command()
def analyze(
    tab: Optional[Path] = typer.Option(
        None,
        "--tab",
        exists=True,
        readable=True,
        help="Reference tab file. Mutually exclusive with --from-audio.",
    ),
    from_audio: Optional[Path] = typer.Option(
        None,
        "--from-audio",
        exists=True,
        readable=True,
        help="Song recording to build the reference from (stem separation + "
        "guitar transcription). Mutually exclusive with --tab.",
    ),
    track: int = typer.Option(0, "--track", help="Track index to evaluate (tab only)."),
    start_measure: int = typer.Option(
        1,
        "--start-measure",
        help="First measure the take actually plays. Earlier measures are dropped "
        "and this measure's first note becomes 0 ms.",
    ),
    end_measure: Optional[int] = typer.Option(
        None,
        "--end-measure",
        help="Last measure the take actually plays. Later measures are dropped; "
        "without it, measures starting more than 2000 ms after the take's last "
        "audible note are dropped automatically.",
    ),
    di: Path = typer.Option(
        ...,
        "--di",
        exists=True,
        readable=True,
        help="Dry DI recording of the take (WAV).",
    ),
    device: str = typer.Option(
        DEFAULT_DEVICE,
        "--device",
        help="Inference device for stem separation; falls back to CPU if cuda fails.",
    ),
    work_dir: Optional[Path] = typer.Option(
        None,
        "--work-dir",
        help="Directory for audio/MIDI intermediates (default: a temp dir that is removed).",
    ),
    tempo_scale: float = typer.Option(
        1.0,
        "--tempo-scale",
        help="Student tempo relative to the tab: 2.0 = played twice as fast.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Perfected section: clean band +/-55 ms, match window +/-120 ms, "
        "bend tolerance 25 cents; every technique flag, every missed chord "
        "string and every octave voicing costs accuracy. Mutually exclusive "
        "with --relaxed.",
    ),
    relaxed: bool = typer.Option(
        False,
        "--relaxed",
        help="First-pass learning: clean band +/-165 ms, match window +/-260 ms, "
        "bend tolerance 85 cents; bends and palm mutes are still reported for "
        "coaching but do not cost the score, a chord group needs only 1 landed "
        "string to be credited, and a note an octave from the tab pitch counts "
        "as played instead of wrong. Mutually exclusive with --strict.",
    ),
    model: str = typer.Option(DEFAULT_MODEL, "--model", help="Ollama model tag."),
    out: Optional[Path] = typer.Option(
        None, "--out", help="Write the report to this path instead of a timestamped log."
    ),
    verbose: bool = typer.Option(
        False, "--verbose", help="Show transcriber and evaluator chatter."
    ),
) -> None:
    """Score a dry DI take against a reference and print a coaching drill."""
    if tempo_scale <= 0.0:
        _fail(f"--tempo-scale must be > 0, got {tempo_scale}")
        return
    if start_measure < 1:
        _fail(f"--start-measure must be >= 1, got {start_measure}")
        return
    if end_measure is not None:
        if end_measure < 1:
            _fail(f"--end-measure must be >= 1, got {end_measure}")
            return
        if end_measure < start_measure:
            _fail(
                f"--end-measure {end_measure} is before --start-measure {start_measure}; "
                "nothing left to score"
            )
            return
    if tab is not None and from_audio is not None:
        _fail("--tab and --from-audio are mutually exclusive; choose one reference source")
        return
    if tab is None and from_audio is None:
        _fail("provide a reference source: --tab <file> or --from-audio <file>")
        return

    if strict and relaxed:
        _fail("--strict and --relaxed are mutually exclusive; choose one difficulty tier")
        return
    tier = STRICT_TIER if strict else RELAXED_TIER if relaxed else NORMAL_TIER
    if verbose:
        console.print(
            f"[dim]Difficulty tier: {tier.label} "
            f"(clean band +/-{tier.hit_band_ms:.0f} ms, match window +/-{tier.hit_window_ms:.0f} ms, "
            f"bend tolerance {tier.bend_tolerance_cents:.0f} cents, technique flags "
            f"{'forgiven' if tier.forgive_technique_in_clean_score else 'scored'}, "
            f"partial chords {'credited' if tier.chord_partial_credit else 'scored'}"
            f"{f' (needs {tier.chord_partial_min_hits} landed string(s))' if tier.chord_partial_credit else ''}, "
            f"octaves {'count as played' if tier.allow_octave_equivalence else 'scored as wrong pitch'}).[/dim]"
        )

    # Intermediates live in a temp work dir created only for the audio path and
    # removed afterwards, so nothing leaks into the user's project directory.
    temp_dir: Optional[Path] = None
    try:
        if tab is not None:
            with _step("Parsing reference...", verbose):
                score = _reference_from_tab(tab, track, verbose)
        elif from_audio is not None:
            if work_dir is None:
                temp_dir = Path(tempfile.mkdtemp(prefix="guitar-coach-fallback-"))
                work = temp_dir
            else:
                work = work_dir
            try:
                with _step("Separating stems and transcribing reference audio...", verbose):
                    score = _extract_reference(from_audio, work, device, verbose)
            except FallbackPipelineError as exc:
                _fail(str(exc))
                return
            if verbose:
                console.print(
                    f"[dim]Built {score.note_count()} reference notes from "
                    f"'{from_audio.name}' at {score.default_bpm:.1f} BPM.[/dim]"
                )
            if score.note_count() == 0:
                console.print(
                    "[yellow]No guitar notes were transcribed from the audio reference — "
                    "every tab note will be scored as MISSED.[/yellow]"
                )
    finally:
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)

    # Anchor the timeline on the bar the player actually started from, so a
    # partial take (or a count-in before the riff) is not scored against measure 1.
    # An already-empty reference stays empty: the warning path below keeps running
    # so the coach still gets a plan rather than the CLI exiting.
    if score.note_count() > 0:
        last_measure = max(score.measures(), default=0)
        trimmed = _trim_to_start_measure(score, start_measure)
        if trimmed.note_count() == 0:
            _fail(
                f"--start-measure {start_measure} is past the last measure ({last_measure}) of "
                f"'{score.title}'; nothing left to score"
            )
            return
        score = trimmed
        if verbose and start_measure > 1:
            console.print(
                f"[dim]Reference trimmed to measure {start_measure}+ "
                f"({score.note_count()} notes).[/dim]"
            )

    with _step("Transcribing BOSS ME-80 DI audio...", verbose):
        try:
            events = _transcribe(di, verbose)
        except DiTranscriptionError as exc:
            _fail(str(exc))
            return

    if verbose:
        console.print(f"[dim]Transcribed {len(events)} student events.[/dim]")
    elif not events:
        console.print(
            "[yellow]No notes were transcribed from the DI file — "
            "check the recording level.[/yellow]"
        )

    alignment = _session_alignment(events, score, tempo_scale, tier.hit_window_ms)
    anchor = alignment.anchor_ms
    if verbose and anchor is not None:
        if alignment.pattern_matches:
            console.print(
                f"[dim]Pitch-pattern anchor: offset {alignment.offset_ms:.0f} ms "
                f"({alignment.pattern_matches} pitch-matched note(s)).[/dim]"
            )
        dropped = len(events) - len(alignment.played)
        if dropped:
            console.print(
                f"[dim]Ignored {dropped} weak leading blip(s); anchored at {anchor:.0f} ms.[/dim]"
            )

    # Grade only the bars the take attempted. A 45-second practice run of a
    # 6-minute song would otherwise score ~115 unplayed measures as MISSED and
    # report 0% accuracy, with `worst_measures` full of bars nobody played.
    # A silent take keeps the existing warn-and-score-all path, since there is no
    # horizon to derive and the coach still needs a plan.
    if score.note_count() > 0:
        score = _trim_to_played_span(
            score, events, anchor, tempo_scale, end_measure, verbose
        )

    with _step("Evaluating performance...", verbose):
        try:
            report = _evaluate(score, events, tempo_scale, tier)
        except ValueError as exc:
            _fail(str(exc))
            return

    progress_delta = _progress_delta(report)
    if verbose and progress_delta:
        console.print(f"[dim]Progress vs last take: {progress_delta}[/dim]")

    with _step(f"Generating Qwen coaching report... ({model})", verbose):
        try:
            markdown = generate_coaching_report(
                report,
                model=model,
                timeout=DEFAULT_TIMEOUT,
                hit_band_ms=tier.hit_band_ms,
                difficulty_label=tier.label,
                progress_delta=progress_delta,
            )
        except CoachServiceError as exc:
            _fail(str(exc))
            return

    console.print(Markdown(markdown))

    # The advice is already on screen, so a failed log write is reported rather
    # than allowed to raise a traceback after the report has been delivered.
    try:
        log_path = _write_log(markdown, report, out)
    except OSError as exc:
        _fail(f"could not write the practice log: {exc}")
        return
    console.print(f"\n[dim]Practice log written to {log_path}[/dim]")


if __name__ == "__main__":  # pragma: no cover
    app()
