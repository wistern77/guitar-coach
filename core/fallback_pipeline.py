"""Stage 5: build a `ReferenceScore` from a song recording instead of a tab file.

Pipeline
--------

1. **Stem separation.** `audio-separator` with the `mel_band_roformer` guitar
   model (`becruily`) isolates the electric guitar from the full mix into
   `work_dir`.
2. **Guitar transcription.** `muscriptor-large` runs on that isolated stem with
   `--instruments electric_guitar` and writes a reference MIDI inside `work_dir`.
3. **Beat quantization.** `librosa.beat.beat_track` estimates tempo and the beat
   grid from the separated stem; the MIDI notes are snapped onto a 4/4 grid at
   960 PPQ and mapped onto `ReferenceNote`, including MIDI pitch-bend wheel
   events converted into `is_bend`/`bend_semitones`.

Design notes / assumptions
--------------------------

* Both heavy backends are injectable (`separator_fn`, `transcriber_fn`) and
  lazy-imported/spawned inside the functions that use them, so importing this
  module never loads torch, downloads a checkpoint, or starts a subprocess.
  Neither `audio-separator` nor `muscriptor-large` is installed in this venv, so
  the default backends are exercised only on a machine with GPU + network; the
  quantization logic is unit-tested with stub backends.
* GPU: `device="cuda"` targets the Blackwell `sm_120` card. If a cuda attempt
  fails (no GPU, no driver, unsupported arch), the default separator retries
  once on CPU rather than aborting the run; an explicit `device="cpu"` skips
  the cuda attempt entirely.
* `librosa` is imported lazily because it pulls in numba and JIT-compiles on
  first use. If the stem cannot be decoded, or beat tracking finds no beats,
  the tempo falls back to the MIDI's own tempo marker and then to
  `DEFAULT_BPM` and the grid is anchored at 0.0 s. A stub/non-audio stem
  therefore degrades to MIDI-anchored timing instead of raising.
* Timing conventions are copied from Stage 1 (`docs/STAGE_NOTES.md`): `tick` is
  **within-measure** at 960 PPQ, `beat = tick / 960` (0-based quarter beats
  inside the measure), `measure` is 1-indexed, and `start_ms` is absolute song
  time derived from the quantized tick at `bpm` — never the raw MIDI time, so
  `start_ms` stays globally non-decreasing.
* Audio MIDI carries no fingering, so `string=1` and `fret=0` are defaults
  (per spec); `evaluator.py` never reads them, and `event_id` keeps the Stage 1
  format so it remains the join key for `EvaluatedEvent.ref_event_id`.
* Pitch bends are taken from the MIDI pitch-wheel events inside each note's
  window, assuming the General MIDI +/-2 semitone wheel range. `is_bend` is set
  only when the peak deviation is clearly audible (`BEND_MIN_SEMITONES`); below
  that `bend_semitones` is forced to 0.0, because `evaluator.py` subtracts
  `ref.bend_semitones * 100` from the pitch error even for non-bend references,
  so a stray wheel event would otherwise turn a clean hit into `WRONG_PITCH`.
* Notes outside `MIN_MIDI_NOTE..MAX_MIDI_NOTE` and zero-length notes are dropped
  rather than clamped, matching Stages 1 and 2. Duplicate pitches on the same
  quantized `(measure, tick)` are collapsed (longest duration wins) so
  `event_id` stays unique within the score.
* Every intermediate file — stem, MIDI, separator logs — is written inside
  `work_dir`; nothing outside it is created or deleted.
"""

from __future__ import annotations

import bisect
import shutil
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pretty_midi

from core.schemas import MAX_MIDI_NOTE, MIN_MIDI_NOTE, ReferenceNote, ReferenceScore

#: Stem-separation checkpoint: Mel Band Roformer guitar model (becruily).
SEPARATOR_MODEL: str = "mel_band_roformer_guitar_becruily.ckpt"
#: `muscriptor-large` instrument name for the electric guitar.
GUITAR_INSTRUMENT: str = "electric_guitar"
#: CLI fallback device when cuda is unavailable.
CPU_DEVICE: str = "cpu"
#: Default inference device on this machine (Blackwell sm_120).
DEFAULT_DEVICE: str = "cuda"

#: Stage 1 tick conventions: 960 PPQ, 4 quarter beats per measure, 4/4 grid.
PPQ: int = 960
BEATS_PER_MEASURE: int = 4
#: Notes are snapped to a 16th-note grid (960 / 4 = 240 ticks per quarter,
#: 60 ticks per 16th). Finer quantization keeps alternate-picking runs usable
#: while still absorbing the sub-frame onset jitter of the transcription model.
QUANTUM_TICKS: int = PPQ // 4 // 4

#: Used when neither beat tracking nor the MIDI carries a tempo.
DEFAULT_BPM: float = 120.0
#: Standard whammy-wheel travel, matching `transcribe_di`'s default range.
BEND_RANGE_SEMITONES: float = 2.0
#: Peak deviation required before a note counts as a bend. 50 cents is the
#: upper end of the magnitude guidance in Stage 2's integration notes; smaller
#: wheel movement is model jitter and must not shift the pitch target.
BEND_MIN_SEMITONES: float = 0.5
#: Raw 14-bit pitch-wheel scale (signed range [-8192, 8191]).
PITCH_BEND_MAX_RAW: int = 8192
#: Standard tuning, lowest string first, as emitted by Stage 1.
DEFAULT_TUNING_MIDI: tuple[int, ...] = (40, 45, 50, 55, 59, 64)
#: Audio has no artist metadata; the coach prompt only reads `song_title`.
UNKNOWN_ARTIST: str = "Unknown Artist"

#: `(audio, work_dir, device) -> guitar stem path`.
SeparatorFn = Callable[[Path, Path, str], Path]
#: `(guitar stem, work_dir) -> reference MIDI path`.
TranscriberFn = Callable[[Path, Path], Path]


class FallbackPipelineError(RuntimeError):
    """Raised when audio is missing, or separation/transcription/beat tracking fail."""


@dataclass(frozen=True)
class _QuantizedNote:
    """A MIDI note snapped onto the beat grid, before schema mapping."""

    measure: int
    tick: int
    start_ms: float
    duration_ms: float
    midi_note: int
    bend_semitones: float


# ---------------------------------------------------------------------------
# Default backends (heavy dependencies stay lazy)
# ---------------------------------------------------------------------------


def _resolve_separator_output(result: Any, work_dir: Path) -> Optional[Path]:
    """Find the separated guitar stem produced by `audio-separator`.

    `Separator.separate()` returns a file name, a list of names, or a path
    depending on the installed version, so the return value is resolved against
    `work_dir` first. If it gives nothing usable, the work directory is scanned
    for a written audio file whose name mentions the guitar instrument.
    """
    candidates: list[Path] = []
    if isinstance(result, (str, Path)):
        candidates.append(Path(result))
    elif isinstance(result, (list, tuple)):
        candidates.extend(Path(item) for item in result if isinstance(item, (str, Path)))

    for candidate in candidates:
        if candidate.is_file():
            return candidate
        if candidate.name:
            in_work_dir = work_dir / candidate.name
            if in_work_dir.is_file():
                return in_work_dir

    if not work_dir.is_dir():
        return None
    suffixes = {".wav", ".mp3", ".flac", ".ogg"}
    for path in sorted(work_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in suffixes:
            if GUITAR_INSTRUMENT.replace("_", "") in path.stem.lower().replace("_", ""):
                return path
    return None


def _build_separator(separator_class: Any, work_dir: Path, attempt: str) -> Any:
    """Instantiate `audio_separator.Separator`, keeping downloads/logs in `work_dir`.

    The constructor's keyword set differs between releases (`torch_device` in
    newer versions, `use_cuda` in older ones, and `model_dir`/`log_path` are not
    always accepted), so the variants are tried from most to least specific. The
    model directory and log directory are pinned inside `work_dir` so a first-run
    checkpoint download cannot litter the user's project.
    """
    pinned = {
        "output_dir": str(work_dir),
        "model_dir": str(work_dir / "models"),
        "log_path": str(work_dir / "logs"),
    }
    variants = [
        {**pinned, "torch_device": attempt},
        {**pinned, "use_cuda": attempt == DEFAULT_DEVICE},
        {"output_dir": str(work_dir), "use_cuda": attempt == DEFAULT_DEVICE},
    ]
    last_error: Exception | None = None
    for kwargs in variants:
        try:
            return separator_class(**kwargs)
        except TypeError as exc:
            last_error = exc
    raise FallbackPipelineError(
        f"Could not configure audio-separator for device {attempt}: {last_error}"
    )


def _default_separate(audio_path: Path, work_dir: Path, device: str) -> Path:
    """Run `audio-separator` with the Mel Band Roformer guitar checkpoint."""
    try:
        from audio_separator.separator import Separator
    except Exception as exc:
        raise FallbackPipelineError(
            "audio-separator is not installed; install it with `pip install "
            "audio-separator` (the first run downloads "
            f"{SEPARATOR_MODEL}), or pass `separator_fn`."
        ) from exc

    attempts = [device, CPU_DEVICE] if device != CPU_DEVICE else [CPU_DEVICE]
    last_error: Exception | None = None
    for attempt in attempts:
        try:
            separator = _build_separator(Separator, work_dir, attempt)
            separator.load_model(model_filename=SEPARATOR_MODEL)
            result = separator.separate(str(audio_path))
            stem = _resolve_separator_output(result, work_dir)
            if stem is not None:
                return stem
            last_error = FallbackPipelineError(
                f"stem separation produced no guitar output in {work_dir}"
            )
        except Exception as exc:  # torch/HF/model failures degrade to the next device
            last_error = exc

    raise FallbackPipelineError(
        f"Stem separation failed with {SEPARATOR_MODEL} on device "
        f"{'/'.join(attempts)}: {last_error}"
    )


def _default_transcribe(stem_path: Path, work_dir: Path) -> Path:
    """Run `muscriptor-large` on the isolated guitar stem and return its MIDI."""
    executable = shutil.which("muscriptor-large")
    if executable is None:
        raise FallbackPipelineError(
            "muscriptor-large is not installed; install it with `pip install "
            "muscriptor-large`, or pass `transcriber_fn`."
        )

    midi_path = work_dir / "reference.mid"
    command = [
        executable,
        str(stem_path),
        "--instruments",
        GUITAR_INSTRUMENT,
        "--output_path",
        str(midi_path),
    ]
    try:
        completed = subprocess.run(
            command,
            cwd=str(work_dir),
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        raise FallbackPipelineError(f"Could not run muscriptor-large: {exc}") from exc

    if completed.returncode != 0:
        stderr = (completed.stderr or "").strip()
        tail = stderr[-400:] if stderr else "no error output"
        raise FallbackPipelineError(
            f"muscriptor-large failed (exit {completed.returncode}) on {stem_path.name}: {tail}"
        )

    if midi_path.is_file():
        return midi_path
    # `--output_path` is relative to `cwd` in some releases; accept the default.
    fallback = work_dir / "data" / "generated_midi.mid"
    if fallback.is_file():
        return fallback
    raise FallbackPipelineError(
        f"muscriptor-large wrote no MIDI file in {work_dir} "
        f"(expected {midi_path.name})"
    )


# ---------------------------------------------------------------------------
# Beat grid estimation
# ---------------------------------------------------------------------------


def _midi_bpm(midi: pretty_midi.PrettyMIDI) -> float:
    """Tempo from the MIDI's own tempo markers, or `DEFAULT_BPM`."""
    try:
        _times, tempos = midi.get_tempo_changes()
    except Exception:
        return DEFAULT_BPM
    values = np.asarray(tempos, dtype=np.float64)
    if values.size == 0:
        return DEFAULT_BPM
    bpm = float(values[0])
    if not np.isfinite(bpm) or bpm <= 0.0:
        return DEFAULT_BPM
    return bpm


def _beat_track(audio_path: Path) -> tuple[float, tuple[float, ...]] | None:
    """`(tempo, beat times)` from librosa, or None when it cannot run.

    The tempo is derived from the median inter-beat interval rather than
    `beat_track`'s scalar estimate: the scalar can drift a few BPM off the real
    tempo, and a global tempo-based grid then accumulates error across a song
    (2% at 4 minutes is several seconds of misalignment, which would break the
    evaluator's ±120 ms hit window for late measures). The tracked beat times are
    local anchors, so quantization stays drift-free.
    """
    try:
        import librosa
    except Exception:
        # Import failure *or* an import-time warning escalated by `-W error`.
        return None
    try:
        signal, sample_rate = librosa.load(str(audio_path), sr=None, mono=True)
        if signal.size == 0:
            return None
        tempo, beats = librosa.beat.beat_track(y=signal, sr=sample_rate)
        beat_times = tuple(float(value) for value in librosa.frames_to_time(np.asarray(beats), sr=sample_rate))
        beat_times = tuple(value for value in beat_times if np.isfinite(value))

        scalar = float(np.asarray(tempo).ravel()[0])
        if beat_times:
            intervals = np.diff(np.asarray(beat_times, dtype=np.float64))
            intervals = intervals[intervals > 0.0]
            if intervals.size:
                bpm = 60.0 / float(np.median(intervals))
            else:
                bpm = scalar
        else:
            bpm = scalar
        if not np.isfinite(bpm) or bpm <= 0.0:
            return None
        return bpm, beat_times
    except Exception:
        # Undecodable audio, too short for beat tracking, or a backend failure:
        # degrade to the MIDI's tempo rather than aborting the reference build.
        return None


def _beat_grid(
    audio_candidates: Sequence[Path], fallback_bpm: float
) -> tuple[float, tuple[float, ...]]:
    """Tempo and tracked beat times, preferring separated audio over the raw mix."""
    for candidate in audio_candidates:
        tracked = _beat_track(candidate)
        if tracked is not None:
            return tracked
    return fallback_bpm, ()


# ---------------------------------------------------------------------------
# MIDI -> quantized notes
# ---------------------------------------------------------------------------


def _bend_semitones_within(bends: Sequence[Any], start_sec: float, end_sec: float) -> float:
    """Largest |bend| in semitones among wheel events inside the note window.

    Raw wheel values are 14-bit. `pretty_midi` stores them signed
    (`[-8192, 8191]`); files written by other tooling may carry the unsigned
    mido value (`[0, 16383]`, centre 8192), so a value above the signed ceiling
    is re-centred before conversion.
    """
    peak = 0.0
    for event in bends:
        time = float(event.time)
        if time < start_sec or time > end_sec:
            continue
        raw = float(event.pitch)
        if raw > float(PITCH_BEND_MAX_RAW):
            raw = raw - float(PITCH_BEND_MAX_RAW)
        raw = max(min(raw, float(PITCH_BEND_MAX_RAW)), -float(PITCH_BEND_MAX_RAW))
        semitones = abs(raw) / float(PITCH_BEND_MAX_RAW) * BEND_RANGE_SEMITONES
        if semitones > peak:
            peak = semitones
    return min(peak, BEND_RANGE_SEMITONES)


def _snap_tick(tick_float: float) -> int:
    """Round a continuous tick position onto the 16th-note grid.

    The result may be negative for audio earlier than the first tracked beat;
    callers clamp the position but keep the snapped *difference*, so a note
    inside the count-in does not collapse to zero length.
    """
    return int(round(tick_float / QUANTUM_TICKS)) * QUANTUM_TICKS


def _global_tick(seconds: float, beat_sec: float, beats: tuple[float, ...]) -> float:
    """Continuous tick position, anchored on the tracked beat grid.

    With beats tracked, each beat interval is interpolated locally, so tempo
    drift in the estimate cannot accumulate across the song. Without beats (or
    outside the tracked range) the grid tempo is used directly, anchored on the
    first tracked beat when there is one.
    """
    if not beats:
        return seconds / beat_sec * PPQ
    if seconds <= beats[0]:
        return (seconds - beats[0]) / beat_sec * PPQ
    if seconds >= beats[-1]:
        return (len(beats) - 1) * PPQ + (seconds - beats[-1]) / beat_sec * PPQ
    index = bisect.bisect_right(beats, seconds) - 1
    span = beats[index + 1] - beats[index]
    if span <= 0.0:
        return index * PPQ
    return index * PPQ + (seconds - beats[index]) / span * PPQ


def _quantize_midi(
    midi: pretty_midi.PrettyMIDI, bpm: float, beats: tuple[float, ...]
) -> list[_QuantizedNote]:
    """Snap MIDI notes onto the 4/4 beat grid, dropping unusable pitches."""
    beat_ms = 60_000.0 / bpm
    beat_sec = beat_ms / 1000.0
    measure_ticks = PPQ * BEATS_PER_MEASURE

    quantized: list[_QuantizedNote] = []
    for instrument in midi.instruments:
        if instrument.is_drum:
            continue
        bends = list(instrument.pitch_bends)
        for note in instrument.notes:
            pitch = int(note.pitch)
            if not MIN_MIDI_NOTE <= pitch <= MAX_MIDI_NOTE:
                continue
            start_sec = float(note.start)
            end_sec = float(note.end)
            if end_sec <= start_sec:
                continue

            raw_start = _snap_tick(_global_tick(start_sec, beat_sec, beats))
            raw_end = _snap_tick(_global_tick(end_sec, beat_sec, beats))
            # Notes earlier than the first tracked beat are clamped onto measure 1,
            # but their duration is kept from the raw grid difference, otherwise a
            # note fully inside the count-in would collapse to zero length.
            start_tick = max(raw_start, 0)
            duration_ms = max(raw_end - raw_start, 0) / PPQ * beat_ms

            measure = start_tick // measure_ticks + 1
            tick = start_tick % measure_ticks
            quantized.append(
                _QuantizedNote(
                    measure=measure,
                    tick=tick,
                    start_ms=start_tick / PPQ * beat_ms,
                    duration_ms=max(duration_ms, 0.0),
                    midi_note=pitch,
                    bend_semitones=_bend_semitones_within(bends, start_sec, end_sec),
                )
            )

    # Collapse duplicate pitches at the same quantized position, keeping the
    # longest note: `event_id` must stay unique within a score (Stage 1).
    best: dict[tuple[int, int, int], _QuantizedNote] = {}
    for note in quantized:
        key = (note.measure, note.tick, note.midi_note)
        current = best.get(key)
        if current is None or note.duration_ms > current.duration_ms:
            best[key] = note

    return sorted(best.values(), key=lambda note: (note.measure, note.tick, note.midi_note))


def _title_from_midi(midi: pretty_midi.PrettyMIDI, midi_path: Path) -> str:
    """Track name / text event when present, else the MIDI file's stem."""
    names = [instrument.name for instrument in midi.instruments if instrument.name]
    for event in midi.text_events:
        text = str(event.text).strip()
        if text:
            return text
    if names:
        return names[0]
    return midi_path.stem or "Audio reference"


def _artist_from_midi(midi: pretty_midi.PrettyMIDI) -> str:
    """Artist when the MIDI carries one; audio files usually do not."""
    texts = [str(event.text).strip() for event in midi.text_events]
    texts += [str(instrument.name).strip() for instrument in midi.instruments]
    for text in texts:
        lowered = text.lower()
        if lowered.startswith("artist:"):
            return text.split(":", 1)[1].strip() or UNKNOWN_ARTIST
        if lowered.startswith("by "):
            return text[3:].strip() or UNKNOWN_ARTIST
    return UNKNOWN_ARTIST


def _build_score(
    midi: pretty_midi.PrettyMIDI, midi_path: Path, bpm: float, beats: tuple[float, ...]
) -> ReferenceScore:
    """Map quantized MIDI notes onto `ReferenceNote`, grouping simultaneous notes."""
    notes = _quantize_midi(midi, bpm, beats)

    counts: dict[tuple[int, int], int] = {}
    for note in notes:
        counts[(note.measure, note.tick)] = counts.get((note.measure, note.tick), 0) + 1

    events: list[ReferenceNote] = []
    for note in notes:
        is_bend = note.bend_semitones >= BEND_MIN_SEMITONES
        chord_group_id = (
            f"m{note.measure}_t{note.tick}" if counts[(note.measure, note.tick)] > 1 else None
        )
        events.append(
            ReferenceNote(
                event_id=f"ref-{note.measure}-{note.tick}-1-{note.midi_note}",
                measure=note.measure,
                beat=note.tick / PPQ,
                tick=note.tick,
                start_ms=note.start_ms,
                duration_ms=note.duration_ms,
                bpm=bpm,
                midi_note=note.midi_note,
                string=1,
                fret=0,
                chord_group_id=chord_group_id,
                is_bend=is_bend,
                bend_semitones=note.bend_semitones if is_bend else 0.0,
            )
        )

    return ReferenceScore(
        title=_title_from_midi(midi, midi_path),
        artist=_artist_from_midi(midi),
        default_bpm=bpm,
        time_signature="4/4",
        tuning_midi=list(DEFAULT_TUNING_MIDI),
        events=events,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def extract_reference_from_audio(
    audio_path: Path,
    work_dir: Path,
    device: str = DEFAULT_DEVICE,
    *,
    separator_fn: SeparatorFn | None = None,
    transcriber_fn: TranscriberFn | None = None,
) -> ReferenceScore:
    """Build a reference score from a full song recording.

    Args:
        audio_path: The song recording to derive the reference from (WAV/MP3).
        work_dir: Directory holding every intermediate file (stem, MIDI). It is
            created if it does not exist.
        device: Inference device for stem separation; ``"cuda"`` by default, and
            the default backend retries on CPU if a cuda attempt fails.
        separator_fn: Override for stem separation, ``(audio, work_dir, device)
            -> stem path``. Defaults to `audio-separator`.
        transcriber_fn: Override for guitar transcription, ``(stem, work_dir)
            -> MIDI path``. Defaults to the `muscriptor-large` CLI.

    Returns:
        A `ReferenceScore` quantized onto a 4/4 grid at the tracked tempo. An
        empty MIDI yields `events=[]` with a valid `default_bpm`, so the
        evaluator still runs without dividing by zero.

    Raises:
        FallbackPipelineError: missing audio, separation failure, transcription
            failure, or an unreadable reference MIDI. Beat-tracking failure is
            *not* fatal: tempo falls back to the MIDI marker, then 120 BPM.
    """
    if not audio_path.is_file():
        raise FallbackPipelineError(f"Audio file not found: {audio_path}")

    try:
        work_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise FallbackPipelineError(f"Could not create the work directory {work_dir}: {exc}") from exc

    separator = separator_fn or _default_separate
    try:
        stem = Path(separator(audio_path, work_dir, device))
    except FallbackPipelineError:
        raise
    except Exception as exc:
        raise FallbackPipelineError(f"Stem separation failed: {exc}") from exc
    if not stem.is_file():
        raise FallbackPipelineError(f"Stem separation produced no guitar stem: {stem}")

    transcriber = transcriber_fn or _default_transcribe
    try:
        midi_path = Path(transcriber(stem, work_dir))
    except FallbackPipelineError:
        raise
    except Exception as exc:
        raise FallbackPipelineError(f"Guitar transcription failed: {exc}") from exc
    if not midi_path.is_file():
        raise FallbackPipelineError(f"Guitar transcription produced no MIDI: {midi_path}")

    try:
        midi = pretty_midi.PrettyMIDI(str(midi_path))
    except Exception as exc:
        raise FallbackPipelineError(
            f"Could not read the reference MIDI {midi_path.name}: {exc}"
        ) from exc

    bpm, beats = _beat_grid([stem, audio_path], _midi_bpm(midi))
    return _build_score(midi, midi_path, bpm, beats)
