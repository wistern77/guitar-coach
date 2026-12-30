"""Unit tests for Stage 5 (`core/fallback_pipeline.py` and the CLI `--from-audio` path).

The stem separator and the guitar transcriber are injected as stubs, so no GPU,
no model download and no subprocess is touched. The MIDI is written with
`pretty_midi` and read back by the real parser, which keeps the quantization,
pitch-bend and chord-grouping assertions honest.
"""

from __future__ import annotations

import ast
import tempfile
from pathlib import Path

import pretty_midi
import pytest
from typer.testing import CliRunner

import cli
from core.fallback_pipeline import (
    BEND_MIN_SEMITONES,
    BEND_RANGE_SEMITONES,
    CPU_DEVICE,
    DEFAULT_BPM,
    DEFAULT_DEVICE,
    DEFAULT_TUNING_MIDI,
    FallbackPipelineError,
    GUITAR_INSTRUMENT,
    PPQ,
    SEPARATOR_MODEL,
    QUANTUM_TICKS,
    extract_reference_from_audio,
)
from core.di_transcriber import DiTranscriptionError
from core.schemas import DiffReport, ReferenceNote, ReferenceScore, StudentEvent

runner = CliRunner()


# ---------------------------------------------------------------- helpers


def _midi(path: Path, bpm: float = 120.0, notes: list[tuple[int, float, float]] = None,
          bends: list[tuple[int, float]] = None) -> Path:
    """Write a minimal guitar MIDI: one non-drum instrument, tempo marker, bends."""
    midi = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    instrument = pretty_midi.Instrument(25, is_drum=False, name="Electric Guitar")
    midi.instruments.append(instrument)
    for pitch, start, end in notes or []:
        instrument.notes.append(pretty_midi.Note(80, pitch, start, end))
    for pitch, time in bends or []:
        instrument.pitch_bends.append(pretty_midi.PitchBend(pitch, time))
    midi.write(str(path))
    return path


def _stub_separator(audio: Path, work_dir: Path, device: str) -> Path:
    """Pretend stem separation: write a placeholder stem inside `work_dir`."""
    stem = work_dir / "guitar_isolated.wav"
    stem.write_bytes(b"not audio, the beat tracker degrades on purpose")
    return stem


def _stub_transcriber(stem: Path, work_dir: Path) -> Path:
    """Pretend `muscriptor-large`: transcribe whatever the stem points at."""
    return _midi(work_dir / "reference.mid", bpm=120.0, notes=[(40, 0.0, 0.5)])


def _extract(tmp_path: Path, notes: list[tuple[int, float, float]],
             bends: list[tuple[int, float]] | None = None,
             bpm: float = 120.0) -> ReferenceScore:
    """Run the pipeline with stub backends over a placeholder audio file."""
    audio = tmp_path / "song.wav"
    audio.write_bytes(b"RIFF stub")
    work = tmp_path / "work"
    return extract_reference_from_audio(
        audio,
        work,
        separator_fn=_stub_separator,
        transcriber_fn=lambda _stem, wd: _midi(wd / "reference.mid", bpm=bpm, notes=notes, bends=bends),
    )


def _by_measure(score: ReferenceScore) -> list[ReferenceNote]:
    return sorted(score.events, key=lambda note: (note.measure, note.tick, note.midi_note))


# ---------------------------------------------------------------- constants


def test_constants_match_stage_1_and_schema_conventions() -> None:
    assert PPQ == 960
    assert QUANTUM_TICKS == PPQ // 16  # 16th note
    assert DEFAULT_BPM == 120.0
    assert DEFAULT_TUNING_MIDI == (40, 45, 50, 55, 59, 64)
    assert BEND_RANGE_SEMITONES == 2.0
    assert BEND_MIN_SEMITONES == 0.5
    assert DEFAULT_DEVICE == "cuda"
    assert SEPARATOR_MODEL == "mel_band_roformer_guitar_becruily.ckpt"


# ---------------------------------------------------------------- quantization


def test_notes_quantize_onto_the_4_4_beat_grid(tmp_path: Path) -> None:
    score = _extract(tmp_path, [(40, 0.0, 0.5), (45, 0.25, 0.75), (50, 1.0, 1.5), (55, 2.0, 2.5)])
    events = _by_measure(score)
    assert [note.measure for note in events] == [1, 1, 1, 2]
    assert [note.tick for note in events] == [0, 480, 1920, 0]
    # `beat` is the 0-based quarter-beat index inside the measure (tick / 960).
    assert [note.beat for note in events] == [0.0, 0.5, 2.0, 0.0]
    assert [note.duration_ms for note in events] == [500.0, 500.0, 500.0, 500.0]
    # `start_ms` is absolute song time derived from the quantized tick, so it is
    # globally non-decreasing and agrees with measure/tick maths at 120 BPM.
    assert [note.start_ms for note in events] == [0.0, 250.0, 1000.0, 2000.0]
    assert all(events[i].start_ms <= events[i + 1].start_ms for i in range(len(events) - 1))


def test_sub_quantum_onsets_snap_to_the_16th_grid(tmp_path: Path) -> None:
    score = _extract(tmp_path, [(43, 0.03, 0.42), (47, 0.09, 0.5), (52, 0.22, 0.6)])
    ticks = [note.tick for note in score.events]
    assert ticks == [60, 180, 420]
    assert all(tick % QUANTUM_TICKS == 0 for tick in ticks)


def test_notes_outside_the_midi_range_and_zero_length_notes_are_dropped(tmp_path: Path) -> None:
    """`pretty_midi` refuses unusable notes, so the raw file is written with mido."""
    import mido

    audio = tmp_path / "song.wav"
    audio.write_bytes(b"RIFF stub")
    work = tmp_path / "work"

    def transcriber(_stem: Path, wd: Path) -> Path:
        track = mido.MidiTrack()
        for pitch, seconds in [(20, 0.0), (122, 0.5), (40, 1.0), (45, 1.5)]:
            track.append(mido.Message("note_on", note=pitch, velocity=80, time=int(seconds * 960)))
            # Last two notes end immediately (`end <= start`).
            track.append(mido.Message("note_off", note=pitch, velocity=0, time=0))
        path = wd / "reference.mid"
        mido.MidiFile(tracks=[track]).save(str(path))
        return path

    score = extract_reference_from_audio(
        audio, work, separator_fn=_stub_separator, transcriber_fn=transcriber
    )
    assert score.events == []
    # No tempo marker in the file, so the pipeline falls back to 120 BPM.
    assert score.default_bpm == DEFAULT_BPM


def test_drum_instrument_is_skipped(tmp_path: Path) -> None:
    audio = tmp_path / "song.wav"
    audio.write_bytes(b"RIFF stub")
    work = tmp_path / "work"
    work.mkdir()

    def transcriber(_stem: Path, wd: Path) -> Path:
        midi = pretty_midi.PrettyMIDI(initial_tempo=120.0)
        guitar = pretty_midi.Instrument(25, is_drum=False, name="Guitar")
        guitar.notes.append(pretty_midi.Note(80, 40, 0.0, 0.5))
        drums = pretty_midi.Instrument(121, is_drum=True, name="Drums")
        drums.notes.append(pretty_midi.Note(80, 60, 0.0, 0.5))
        midi.instruments.extend([guitar, drums])
        midi.write(str(wd / "reference.mid"))
        return wd / "reference.mid"

    score = extract_reference_from_audio(
        audio, work, separator_fn=_stub_separator, transcriber_fn=transcriber
    )
    assert [note.midi_note for note in score.events] == [40]


def test_event_ids_follow_stage_1_format_and_are_unique(tmp_path: Path) -> None:
    score = _extract(tmp_path, [(40, 0.0, 0.5), (45, 0.25, 0.75), (40, 1.0, 1.5)])
    ids = [note.event_id for note in score.events]
    assert ids == ["ref-1-0-1-40", "ref-1-480-1-45", "ref-1-1920-1-40"]
    assert len(set(ids)) == len(ids)


def test_beat_grid_interpolation_is_local_and_drift_free() -> None:
    """Ticks are anchored on each tracked beat, not on one global tempo estimate.

    `beat_track`'s scalar tempo on a 120 BPM fixture reads ~117.5 BPM; a
    grid built from that scalar would drift a whole quarter note over the song.
    """
    from core.fallback_pipeline import _global_tick, _snap_tick

    beats = (0.534, 1.022, 1.533, 2.020)
    assert _snap_tick(_global_tick(1.022, 0.5, beats)) == 960
    assert _snap_tick(_global_tick(2.020, 0.5, beats)) == 2880
    # Inside a beat interval the position is interpolated between its two beats.
    assert _snap_tick(_global_tick(0.777, 0.5, beats)) == 480
    # Audio earlier than the first tracked beat stays negative, so a count-in
    # note keeps its snapped span instead of collapsing to zero length.
    span = _snap_tick(_global_tick(0.47, 0.5, beats)) - _snap_tick(_global_tick(0.02, 0.5, beats))
    assert span == 840
    # With no tracked beats the grid falls back to the tempo, anchored at 0.
    assert _snap_tick(_global_tick(0.25, 0.5, ())) == 480


def test_duplicate_pitch_on_the_same_beat_is_collapsed_to_the_longest_note(tmp_path: Path) -> None:
    """Two instruments carrying the same pitch at one beat must not repeat an id.

    `pretty_midi` merges same-pitch overlap inside a single instrument, so the
    duplicates are written as separate instruments (common in MIDI exports).
    """
    audio = tmp_path / "song.wav"
    audio.write_bytes(b"RIFF stub")
    work = tmp_path / "work"

    def transcriber(_stem: Path, wd: Path) -> Path:
        midi = pretty_midi.PrettyMIDI(initial_tempo=120.0)
        for pitch, start, end in [(40, 0.0, 0.3), (40, 0.01, 0.6), (40, 0.0, 0.1)]:
            instrument = pretty_midi.Instrument(25, is_drum=False, name="Guitar")
            instrument.notes.append(pretty_midi.Note(80, pitch, start, end))
            midi.instruments.append(instrument)
        midi.write(str(wd / "reference.mid"))
        return wd / "reference.mid"

    score = extract_reference_from_audio(
        audio, work, separator_fn=_stub_separator, transcriber_fn=transcriber
    )
    assert len(score.events) == 1
    assert score.events[0].tick == 0
    assert score.events[0].duration_ms == pytest.approx(593.75)  # 0.6 s snapped to tick 1140
    assert score.events[0].event_id == "ref-1-0-1-40"


# ---------------------------------------------------------------- chord grouping


def test_simultaneous_notes_share_a_chord_group(tmp_path: Path) -> None:
    score = _extract(tmp_path, [(40, 0.0, 0.5), (45, 0.0, 0.5), (50, 0.01, 0.5), (55, 0.5, 1.0)])
    grouped = {note.chord_group_id for note in score.events}
    assert grouped == {"m1_t0", None}
    chord = [note for note in score.events if note.chord_group_id == "m1_t0"]
    assert len(chord) == 3
    assert chord[0].measure == 1 and chord[0].tick == 0


# ---------------------------------------------------------------- pitch bends


def test_pitch_wheel_events_become_is_bend_and_semitones(tmp_path: Path) -> None:
    score = _extract(tmp_path, [(40, 0.0, 0.5)], bends=[(0, 0.1), (2048, 0.25), (-3072, 0.4)])
    note = score.events[0]
    # Peak magnitude is 3072/8192 * 2 = 0.75 semitones, above the audible gate.
    assert note.is_bend is True
    assert note.bend_semitones == pytest.approx(0.75)


def test_wheel_events_outside_the_note_window_are_ignored(tmp_path: Path) -> None:
    score = _extract(tmp_path, [(40, 0.0, 0.5)], bends=[(4096, 0.9)])
    assert score.events[0].is_bend is False
    assert score.events[0].bend_semitones == 0.0


@pytest.mark.parametrize(
    "raw, expected", [(0, 0.0), (2048, 0.5), (-4096, 1.0), (8191, 8191 / 8192 * 2.0)]
)
def test_signed_wheel_values_map_to_semitones(tmp_path: Path, raw: int, expected: float) -> None:
    score = _extract(tmp_path, [(40, 0.0, 0.5)], bends=[(raw, 0.2)])
    note = score.events[0]
    assert note.bend_semitones == pytest.approx(expected)
    assert note.is_bend is (expected >= BEND_MIN_SEMITONES)


def test_wheel_values_beyond_the_14_bit_scale_are_clamped(tmp_path: Path) -> None:
    """mido refuses out-of-scale values on write, so the helper is probed directly."""
    from core.fallback_pipeline import _bend_semitones_within

    class _Event:
        def __init__(self, pitch: int, time: float) -> None:
            self.pitch = pitch
            self.time = time

    assert _bend_semitones_within([_Event(20000, 0.2)], 0.0, 0.5) == pytest.approx(2.0)
    assert _bend_semitones_within([_Event(-20000, 0.2)], 0.0, 0.5) == pytest.approx(2.0)


def test_wheel_values_below_the_gate_do_not_shift_the_pitch_target(tmp_path: Path) -> None:
    """`evaluator.py` subtracts `bend_semitones * 100` even for non-bend notes."""
    score = _extract(tmp_path, [(40, 0.0, 0.5)], bends=[(1024, 0.2)])
    note = score.events[0]
    assert note.is_bend is False
    assert note.bend_semitones == 0.0


# ---------------------------------------------------------------- score metadata / tempo


def test_score_metadata_and_defaults(tmp_path: Path) -> None:
    score = _extract(tmp_path, [(40, 0.0, 0.5)])
    assert score.title == "Electric Guitar"
    assert score.artist == "Unknown Artist"
    assert score.default_bpm == 120.0
    assert score.time_signature == "4/4"
    assert score.tuning_midi == [40, 45, 50, 55, 59, 64]
    assert score.note_count() == 1
    assert score.measures() == [1]
    note = score.events[0]
    assert note.string == 1 and note.fret == 0
    assert note.is_palm_mute is False and note.is_vibrato is False


def test_tempo_falls_back_to_the_midi_marker_then_default(tmp_path: Path) -> None:
    scored = _extract(tmp_path, [(40, 0.0, 0.75)], bpm=160.0)
    assert scored.default_bpm == 160.0
    assert scored.events[0].bpm == 160.0
    assert scored.events[0].tick == 0
    assert scored.events[0].duration_ms == pytest.approx(750.0)

    audio = tmp_path / "no-tempo.wav"
    audio.write_bytes(b"RIFF stub")
    work = tmp_path / "work2"

    def transcriber(_stem: Path, wd: Path) -> Path:
        midi = pretty_midi.PrettyMIDI()
        instrument = pretty_midi.Instrument(25, is_drum=False, name="Guitar")
        instrument.notes.append(pretty_midi.Note(80, 40, 0.0, 0.5))
        midi.instruments.append(instrument)
        midi.write(str(wd / "reference.mid"))
        return wd / "reference.mid"

    bare = extract_reference_from_audio(
        audio, work, separator_fn=_stub_separator, transcriber_fn=transcriber
    )
    assert bare.default_bpm == DEFAULT_BPM


def test_empty_midi_yields_an_empty_score_with_a_valid_tempo(tmp_path: Path) -> None:
    score = _extract(tmp_path, [])
    assert score.events == []
    assert score.default_bpm == 120.0
    assert score.measures() == []


# ---------------------------------------------------------------- failure contract


def test_missing_audio_raises_fallback_pipeline_error(tmp_path: Path) -> None:
    with pytest.raises(FallbackPipelineError) as excinfo:
        extract_reference_from_audio(
            tmp_path / "absent.wav", tmp_path / "work", separator_fn=_stub_separator
        )
    assert "Audio file not found" in str(excinfo.value)


def test_separator_failure_is_wrapped(tmp_path: Path) -> None:
    audio = tmp_path / "song.wav"
    audio.write_bytes(b"RIFF stub")

    def broken(_audio: Path, _work: Path, _device: str) -> Path:
        raise RuntimeError("torch.cuda is unavailable")

    with pytest.raises(FallbackPipelineError) as excinfo:
        extract_reference_from_audio(audio, tmp_path / "work", separator_fn=broken)
    assert "Stem separation failed" in str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, RuntimeError)


def test_separator_returning_a_missing_stem_is_an_error(tmp_path: Path) -> None:
    audio = tmp_path / "song.wav"
    audio.write_bytes(b"RIFF stub")
    with pytest.raises(FallbackPipelineError) as excinfo:
        extract_reference_from_audio(
            audio,
            tmp_path / "work",
            separator_fn=lambda _a, _w, _d: _w / "nothing.wav",
        )
    assert "no guitar stem" in str(excinfo.value)


def test_transcription_failure_is_wrapped(tmp_path: Path) -> None:
    audio = tmp_path / "song.wav"
    audio.write_bytes(b"RIFF stub")
    with pytest.raises(FallbackPipelineError) as excinfo:
        extract_reference_from_audio(
            audio,
            tmp_path / "work",
            separator_fn=_stub_separator,
            transcriber_fn=lambda _stem, _w: (_ for _ in ()).throw(RuntimeError("model crashed")),
        )
    assert "Guitar transcription failed" in str(excinfo.value)


def test_transcription_producing_no_midi_is_an_error(tmp_path: Path) -> None:
    audio = tmp_path / "song.wav"
    audio.write_bytes(b"RIFF stub")
    with pytest.raises(FallbackPipelineError) as excinfo:
        extract_reference_from_audio(
            audio,
            tmp_path / "work",
            separator_fn=_stub_separator,
            transcriber_fn=lambda _stem, w: w / "absent.mid",
        )
    assert "produced no MIDI" in str(excinfo.value)


def test_unreadable_midi_is_an_error(tmp_path: Path) -> None:
    audio = tmp_path / "song.wav"
    audio.write_bytes(b"RIFF stub")
    work = tmp_path / "work"
    work.mkdir()
    (work / "reference.mid").write_bytes(b"total garbage")
    with pytest.raises(FallbackPipelineError) as excinfo:
        extract_reference_from_audio(
            audio,
            work,
            separator_fn=_stub_separator,
            transcriber_fn=lambda _stem, w: w / "reference.mid",
        )
    assert "Could not read the reference MIDI" in str(excinfo.value)


def test_fallback_pipeline_error_is_a_runtime_error() -> None:
    assert issubclass(FallbackPipelineError, RuntimeError)


def test_default_backends_report_install_hint(tmp_path: Path) -> None:
    """Without injected backends the failure names what to install."""
    audio = tmp_path / "song.wav"
    audio.write_bytes(b"RIFF stub")
    with pytest.raises(FallbackPipelineError) as excinfo:
        extract_reference_from_audio(audio, tmp_path / "work")
    assert SEPARATOR_MODEL in str(excinfo.value) or "audio-separator" in str(excinfo.value)

    with pytest.raises(FallbackPipelineError) as excinfo:
        extract_reference_from_audio(audio, tmp_path / "work", separator_fn=_stub_separator)
    assert "muscriptor-large" in str(excinfo.value)


def test_intermediates_stay_inside_work_dir(tmp_path: Path) -> None:
    score = _extract(tmp_path, [(40, 0.0, 0.5)])
    assert score.note_count() == 1
    work = tmp_path / "work"
    assert (work / "guitar_isolated.wav").is_file()
    assert (work / "reference.mid").is_file()
    # Nothing was created outside the work directory except the input audio.
    assert sorted(p.name for p in tmp_path.iterdir()) == ["song.wav", "work"]


def test_module_stays_cli_free_and_imports_only_from_core_schemas() -> None:
    tree = ast.parse(Path("core/fallback_pipeline.py").read_text(encoding="utf-8"))
    top_level: set[str] = set()
    lazy: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            names = {(node.module or "").split(".")[0]}
        else:
            continue
        if node.col_offset == 0:
            top_level |= names
        else:
            lazy |= names

    assert top_level == {"__future__", "bisect", "shutil", "subprocess", "collections",
                         "dataclasses", "pathlib", "typing", "numpy", "pretty_midi", "core"}
    assert lazy == {"librosa", "audio_separator"}

    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    assert not any(getattr(node.func, "id", None) in {"print", "input"} for node in calls)
    assert not any(name in {"typer", "rich", "argparse", "fastapi"} for name in top_level | lazy)

    # Schemas are imported from `core.schemas` and never redefined here.
    assert "ReferenceNote" not in {node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}
    assert "ReferenceScore" not in {node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}
    assert {alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
            and node.module == "core.schemas" for alias in node.names} == {
        "MAX_MIDI_NOTE", "MIN_MIDI_NOTE", "ReferenceNote", "ReferenceScore"}


# ---------------------------------------------------------------- CLI


@pytest.fixture()
def audio_file(tmp_path: Path) -> Path:
    path = tmp_path / "song.wav"
    path.write_bytes(b"RIFF stub")
    return path


@pytest.fixture()
def di_file(tmp_path: Path) -> Path:
    path = tmp_path / "take.wav"
    path.write_bytes(b"RIFF stub")
    return path


@pytest.fixture()
def tab_file(tmp_path: Path) -> Path:
    path = tmp_path / "song.gp5"
    path.write_bytes(b"stub")
    return path


def _reference(notes: list[ReferenceNote], title: str = "Loose Reference") -> ReferenceScore:
    return ReferenceScore(
        title=title,
        artist="Unknown Artist",
        default_bpm=120.0,
        time_signature="4/4",
        tuning_midi=[40, 45, 50, 55, 59, 64],
        events=notes,
    )


def _ref_note(measure: int, tick: int, midi: int) -> ReferenceNote:
    return ReferenceNote(
        event_id=f"ref-{measure}-{tick}-1-{midi}",
        measure=measure,
        beat=tick / PPQ,
        tick=tick,
        start_ms=(measure - 1) * 4 * 500.0 + tick / PPQ * 500.0,
        duration_ms=500.0,
        bpm=120.0,
        midi_note=midi,
        string=1,
        fret=0,
    )


def test_analyze_rejects_both_reference_sources(
    monkeypatch: pytest.MonkeyPatch, tab_file: Path, audio_file: Path, di_file: Path, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(
        cli.app, ["analyze", "--tab", str(tab_file), "--from-audio", str(audio_file), "--di", str(di_file)]
    )
    assert result.exit_code == 1
    assert "mutually exclusive" in result.stdout


def test_analyze_requires_a_reference_source(
    monkeypatch: pytest.MonkeyPatch, di_file: Path, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(cli.app, ["analyze", "--di", str(di_file)])
    assert result.exit_code == 1
    assert "provide a reference source" in result.stdout


def test_analyze_from_audio_feeds_the_same_evaluator_pipeline(
    monkeypatch: pytest.MonkeyPatch, audio_file: Path, di_file: Path, tmp_path: Path
) -> None:
    captured: list[DiffReport] = []

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        cli, "extract_reference_from_audio",
        lambda *_a, **_k: _reference([_ref_note(1, 0, 40), _ref_note(1, 480, 45), _ref_note(1, 960, 50)]),
    )
    monkeypatch.setattr(
        cli, "transcribe_di",
        lambda _path: [StudentEvent(onset_ms=0.0, offset_ms=100.0, midi_note=40),
                       StudentEvent(onset_ms=250.0, offset_ms=350.0, midi_note=45),
                       StudentEvent(onset_ms=500.0, offset_ms=600.0, midi_note=50)],
    )
    monkeypatch.setattr(cli, "generate_coaching_report", lambda report, **_k: (captured.append(report), _coach_ok(report))[1])

    result = runner.invoke(cli.app, ["analyze", "--from-audio", str(audio_file), "--di", str(di_file)])

    assert result.exit_code == 0
    assert len(captured) == 1
    report = captured[0]
    assert report.song_title == "Loose Reference"
    assert report.overall_accuracy_pct == 100.0
    assert "Take Summary & Score" in result.stdout


def _coach_ok(report: DiffReport) -> str:
    return "## 1. Take Summary & Score\nok"


def test_analyze_from_audio_tempo_scale_still_applies(
    monkeypatch: pytest.MonkeyPatch, audio_file: Path, di_file: Path, tmp_path: Path
) -> None:
    captured: list[DiffReport] = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        cli, "extract_reference_from_audio",
        lambda *_a, **_k: _reference([_ref_note(1, 0, 40), _ref_note(1, 480, 45)]),
    )
    monkeypatch.setattr(
        cli, "transcribe_di",
        lambda _path: [StudentEvent(onset_ms=0.0, offset_ms=50.0, midi_note=40),
                       StudentEvent(onset_ms=125.0, offset_ms=175.0, midi_note=45)],
    )
    monkeypatch.setattr(cli, "generate_coaching_report", lambda report, **_k: captured.append(report) or "# ok")

    result = runner.invoke(
        cli.app, ["analyze", "--from-audio", str(audio_file), "--di", str(di_file), "--tempo-scale", "2.0"]
    )
    assert result.exit_code == 0
    assert captured[0].tempo_scale == 2.0
    assert captured[0].overall_accuracy_pct == 100.0


def test_analyze_from_audio_silences_backend_chatter_unless_verbose(
    monkeypatch: pytest.MonkeyPatch, audio_file: Path, di_file: Path, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)

    def chatty(*_a: object, **_k: object) -> ReferenceScore:
        print("Downloading mel_band_roformer checkpoint...")
        return _reference([_ref_note(1, 0, 40)])

    monkeypatch.setattr(cli, "extract_reference_from_audio", chatty)
    monkeypatch.setattr(cli, "transcribe_di", lambda _path: [StudentEvent(onset_ms=0.0, offset_ms=50.0, midi_note=40)])
    monkeypatch.setattr(cli, "generate_coaching_report", lambda *_a, **_k: "# ok")

    quiet = runner.invoke(cli.app, ["analyze", "--from-audio", str(audio_file), "--di", str(di_file)])
    assert quiet.exit_code == 0
    assert "Downloading mel_band_roformer" not in quiet.stdout

    loud = runner.invoke(cli.app, ["analyze", "--from-audio", str(audio_file), "--di", str(di_file), "--verbose"])
    assert loud.exit_code == 0
    assert "Downloading mel_band_roformer" in loud.stdout


def test_analyze_from_audio_warns_on_an_empty_reference(
    monkeypatch: pytest.MonkeyPatch, audio_file: Path, di_file: Path, tmp_path: Path
) -> None:
    captured: list[DiffReport] = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "extract_reference_from_audio", lambda *_a, **_k: _reference([]))
    monkeypatch.setattr(cli, "transcribe_di", lambda _path: [StudentEvent(onset_ms=0.0, offset_ms=50.0, midi_note=40)])
    monkeypatch.setattr(cli, "generate_coaching_report", lambda report, **_k: captured.append(report) or "# ok")

    result = runner.invoke(cli.app, ["analyze", "--from-audio", str(audio_file), "--di", str(di_file)])
    assert result.exit_code == 0
    assert "No guitar notes were transcribed" in result.stdout
    assert captured[0].overall_accuracy_pct == 0.0


@pytest.mark.parametrize(
    "patch_target, error, expected",
    [
        ("extract_reference_from_audio", FallbackPipelineError("audio-separator is not installed"), "audio-separator"),
        ("extract_reference_from_audio", FallbackPipelineError("Stem separation failed"), "Stem separation failed"),
        ("transcribe_di", DiTranscriptionError("DI file unreadable"), "DI file unreadable"),
    ],
)
def test_analyze_from_audio_reports_failures_and_writes_no_log(
    monkeypatch: pytest.MonkeyPatch, patch_target: str, error: Exception, expected: str,
    audio_file: Path, di_file: Path, tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "extract_reference_from_audio", lambda *_a, **_k: _reference([_ref_note(1, 0, 40)]))
    monkeypatch.setattr(cli, "transcribe_di", lambda _path: [StudentEvent(onset_ms=0.0, offset_ms=50.0, midi_note=40)])
    monkeypatch.setattr(cli, "generate_coaching_report", lambda *_a, **_k: "# ok")

    def raiser(*_args: object, **_kwargs: object) -> object:
        raise error

    monkeypatch.setattr(cli, patch_target, raiser)

    result = runner.invoke(cli.app, ["analyze", "--from-audio", str(audio_file), "--di", str(di_file)])
    assert result.exit_code == 1
    assert expected in result.stdout
    assert not list((tmp_path / "practice_logs").glob("*.md"))


def test_analyze_from_audio_removes_the_temp_work_dir(
    monkeypatch: pytest.MonkeyPatch, audio_file: Path, di_file: Path, tmp_path: Path
) -> None:
    seen: list[Path] = []

    def fake(_audio: Path, work: Path, **_k: object) -> ReferenceScore:
        work.mkdir(parents=True, exist_ok=True)
        (work / "reference.mid").write_bytes(b"x")
        seen.append(work)
        return _reference([_ref_note(1, 0, 40)])

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "extract_reference_from_audio", fake)
    monkeypatch.setattr(cli, "transcribe_di", lambda _path: [StudentEvent(onset_ms=0.0, offset_ms=50.0, midi_note=40)])
    monkeypatch.setattr(cli, "generate_coaching_report", lambda *_a, **_k: "# ok")

    result = runner.invoke(cli.app, ["analyze", "--from-audio", str(audio_file), "--di", str(di_file)])
    assert result.exit_code == 0
    assert len(seen) == 1
    assert seen[0].name.startswith("guitar-coach-fallback-")
    assert not seen[0].exists()
    # The temp dir is outside the project directory.
    assert tmp_path not in seen[0].parents


def test_analyze_from_audio_keeps_an_explicit_work_dir(
    monkeypatch: pytest.MonkeyPatch, audio_file: Path, di_file: Path, tmp_path: Path
) -> None:
    seen: list[Path] = []
    work = tmp_path / "keep-me"

    def fake(_audio: Path, dir_: Path, **_k: object) -> ReferenceScore:
        dir_.mkdir(parents=True, exist_ok=True)
        (dir_ / "reference.mid").write_bytes(b"x")
        seen.append(dir_)
        return _reference([_ref_note(1, 0, 40)])

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "extract_reference_from_audio", fake)
    monkeypatch.setattr(cli, "transcribe_di", lambda _path: [StudentEvent(onset_ms=0.0, offset_ms=50.0, midi_note=40)])
    monkeypatch.setattr(cli, "generate_coaching_report", lambda *_a, **_k: "# ok")

    result = runner.invoke(
        cli.app, ["analyze", "--from-audio", str(audio_file), "--di", str(di_file), "--work-dir", str(work)]
    )
    assert result.exit_code == 0
    assert seen == [work]
    assert (work / "reference.mid").is_file()


def test_analyze_from_audio_passes_device_to_the_separator(
    monkeypatch: pytest.MonkeyPatch, audio_file: Path, di_file: Path, tmp_path: Path
) -> None:
    seen: dict[str, object] = {}

    def fake(_audio: Path, _work: Path, *args: object, **kwargs: object) -> ReferenceScore:
        seen["args"] = args
        seen["kwargs"] = kwargs
        return _reference([_ref_note(1, 0, 40)])

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "extract_reference_from_audio", fake)
    monkeypatch.setattr(cli, "transcribe_di", lambda _path: [StudentEvent(onset_ms=0.0, offset_ms=50.0, midi_note=40)])
    monkeypatch.setattr(cli, "generate_coaching_report", lambda *_a, **_k: "# ok")

    result = runner.invoke(
        cli.app, ["analyze", "--from-audio", str(audio_file), "--di", str(di_file), "--device", "cpu"]
    )
    assert result.exit_code == 0
    assert seen["kwargs"] == {"device": "cpu"}


def test_analyze_tab_path_is_unchanged(
    monkeypatch: pytest.MonkeyPatch, tab_file: Path, di_file: Path, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "list_tracks", lambda _path: [
        {"index": 0, "name": "Lead Guitar", "instrument": "Guitar (Standard)",
         "tuning_midi": [40, 45, 50, 55, 59, 64], "string_count": 6, "measure_count": 8,
         "is_percussion": False}
    ])
    monkeypatch.setattr(cli, "parse_tab", lambda _path, track_index=0: _reference([_ref_note(1, 0, 40)]))
    monkeypatch.setattr(cli, "transcribe_di", lambda _path: [StudentEvent(onset_ms=0.0, offset_ms=50.0, midi_note=40)])

    def no_fallback(*_a: object, **_k: object) -> ReferenceScore:
        raise AssertionError("--from-audio must not run when --tab is given")

    monkeypatch.setattr(cli, "extract_reference_from_audio", no_fallback)
    monkeypatch.setattr(cli, "generate_coaching_report", lambda *_a, **_k: "# ok")

    result = runner.invoke(cli.app, ["analyze", "--tab", str(tab_file), "--di", str(di_file)])
    assert result.exit_code == 0
    assert "loose-reference" in result.stdout
    assert not list(tmp_path.glob("guitar-coach-fallback-*"))


def test_default_separator_falls_back_from_cuda_to_cpu(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A cuda failure must retry on CPU rather than aborting the reference build."""
    import sys
    import types

    calls: list[dict] = []

    class FakeSeparator:
        def __init__(self, **kwargs: object) -> None:
            calls.append(kwargs)
            self.device = str(kwargs.get("torch_device", kwargs.get("use_cuda")))

        def load_model(self, model_filename: str) -> None:
            assert model_filename == SEPARATOR_MODEL

        def separate(self, _audio: str) -> str:
            if "cuda" in self.device:
                raise RuntimeError("CUDA error: no kernel image is available for sm_120")
            stem = Path(calls[0]["output_dir"]) / "song_guitar_isolated.wav"
            stem.write_bytes(b"stem")
            return stem.name

    module = types.ModuleType("audio_separator.separator")
    module.Separator = FakeSeparator  # type: ignore[attr-defined]
    package = types.ModuleType("audio_separator")
    package.separator = module  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "audio_separator", package)
    monkeypatch.setitem(sys.modules, "audio_separator.separator", module)

    audio = tmp_path / "song.wav"
    audio.write_bytes(b"RIFF stub")
    work = tmp_path / "work"
    stem = extract_reference_from_audio(
        audio,
        work,
        transcriber_fn=lambda _s, w: _midi(w / "reference.mid", bpm=120.0, notes=[(40, 0.0, 0.5)]),
    )
    assert stem.note_count() == 1
    assert [entry["torch_device"] for entry in calls] == ["cuda", CPU_DEVICE]
    # Downloads and logs are pinned inside the work directory.
    assert str(work / "models") == calls[0]["model_dir"]
    assert str(work / "logs") == calls[0]["log_path"]
    assert (work / "song_guitar_isolated.wav").is_file()


def test_default_separator_reports_both_devices_when_all_attempts_fail(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import sys
    import types

    class FailingSeparator:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def load_model(self, model_filename: str) -> None:
            assert model_filename == SEPARATOR_MODEL
            raise RuntimeError("checkpoint download rejected")

    module = types.ModuleType("audio_separator.separator")
    module.Separator = FailingSeparator  # type: ignore[attr-defined]
    package = types.ModuleType("audio_separator")
    package.separator = module  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "audio_separator", package)
    monkeypatch.setitem(sys.modules, "audio_separator.separator", module)

    audio = tmp_path / "song.wav"
    audio.write_bytes(b"RIFF stub")
    with pytest.raises(FallbackPipelineError) as excinfo:
        extract_reference_from_audio(audio, tmp_path / "work")
    message = str(excinfo.value)
    assert SEPARATOR_MODEL in message
    assert "cuda/cpu" in message
    assert "checkpoint download rejected" in message


def test_default_transcriber_runs_the_muscriptor_cli(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The subprocess call is stubbed, so no real model or process is spawned."""
    recorded: list[list[str]] = []

    monkeypatch.setattr("shutil.which", lambda _name: "/usr/bin/muscriptor-large")

    def fake_run(command: list[str], **kwargs: object) -> object:
        recorded.append(command)
        assert kwargs["cwd"] == str(tmp_path / "work")
        assert kwargs["capture_output"] is True
        assert "--instruments" in command and GUITAR_INSTRUMENT in command
        _midi(Path(command[command.index("--output_path") + 1]), bpm=120.0, notes=[(45, 0.0, 0.5)])
        return type("Completed", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr("subprocess.run", fake_run)

    audio = tmp_path / "song.wav"
    audio.write_bytes(b"RIFF stub")
    score = extract_reference_from_audio(
        audio, tmp_path / "work", separator_fn=_stub_separator
    )
    assert [note.midi_note for note in score.events] == [45]
    assert len(recorded) == 1


def test_default_transcriber_reports_a_nonzero_exit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("shutil.which", lambda _name: "/usr/bin/muscriptor-large")

    def failing_run(*_args: object, **_kwargs: object) -> object:
        return type("Completed", (), {"returncode": 2, "stdout": "", "stderr": "instrument not found"})()

    monkeypatch.setattr("subprocess.run", failing_run)
    audio = tmp_path / "song.wav"
    audio.write_bytes(b"RIFF stub")
    with pytest.raises(FallbackPipelineError) as excinfo:
        extract_reference_from_audio(audio, tmp_path / "work", separator_fn=_stub_separator)
    assert "exit 2" in str(excinfo.value)
    assert "instrument not found" in str(excinfo.value)


def test_analyze_from_audio_reports_the_real_backend_failure_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch, audio_file: Path, di_file: Path, tmp_path: Path
) -> None:
    """End-to-end wiring with the *real* pipeline and no injected backends.

    `audio-separator` is not installed in this venv, so the run must fail with an
    install hint, write no log, and remove its temp work directory.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "transcribe_di", lambda _path: [StudentEvent(onset_ms=0.0, offset_ms=50.0, midi_note=40)])
    monkeypatch.setattr(cli, "generate_coaching_report", lambda *_a, **_k: "# ok")

    created: list[Path] = []
    real_mkdtemp = tempfile.mkdtemp

    def spy_mkdtemp(**kwargs: object) -> str:
        path = real_mkdtemp(**kwargs)
        created.append(Path(path))
        return path

    monkeypatch.setattr(tempfile, "mkdtemp", spy_mkdtemp)

    result = runner.invoke(cli.app, ["analyze", "--from-audio", str(audio_file), "--di", str(di_file)])
    assert result.exit_code == 1
    assert "audio-separator" in result.stdout
    assert len(created) == 1
    assert not created[0].exists()
    assert not list((tmp_path / "practice_logs").glob("*.md"))


def test_help_documents_the_new_options() -> None:
    help_text = runner.invoke(cli.app, ["analyze", "--help"]).stdout
    assert "--from-audio" in help_text
    assert "--tab" in help_text
    assert "--work-dir" in help_text
    assert "--device" in help_text
