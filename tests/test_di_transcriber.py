"""Unit tests for `core.di_transcriber` (Stage 2).

Fixtures are synthesized with a Karplus-Strong plucked-string model, so no
binary audio assets are checked into the repo. Three shapes are covered:

* an open, sustained note (slow decay, no bend);
* a palm-muted note (high-band energy collapses within 60 ms);
* a sustained note bent by +200 cents.

The `basic-pitch` backend is injected as a fake so cleanup, contour decoding and
palm-mute detection are exercised deterministically; one smoke test runs the real
model when `basic-pitch` (with an ONNX/TFLite/TF backend) is importable. The
confidence gate is duration-aware (strict 0.45 under 50 ms, 0.35 for longer
notes, rising to 0.48 when another note is already sounding within 35 ms) so fast
palm-muted picking is not mistaken for a ghost blip while a strum's sympathetic
ring is. Harmonic overtones at +19 semitones that ring alongside a stronger
fundamental are dropped whatever their length, since a dry DI power chord sustains
its own harmonics for as long as it is held; a +12 octave is dropped only when
faint (< 0.45), because power chords are 3-note shapes (`root + 5th + octave`)
whose octave string is genuinely fretted.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.signal
import soundfile as sf

from core.di_transcriber import (
    BANDPASS_HIGH_HZ,
    BANDPASS_LOW_HZ,
    BANDPASS_ORDER,
    CONTOUR_BASE_HZ,
    CONTOUR_BINS_PER_SEMITONE,
    HARMONIC_OVERTONE_SEMITONES,
    OCTAVE_BLEED_MAX_CONFIDENCE,
    PITCH_FRAME_SEC,
    SIMULTANEOUS_MIN_CONFIDENCE,
    SIMULTANEOUS_ONSET_WINDOW_MS,
    TARGET_RMS_DBFS,
    DiTranscriptionError,
    _band_power_frames,
    _bandpass,
    _contour_pitch_hz,
    _detect_palm_mute,
    _is_harmonic_ring,
    _load_mono,
    _mean_band_power,
    _normalize_rms,
    _rms_dbfs,
    transcribe_di,
)
from core.schemas import StudentEvent

SAMPLE_RATE = 44100
N_CONTOUR_BINS = 88 * int(CONTOUR_BINS_PER_SEMITONE)

#: The Karplus-Strong noise seed is fixed: an unseeded buffer occasionally puts
#: the pluck's energy on the octave harmonic, and the real `basic-pitch` smoke
#: test then asserts MIDI 57/81 against the expected 43..47 window. Seeding per
#: call (rather than a module-wide generator) keeps the fixtures deterministic
#: regardless of test order.
FIXTURE_SEED = 20261229


def _noise(n: int, *, seed: int = FIXTURE_SEED) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-1.0, 1.0, n)


# ---------------------------------------------------------------------------
# Synthesized guitar fixtures
# ---------------------------------------------------------------------------


def karplus_strong(
    freq_hz: float,
    n_samples: int,
    sample_rate: int = SAMPLE_RATE,
    damping: float = 0.002,
    decay_tau_s: float = 1.0,
) -> np.ndarray:
    """Karplus-Strong plucked string with an exponential sustain envelope."""
    delay = max(2, int(sample_rate / freq_hz))
    buffer = _noise(delay)
    out = np.zeros(n_samples, dtype=np.float32)
    index = 0
    for i in range(n_samples):
        nxt = 0.5 * (buffer[index] + buffer[(index + 1) % delay])
        buffer[index] = nxt * (1.0 - damping)
        out[i] = buffer[index]
        index = (index + 1) % delay
    envelope = np.exp(-np.arange(n_samples) / (decay_tau_s * sample_rate), dtype=np.float32)
    return out * envelope


def bend_segment(
    base_hz: float,
    n_samples: int,
    peak_cents: float,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """A tone whose pitch ramps up to `peak_cents` above `base_hz`, then holds."""
    t = np.arange(n_samples, dtype=np.float32) / sample_rate
    phase = np.zeros(n_samples, dtype=np.float32)
    cents = peak_cents * np.minimum(t / (0.4 * n_samples / sample_rate), 1.0)
    freqs = base_hz * 2.0 ** (cents / 1200.0)
    phase[1:] = np.cumsum(freqs[1:]) / sample_rate
    tone = np.sin(2.0 * np.pi * phase).astype(np.float32)
    envelope = np.exp(-t / 0.9, dtype=np.float32)
    return tone * envelope * 0.6


def write_wav(path: Path, signal: np.ndarray, sample_rate: int = SAMPLE_RATE) -> Path:
    sf.write(str(path), signal.astype(np.float32), sample_rate, subtype="PCM_32")
    return path


@pytest.fixture
def open_note_wav(tmp_path: Path) -> Path:
    """A 1.2 s sustained A2 (MIDI 45) pluck followed by silence."""
    signal = np.zeros(int(SAMPLE_RATE * 1.6), dtype=np.float32)
    signal[: int(SAMPLE_RATE * 1.2)] += karplus_strong(110.0, int(SAMPLE_RATE * 1.2), damping=0.002, decay_tau_s=1.2) * 0.35
    return write_wav(tmp_path / "open.wav", signal)


@pytest.fixture
def palm_mute_wav(tmp_path: Path) -> Path:
    """A palm-muted A2: strong damping, 20 ms sustain envelope."""
    signal = np.zeros(int(SAMPLE_RATE * 1.6), dtype=np.float32)
    signal[: int(SAMPLE_RATE * 0.9)] += karplus_strong(110.0, int(SAMPLE_RATE * 0.9), damping=0.35, decay_tau_s=0.02) * 0.5
    return write_wav(tmp_path / "mute.wav", signal)


@pytest.fixture
def bend_wav(tmp_path: Path) -> Path:
    """Open pluck, then a +200 cent bend on E2 (MIDI 40)."""
    signal = np.zeros(int(SAMPLE_RATE * 2.2), dtype=np.float32)
    signal[: int(SAMPLE_RATE * 0.9)] += karplus_strong(110.0, int(SAMPLE_RATE * 0.9), damping=0.002, decay_tau_s=1.0) * 0.3
    start = int(SAMPLE_RATE * 1.0)
    signal[start : start + int(SAMPLE_RATE * 0.9)] += bend_segment(82.41, int(SAMPLE_RATE * 0.9), 200.0)
    return write_wav(tmp_path / "bend.wav", signal)


# ---------------------------------------------------------------------------
# Fake inference backend
# ---------------------------------------------------------------------------


def contour_matrix(contour_hz: list[float], n_frames: int) -> np.ndarray:
    """Build a contour probability matrix from per-frame Hz values (0 = unvoiced)."""
    matrix = np.zeros((n_frames, N_CONTOUR_BINS), dtype=np.float32)
    for frame, hz in enumerate(contour_hz[:n_frames]):
        if hz <= 0.0:
            continue
        bin_index = 12.0 * CONTOUR_BINS_PER_SEMITONE * math.log2(hz / CONTOUR_BASE_HZ)
        low = int(math.floor(bin_index))
        high = int(math.ceil(bin_index))
        if low == high:
            matrix[frame, low] = 1.0
        else:
            matrix[frame, low] = high - bin_index
            matrix[frame, high] = bin_index - low
    return matrix


def onset_matrix(onsets_ms: list[float], n_frames: int, strength: float = 0.9) -> np.ndarray:
    matrix = np.zeros((n_frames, 88), dtype=np.float32)
    for onset_ms in onsets_ms:
        frame = int(round(onset_ms / 1000.0 / PITCH_FRAME_SEC))
        if 0 <= frame < n_frames:
            matrix[frame, :] = strength
    return matrix


def make_predict(
    note_events: list[tuple[float, float, int, float, list[int] | None]],
    contour_hz: list[float],
    onsets_ms: list[float],
) -> Any:
    """A stand-in for `basic_pitch.inference.predict`.

    `note_events` are in milliseconds internally and converted to seconds,
    matching the library's `(start, end, pitch, amplitude, pitch_bends)` tuple.
    """
    def predict(audio_path: Path) -> tuple[dict[str, Any], Any, list[Any]]:
        info = sf.info(str(audio_path))
        n_frames = int(math.ceil(info.frames / (PITCH_FRAME_SEC * info.samplerate)))
        output = {
            "note": np.zeros((n_frames, 88), dtype=np.float32),
            "onset": onset_matrix(onsets_ms, n_frames),
            "contour": contour_matrix(contour_hz, n_frames),
        }
        events = [
            (start_ms / 1000.0, end_ms / 1000.0, pitch, amplitude, bends)
            for start_ms, end_ms, pitch, amplitude, bends in note_events
        ]
        return output, None, events

    return predict


def flat_contour(hz: float, start_ms: float, end_ms: float, total_ms: float) -> list[float]:
    frames = int(math.ceil(total_ms / 1000.0 / PITCH_FRAME_SEC))
    contour = [0.0] * frames
    for frame in range(frames):
        frame_ms = frame * PITCH_FRAME_SEC * 1000.0
        if start_ms <= frame_ms <= end_ms:
            contour[frame] = hz
    return contour


def midi_hz(midi_note: int) -> float:
    return 440.0 * 2.0 ** ((midi_note - 69) / 12.0)


# ---------------------------------------------------------------------------
# DSP front end
# ---------------------------------------------------------------------------


def test_load_downmixes_stereo(tmp_path: Path) -> None:
    stereo = np.stack([np.full(200, 0.2, dtype=np.float32), np.full(200, 0.4, dtype=np.float32)], axis=1)
    path = write_wav(tmp_path / "stereo.wav", stereo)
    events = transcribe_di(path, predict_fn=make_predict([], [], []))
    assert events == []


def test_stereo_downmix_matches_its_mono_equivalent(tmp_path: Path) -> None:
    """A stereo DI file must transcribe exactly like the averaged mono signal."""
    signal = karplus_strong(110.0, int(SAMPLE_RATE * 1.2), damping=0.002, decay_tau_s=1.2) * 0.35
    mono_path = write_wav(tmp_path / "mono.wav", signal)
    stereo_path = write_wav(tmp_path / "stereo.wav", np.stack([signal, signal * 0.6], axis=1))
    predict = make_predict(
        [(0.0, 1000.0, 45, 0.9, None)], flat_contour(midi_hz(45), 0.0, 1000.0, 1600.0), [0.0]
    )
    stereo_events = transcribe_di(stereo_path, predict_fn=predict)
    mono_events = transcribe_di(mono_path, predict_fn=predict)
    assert len(stereo_events) == len(mono_events)
    for stereo_event, mono_event in zip(stereo_events, mono_events):
        assert stereo_event.midi_note == mono_event.midi_note
        assert stereo_event.onset_ms == pytest.approx(mono_event.onset_ms)
        assert stereo_event.pitch_cents_offset == pytest.approx(mono_event.pitch_cents_offset, abs=1.0)
        assert stereo_event.is_palm_mute_detected == mono_event.is_palm_mute_detected


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(DiTranscriptionError):
        transcribe_di(tmp_path / "nope.wav", predict_fn=make_predict([], [], []))


def test_contour_decode_recovers_pitch_and_unvoiced_frames() -> None:
    target_hz = midi_hz(45) * 2.0 ** (150.0 / 1200.0)  # A2 bent by +150 cents
    decoded = _contour_pitch_hz(contour_matrix([target_hz, 0.0, target_hz], 3))
    assert decoded[0] == pytest.approx(target_hz, rel=0.005)
    assert decoded[1] == 0.0
    assert decoded[2] == pytest.approx(target_hz, rel=0.005)


def _tone_db(freq_hz: float, *, low: float, high: float, sample_rate: int = SAMPLE_RATE) -> float:
    """Gain (dB) the bandpass applies to a steady tone, ignoring filter start-up."""
    t = np.arange(sample_rate * 0.6, dtype=np.float32) / sample_rate
    tone = (np.sin(2.0 * np.pi * freq_hz * t) * 0.4).astype(np.float32)
    filtered = _bandpass(tone, sample_rate, low, high, BANDPASS_ORDER)
    skip = int(sample_rate * 0.15)
    before = float(np.sqrt(np.mean(filtered[skip:] ** 2)))
    after = float(np.sqrt(np.mean(tone[skip:] ** 2)))
    return 20.0 * float(np.log10(max(before, 1e-12) / after))


def test_bandpass_lower_cutoff_keeps_the_low_string_fundamentals() -> None:
    """A 70 Hz knee attenuated E2 (82.4 Hz) by ~0.9 dB and slow behind-the-nut bends.

    The cutoff sits at 55 Hz so the low fundamentals stay essentially unattenuated
    while rumble below them still goes: no guitar fundamental lives between 40 Hz
    and B1's 61.7 Hz.
    """
    assert BANDPASS_LOW_HZ == 55.0
    assert _tone_db(midi_hz(40), low=BANDPASS_LOW_HZ, high=BANDPASS_HIGH_HZ) > -1.0  # E2 82.4 Hz
    assert _tone_db(midi_hz(38), low=BANDPASS_LOW_HZ, high=BANDPASS_HIGH_HZ) > -1.0  # D2 73.4 Hz
    assert _tone_db(midi_hz(35), low=BANDPASS_LOW_HZ, high=BANDPASS_HIGH_HZ) > -1.5  # B1 61.7 Hz
    # Measured against the old knee: the low E is now ~8x less attenuated.
    assert _tone_db(midi_hz(40), low=70.0, high=BANDPASS_HIGH_HZ) < _tone_db(
        midi_hz(40), low=BANDPASS_LOW_HZ, high=BANDPASS_HIGH_HZ
    )


def test_bandpass_still_blocks_rumble_and_mains_hum() -> None:
    assert _tone_db(30.0, low=BANDPASS_LOW_HZ, high=BANDPASS_HIGH_HZ) < -20.0
    # 50 Hz UK mains hum: attenuated, though less than a 70 Hz knee gave.
    assert _tone_db(50.0, low=BANDPASS_LOW_HZ, high=BANDPASS_HIGH_HZ) < -4.0
    assert _tone_db(27.5, low=BANDPASS_LOW_HZ, high=BANDPASS_HIGH_HZ) < -20.0


def test_bandpass_removes_sub_rumble_and_pick_scrape(tmp_path: Path) -> None:
    t = np.arange(int(SAMPLE_RATE * 0.5), dtype=np.float32) / SAMPLE_RATE
    rumble = (np.sin(2.0 * np.pi * 30.0 * t) * 0.5).astype(np.float32)
    scrape = (_noise(t.size) * 0.3).astype(np.float32)
    filtered = _bandpass(rumble + scrape, SAMPLE_RATE, BANDPASS_LOW_HZ, BANDPASS_HIGH_HZ, BANDPASS_ORDER)
    assert _rms_dbfs(filtered) < _rms_dbfs(rumble + scrape) - 10.0


def test_bandpass_uses_second_order_sections_and_is_stable() -> None:
    sos = scipy.signal.butter(
        BANDPASS_ORDER, [BANDPASS_LOW_HZ, BANDPASS_HIGH_HZ], btype="bandpass", fs=SAMPLE_RATE, output="sos"
    )
    # 4 rows of (b0, b1, b2, a0, a1, a2) == 4 cascaded second-order sections.
    assert sos.shape == (4, 6)
    filtered = _bandpass(
        _noise(5000).astype(np.float32), SAMPLE_RATE, BANDPASS_LOW_HZ, BANDPASS_HIGH_HZ, BANDPASS_ORDER
    )
    assert np.all(np.isfinite(filtered))


@pytest.mark.parametrize("sample_rate", [44100, 48000])
def test_bandpass_valid_at_both_di_sample_rates(sample_rate: int) -> None:
    """BOSS ME-80 DI files arrive at 44.1 kHz or 48 kHz; the filter tracks `fs`."""
    t = np.arange(int(sample_rate * 0.5), dtype=np.float32) / sample_rate
    tone = (np.sin(2.0 * np.pi * 82.41 * t) * 0.4).astype(np.float32)
    filtered = _bandpass(tone, sample_rate, BANDPASS_LOW_HZ, BANDPASS_HIGH_HZ, BANDPASS_ORDER)
    assert np.all(np.isfinite(filtered))
    assert abs(_rms_dbfs(filtered) - _rms_dbfs(tone)) < 1.0


@pytest.mark.parametrize("sample_rate", [44100, 48000])
def test_transcribe_keeps_a_low_e_bend_at_both_rates(tmp_path: Path, sample_rate: int) -> None:
    """The intro bend on E2 must survive the front end, not be filtered away."""
    signal = np.zeros(int(sample_rate * 1.6), dtype=np.float32)
    signal[: int(sample_rate * 1.2)] += bend_segment(82.41, int(sample_rate * 1.2), 200.0, sample_rate=sample_rate)
    path = write_wav(tmp_path / "low-e-bend.wav", signal)
    events = transcribe_di(
        path,
        predict_fn=make_predict(
            [(0.0, 1200.0, 40, 0.6, None)], flat_contour(midi_hz(42), 0.0, 1200.0, 1600.0), [0.0]
        ),
    )
    assert len(events) == 1
    assert events[0].midi_note == 40
    assert events[0].onset_strength > 0.0
    # The contour carries the bend even though the attack is soft.
    assert events[0].pitch_cents_offset > 100.0


@pytest.mark.parametrize("sample_rate", [44100, 48000])
def test_transcribe_handles_44k_and_48k_fixtures(tmp_path: Path, sample_rate: int) -> None:
    """End-to-end transcription and palm-mute detection at both recording rates."""
    mute = np.zeros(int(sample_rate * 1.6), dtype=np.float32)
    mute[: int(sample_rate * 0.9)] += (
        karplus_strong(110.0, int(sample_rate * 0.9), sample_rate=sample_rate, damping=0.35, decay_tau_s=0.02) * 0.5
    )
    open_sig = np.zeros(int(sample_rate * 1.6), dtype=np.float32)
    open_sig[: int(sample_rate * 1.2)] += (
        karplus_strong(110.0, int(sample_rate * 1.2), sample_rate=sample_rate, damping=0.002, decay_tau_s=1.2) * 0.35
    )
    predict = make_predict(
        [(0.0, 1000.0, 45, 0.9, None)], flat_contour(midi_hz(45), 0.0, 1000.0, 1600.0), [0.0]
    )
    mute_events = transcribe_di(
        write_wav(tmp_path / f"mute-{sample_rate}.wav", mute, sample_rate), predict_fn=predict
    )
    open_events = transcribe_di(
        write_wav(tmp_path / f"open-{sample_rate}.wav", open_sig, sample_rate), predict_fn=predict
    )
    assert [e.midi_note for e in mute_events] == [45]
    assert mute_events[0].is_palm_mute_detected is True
    assert open_events[0].is_palm_mute_detected is False


def test_rms_normalization_targets_minus_18_dbfs(tmp_path: Path) -> None:
    quiet = karplus_strong(110.0, 4000, damping=0.01, decay_tau_s=0.3) * 0.01
    normalized = _normalize_rms(quiet)
    assert abs(_rms_dbfs(normalized) - TARGET_RMS_DBFS) < 0.5

    loud = karplus_strong(110.0, 4000, damping=0.01, decay_tau_s=0.3) * 3.0
    normalized_loud = _normalize_rms(loud)
    assert np.max(np.abs(normalized_loud)) <= 1.0
    # Clipping guard caps the gain, so the target is reached within rounding.
    assert abs(_rms_dbfs(normalized_loud) - TARGET_RMS_DBFS) < 0.5


def test_silent_recording_returns_no_events(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "silence.wav", np.zeros(int(SAMPLE_RATE * 0.5), dtype=np.float32))
    assert transcribe_di(path, predict_fn=make_predict([(0, 500, 45, 1.0, None)], [], [])) == []


def test_invalid_bend_range_rejected(open_note_wav: Path) -> None:
    with pytest.raises(ValueError):
        transcribe_di(open_note_wav, bend_range_semitones=0.0, predict_fn=make_predict([], [], []))


# ---------------------------------------------------------------------------
# Ghost blips, simultaneous harmonic ring and overtone spikes
# ---------------------------------------------------------------------------


def test_ghost_blips_shorter_than_35ms_are_discarded(open_note_wav: Path) -> None:
    events = transcribe_di(
        open_note_wav,
        predict_fn=make_predict(
            [
                (0.0, 1000.0, 45, 0.9, None),
                (1050.0, 1070.0, 52, 0.8, None),  # 20 ms squeak
            ],
            flat_contour(midi_hz(45), 0.0, 1000.0, 1600.0),
            [0.0, 1050.0],
        ),
    )
    assert [e.midi_note for e in events] == [45]


def test_duration_aware_confidence_gate(tmp_path: Path) -> None:
    """Metal picking: a sustained low-amplitude note survives, a quiet blip does not."""
    signal = karplus_strong(110.0, int(SAMPLE_RATE * 1.2), damping=0.002, decay_tau_s=1.2) * 0.35
    path = write_wav(tmp_path / "gate.wav", signal)
    events = transcribe_di(
        path,
        predict_fn=make_predict(
            [
                (0.0, 1000.0, 45, 0.9, None),
                (1050.0, 1110.0, 45, 0.40, None),  # 60 ms, amplitude 0.40 -> kept
                (1150.0, 1190.0, 50, 0.40, None),  # 40 ms, amplitude 0.40 -> dropped
                (1250.0, 1310.0, 48, 0.34, None),  # 60 ms, amplitude below 0.35 -> dropped
                (1350.0, 1380.0, 47, 0.95, None),  # 30 ms, high confidence -> dropped
            ],
            flat_contour(midi_hz(45), 0.0, 1110.0, 1600.0),
            [0.0, 1050.0, 1150.0, 1250.0, 1350.0],
        ),
    )
    assert [(e.midi_note, round(e.offset_ms - e.onset_ms)) for e in events] == [(45, 1000), (45, 60)]


def test_low_confidence_short_blips_are_discarded(open_note_wav: Path) -> None:
    """A quiet blip under 50 ms fails the strict 0.45 gate."""
    events = transcribe_di(
        open_note_wav,
        predict_fn=make_predict(
            [
                (0.0, 1000.0, 45, 0.9, None),
                (1100.0, 1140.0, 50, 0.42, None),  # 40 ms, confidence below 0.45
            ],
            flat_contour(midi_hz(45), 0.0, 1000.0, 1600.0),
            [0.0, 1100.0],
        ),
    )
    assert [e.midi_note for e in events] == [45]


def test_octave_overtone_spike_is_suppressed(open_note_wav: Path) -> None:
    events = transcribe_di(
        open_note_wav,
        predict_fn=make_predict(
            [
                (0.0, 900.0, 45, 0.85, None),
                (400.0, 440.0, 57, 0.7, None),  # 40 ms overtone at +12
            ],
            flat_contour(midi_hz(45), 0.0, 900.0, 1600.0),
            [0.0, 400.0],
        ),
    )
    assert [e.midi_note for e in events] == [45]


def test_octave_fifth_overtone_spike_is_suppressed(open_note_wav: Path) -> None:
    """A short +19 blip above a sustained note is the chord's harmonic, not a note."""
    events = transcribe_di(
        open_note_wav,
        predict_fn=make_predict(
            [
                (0.0, 900.0, 45, 0.85, None),
                (400.0, 440.0, 64, 0.7, None),  # 40 ms overtone at +19
            ],
            flat_contour(midi_hz(45), 0.0, 900.0, 1600.0),
            [0.0, 400.0],
        ),
    )
    assert [e.midi_note for e in events] == [45]


def test_long_octave_note_is_kept(tmp_path: Path) -> None:
    """A real octave note (> 50 ms) is a played note, not a harmonic artifact."""
    path = write_wav(tmp_path / "octave.wav", karplus_strong(220.0, int(SAMPLE_RATE * 1.0)) * 0.3)
    events = transcribe_di(
        path,
        predict_fn=make_predict(
            [
                (0.0, 900.0, 45, 0.85, None),
                (500.0, 950.0, 57, 0.8, None),
            ],
            flat_contour(midi_hz(45), 0.0, 900.0, 1500.0),
            [0.0, 500.0],
        ),
    )
    assert sorted(e.midi_note for e in events) == [45, 57]


def test_short_note_at_non_octave_interval_is_kept(open_note_wav: Path) -> None:
    """A short +13 semitone jump is a real note; only exact +12/+19 are overtones."""
    events = transcribe_di(
        open_note_wav,
        predict_fn=make_predict(
            [
                (0.0, 900.0, 45, 0.85, None),
                (400.0, 440.0, 58, 0.7, None),
            ],
            flat_contour(midi_hz(45), 0.0, 900.0, 1600.0),
            [0.0, 400.0],
        ),
    )
    assert sorted(e.midi_note for e in events) == [45, 58]


def test_power_chord_octave_string_survives_the_ring_filter(tmp_path: Path) -> None:
    """A fretted power-chord octave is a played note, not harmonic ring.

    Live BOSS ME-80 finding (`Iron Man`): rock/metal power chords are 3-note
    shapes (`root + 5th + octave`, `B1 + F#2 + B2`), so dropping every weaker +12
    deleted the legitimately fretted octave string. An octave at or above
    `OCTAVE_BLEED_MAX_CONFIDENCE` is kept even beside a stronger fundamental,
    while the +19 (octave+fifth) ring — never fretted in a standard power chord —
    is still dropped whatever its length.
    """
    signal = karplus_strong(midi_hz(40), int(SAMPLE_RATE * 1.4), damping=0.002, decay_tau_s=1.4) * 0.35
    path = write_wav(tmp_path / "powerchord.wav", signal)
    events = transcribe_di(
        path,
        predict_fn=make_predict(
            [
                (0.0, 1200.0, 40, 0.82, None),  # fretted E2 fundamental
                (10.0, 1150.0, 52, 0.60, None),  # +12 fretted octave string
                (20.0, 1100.0, 59, 0.58, None),  # +19 octave+fifth ring
            ],
            flat_contour(midi_hz(40), 0.0, 1200.0, 1800.0),
            [0.0, 10.0, 20.0],
        ),
    )
    assert sorted(e.midi_note for e in events) == [40, 52]
    assert HARMONIC_OVERTONE_SEMITONES == (12, 19)
    assert OCTAVE_BLEED_MAX_CONFIDENCE == 0.45


def test_faint_octave_bleed_is_suppressed_but_a_fretted_octave_is_not() -> None:
    """Only a faint (+12) sympathetic bleed is dropped by the ring filter."""
    fundamental = (0.0, 1200.0, 40, 0.82)
    faint_octave = (10.0, 1150.0, 52, 0.40)
    played_octave = (10.0, 1150.0, 52, 0.45)
    faint_fifth = (20.0, 1100.0, 59, 0.40)
    played_fifth = (20.0, 1100.0, 59, 0.90)

    assert _is_harmonic_ring(faint_octave, [fundamental]) is True
    assert _is_harmonic_ring(played_octave, [fundamental]) is False
    # +19 keeps the old confidence-ordered rule: a stronger fundamental suppresses it.
    assert _is_harmonic_ring(faint_fifth, [fundamental]) is True
    assert _is_harmonic_ring(played_fifth, [fundamental]) is False
    # An octave outside the simultaneous window is never ring.
    assert _is_harmonic_ring((300.0, 900.0, 52, 0.40), [fundamental]) is False
    # +11/+13 intervals are untouched.
    assert _is_harmonic_ring((10.0, 900.0, 51, 0.30), [fundamental]) is False
    assert _is_harmonic_ring((10.0, 900.0, 53, 0.30), [fundamental]) is False


def test_louder_octave_counts_as_a_real_chord_note(tmp_path: Path) -> None:
    """A chord note louder than the pitch below it is playing, not ringing."""
    signal = karplus_strong(midi_hz(40), int(SAMPLE_RATE * 1.4), damping=0.002, decay_tau_s=1.4) * 0.35
    path = write_wav(tmp_path / "octave-chord.wav", signal)
    events = transcribe_di(
        path,
        predict_fn=make_predict(
            [
                (0.0, 1200.0, 40, 0.50, None),
                (5.0, 1200.0, 52, 0.75, None),
            ],
            flat_contour(midi_hz(40), 0.0, 1200.0, 1800.0),
            [0.0, 5.0],
        ),
    )
    assert sorted(e.midi_note for e in events) == [40, 52]


def test_octave_note_picked_after_the_strum_window_is_kept(tmp_path: Path) -> None:
    """Ring can only explain a pitch starting inside the simultaneous window."""
    signal = karplus_strong(midi_hz(40), int(SAMPLE_RATE * 1.4), damping=0.002, decay_tau_s=1.4) * 0.35
    path = write_wav(tmp_path / "later-octave.wav", signal)
    events = transcribe_di(
        path,
        predict_fn=make_predict(
            [
                (0.0, 1200.0, 40, 0.85, None),
                (250.0, 900.0, 52, 0.60, None),  # genuinely picked 250 ms later
            ],
            flat_contour(midi_hz(40), 0.0, 1200.0, 1800.0),
            [0.0, 250.0],
        ),
    )
    assert sorted(e.midi_note for e in events) == [40, 52]


def test_simultaneous_secondary_note_needs_a_higher_confidence_floor(tmp_path: Path) -> None:
    """A quiet second pitch at the moment of a strum is sympathetic ring."""
    signal = karplus_strong(midi_hz(40), int(SAMPLE_RATE * 1.4), damping=0.002, decay_tau_s=1.4) * 0.35
    path = write_wav(tmp_path / "ring-vs-chord.wav", signal)
    events = transcribe_di(
        path,
        predict_fn=make_predict(
            [
                (0.0, 1200.0, 40, 0.85, None),
                (25.0, 140.0, 45, 0.42, None),  # open A ringing at low amplitude
            ],
            flat_contour(midi_hz(40), 0.0, 1200.0, 1800.0),
            [0.0, 25.0],
        ),
    )
    assert [e.midi_note for e in events] == [40]

    # The same amplitude on its own is a palm-muted chug and must survive.
    isolated = transcribe_di(
        path,
        predict_fn=make_predict(
            [(0.0, 120.0, 45, 0.42, None)],
            flat_contour(midi_hz(45), 0.0, 120.0, 1800.0),
            [0.0],
        ),
    )
    assert [e.midi_note for e in isolated] == [45]
    assert SIMULTANEOUS_MIN_CONFIDENCE == 0.48
    assert SIMULTANEOUS_ONSET_WINDOW_MS == 35.0


def test_a_sub_35ms_squeak_cannot_raise_a_real_note_floor(tmp_path: Path) -> None:
    """Short ghosts never count as simultaneous partners for the 0.48 floor."""
    signal = karplus_strong(midi_hz(45), int(SAMPLE_RATE * 1.2), damping=0.002, decay_tau_s=1.2) * 0.3
    path = write_wav(tmp_path / "squeak.wav", signal)
    events = transcribe_di(
        path,
        predict_fn=make_predict(
            [
                (0.0, 900.0, 45, 0.40, None),  # sustained at 0.40 -> kept
                (920.0, 940.0, 57, 0.9, None),  # 20 ms squeak -> dropped
            ],
            flat_contour(midi_hz(45), 0.0, 900.0, 1600.0),
            [0.0, 920.0],
        ),
    )
    assert [e.midi_note for e in events] == [45]


def test_fast_16th_picking_at_200bpm_is_preserved(tmp_path: Path) -> None:
    """16th notes at 200 BPM are 75 ms apart: no ghost, no overtone filtering."""
    spacing_ms = 75.0  # 60_000 / 200 / 4
    pitches = [40, 45, 52, 40, 45, 52, 47]  # includes exact +12 jumps
    note_len_ms = 70.0
    total_ms = spacing_ms * len(pitches) + 100.0
    signal = np.zeros(int(SAMPLE_RATE * total_ms / 1000.0), dtype=np.float32)
    note_events: list[tuple[float, float, int, float, list[int] | None]] = []
    onsets_ms: list[float] = []
    frames = int(math.ceil(total_ms / 1000.0 / PITCH_FRAME_SEC))
    contour: list[float] = [0.0] * frames
    for index, pitch in enumerate(pitches):
        start_ms = index * spacing_ms
        end_ms = start_ms + note_len_ms
        samples = int((end_ms - start_ms) / 1000.0 * SAMPLE_RATE)
        signal[int(start_ms / 1000.0 * SAMPLE_RATE) : int(start_ms / 1000.0 * SAMPLE_RATE) + samples] += (
            karplus_strong(midi_hz(pitch), samples, damping=0.05, decay_tau_s=0.07) * 0.4
        )
        note_events.append((start_ms, end_ms, pitch, 0.8, None))
        onsets_ms.append(start_ms)
        for frame in range(frames):
            frame_ms = frame * PITCH_FRAME_SEC * 1000.0
            if start_ms <= frame_ms <= end_ms:
                contour[frame] = midi_hz(pitch)
    path = write_wav(tmp_path / "sixteenths.wav", signal)
    events = transcribe_di(path, predict_fn=make_predict(note_events, contour, onsets_ms))
    assert [e.midi_note for e in events] == pitches
    assert [round(e.onset_ms) for e in events] == [round(i * spacing_ms) for i in range(len(pitches))]


def test_out_of_range_pitch_is_dropped(open_note_wav: Path) -> None:
    events = transcribe_di(
        open_note_wav,
        predict_fn=make_predict(
            [(0.0, 500.0, 130, 0.9, None), (0.0, 500.0, 10, 0.9, None)],
            flat_contour(midi_hz(45), 0.0, 500.0, 1600.0),
            [0.0],
        ),
    )
    assert events == []


# ---------------------------------------------------------------------------
# Pitch bend extraction
# ---------------------------------------------------------------------------


def test_bend_peak_cents_from_contour(bend_wav: Path) -> None:
    total_ms = 2200.0
    frames = int(math.ceil(total_ms / 1000.0 / PITCH_FRAME_SEC))
    contour: list[float] = [0.0] * frames
    for frame in range(frames):
        frame_ms = frame * PITCH_FRAME_SEC * 1000.0
        if frame_ms <= 900.0:
            contour[frame] = midi_hz(45)
        elif 1000.0 <= frame_ms <= 1900.0:
            cents = 200.0 * min((frame_ms - 1000.0) / 400.0, 1.0)
            contour[frame] = midi_hz(40) * 2.0 ** (cents / 1200.0)
    events = transcribe_di(
        bend_wav,
        predict_fn=make_predict(
            [(0.0, 900.0, 45, 0.9, None), (1000.0, 1900.0, 40, 0.85, None)],
            contour,
            [0.0, 1000.0],
        ),
    )
    assert len(events) == 2
    assert events[0].pitch_cents_offset == pytest.approx(0.0, abs=3.0)
    assert events[1].pitch_cents_offset == pytest.approx(200.0, abs=25.0)


def test_bend_clamped_to_bend_range(bend_wav: Path) -> None:
    total_ms = 2200.0
    frames = int(math.ceil(total_ms / 1000.0 / PITCH_FRAME_SEC))
    contour: list[float] = [0.0] * frames
    for frame in range(frames):
        frame_ms = frame * PITCH_FRAME_SEC * 1000.0
        if 1000.0 <= frame_ms <= 1900.0:
            cents = 200.0 * min((frame_ms - 1000.0) / 400.0, 1.0)
            contour[frame] = midi_hz(40) * 2.0 ** (cents / 1200.0)
        else:
            contour[frame] = midi_hz(45)
    events = transcribe_di(
        bend_wav,
        bend_range_semitones=1.0,
        predict_fn=make_predict(
            [(1000.0, 1900.0, 40, 0.85, None)],
            contour,
            [1000.0],
        ),
    )
    assert len(events) == 1
    assert events[0].pitch_cents_offset == pytest.approx(100.0, abs=25.0)


def test_pitch_cents_follow_fractional_contour(open_note_wav: Path) -> None:
    """A +150 cent contour must report ~150 cents, not snap to an integer MIDI step."""
    total_ms = 1600.0
    frames = int(math.ceil(total_ms / 1000.0 / PITCH_FRAME_SEC))
    bent_hz = midi_hz(45) * 2.0 ** (150.0 / 1200.0)
    contour: list[float] = [0.0] * frames
    for frame in range(frames):
        frame_ms = frame * PITCH_FRAME_SEC * 1000.0
        if 0.0 <= frame_ms <= 1000.0:
            contour[frame] = bent_hz
    events = transcribe_di(
        open_note_wav,
        predict_fn=make_predict([(0.0, 1000.0, 45, 0.9, None)], contour, [0.0]),
    )
    assert len(events) == 1
    assert events[0].midi_note == 45
    assert events[0].pitch_cents_offset == pytest.approx(150.0, abs=15.0)
    assert events[0].pitch_cents_offset % 100.0 != 0.0


def test_pitch_bends_fallback_when_contour_missing(open_note_wav: Path) -> None:
    """With no contour frames, the note's own pitch-bend list still reports cents."""
    def predict(audio_path: Path) -> tuple[dict[str, Any], Any, list[Any]]:
        info = sf.info(str(audio_path))
        n_frames = int(math.ceil(info.frames / (PITCH_FRAME_SEC * info.samplerate)))
        return (
            {"note": np.zeros((n_frames, 88), dtype=np.float32), "onset": np.zeros((n_frames, 88), dtype=np.float32)},
            None,
            [(1.0, 1.9, 40, 0.8, [0, 1, 2, 2])],
        )

    events = transcribe_di(open_note_wav, predict_fn=predict)
    assert len(events) == 1
    assert events[0].pitch_cents_offset == pytest.approx(200.0)


# ---------------------------------------------------------------------------
# Palm mute detection
# ---------------------------------------------------------------------------


def test_palm_mute_detected(palm_mute_wav: Path) -> None:
    events = transcribe_di(
        palm_mute_wav,
        predict_fn=make_predict(
            [(0.0, 600.0, 45, 0.8, None)],
            flat_contour(midi_hz(45), 0.0, 600.0, 1600.0),
            [0.0],
        ),
    )
    assert len(events) == 1
    assert events[0].is_palm_mute_detected is True


def test_open_note_is_not_palm_muted(open_note_wav: Path) -> None:
    events = transcribe_di(
        open_note_wav,
        predict_fn=make_predict(
            [(0.0, 1000.0, 45, 0.9, None)],
            flat_contour(midi_hz(45), 0.0, 1000.0, 1600.0),
            [0.0],
        ),
    )
    assert len(events) == 1
    assert events[0].is_palm_mute_detected is False


def test_short_note_is_not_palm_muted(tmp_path: Path) -> None:
    """A 30 ms dead note sustains less than the analysis window: not a mute."""
    signal = karplus_strong(110.0, int(SAMPLE_RATE * 0.3), damping=0.5, decay_tau_s=0.02) * 0.5
    path = write_wav(tmp_path / "short.wav", signal)
    events = transcribe_di(
        path,
        predict_fn=make_predict(
            [(0.0, 38.0, 45, 0.8, None)],
            flat_contour(midi_hz(45), 0.0, 38.0, 300.0),
            [0.0],
        ),
    )
    assert len(events) == 1
    assert events[0].is_palm_mute_detected is False


def test_detect_palm_mute_reports_decay_directly(palm_mute_wav: Path, open_note_wav: Path) -> None:
    mute_signal, mute_sr = _load_mono(palm_mute_wav)
    open_signal, open_sr = _load_mono(open_note_wav)
    assert _detect_palm_mute(mute_signal, mute_sr, 0.0, 600.0) is True
    assert _detect_palm_mute(open_signal, open_sr, 0.0, 1000.0) is False


def test_band_power_decay_is_measured_in_decibels(palm_mute_wav: Path, open_note_wav: Path) -> None:
    """The 18 dB threshold is a *power* ratio over the first 60 ms."""
    mute_signal, mute_sr = _load_mono(palm_mute_wav)
    open_signal, open_sr = _load_mono(open_note_wav)
    mute_powers, hop, frame_len = _band_power_frames(mute_signal, mute_sr)
    open_powers, hop_open, frame_len_open = _band_power_frames(open_signal, open_sr)
    mute_early = _mean_band_power(mute_powers, hop, frame_len, 0.0, 15.0)
    mute_late = _mean_band_power(mute_powers, hop, frame_len, 45.0, 60.0)
    open_early = _mean_band_power(open_powers, hop_open, frame_len_open, 0.0, 15.0)
    open_late = _mean_band_power(open_powers, hop_open, frame_len_open, 45.0, 60.0)
    assert 10.0 * math.log10(mute_early / mute_late) > 18.0
    assert 10.0 * math.log10(open_early / open_late) < 18.0


def test_band_frames_reused_across_events(palm_mute_wav: Path) -> None:
    """A precomputed FFT sweep gives the same verdict as computing it inline."""
    signal, sr = _load_mono(palm_mute_wav)
    frames = _band_power_frames(signal, sr)
    assert _detect_palm_mute(signal, sr, 0.0, 600.0, band_frames=frames) is True
    assert _detect_palm_mute(signal, sr, 0.0, 600.0) is True


# ---------------------------------------------------------------------------
# Output contract
# ---------------------------------------------------------------------------


def test_events_match_student_event_contract_and_order(bend_wav: Path) -> None:
    events = transcribe_di(
        bend_wav,
        predict_fn=make_predict(
            [
                (1000.0, 1900.0, 40, 0.85, None),
                (0.0, 900.0, 45, 0.9, None),
            ],
            flat_contour(midi_hz(45), 0.0, 1900.0, 2200.0),
            [0.0, 1000.0],
        ),
    )
    assert [e.onset_ms for e in events] == [0.0, 1000.0]
    for event in events:
        assert isinstance(event, StudentEvent)
        assert event.offset_ms is not None and event.offset_ms > event.onset_ms
        assert 0.0 <= event.confidence <= 1.0
        assert event.onset_strength > 0.0
        assert event.model_extra is None


# ---------------------------------------------------------------------------
# Real model smoke test
# ---------------------------------------------------------------------------


def test_real_basic_pitch_smoke(tmp_path: Path, open_note_wav: Path) -> None:
    """Runs the bundled `basic-pitch` model if a backend is installed."""
    try:
        import basic_pitch  # noqa: F401
    except Exception:
        pytest.skip("basic-pitch (with an inference backend) is not installed")
    events = transcribe_di(open_note_wav)
    assert events, "expected the real model to transcribe the synthesized pluck"
    assert min(e.midi_note for e in events) >= 43
    assert max(e.midi_note for e in events) <= 47
