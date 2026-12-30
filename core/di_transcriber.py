"""Stage 2: transcribe a dry DI electric-guitar `.wav` into `StudentEvent`s.

Pipeline
--------

1. **Load** the WAV with `soundfile` and downmix stereo to mono (the DI signal is
   mono in practice; a stereo file is averaged rather than discarded so the
   transcriber never silently loses half the signal).
2. **Bandpass** with a 4th-order Butterworth SOS filter (55 Hz .. 1200 Hz).
   This removes sub-rumble (room/USB noise below the low B string) and most of
   the broadband pick-scrape fizz above the harmonic range. The lower edge sits
   at 55 Hz rather than 70 Hz so the low strings' fundamentals stay intact: a
   behind-the-nut bend on E2 starts *below* its 82.4 Hz open pitch and decays
   slowly, and a 70 Hz knee attenuates that attack enough to drop the onset.
3. **RMS-normalise** to -18 dBFS so the model sees a consistent loudness
   regardless of the interface gain staging.
4. **Infer** with Spotify `basic-pitch` (`basic_pitch.inference.predict`), which
   yields note events, per-frame onset probabilities and a continuous pitch
   contour.
5. **Clean up** rock/metal DI artifacts: ghost blips (always < 35 ms, or
   confidence < 0.45 when under 50 ms, < 0.35 when longer — rising to 0.48 when
   another note is already sounding within 35 ms), +19 harmonic ring ringing
   alongside a stronger fundamental at the same moment, +12 octaves that ring
   alongside a stronger fundamental *only when faint* (< 0.45 — a power chord's
   fretted octave string is kept), and isolated +12/+19 overtone spikes (< 50 ms)
   riding on a longer sustained note.
6. **Extract technique**: peak pitch deviation in cents from the contour, and a
   palm-mute flag from the decay of the 800..2500 Hz band inside the first
   60 ms after the onset.

Design notes / assumptions
--------------------------

* `basic-pitch` resamples to 22050 Hz internally and emits frames at
  `FFT_HOP / AUDIO_SAMPLE_RATE` = 256/22050 s (~11.628 ms). The frame grid is
  independent of the file's sample rate, so contour timing is derived from that
  constant rather than from the loaded WAV. All DSP (bandpass, RMS, palm-mute
  analysis) runs at the recording's own rate, so 44.1 kHz and 48 kHz BOSS ME-80
  DI files behave identically.
* The inference backend is injectable (`predict_fn`). The default backend
  imports `basic_pitch` lazily: TensorFlow/onnxruntime import warnings and model
  loading must not happen when `core.di_transcriber` is merely imported.
* Palm-mute band analysis runs on the *normalised but not bandpassed* signal, as
  a short-time FFT band power sweep: the 800..2500 Hz diagnostic band extends
  past the 1200 Hz DI bandpass ceiling, so filtering first would silently throw
  away the upper half of it.
* `bend_range_semitones` describes the whammy bar travel the student is expected
  to use. Contour frames beyond that range are treated as artifacts (harmonic
  jumps, model bleed) and the reported offset is clamped to +/- that range.
* Overlapping notes are kept: chords and fast alternate picking produce several
  events at the same onset, which `evaluator.py` matches against chord groups.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
import numpy.typing as npt
import scipy.signal
import soundfile as sf

from core.schemas import MAX_MIDI_NOTE, MIN_MIDI_NOTE, StudentEvent

#: Signal-processing constants, all documented in the module docstring.
BANDPASS_ORDER: int = 4
#: Lower cutoff chosen so the low strings stay unattenuated: E2 (82.4 Hz) loses
#: ~0.1 dB, D2 (73.4 Hz) ~0.3 dB and B1 (61.7 Hz) ~1.3 dB, while 30 Hz room
#: rumble still loses ~25 dB. 50 Hz UK mains hum loses ~5 dB (weaker than the
#: ~13 dB a 70 Hz knee gave) — acceptable because `basic-pitch` reports pitch
#: from the contour, not from broadband energy, and no guitar fundamental sits
#: between 40 Hz and 55 Hz (B1's open pitch is 61.7 Hz).
BANDPASS_LOW_HZ: float = 55.0
BANDPASS_HIGH_HZ: float = 1200.0
TARGET_RMS_DBFS: float = -18.0

MIN_NOTE_DURATION_MS: float = 35.0
#: Confidence gate for short blips (< `SHORT_BLIP_MAX_DURATION_MS`).
MIN_NOTE_CONFIDENCE: float = 0.45
#: Confidence gate for sustained notes: distorted DI signals and palm-muted
#: alternate-picking runs regularly report 0.35..0.45 amplitude on real notes,
#: so a flat 0.45 gate would delete legitimate 16th notes.
MIN_SUSTAINED_NOTE_CONFIDENCE: float = 0.35
#: Below this duration a note is treated as a blip and gets the strict gate.
SHORT_BLIP_MAX_DURATION_MS: float = 50.0

#: Intervals a distorted DI power chord radiates as harmonic overtones of its
#: fundamental: octave (+12) and octave+fifth (+19). Both ring for as long as the
#: chord sustains, so duration is not evidence here — only pitch and confidence.
HARMONIC_OVERTONE_SEMITONES: tuple[int, ...] = (12, 19)
#: Confidence below which a +12 (octave) event is sympathetic bleed rather than a
#: fretted string. Rock/metal power chords are 3-note shapes (`root + 5th +
#: octave`, e.g. B1 + F#2 + B2), so an octave at or above this level was played
#: and must reach the evaluator; only a faint ring below it is dropped. +19 is
#: never part of a standard power chord, so it stays suppressed unconditionally.
OCTAVE_BLEED_MAX_CONFIDENCE: float = 0.45
#: A short harmonic blip riding on a longer sustained note is dropped outright.
OVERTONE_MAX_DURATION_MS: float = 50.0
#: An overtone spike is only suppressed when the note it rides on is clearly
#: longer than the spike itself. This keeps fast alternate picking (e.g. 16th
#: notes at 200 BPM, 75 ms apart) intact.
OVERTONE_HOST_MIN_DURATION_MS: float = 100.0

#: Onsets this close are one strum, not two played notes. `basic-pitch` splits a
#: power chord's harmonic ring and sympathetic open-string ring across adjacent
#: contour frames (~11.6 ms each), so everything landing inside this window is
#: judged as simultaneous with its neighbours.
SIMULTANEOUS_ONSET_WINDOW_MS: float = 35.0
#: Confidence floor for a note sounding *alongside* another note. An isolated
#: palm-muted chug legitimately transcribes at 0.35..0.45 (see
#: `MIN_SUSTAINED_NOTE_CONFIDENCE`), but a low-amplitude second pitch at the same
#: moment as a confident fundamental is almost always ring, not picking.
SIMULTANEOUS_MIN_CONFIDENCE: float = 0.48

PALM_MUTE_BAND_LOW_HZ: float = 800.0
PALM_MUTE_BAND_HIGH_HZ: float = 2500.0
#: Short-time FFT geometry for the palm-mute band measurement. An explicit
#: windowed FFT (rather than a bandpass filter applied to each slice) avoids the
#: filter start-up transient inside the *early* window of a note that starts at
#: frame 0, which would otherwise under-report the decay.
PALM_MUTE_N_FFT: int = 1024
PALM_MUTE_FRAME_MS: float = 5.0
PALM_MUTE_WINDOW_MS: float = 60.0
PALM_MUTE_EARLY_MS: float = 15.0
PALM_MUTE_DECAY_DB: float = 18.0

#: `basic-pitch` frame grid: 22050 Hz audio, FFT hop 256 samples.
BASIC_PITCH_SAMPLE_RATE: int = 22050
BASIC_PITCH_FFT_HOP: int = 256
PITCH_FRAME_SEC: float = BASIC_PITCH_FFT_HOP / BASIC_PITCH_SAMPLE_RATE

#: Contour bin geometry: 3 bins per semitone, bin 0 is the central bin of the
#: first semitone, so `freq(bin) = CONTOUR_BASE_HZ * 2 ** (bin / 36)`.
CONTOUR_BINS_PER_SEMITONE: float = 3.0
CONTOUR_BASE_HZ: float = 27.5
#: A contour frame needs at least this probability in its argmax bin to count.
CONTOUR_FRAME_MIN_PROBABILITY: float = 0.5
#: Bin window around the argmax used for the probability-weighted pitch centroid.
CONTOUR_CENTROID_BINS: int = 5

#: Return type of an inference backend: (model_output, midi, note_events).
PredictFn = Callable[[Path], tuple[dict[str, Any], Any, Sequence[Any]]]


class DiTranscriptionError(RuntimeError):
    """Raised when the DI audio cannot be loaded or the model cannot run."""


# ---------------------------------------------------------------------------
# Audio front end
# ---------------------------------------------------------------------------


def _load_mono(wav_path: Path) -> tuple[npt.NDArray[np.float32], int]:
    """Read a WAV file and return a mono float32 signal plus its sample rate."""
    if not wav_path.is_file():
        raise DiTranscriptionError(f"DI audio file not found: {wav_path}")
    try:
        data, sample_rate = sf.read(str(wav_path), always_2d=True)
    except Exception as exc:  # soundfile raises LibsndfileError on junk files
        raise DiTranscriptionError(f"Could not read WAV file {wav_path}: {exc}") from exc
    if data.shape[1] > 1:
        data = data.mean(axis=1)
    else:
        data = data[:, 0]
    mono = np.asarray(data, dtype=np.float32)
    if mono.size == 0:
        raise DiTranscriptionError(f"DI audio file is empty: {wav_path}")
    return mono, int(sample_rate)


def _bandpass(
    signal: npt.NDArray[np.float32],
    sample_rate: int,
    low_hz: float,
    high_hz: float,
    order: int,
) -> npt.NDArray[np.float32]:
    """Apply a Butterworth bandpass (second-order sections, causal `sosfilt`)."""
    if low_hz <= 0 or high_hz <= low_hz or high_hz >= sample_rate / 2:
        raise DiTranscriptionError(
            f"Bandpass {low_hz}-{high_hz} Hz is invalid for sample rate {sample_rate} Hz."
        )
    sos = scipy.signal.butter(
        order,
        [low_hz, high_hz],
        btype="bandpass",
        fs=sample_rate,
        output="sos",
    )
    return scipy.signal.sosfilt(sos, signal).astype(np.float32)


def _rms_dbfs(signal: npt.NDArray[np.float32]) -> float:
    rms = float(np.sqrt(np.mean(np.square(signal)))) if signal.size else 0.0
    if rms <= 1e-9:
        return -120.0
    return 20.0 * float(np.log10(rms))


def _normalize_rms(
    signal: npt.NDArray[np.float32], target_dbfs: float = TARGET_RMS_DBFS
) -> npt.NDArray[np.float32]:
    """Scale the signal so its RMS equals `target_dbfs`, without clipping."""
    rms = float(np.sqrt(np.mean(np.square(signal)))) if signal.size else 0.0
    if rms <= 1e-9:
        return signal
    target = 10.0 ** (target_dbfs / 20.0)
    gain = target / rms
    peak = float(np.max(np.abs(signal)))
    if peak > 0.0 and peak * gain > 1.0:
        gain = 1.0 / peak
    return (signal * gain).astype(np.float32)


def _write_temp_wav(signal: npt.NDArray[np.float32], sample_rate: int) -> Path:
    """Write the cleaned signal to a temp WAV; `basic-pitch` takes a file path."""
    tmp = NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    path = Path(tmp.name)
    try:
        sf.write(str(path), signal, sample_rate, subtype="PCM_32", format="WAV")
    except Exception as exc:
        path.unlink(missing_ok=True)
        raise DiTranscriptionError(f"Could not write cleaned DI audio: {exc}") from exc
    return path


def _default_predict(audio_path: Path) -> tuple[dict[str, Any], Any, Sequence[Any]]:
    """Run Spotify `basic-pitch` inference on a WAV file path."""
    try:
        from basic_pitch.inference import predict
    except ImportError as exc:
        raise DiTranscriptionError(
            "basic-pitch is not installed; install it (with an ONNX, TFLite or "
            "TensorFlow backend) or pass `predict_fn`."
        ) from exc
    try:
        model_output, midi_data, note_events = predict(str(audio_path))
    except Exception as exc:
        raise DiTranscriptionError(f"basic-pitch inference failed: {exc}") from exc
    return model_output, midi_data, note_events


# ---------------------------------------------------------------------------
# Pitch contour decoding
# ---------------------------------------------------------------------------


def _midi_to_hz(midi_note: int) -> float:
    return 440.0 * 2.0 ** ((midi_note - 69) / 12.0)


def _contour_pitch_hz(contour: npt.NDArray[np.float32] | None) -> npt.NDArray[np.float32]:
    """Decode the per-frame contour probability matrix into Hz (0 = unvoiced).

    The contour has `CONTOUR_BINS_PER_SEMITONE` bins per semitone starting at
    `CONTOUR_BASE_HZ` (bin 0 is 27.5 Hz). Each frame's pitch is the
    probability-weighted centroid of the bins around its argmax, which gives
    sub-bin resolution and keeps a bend smooth instead of quantised to a third
    of a semitone. Frames with a weak argmax are reported as unvoiced (0 Hz).
    """
    if contour is None or np.asarray(contour).size == 0:
        return np.zeros(0, dtype=np.float32)
    matrix = np.asarray(contour, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] == 0:
        return np.zeros(0, dtype=np.float32)
    peak_bins = np.argmax(matrix, axis=1)
    peak_probs = np.take_along_axis(matrix, peak_bins[:, None], axis=1)[:, 0]
    offsets = np.arange(-(CONTOUR_CENTROID_BINS // 2), CONTOUR_CENTROID_BINS // 2 + 1)
    window_bins = np.clip(peak_bins[:, None] + offsets[None, :], 0, matrix.shape[1] - 1).astype(np.int64)
    weights = np.take_along_axis(matrix, window_bins, axis=1)
    window_indices = np.arange(matrix.shape[1], dtype=np.float32)[window_bins]
    centroid_bins = (weights * window_indices).sum(axis=1) / np.maximum(weights.sum(axis=1), 1e-9)
    hz = CONTOUR_BASE_HZ * 2.0 ** (centroid_bins / (CONTOUR_BINS_PER_SEMITONE * 12.0))
    hz = np.where(peak_probs >= CONTOUR_FRAME_MIN_PROBABILITY, hz, 0.0)
    return hz.astype(np.float32)


def _frames_for_time(start_ms: float, end_ms: float, n_frames: int) -> tuple[int, int]:
    """Half-open contour frame range covering `[start_ms, end_ms]`."""
    first = int(np.floor(start_ms / 1000.0 / PITCH_FRAME_SEC))
    last = int(np.ceil(end_ms / 1000.0 / PITCH_FRAME_SEC))
    return max(first, 0), min(max(last, first), n_frames)


def _peak_cents_offset(
    contour_hz: npt.NDArray[np.float32],
    start_ms: float,
    end_ms: float,
    base_midi: int,
    bend_range_semitones: float,
) -> float:
    """Largest signed deviation from `base_midi`, in cents, within the note window.

    Frames an octave (or more) above the base pitch are skipped: those are the
    harmonic-overone bleed typical of distorted DI signals, not a bend.
    """
    limit_cents = float(bend_range_semitones) * 100.0
    base_hz = _midi_to_hz(base_midi)
    first, last = _frames_for_time(start_ms, end_ms, contour_hz.shape[0])
    best = 0.0
    for hz in contour_hz[first:last]:
        if hz <= 0.0:
            continue
        cents = 1200.0 * float(np.log2(hz / base_hz))
        if abs(cents) > limit_cents:
            continue
        if abs(cents) > abs(best):
            best = cents
    return best


def _peak_cents_from_pitch_bends(pitch_bends: Sequence[Any] | None, limit_cents: float) -> float:
    """Fallback when no contour is available: `basic-pitch` note pitch bends are semitones."""
    if not pitch_bends:
        return 0.0
    best = 0.0
    for value in pitch_bends:
        cents = float(value) * 100.0
        if abs(cents) > limit_cents:
            continue
        if abs(cents) > abs(best):
            best = cents
    return best


def _onset_strength(model_output: dict[str, Any], onset_ms: float) -> float:
    """Peak onset probability within +/- 2 frames of the note onset."""
    onset = np.asarray(model_output.get("onset"), dtype=np.float32)
    if onset.ndim != 2 or onset.shape[0] == 0:
        return 0.0
    frame = int(round(onset_ms / 1000.0 / PITCH_FRAME_SEC))
    first = max(frame - 2, 0)
    last = min(frame + 3, onset.shape[0])
    if last <= first:
        return 0.0
    return float(np.max(onset[first:last]))


# ---------------------------------------------------------------------------
# Rock/metal artifact cleanup
# ---------------------------------------------------------------------------


def _is_ghost(
    start_ms: float, end_ms: float, confidence: float, *, simultaneous: bool = False
) -> bool:
    """Drop blips that are too short, or too quiet for their length.

    Anything under 35 ms is a ghost regardless of confidence. Notes under 50 ms
    need confidence >= 0.45; longer notes only need >= 0.35, because a
    palm-muted or heavily distorted 16th note regularly transcribes at a low
    amplitude even though it is a real played note.

    A note that sounds *with* another note (onset within
    `SIMULTANEOUS_ONSET_WINDOW_MS`) needs `SIMULTANEOUS_MIN_CONFIDENCE`
    instead: a quiet second pitch at the moment of a strum is sympathetic ring
    or harmonic bleed, while the same amplitude on its own is a real chug.
    """
    duration_ms = end_ms - start_ms
    if duration_ms < MIN_NOTE_DURATION_MS:
        return True
    threshold = (
        MIN_NOTE_CONFIDENCE if duration_ms < SHORT_BLIP_MAX_DURATION_MS else MIN_SUSTAINED_NOTE_CONFIDENCE
    )
    if simultaneous:
        threshold = max(threshold, SIMULTANEOUS_MIN_CONFIDENCE)
    return confidence < threshold


def _has_simultaneous_onset(
    start_ms: float, others: Sequence[tuple[float, float, int, float]]
) -> bool:
    """Whether another parsed note shares this one's onset window.

    Another note counts when its onset lands within `SIMULTANEOUS_ONSET_WINDOW_MS`
    of this one's — including an equal onset, which is what a strum split across
    contour frames produces. Sustaining overlap is deliberately *not* counted:
    legato playing rings one note into the next, and that must not raise the
    confidence floor of a genuinely picked note.
    """
    return any(
        abs(other_start - start_ms) <= SIMULTANEOUS_ONSET_WINDOW_MS
        for other_start, _end, _pitch, _confidence in others
    )


def _is_harmonic_ring(
    candidate: tuple[float, float, int, float], sounding: Sequence[tuple[float, float, int, float]]
) -> bool:
    """A weaker +12/+19 pitch ringing alongside a confident fundamental.

    A dry DI power chord keeps feeding energy into the open strings and its own
    harmonics, so `basic-pitch` emits a sustained octave (and sometimes an
    octave+fifth) event next to the fretted note. Duration cannot tell those
    apart from a real played octave — a held power chord rings for seconds — so
    the test is pitch interval plus confidence.

    Live BOSS ME-80 finding (`Iron Man`): a power chord is a 3-note shape of
    `root + 5th + octave` (`B1 + F#2 + B2`), so suppressing *every* weaker +12
    deletes the legitimately fretted octave string. An octave is therefore
    dropped only when it is faint (`confidence < OCTAVE_BLEED_MAX_CONFIDENCE`)
    *and* a stronger fundamental starts within the simultaneous window; anything
    at or above that level is a played string and reaches `SessionEvaluator`.
    +19 (octave+fifth) is never fretted in a standard power chord, so it stays
    suppressed whenever a stronger fundamental rings alongside it, and +11/+13
    intervals are never touched.
    """
    start_ms, _end_ms, pitch, confidence = candidate
    best_fundamental = -1.0
    for other_start, _other_end, other_pitch, other_confidence in sounding:
        interval = pitch - other_pitch
        if interval not in HARMONIC_OVERTONE_SEMITONES:
            continue
        if abs(other_start - start_ms) > SIMULTANEOUS_ONSET_WINDOW_MS:
            continue
        if interval == 12 and confidence >= OCTAVE_BLEED_MAX_CONFIDENCE:
            continue
        if other_confidence > confidence and other_confidence > best_fundamental:
            best_fundamental = other_confidence
    return best_fundamental >= 0.0


def _is_overtone_spike(
    candidate: tuple[float, float, int], sustained: Sequence[tuple[float, float, int]]
) -> bool:
    """An isolated +12 or +19 semitone blip riding on a longer sustained note.

    Distorted DI signals commonly produce a short harmonic-above event while a
    note sustains; it is not a second played note. Both pitches are whole MIDI
    numbers, so the interval is tested exactly: a genuine interval of +11 or +13
    semitones is never mistaken for an overtone.
    """
    start_ms, end_ms, pitch = candidate
    duration_ms = end_ms - start_ms
    if duration_ms >= OVERTONE_MAX_DURATION_MS:
        return False
    for other_start, other_end, other_pitch in sustained:
        if pitch - other_pitch not in HARMONIC_OVERTONE_SEMITONES:
            continue
        if other_end - other_start < OVERTONE_HOST_MIN_DURATION_MS:
            continue
        # The spike must sit inside (or overlap) the sustained note.
        if start_ms < other_end and end_ms > other_start:
            return True
    return False


def _cleanup_note_events(
    note_events: Sequence[Any],
) -> list[tuple[float, float, int, float, Sequence[Any] | None]]:
    """Drop ghost blips, simultaneous harmonic ring, and overtone spikes.

    Returns `(start_ms, end_ms, midi, conf, bends)`.
    """
    raw: list[tuple[float, float, int, float, Sequence[Any] | None]] = []
    for event in note_events:
        start_sec, end_sec, pitch, amplitude = event[0], event[1], event[2], event[3]
        pitch_bends = event[4] if len(event) > 4 else None
        start_ms = float(start_sec) * 1000.0
        end_ms = float(end_sec) * 1000.0
        midi_note = int(pitch)
        confidence = float(amplitude)
        if start_ms < 0.0:
            start_ms = 0.0
        if end_ms <= start_ms:
            continue
        if not MIN_MIDI_NOTE <= midi_note <= MAX_MIDI_NOTE:
            continue
        raw.append((start_ms, end_ms, midi_note, confidence, pitch_bends))

    # Simultaneity is judged over every plausible note (one that clears the
    # duration floor), in either order, so a chord split across contour frames is
    # detected whichever pitch `basic-pitch` emitted first. A pure squeak under
    # 35 ms cannot raise a real note's confidence floor.
    plausible: list[tuple[float, float, int, float]] = [
        (start_ms, end_ms, midi, conf)
        for start_ms, end_ms, midi, conf, _ in raw
        if end_ms - start_ms >= MIN_NOTE_DURATION_MS
    ]
    parsed: list[tuple[float, float, int, float, Sequence[Any] | None]] = []
    for start_ms, end_ms, midi_note, confidence, pitch_bends in raw:
        others = [item for item in plausible if item[0] != start_ms or item[2] != midi_note]
        simultaneous = _has_simultaneous_onset(start_ms, others)
        if _is_ghost(start_ms, end_ms, confidence, simultaneous=simultaneous):
            continue
        parsed.append((start_ms, end_ms, midi_note, confidence, pitch_bends))

    # Ring is judged against notes that survived the ghost gate, so a dropped
    # neighbour can never act as the fundamental that hides a real note.
    survivors = [(start_ms, end_ms, midi, conf) for start_ms, end_ms, midi, conf, _ in parsed]
    kept: list[tuple[float, float, int, float, Sequence[Any] | None]] = []
    sustained = [(start_ms, end_ms, midi) for start_ms, end_ms, midi, _, _ in parsed]
    for event in parsed:
        if _is_harmonic_ring(event[:4], survivors):
            continue
        if _is_overtone_spike(event[:3], sustained):
            continue
        kept.append(event)
    kept.sort(key=lambda item: (item[0], item[2]))
    return kept


# ---------------------------------------------------------------------------
# Palm-mute detection
# ---------------------------------------------------------------------------


def _band_power_frames(
    signal: npt.NDArray[np.float32],
    sample_rate: int,
    low_hz: float = PALM_MUTE_BAND_LOW_HZ,
    high_hz: float = PALM_MUTE_BAND_HIGH_HZ,
    *,
    n_fft: int = PALM_MUTE_N_FFT,
    hop_ms: float = PALM_MUTE_FRAME_MS,
) -> tuple[npt.NDArray[np.float32], float, float]:
    """Mean spectral power in `[low_hz, high_hz]` for each sliding FFT frame.

    Returns `(powers, hop_sec, frame_len_sec)`; frame `i` starts at
    `i * hop_sec` and spans `frame_len_sec`, so its centre time is
    `i * hop_sec + frame_len_sec / 2`. Computed once per recording and reused
    for every note event.
    """
    hop = max(1, int(round(sample_rate * hop_ms / 1000.0)))
    frame_len = min(n_fft, len(signal))
    hop_sec = hop / sample_rate
    frame_len_sec = frame_len / sample_rate
    if frame_len < 8:
        return np.zeros(0, dtype=np.float32), hop_sec, frame_len_sec
    freqs = np.fft.rfftfreq(frame_len, d=1.0 / sample_rate)
    band = (freqs >= low_hz) & (freqs <= high_hz)
    if not band.any():
        return np.zeros(0, dtype=np.float32), hop_sec, frame_len_sec
    window = scipy.signal.windows.hann(frame_len)
    starts = np.arange(0, len(signal) - frame_len + 1, hop)
    powers = np.empty(starts.size, dtype=np.float32)
    for index, start in enumerate(starts):
        spectrum = np.abs(np.fft.rfft(signal[start : start + frame_len] * window)) ** 2
        powers[index] = float(spectrum[band].mean())
    return powers, hop_sec, frame_len_sec


def _mean_band_power(
    powers: npt.NDArray[np.float32],
    hop_sec: float,
    frame_len_sec: float,
    start_ms: float,
    end_ms: float,
) -> float:
    """Average band power over the frames whose *centre* falls inside the window."""
    if powers.size == 0:
        return 0.0
    centres = (np.arange(powers.size) * hop_sec + frame_len_sec / 2.0) * 1000.0
    selected = (centres >= start_ms) & (centres <= end_ms)
    if not selected.any():
        return 0.0
    return float(powers[selected].mean())


def _detect_palm_mute(
    signal: npt.NDArray[np.float32],
    sample_rate: int,
    onset_ms: float,
    end_ms: float,
    *,
    band_frames: tuple[npt.NDArray[np.float32], float, float] | None = None,
) -> bool:
    """True when the 800..2500 Hz band loses > 18 dB within the first 60 ms.

    A palm mute kills the high harmonics almost immediately while the
    fundamental still thumps; an open note keeps its brightness far longer.
    The note must actually sustain past the analysis window, otherwise a short
    open note would be mistaken for a mute. `band_frames` lets a caller reuse
    one FFT sweep across many events.
    """
    if end_ms - onset_ms < PALM_MUTE_WINDOW_MS:
        return False
    powers, hop_sec, frame_len_sec = band_frames or _band_power_frames(signal, sample_rate)
    early = _mean_band_power(powers, hop_sec, frame_len_sec, onset_ms, onset_ms + PALM_MUTE_EARLY_MS)
    late = _mean_band_power(
        powers, hop_sec, frame_len_sec, onset_ms + 0.75 * PALM_MUTE_WINDOW_MS, onset_ms + PALM_MUTE_WINDOW_MS
    )
    if early <= 1e-9:
        return False
    if late <= 1e-9:
        return True
    decay_db = 10.0 * float(np.log10(early / late))
    return decay_db > PALM_MUTE_DECAY_DB


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _build_events(
    normalized: npt.NDArray[np.float32],
    sample_rate: int,
    model_output: dict[str, Any],
    note_events: Sequence[Any],
    bend_range_semitones: float,
) -> list[StudentEvent]:
    """Clean model note events and map them onto the `StudentEvent` contract."""
    contour_hz = _contour_pitch_hz(model_output.get("contour"))
    band_frames = _band_power_frames(normalized, sample_rate)
    limit_cents = float(bend_range_semitones) * 100.0

    events: list[StudentEvent] = []
    for start_ms, end_ms, midi_note, confidence, pitch_bends in _cleanup_note_events(note_events):
        cents = _peak_cents_offset(contour_hz, start_ms, end_ms, midi_note, bend_range_semitones)
        if cents == 0.0:
            cents = _peak_cents_from_pitch_bends(pitch_bends, limit_cents)
        cents = float(np.clip(cents, -limit_cents, limit_cents))
        events.append(
            StudentEvent(
                onset_ms=start_ms,
                offset_ms=end_ms,
                midi_note=midi_note,
                pitch_cents_offset=cents,
                confidence=min(max(confidence, 0.0), 1.0),
                onset_strength=_onset_strength(model_output, start_ms),
                is_palm_mute_detected=_detect_palm_mute(
                    normalized, sample_rate, start_ms, end_ms, band_frames=band_frames
                ),
            )
        )
    return events


def transcribe_di(
    wav_path: Path,
    bend_range_semitones: float = 2.0,
    *,
    predict_fn: PredictFn | None = None,
) -> list[StudentEvent]:
    """Transcribe a dry DI `.wav` into canonical `StudentEvent`s.

    Args:
        wav_path: Path to the student's dry DI recording (mono or stereo WAV).
        bend_range_semitones: Expected whammy/technique range; pitch deviations
            beyond it are ignored and the reported offset is clamped to it.
        predict_fn: Optional inference backend override, `(path) ->
            (model_output, midi, note_events)`. Defaults to
            `basic_pitch.inference.predict`.

    Returns:
        Note events ordered by onset time; empty when the recording is silent.
    """
    if bend_range_semitones <= 0.0:
        raise ValueError("bend_range_semitones must be positive")

    raw, sample_rate = _load_mono(wav_path)
    normalized = _normalize_rms(raw)
    cleaned = _bandpass(normalized, sample_rate, BANDPASS_LOW_HZ, BANDPASS_HIGH_HZ, BANDPASS_ORDER)
    if _rms_dbfs(cleaned) <= -60.0:
        return []

    backend = predict_fn or _default_predict
    temp_path = _write_temp_wav(cleaned, sample_rate)
    try:
        model_output, _midi, note_events = backend(temp_path)
    finally:
        temp_path.unlink(missing_ok=True)

    return _build_events(normalized, sample_rate, model_output, note_events, bend_range_semitones)
