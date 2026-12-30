# Stage Notes — v1 Guitar Practice Assistant

## Stage 0 — Scaffolding & Canonical Pydantic Models (`core/schemas.py`)

### Bugs Fixed & Stress-Test Findings
- `tests/test_schemas.py` JSON round-trip initially called `model.model_dump_json()` on the **class**, raising `TypeError: missing 1 required positional argument: 'self'`; fixed by validating an instance first (`model.model_validate(payload).model_dump_json()`). 29/29 pass, clean under `-W error`.
- `StudentEvent` with `offset_ms` unset serializes to `null` and re-validates equal — onset-only emission (v2 live path) is safe.
- Nested round-trips verified: `ReferenceScore.events`, `MeasureSummary.events`, `DiffReport.worst_measures` stay typed model instances after JSON round-trip, not dicts.
- Invalid `status` strings (`"ALMOST_HIT"`) are rejected by the `Literal`; unknown extra fields (`sustain_ms`) are rejected by `extra="forbid"`.
- Audit-script noise (`typing.Literal` repr, `PydanticUndefined` for required fields, instance-level `model_fields` deprecation) was false positives, not project defects — no project code touched.
- `pytest` had been declared in `[project.optional-dependencies].dev`; spec required it in `dependencies` — moved (dev extra kept).

### Spec Deviations & Tuned Constants
- Added field constraints the prompt did not state: `midi_note` 28–121 (E1 .. MIDI ceiling), `measure >= 1`, `tick >= 0`, `string >= 1`, `fret >= 0`, `bpm > 0`, `tempo_scale > 0`, `start_ms/duration_ms >= 0`, `confidence` 0–1, `onset_strength >= 0`, `bend_semitones >= 0`, all `*_pct` 0–100, `std_timing_error_ms`/`timing_jitter_ms >= 0`.
- Deliberately **unconstrained** (legitimately negative): `timing_error_ms`, `pitch_cents_offset`, `mean_timing_error_ms`, `mean_timing_drift_ms`.
- Defaults added beyond the prompt: `confidence=1.0`, `onset_strength=0.0`, `pitch_cents_offset=0.0`, `pitch_error_cents=0.0`, empty-list factories.
- `extra="forbid"` on all six models; exported alias `EventStatus`; two read-only helpers (`ReferenceScore.note_count()`, `.measures()`).
- `requires-python = ">=3.11"`; runtime here is Python 3.14 with pydantic 2.14.4 in `.venv/` (only pydantic + pytest installed — audio/ML deps not yet needed).

### Downstream Integration Notes
- Musical vs baseline time must stay consistent: `tick` is **within-measure** at 960 PPQ; `start_ms` is absolute song time at `bpm`. Stage 1 tab parsing must derive `start_ms = (measure - 1) * beats_per_measure * 60000 / bpm + beat_offset_ms`, and v2 tempo scaling should recompute `start_ms/duration_ms` from `tick`/`beat` × `tempo_scale`, never edit `tick`.
- `tuning_midi` is ordered lowest string first (e.g. standard `[28, 33, 38, 43, 48, 55]`); `string` is tab numbering where 1 = highest pitch — the two orders are opposite, so string→MIDI lookups must reverse the list.
- `StudentEvent` is the sole transcriber output contract; `offset_ms=None` means "still ringing", so `SessionEvaluator` must not treat it as a zero-length note.
- `EvaluatedEvent.timing_error_ms` = student onset − reference onset (negative = EARLY); `pitch_error_cents` = 0 for `MISSED`; `EXTRA_NOTE` events carry `ref_event_id=None`.
- `MeasureSummary`/`DiffReport` percentages are computed values, not stored; aggregations should use the same bounds above so no stage emits >100% or negative jitter.
- At Stage 0 close-out `core/` contained only `schemas.py`, importing just `typing` + `pydantic`. Since then `core/tab_parser.py` (imports `guitarpro`) and `core/di_transcriber.py` (imports `numpy`, `scipy`, `soundfile`, lazy `basic_pitch`) appeared outside this chat's turns — both correctly import only from `core.schemas` and stay CLI-free, but they have no notes section yet.
- `core/schemas.py` exports `MIN_MIDI_NOTE`/`MAX_MIDI_NOTE`, reused by `di_transcriber.py` rather than redefined.
- `[project.scripts] guitar-coach = "cli:app"` still has no `cli.py`; the entrypoint only resolves once the CLI stage lands.

## Stage 1 — Tab Parsing (`core/tab_parser.py`)

Audit run: `pytest tests/test_tab_parser.py` → 32 passed; full suite → 61 passed under `-W error` (0 warnings). Module imports only `bisect`, `zipfile`, `xml.etree.ElementTree`, `dataclasses`, `pathlib`, `typing`, `guitarpro`, `core.schemas` — zero `typer`/`rich`/`argparse`/`print()`/`input()`, and no redefined models (`ReferenceNote`/`ReferenceScore` exist only in `core/schemas.py`; parsing uses private `_TabNote`/`_TabBeat`/`_TabMeasure`/`_TabTrack`).

### Bugs Fixed & Stress-Test Findings
- **Bar-length overflow broke timestamp monotonicity.** A measure whose beats exceeded the declared time signature (2/4 header holding four quarter beats) advanced the timeline by only `header.length`, so the next measure started before this one ended. Fixed in `_binary_measure`: bar ticks = `max(header.length, longest beat's tick_offset + duration)`. Verified `[0.0, 500.0, 1000.0, 1500.0, 2000.0]` across the boundary.
- **Repeat-open measures were emitted twice.** The opening bar was appended as a standalone measure *and* again inside its region. Measures inside an unresolved group are now deferred until the closing bar defines the region; an unclosed `RepeatOpen` still emits its measures once instead of dropping them.
- **GPIF `<Repeat>` lives on the opening bar but names the closing bar.** Reading open/close from the same element produced no unrolling. Repeats are collected first and stamped on both ends (`start`→open, `end`→close, `count`→plays).
- **GPIF tempo automation was anchored to the wrong tick.** `<Automation>` gives bar + position; it was converted to bar-relative ticks measured from song start. It is now resolved against the bar's position in the unrolled timeline and re-applies whenever that bar is played.
- **`max(values, 0)` TypeError** in bend conversion (positional max on a list) — now `max(max(values), 0)`, so negative bend values clamp to 0.
- **Tuning order inverted**: `sorted(..., reverse=True)` gave highest pitch first; the schema wants lowest string first.
- **`ET.Element` truthiness** (`elem or elem2`) raised under `-W error`; replaced with explicit `is not None` checks.
- **GPIF values nested in `<Float>`/`<Int>` children** read as empty text; `_prop` now descends into value children.
- **Sparse XML stress cases degrade instead of crashing**: empty `<GPIF/>`, empty `<Part>`, bars missing `<Time>`/`<Repeat>`, beats missing `<Rhythm>`/`<Notes>` (treated as rests), notes with empty `<Properties>` (skipped), `<Bended>` with no values (0 semitones), `<Repeat>` without attributes (no loop). Malformed XML and a zip lacking `score.gpif` raise `TabParseError`.
- **Drum-track detection**: GM `Table`/`PrimaryChannel` live inside `<GeneralMidi>`, not as direct track properties; `is_percussion` now checks the table name (`percussion`/`drums`) and `channel % 16 == 9`.
- **Real-model quirk, not a bug:** GP3 stores no per-note palm-mute flag (GP4+ do), so `is_palm_mute` is `False` for `.gp3`. Asserted in the parametrized GP3/GP4 test rather than guessed with a heuristic.

### Spec Deviations & Tuned Constants
- **PPQ = 960** exactly as specified; GP5's `Duration.quarterTime` is already 960, so no rescaling.
- **`GP_BEND_UNITS_PER_SEMITONE = 50.0`** as specified (50 → 1.0, 100 → 2.0), but the value taken is the **max of `BendEffect.value` and every `BendPoint.value`** — real files often leave `value` at 0 while the curve points carry the target.
- **`pyguitarpro` imports as `guitarpro`** (PyPI name ≠ import name). `.gp3/.gp4/.gp5` go through it; `.gp`/`.gpx` are parsed here because the library only reads GP3-5 binary.
- **`repeatClose` semantics**: as stored by `guitarpro` it counts *extra* plays, so `total_plays = repeatClose + 1` (raw file byte = total plays; the writer round-trips `repeatClose + 1`).
- **Alternate endings rule**: a measure plays on pass *k* iff its bitmask contains *k*; when passes outnumber the numbered endings, the highest-numbered ending repeats for the remaining passes. Nested repeats flatten outermost-first; a group spans `open .. close` inclusive.
- **`beat` is a float quarter-beat index within the measure** (`tick / 960`, 0-based — eighth notes give 0.0/0.5/1.0/1.5); the prompt left the unit unspecified.
- **Notes are dropped, not clamped**: rests and dead notes are skipped (dead notes carry `value=0` and would yield out-of-range MIDI), and pitches outside 28–121 are skipped.
- **`chord_group_id` is assigned only when a beat has >1 note** (`"m{measure}_t{tick}"`); single notes stay `None`.
- **GPIF is undocumented**, so property lookups tolerate `<Fret>3</Fret>`, `<Fret value="3"/>`, `<Property name="Fret" value="3"/>` and nested value elements. GP6 `BCFZ`/`BCFS` containers (not zip) are **unsupported** and raise a clear `TabParseError`; only zip-based `.gp`/`.gpx` archives are read.
- **`time_signature` reports the first measure's signature**; per-measure signature changes are honoured in tick maths but not surfaced on the model (no field exists for them).

### Downstream Integration Notes
- Events arrive in playback order: `measure` is strictly 1..N over the **unrolled** sequence (a repeated bar gets new numbers), in-measure `tick` is non-decreasing within a measure, and `start_ms` is globally non-decreasing. No future-audio lookahead is used, so v2 can feed events live.
- `tick`/`beat` are musical positions inside the measure; `start_ms`/`duration_ms`/`bpm` are wall-clock at the tempo in force. Tempo changes scale `duration_ms` and every later `start_ms` (e.g. 160 BPM → 375 ms per quarter); recompute `start_ms` from ticks, never edit `tick`.
- `tuning_midi` is lowest-string-first (standard E2 tuning gives `[40, 45, 50, 55, 59, 64]`) while `string` is tab numbering with 1 = highest pitch — opposite orders. GPIF string indices are 0-based from the lowest string and are converted to 1-based tab numbering; `CapoFret` is added to frets when present.
- Technique flags are per-note: `is_palm_mute`, `is_bend` + `bend_semitones` (curve max), `is_vibrato` (note-level or beat-level). For `.gp3`, treat `is_palm_mute=False` as "unknown", not "not palm muted".
- `event_id` format is `ref-{measure}-{tick}-{string}-{midi}`, unique within a score; keep it as the join key for `EvaluatedEvent.ref_event_id`.
- `list_tracks()` returns plain dicts (`index`, `name`, `instrument`, `tuning_midi`, `string_count`, `measure_count`, `is_percussion`) whose `index` matches `parse_tab(..., track_index=)`; percussion tracks should be filtered out before evaluation.
- Every failure path raises `TabParseError` (a `ValueError`): unsupported suffix, truncated binary, malformed or missing `score.gpif`, out-of-range `track_index`. Callers should catch that rather than `guitarpro.GPException`.
- Empty scores yield `ReferenceScore(events=[])` with a valid `default_bpm` (120 fallback), so downstream stages must handle zero events without dividing by zero.

## Stage 2 — DI Transcription (`core/di_transcriber.py`)

Audit run: `pytest tests/test_di_transcriber.py` → 33 passed; full suite → 94 passed under `-W error`. Module imports only `numpy`, `numpy.typing`, `scipy.signal`, `soundfile` and `core.schemas` (`MAX_MIDI_NOTE`, `MIN_MIDI_NOTE`, `StudentEvent`); `basic_pitch.inference.predict` is imported lazily inside `_default_predict`. Zero `typer`/`rich`/`argparse`/`fastapi`, zero `print()`/`input()`.

### Bugs Fixed & Stress-Test Findings
- **basic-pitch cannot be installed on Python 3.14** — its pin `tensorflow<2.15.1` has no cp314 wheel. Workaround: `pip install --no-deps basic-pitch` plus `onnxruntime`, which uses the bundled `saved_models/icassp_2022/nmp.onnx`. Real inference works, so the suite includes a non-skipped smoke test.
- **Wrong kwarg**: `basic_pitch.inference.predict` takes positional `model_or_model_path`, not `model_path` (a `TypeError` in the first probe).
- **Palm-mute measurement was transient-biased**: the 800–2500 Hz decay was computed by running `sosfilt` separately on each slice, so the filter's start-up ringing landed inside the *early* window of a note beginning at frame 0 and under-reported the decay (false negatives). Replaced with one short-time FFT sweep (`_band_power_frames`) reused across all events; frames are selected by centre time, so the attack and the decay window are measured consistently at 44.1 kHz and 48 kHz.
- **Overtone tolerance deleted real notes**: the +12 spike rule used ±1 semitone, so short notes at +11 or +13 were dropped. Both pitches are whole MIDI numbers, so the rule now matches exactly +12.
- **Confidence gate killed legitimate metal picking**: on dense synthetic 16th runs the real model reports amplitude 0.38–0.45 on genuine notes, so the flat `< 0.45` discard reduced a 7-note run to 1 event. Made duration-aware (see below); the same fixture now keeps 3–4 events.
- **RMS clamp assertion was too strict**: with the peak guard the loud fixture lands at −18.0 dBFS ± rounding (`-17.9999994`), so the test asserts a tolerance rather than `<=` the target.
- **SOS shape expectation**: scipy returns `(4, 6)` for a 4th-order bandpass (4 sections of `b0,b1,b2,a0,a1,a2`), not `(4, 4)`.
- **Real-model limits observed, not defects**: extremely short muted notes (< basic-pitch's 127.7 ms minimum note length) produce no events at all; adjacent fast notes are merged by the model, so onset times can be shared by two events.
- **Fixture flakiness fixed at the Stage 3 audit**: the Karplus-Strong fixtures used unseeded `np.random.uniform`, so the real-model smoke test failed roughly 2 of 3 runs — the noise buffer occasionally put the pluck's energy on the octave harmonic and the assertion saw MIDI 57/81 against the expected 43–47 window. `_noise(n, seed=FIXTURE_SEED)` now seeds per call (`FIXTURE_SEED = 20261229`), which is order-independent, so the smoke test passes deterministically (verified 5/5) without weakening the assertion.

### Spec Deviations & Tuned Constants
- **Duration-aware confidence gate** (user-approved change from "discard confidence < 0.45"): always drop `duration < 35 ms`; `35 ms <= duration < 50 ms` needs `confidence >= 0.45`; `duration >= 50 ms` needs `confidence >= 0.35` (`MIN_SUSTAINED_NOTE_CONFIDENCE = 0.35`, `SHORT_BLIP_MAX_DURATION_MS = 50.0`).
- **Overtone suppression needs an explicit host**: spike `< 50 ms`, exactly `+12` semitones, overlapping a sustained host note of `>= 100 ms` (`OVERTONE_HOST_MIN_DURATION_MS`). Longer octave notes are treated as played notes.
- **Pitch contour decoding is not argmax**: bins are `freq = 27.5 * 2**(bin/36)` (bin 0 is the *central* bin of the first semitone; the naive `bin + 0.5` offset added ~16.7 cents bias). Frames use a probability-weighted centroid over ±2 bins (`CONTOUR_CENTROID_BINS = 5`), giving sub-bin resolution; frames whose argmax probability `< 0.5` are unvoiced and skipped.
- **`bend_range_semitones` is both a filter and a clamp**: contour frames beyond `±bend_range_semitones*100` cents are ignored, and the reported `pitch_cents_offset` is clamped to that range. Default `2.0`.
- **Fallback path added**: when a backend returns no usable contour, `pitch_cents_offset` comes from `basic-pitch`'s per-note `pitch_bends` (semitones → cents), still clamped.
- **Palm-mute decay is a power ratio**: `10*log10(early/late)` over onset→onset+15 ms vs onset+45→onset+60 ms, threshold `> 18 dB`; analysis runs on the normalised-but-not-bandpassed signal because the 800–2500 Hz diagnostic band extends past the 1200 Hz DI bandpass ceiling. Notes sustaining `< 60 ms` are never flagged.
- **`sosfilt` (causal), not `sosfiltfilt`**, per the spec: zero-phase filtering would have been cleaner for onset alignment, but the prompt specified `sosfilt`; basic-pitch resamples to 22050 Hz internally, so DSP runs at the file's own rate while contour timing uses the 256/22050 s (~11.628 ms) frame grid.
- **Silence guard**: after bandpass, if RMS `<= -60 dBFS` the module returns `[]` instead of calling the model.
- **Injectable backend**: `transcribe_di(..., *, predict_fn=None)` added so tests are deterministic; the default lazy-imports `basic_pitch`. Out-of-range pitches (outside 28–121) are dropped, not clamped; negative `start` is clamped to 0 and `end <= start` is dropped.

### Downstream Integration Notes
- Events are ordered by `(onset_ms, midi_note)`; `offset_ms` is always set here (never `None`), so Stage 3 may use it for sustain comparison but must still tolerate `None` from the v2 live front end.
- `pitch_cents_offset` is the **peak absolute deviation** within the note window, signed, and clamped to `±bend_range_semitones*100`. It is not a bend target and does not indicate direction changes; a note with vibrato yields a small nonzero offset, so `is_bend` must be inferred from magnitude (e.g. >= 30–50 cents), not from nonzero-ness.
- `onset_strength` is the peak onset probability within ±2 contour frames — useful for rejecting weak onsets, but it is not a confidence substitute.
- `confidence` is basic-pitch's note amplitude (mean frame probability), not a correctness score; with the tuned gate, values 0.35–0.45 are real notes plus some harmonic bleed, so `EXTRA_NOTE` matching should stay tolerant.
- `is_palm_mute_detected` is an acoustic measurement on the student's audio, independent of what basic-pitch reports; only notes sustaining past 60 ms can be flagged, so fast muted 16th runs may report `False` even when the player is muting.
- Absolute timing: onsets are measured from the start of the DI file, and the 11.628 ms contour grid plus causal filter ringing mean onset accuracy is roughly ±15 ms. Stage 3's timing tolerance should not be tighter than that.
- Chords and fast picking produce overlapping events at the same onset; the evaluator must match against chord groups rather than assume a one-event-per-onset sequence.
- Failure contract: missing/unreadable WAV, bad bandpass range for the sample rate, missing backend, or backend failure raise `DiTranscriptionError` (a `RuntimeError`). Callers should catch that, and `bend_range_semitones <= 0` raises `ValueError`.
- The temp WAV handed to the model is created per call and always deleted (including on failure); `basic-pitch` prints `Predicting MIDI for ...` to stdout — the CLI stage should redirect stdout if a quiet run is wanted.

## Stage 3 — Diff Evaluation (`core/evaluator.py`)

Audit run: `pytest tests/test_evaluator.py` → 68 passed; full suite → 162 passed under `-W error` (0 warnings). Module imports only `bisect`, `math`, `typing`, `core.schemas` — zero `typer`/`rich`/`argparse`/`httpx`/`fastapi`, zero `print()`/`input()`, and no Ollama call. `SessionEvaluator` holds no `StudentEvent` list: `process_event` consumes exactly one event and only reads reference notes inside `±hit_window_ms`.

### Bugs Fixed During Audit
- **`MISSING_PALM_MUTE` penalised fast chugs.** Stage 2 measures mute decay over the first 60 ms and never flags shorter notes, so a 50 ms muted 16th at 240 BPM reported `is_palm_mute_detected=False` and was scored as a technique failure. The flag now requires sustain `>= PALM_MUTE_MIN_SUSTAIN_MS` (60 ms) *or* `offset_ms is None`.
- **Chord matching grabbed the nearest note, not the right string.** The tie-break ranked distance before pitch, so a chord whose reference notes sit a few ms apart (contour grid is 11.6 ms) matched a student note to the wrong string and left the correct one `MISSED`. Candidates within `CHORD_TIE_MS` (30 ms) of the closest one are now pitch-ranked; anything farther stays distance-ranked, so an early note cannot steal the next beat's reference note (asserted by `test_pitch_preference_does_not_steal_a_later_note`).
- **`MISSED` verdicts polluted drift and jitter.** They store `timing_error_ms=0.0`, which pulled `mean_timing_drift_ms` and `timing_jitter_ms` toward zero and made technique percentages count unplayed notes as attempts. `_is_judged()` excludes `MISSED`/`EXTRA_NOTE` from timing stats and from the bend/palm denominators.
- **Dead progress state.** `_last_song_ms` was written but never exposed; it is now the read-only `last_song_ms` property for a v2 UI clock, and verified not to affect verdicts.
- **O(n²) report aggregation.** `_ref_by_id` rescanned the reference list per verdict; reference notes are now indexed by `event_id` (unique per Stage 1), verified with a 2000-note 16th-run fixture.
- **Fixture bug, not product bug:** the test helper set `offset_ms` to an absolute 100 ms regardless of onset, producing negative sustains. `offset_ms` is absolute recording time, so `_event(..., sustain_ms=...)` now derives the end from the onset; `onset_only=True` models the v2 onset-only path.

### Spec Deviations & Tuned Constants
- `HIT_BAND_MS = 35.0` (inclusive), `BEND_TOLERANCE_CENTS = 25.0`, `WORST_MEASURE_LIMIT = 5`, `CHORD_TIE_MS = 30.0`, `PALM_MUTE_MIN_SUSTAIN_MS = 60.0`, default `hit_window_ms = 120.0`. All above the ~15 ms DI onset accuracy floor noted in Stage 2.
- `tempo_scale` convention follows the spec formula `scaled_ms = ref.start_ms / tempo_scale`, so `2.0` means the student played twice as fast (reference timings compress) and `0.5` means half the tab tempo. The `ReferenceScore` is never mutated: reference notes are copied into a private list and only the derived `_scaled_start` array changes.
- Status precedence: a pitch mismatch on a non-bend reference becomes `WRONG_PITCH` even when the timing band would have been `EARLY`/`LATE`; the timing error is still recorded, so drift statistics remain meaningful. Bend references never become `WRONG_PITCH` — magnitude errors surface as `UNDER_BENT`/`OVER_BENT` flags instead.
- `pitch_error_cents = (event.midi_note - ref.midi_note) * 100 + event.pitch_cents_offset - ref.bend_semitones * 100`, i.e. deviation from the *expected* pitch/bend target, not from the raw midi number.
- Overall accuracy counts a `HIT` as accurate only when no technique flag is present; `worst_measures` returns the lowest-accuracy measures (up to 5), ranked by accuracy then by |mean drift|, and includes perfect measures so a clean take still shows its ranking.
- `generate_report()` is terminal: it marks every still-unmatched note `MISSED`, is idempotent on repeat calls, and never re-emits a flushed note. A late student event against a flushed note is `EXTRA_NOTE`, not a revived `HIT`.
- `align_count_in()` accepts positive *and* negative offsets (a pick landing before measure 1 gives a negative offset); with no reference notes it keeps the offset at `0.0` so every event is `EXTRA_NOTE` rather than silently matched.
- Empty-session safety: `events=[]` → accuracy `0.0`, drift/jitter `0.0`, `worst_measures=[]`; 0 played notes or 0 judged events → drift/jitter `0.0`; 0 bends / 0 palm mutes → technique accuracy `100.0` (vacuous). No `ZeroDivisionError` on any path.

### Downstream Integration Notes
- Stage 4 (`coach.py`) must read `DiffReport.worst_measures[].events[]` for per-note advice; `EvaluatedEvent.ref_event_id` is the join key back to `ReferenceNote`, and `EXTRA_NOTE` carries `None`.
- For live v2 streaming: call `align_count_in(first_onset)` once when the first audible onset arrives, feed `process_event` per onset, and call `flush_missed_until(current_song_ms)` on each tick (song time, **not** raw recording time). `last_song_ms` is the progress clock.
- `StudentEvent.offset_ms=None` must reach the evaluator unmodified — it means "still ringing", and it keeps palm-mute penalties applicable rather than treating the note as too short.
- Percentages are clamped to `[0, 100]` and jitter is population std dev (`0.0` for fewer than two judged events), so the coach prompt never receives out-of-range numbers.
- Chord advice should group judged events by `chord_group_id` before narrating; one onset can legitimately produce several verdicts, and a partially played chord yields `HIT`s plus `MISSED`s in the same measure.

## Stage 4 — Coaching Report & CLI (`core/coach.py`, `cli.py`)

Audit run: `pytest tests/test_coach.py` → 36 passed; full suite (Stages 0–4) → **198 passed** under `-W error` (0 warnings), with the socket layer blocked so no live Ollama call can happen. `pyflakes cli.py core/coach.py tests/test_coach.py tests/conftest.py` is clean. `core/coach.py` imports only `json`, `typing`, `httpx` and `core.schemas` — zero `typer`/`rich`/`argparse`/`fastapi`, zero `print()`/`input()` (asserted by AST inspection, not substring grep, since the docstring legitimately mentions the forbidden names). `cli.py` is the only module that renders or writes files, and it contains no DSP, evaluation math, or prompt text.

### Environment Change
- `httpx`, `typer` and `rich` were declared in `pyproject.toml` but were **not installed** in `.venv` (Python 3.14.10). Installed them (`httpx 0.29.0`, `typer 0.30.3`, `rich 15.0.0`); `guitar-coach = "cli:app"` now resolves. No other stage's code or tests were touched, and `pyproject.toml` itself is unchanged.

### Bugs Fixed During Audit
- **The prompt asked for a field the payload does not carry.** Stage 3's integration note implies the report carries `chord_group_id`, but that field lives on `ReferenceNote`; `EvaluatedEvent` has none, so the serialized `DiffReport` never contains it and the model would have hunted for data that isn't there (invented chord ids). The prompt now states the payload's actual event fields and says explicitly that there is no chord-group id, string number, fret, or onset time, and groups chord advice by *same measure + near-identical `timing_error_ms`*. Enforced by `test_prompt_names_only_fields_the_payload_actually_carries`, which extracts every backticked field name from `SYSTEM_PROMPT` and asserts it exists in `DiffReport`/`MeasureSummary`/`EvaluatedEvent`.
- **Fixture used `chord_group_id` on `EvaluatedEvent`,** which `extra="forbid"` rejects (`ValidationError: Extra inputs are not permitted`). Removed.
- **A blocked log path raised an uncaught `OSError` after the report was printed** (e.g. `practice_logs` existing as a file), producing a traceback instead of a clean CLI failure. `_write_log` is now wrapped: the Markdown is still shown, then `Error: could not write the practice log: …` and exit 1.
- **Bottleneck cap wording was loose** ("at most THREE"); the spec caps focus to the top 2–3, so the prompt now says "TWO or THREE bottlenecks (never more than three)". `event_id` in the recitation ban was also corrected to `ref_event_id`, the name the report actually uses.
- **Substring-based CLI-free check was self-defeating:** the module docstring mentions `typer`/`rich`, so a `grep`-style assertion fails on a clean module. Replaced with AST import + call-node inspection.
- **Rich cropped the `tracks` table** at 80 columns, truncating the tuning and instrument cells; the test sets `COLUMNS=200` rather than weakening the assertion.
- **Log path is printed relative** (`practice_logs/…`) because the CLI is cwd-relative by design; asserting the absolute tmp-path failed. Tests accept either form.

### Spec Deviations & Tuned Constants
- `DEFAULT_MODEL = "qwen2.5:14b"`, `DEFAULT_OLLAMA_URL = "http://localhost:11434/api/chat"`, `DEFAULT_TIMEOUT = 60.0`, `COACH_TEMPERATURE = 0.3`, `KEEP_ALIVE = "30s"`. `keep_alive` is a string seconds value, which is what Ollama accepts for unloading; the offline CLI makes exactly one inference per take, so holding a 14B model resident between takes would waste VRAM.
- Payload contract: `{model, messages: [system, user], stream: False, keep_alive, options: {temperature}}`; the user message is `report.model_dump_json()`, and every interpretation rule lives in `SYSTEM_PROMPT` so the prompt can be retuned without touching transport code.
- `REQUIRED_SECTIONS` holds the three headings the prompt demands (`## 1. Take Summary & Score`, `## 2. Top Mechanical Bottlenecks`, `## 3. 10-Minute Targeted Drill`) so the CLI and tests assert the contract without duplicating the prompt.
- **`CoachServiceError` covers five failure shapes**, not just connection: `httpx.TimeoutException`, `httpx.ConnectError` (message names `ollama serve` and `ollama pull <model>`), any other `httpx.HTTPError`, HTTP `>= 400` (Ollama's `error` field is surfaced when present, else the raw body), and a malformed/empty body — including a 200 with a non-object body, a missing `message.content`, or an empty completion, which would otherwise hand the CLI blank Markdown. Original exceptions are chained as `__cause__`.
- `timeout <= 0` raises `CoachServiceError` **before** any request is issued.
- CLI log path: `practice_logs/<slug>-<YYYYMMDD-HHMMSS>.md`, directory auto-created; `--out` overrides it entirely (no `practice_logs/` is created). Slug is `[a-z0-9]`-normalised, capped at 48 chars, fallback `"take"`.
- **Chatter suppression:** `contextlib.redirect_stdout(io.StringIO())` around `transcribe_di()` unless `--verbose`; verified by a transcriber stub that prints `Predicting MIDI for …`.
- **Percussion guard:** `analyze` calls `list_tracks()` and rejects a percussion `--track` with a clear error rather than evaluating a drum track. The lookup is wrapped in its own `except TabParseError` so a file the parser cannot enumerate degrades to `parse_tab`'s error instead of masking it.
- `--tempo-scale <= 0` is validated in the CLI (exit 1) before `SessionEvaluator` raises `ValueError`; `tempo_scale = 2.0` still means "student played twice as fast" per Stage 3.
- Silent takes are surfaced as a warning plus a report with `overall_accuracy_pct = 0.0` and `MISSED` verdicts — `generate_report()` is still called, so the coach gets a plan instead of the CLI exiting.
- **`tests/conftest.py` blocks the socket layer** (`socket.socket.connect`, `socket.create_connection`) for every test, so a live Ollama request can never be made by the suite; set `GUITAR_COACH_ALLOW_NETWORK=1` to opt out (e.g. for a real-model integration run). Stages 0–3 pass unchanged under this guard.
- **Offline behaviour verified without mocks:** calling `generate_coaching_report` against a machine with no Ollama running raises `CoachServiceError: cannot reach Ollama at http://localhost:11434/api/chat — start it with \`ollama serve\` and pull the model (\`ollama pull qwen2.5:14b\`)`. Actual inference with a loaded `qwen2.5:14b` has **not** been exercised here; payload shape is proven by the mock, model output quality is not.

### Downstream Integration Notes
- Stage 5 (`--from-audio`) should reuse `generate_coaching_report(report, model=…, timeout=…)` unchanged; only the transcriber input source differs.
- Failure contract for callers: catch `TabParseError`, `DiTranscriptionError`, `CoachServiceError` (and `ValueError` from an invalid `tempo_scale`) — the CLI maps each to a rich error plus exit code 1, and writes no log file on failure.
- The prompt's diagnosis vocabulary is coupled to `core/evaluator.py` constants (`EARLY`/`LATE`/`WRONG_PITCH`/`MISSED`/`EXTRA_NOTE`, `UNDER_BENT`, `OVER_BENT`, `MISSING_PALM_MUTE`). Renaming a flag there must be mirrored in `SYSTEM_PROMPT`.
- Drift sign is documented in the prompt (negative = rushing), matching Stage 3's `timing_error_ms = student − reference`; a v2 live UI can reuse that wording.
- The coach returns exactly what the model emitted, whitespace-stripped; it does **not** validate that the three headings came back. Enforcing them is a Stage 5+ concern if a weaker model starts drifting.
- `core/coach.py` takes the full URL, so a non-default Ollama host/port needs no code change; there is no retry loop by design — one take, one inference.

## Stage 5 — Audio Reference Fallback (`core/fallback_pipeline.py`, `--from-audio`)

Audit run: `pytest tests/test_fallback_pipeline.py` → 49 passed; full suite (Stages 0–5) → **247 passed** under `-W error` (0 warnings, 0 socket attempts — the Stage 4 guard is active and was probed directly). Module imports only `bisect`, `shutil`, `subprocess`, `collections.abc`, `dataclasses`, `pathlib`, `typing`, `numpy`, `pretty_midi` and `core.schemas`; `librosa` and `audio_separator` are imported lazily inside the functions that use them. Zero `typer`/`rich`/`argparse`/`print()`/`input()` (AST-inspected). `cli.py` gained `_reference_from_tab`/`_extract_reference` and owns the temp work directory; no DSP or evaluation math moved into it.

### Environment Constraints
- Neither `audio-separator` nor `muscriptor-large` is installed in this venv, so **the GPU/model path has not been exercised here**. Unit tests inject `separator_fn`/`transcriber_fn`; `test_analyze_from_audio_reports_the_real_backend_failure_and_cleans_up` runs the real pipeline and asserts it fails with an install hint (exit 1, temp dir removed, no log).
- `audio-separator` downloads `mel_band_roformer_guitar_becruily.ckpt` on first run; `device="cuda"` targets Blackwell `sm_120` and the default separator retries once on CPU before failing.

### Bugs Found & Fixed During Implementation
- **A global tempo-based grid drifted a whole quarter note.** librosa's scalar `beat_track` tempo read 117.45 BPM on a 120 BPM fixture; building ticks from that scalar alone put later notes off by hundreds of ticks and would push late measures outside the evaluator's ±120 ms window. Ticks are now interpolated **between consecutive tracked beat times** (`_global_tick`), so each beat is a local anchor; `default_bpm` comes from the median inter-beat interval (120.185 on the same fixture).
- **Count-in notes collapsed to zero length.** `_snap_tick` clamped negatives, so a note entirely before the first tracked beat landed at tick 0 with duration 0. Snapping now keeps the signed value; only the position is clamped to 0 and the duration is the snapped difference (a 0.02–0.47 s note now reports 468 ms).
- **`pretty_midi` refuses the edge cases the spec asks about**: `Note` rejects `end <= start` and mido rejects pitchwheel values outside `[-8192, 8191]`. Those paths are covered by writing raw MIDI with `mido` and by probing `_bend_semitones_within` directly.
- **A stray wheel event would have poisoned pitch judging.** `evaluator.py` subtracts `ref.bend_semitones * 100` even when `is_bend` is `False`, so sub-gate bends are reported as `bend_semitones = 0.0`.
- **Stage 5's runtime dependencies were undeclared.** `audio-separator` and `muscriptor-large` were missing from `pyproject.toml`; added them as an `audio` optional extra (kept out of the main dependencies because `audio-separator` pulls in torch and both need a GPU + checkpoint download).
- **`audio-separator` could write outside `work_dir`.** The default separator only pinned `output_dir`, so a first-run checkpoint download and its log directory landed in the user's project. `_build_separator` now pins `model_dir=work_dir/models` and `log_path=work_dir/logs`, and tries constructor variants from most to least specific (`torch_device` → `use_cuda` → bare) because the keyword set differs between releases. Verified with a stubbed `audio_separator.separator` module: cuda raises, cpu succeeds, and the recorded kwargs point inside the work directory.

### Spec Deviations & Tuned Constants
- `QUANTUM_TICKS = 60` (16th note) — eighth notes stay exact (480), 16ths snap, and the model's sub-frame onset jitter cannot leak into `tick`.
- `BEND_MIN_SEMITONES = 0.5` gate; `BEND_RANGE_SEMITONES = 2.0` clamp (GM wheel range), matching Stage 2's default bend range. Raw values above the signed ceiling are re-centred on 8192 before scaling.
- Tempo precedence: beat tracking on the separated stem → the raw mix → the MIDI tempo marker → `DEFAULT_BPM = 120.0`. Beat-tracking failure is deliberately **not** fatal.
- Drum instruments are skipped; notes outside `MIN_MIDI_NOTE..MAX_MIDI_NOTE` and zero-length notes are dropped, not clamped. Duplicate pitches on the same quantized `(measure, tick)` are collapsed keeping the longest duration, so `event_id` stays unique (Stage 1 invariant).
- `string=1`, `fret=0`, `tuning_midi=[40,45,50,55,59,64]`, `is_palm_mute=False`, `is_vibrato=False`: audio MIDI carries no fingering or technique metadata, and the evaluator reads none of them.
- `artist` is `Unknown Artist` unless the MIDI carries an `Artist:`/`By ` text event; the coach prompt only reads `song_title`.
- CLI: `--tab` became optional; both sources or neither is a rich error + **exit 1** (not `typer.BadParameter`, which exits 2 and would break the Stage 4 failure convention). Added `--device` (default `cuda`) and `--work-dir`; without `--work-dir` a `mkdtemp("guitar-coach-fallback-")` directory is created and removed in a `finally`, including on failure.

### Downstream Integration Notes
- Stage 5 emits the same contract as Stage 1: 1-indexed `measure`, within-measure `tick` at 960 PPQ, `beat = tick/960`, `start_ms` derived from the quantized tick at `default_bpm`, globally non-decreasing, `chord_group_id = "m{measure}_t{tick}"` only when >1 note shares a beat.
- `tuning_midi` is standard E2 while pitches come from audio, so `string`/`fret` are placeholders — do not build tab-style advice from them.
- An empty MIDI yields `events=[]` with a valid `default_bpm`; the CLI warns and still runs `generate_report()`, so the coach gets a plan instead of the CLI exiting.
- Failure contract for callers: `FallbackPipelineError` (a `RuntimeError`) covers missing audio, an uncreatable `work_dir`, separation failure, no stem, transcription failure, no MIDI, and an unreadable MIDI. Beat-tracking failure degrades instead. The CLI catches it alongside `TabParseError`, `DiTranscriptionError` and `CoachServiceError`.
- All intermediates stay inside `work_dir`; nothing outside it is created or deleted. Chatter from the separator/transcriber is suppressed unless `--verbose`.

### Known Limitations (observed, not defects)
- **Measure 1 begins at the first tracked beat.** `librosa.beat.beat_track` can skip leading beats (on a 120 BPM click fixture it reported the first beat at 1.022 s, and its scalar tempo read 117.45 against a true 120). Notes earlier than that beat are clamped to `measure=1, tick=0`, so a count-in note can share a beat with the downbeat — its *duration* survives (468 ms on the fixture) but its position collapses. `default_bpm` comes from the median inter-beat interval (0.51 s), so `start_ms` matches the audio's own beat spacing rather than the nominal tempo.
- **Quantized durations snap on the same grid as onsets**, so a 0.6 s note reports 593.75 ms (tick 1140). Sub-16th notes can report duration 0.
- `is_palm_mute` and `is_vibrato` are always `False` from audio MIDI; there is no wheel/decay signal in the reference that distinguishes them.
- Real inference has **not** been exercised: no checkpoint download, no GPU run. The quantization/mapping logic is proven against stubbed backends plus synthetic audio beat tracking.

### Final v1 Verification
- `pytest -W error` → 247 passed, 0 warnings; per stage: schemas 29, tab_parser 32, di_transcriber 33, evaluator 68, coach 36, fallback_pipeline 49.
- Network guard probed directly: `socket.create_connection` is blocked in-suite and raises `tests must not make live network calls`; nothing in Stages 0–5 attempts a socket.
- Parity audit against Stage 1 conventions (real beat tracking + chord, count-in, out-of-range and zero-length fixtures): `measure >= 1`, `tick` within `0..3839`, `beat == tick/960`, `start_ms == tick-derived` to 1e-6 and globally non-decreasing, `tuning_midi` lowest-first, `chord_group_id` present iff >1 note shares `(measure, tick)`, `event_id` unique and correctly formatted, JSON round-trip equal and typed.
- CLI audit with real subprocesses (temp cwd, `PYTHONPATH` set): both sources → exit 1 with "mutually exclusive"; neither → exit 1 with "provide a reference source"; `--from-audio` with uninstalled backends → exit 1 with the install hint; in every case 0 tracebacks, no `practice_logs/` entry, no `--out` file, and no leftover `guitar-coach-fallback-*` temp directory.
- `core/` contains no UI/transport dependency (`coach.py`'s `httpx` is the only network client, by design); no `realtime/`, `android/`, `app/`, `server/` or `ui/` directory exists — v2 has not been started.

## Real-World Fix — Songsterr `.gp` GPIF Containers (2026-12-29)

Found by running `guitar-coach tracks Black_Sabbath_-_Iron_Man.gp` (downloaded from Songsterr): it reported **1 track, `Measures = 0`** (`Track 1`, `guitar`, standard tuning) instead of the 5 real tracks with 149 bars.

### What the actual `Content/score.gpif` looks like (GPVersion 8.1.3, GPRevision 13007)
Inspected read-only by unzipping a **copy** of the file into `/tmp/gpif_inspect` (the downloaded `.gp` was never modified). Root `<GPIF>` with direct collections, each item carrying an `id` attribute:

- `<Score>` → `Title`/`SubTitle`/`Artist`/`Album`/… (metadata is *not* on the root).
- `<MasterTrack>` → `<Tracks>` + `<Automations><Automation>` with `Type`=**Tempo** (8 of them), `Bar` (0-based), `Position`, `Value` = `"65 2"` (BPM + unit).
- `<Tracks><Track id="0..4">` → `Name`, `InstrumentSet/Type` (`drumKit`, `electricGuitar`, `electricBass`, `saxophone`), `MidiConnection/PrimaryChannel`, `Staves/Staff/Properties`.
- `<MasterBars><MasterBar>` (**no `id`**) → `Key`, `Time` (`"4/4"`), `Bars` = one bar id **per track** (`"1 150 299 448 597"`), `Section`.
- `<Bars><Bar id>` → `Voices` = id list, `Clef`. `<Voices><Voice id>` → `Beats` = id list. `<Beats><Beat id>` → `Dynamic`, `<Rhythm ref="0"/>`, `Notes` = id list (empty text = rest), `Properties`, `XProperties`.
- `<Rhythms><Rhythm id>` → `<NoteValue>Quarter</NoteValue>` (**name**, not a number), `<AugmentationDot count="1"/>`, `<PrimaryTuplet num="3" den="2"/>`.
- `<Notes><Note id>` → `Properties/Property name="ConcertPitch|TransposedPitch|String|Fret|Midi|Bended|BendOriginValue|BendMiddleValue|BendDestinationValue|PalmMuted|Slide|HopoOrigin|HopoDestination|VibratoWTremBar"`, values nested in `<Pitch>`/`<String>`/`<Fret>`/`<Number>`/`<Float>`/`<Enable>`/`<Strength>`; plus `Accent`, `AntiAccent`, `Tie`, `InstrumentArticulation`.
- Counts: 149 master bars, 745 bars, 474 voices, 5405 beats, 5259 notes, 16 rhythms. Drum notes have **no** `String`/`Fret`/`Midi` — their `ConcertPitch` is a placeholder (`C`, octave `-1`) and the hit is encoded by `InstrumentArticulation` index into the drum kit's flattened `<Articulations>` (`0`=Snare 38, `3`=Hi-Hat closed 42, `8`=Kick 36 …).

### Bugs fixed in `core/tab_parser.py`
- **Collections were never found.** `_parts` only understood `<Parts><Part Type="X"><Element id>`; real GPIF uses `<Tracks>/<MasterBars>/<Bars>/<Voices>/<Beats>/<Rhythms>/<Notes>` with items keyed by `id`. Both shapes are now indexed (id-less items such as `<MasterBar>` get positional ids), so the fallback "Track 1 / 0 measures" no longer fires.
- **Title/artist were empty.** They live under `<Score>`, not the root; `<Score>` is read first.
- **Tempo was 120 with no changes.** `MasterTrack` has no `<Tempo>` child; the default BPM now comes from the earliest `<Automation>` (`65` here) when nothing else declares it. `<MasterTrack>` is also resolved as a plain root child, not only as a `<Part>` wrapper.
- **Every rhythm became a quarter note.** `<NoteValue>` is a *name* (`Quarter`, `Eighth`, `16th`, `Half`, `Whole`, `64th`), which `_as_int` turned into the numeric default. Names are mapped to ticks; numeric denominators still work. Dots (`<AugmentationDot count="1"/>`) and tuplets (`<PrimaryTuplet num="3" den="2"/>`) are read from attributes as well as text.
- **Rhythm references were ignored.** `<Rhythm ref="0"/>` carries the id on the child's `ref` attribute; `_reference` now resolves attr/text/own-attribute forms.
- **Rest beats silently shifted every later note left.** A beat with a rhythm and an empty `Notes` list contributes length but no pitch; only beats with *neither* are dropped, so chord/lead positions stay true to the file.
- **Notes read no pitch, string, fret, bend or palm mute.** Property lookup now handles `<Property name="Fret"><Fret>2</Fret></Property>` and the `<Number>`/`<Float>` value nesting, on the element's own `Properties` first and then its subtree.
- **Enable flags were never seen.** `<Property name="PalmMuted"><Enable/></Property>` and `<Property name="Bended">…` are matched by property name, so palm mute (4 notes) and bends (51 notes on the lead track) survive.
- **Vibrato came from the wrong place.** `VibratoWTremBar` sits on the **beat**, so beats are passed into `_gpif_notes` and the flag propagates to their notes (note-level `WideVibrato`/`Vibrato` still honoured).
- **Every track read the drum bar.** `<MasterBar><Bars>` lists one bar per track; voice resolution now takes the bar at the selected `track_index`, so `parse_tab(path, 1)` reads guitar, `2` the overdub, `3` the bass.
- **Bass reported 6-string guitar tuning.** Tuning now comes from `Staves/Staff/Properties/Property name="Tuning"/Pitches` (`28 33 38 43` for the bass), and a percussion instrument with no tuning reports an empty `tuning_midi` instead of a fake guitar one. `CapoFret` is read from the same staff properties.
- **Per-track measure counts were the global total.** Counts are derived from how many master bars carry a bar for that track (`149` for all five here).

### Verification
- `pytest -W error` → **252 passed**, 0 warnings (tab_parser 37, incl. the new `TestSongsterrGpifLayout` regression class: 5 tests covering collection/reference layout, named rhythms with dots and tuplets, `Property`-wrapped notes, staff tuning/capo, beat-level vibrato, bar-per-track selection, drum notes yielding no pitch, and the downloaded file itself when present).
- `guitar-coach tracks Black_Sabbath_-_Iron_Man.gp` → 5 tracks, **149 measures each**: `drumKit` (percussion, no tuning), `electricGuitar` ×2 (`40 45 50 55 59 64`), `electricBass` (`28 33 38 43`), `saxophone`/Lead Vocals (`40 45 50 55 59 64`).
- `parse_tab(..., track_index=1)` → title `Iron Man`, artist `Black Sabbath`, `default_bpm` **65.0**, 1103 events, 4 palm mutes, 51 bends, `start_ms` monotonic, last event ≈367.1 s; bass track → 1363 events; overdub → 8 events (measures 109–116); drums → 0 pitch events by design.

### Limitations kept as-is
- Drum hits are **not** emitted as reference notes: Songsterr encodes them only via `InstrumentArticulation`, and v1 coaching compares fretted string playing. The mapping to MIDI (`Articulation/InputMidiNumbers`) is verified but unused.
- `Slide`/`HopoOrigin`/`HopoDestination`/`Tie` are ignored; a tied or slid note keeps its own beat duration (`duration_ms` is the rhythm length, as in the binary path).
- **Multiple voices in one bar are simultaneous, not sequential.** `<Bar><Voices>` lists every voice and each `<Voice><Beats>` starts from the bar downbeat, so beats from voice 0 and voice 1 can share a tick. That matches Guitar Pro's semantics: cross-voice notes at the same tick are grouped into one `chord_group_id`. Measure length is the **longest** voice (`max(expected, longest offset)`), never the sum, so timestamps stay monotonic. Iron Man uses one voice per bar, so nothing changed there.

## Real-World Fix — First Live BOSS ME-80 Take (2026-12-29)

Run: `guitar-coach analyze --tab Black_Sabbath_-_Iron_Man.gp --track 1 --di <ME-80 DI wav>`.
Three problems showed up that unit fixtures never modelled: a recording that does
not start on measure 1, a stray pick scrape before playing, and `qwen2.5:14b`
ignoring the report contract.

### 1. Anchoring: `--start-measure` + weak pre-roll gate (`cli.py`)
- **Symptom:** `align_count_in()` was fed `events[0].onset_ms` blindly. A take that
  starts on a riff (or begins with a string touch) put measure 1's downbeat on the
  wrong note, so every later onset was compared against a shifted timeline and pitch
  errors landed in the `-900` to `-1900` cent range — the evaluator was matching the
  student's notes to bars they never played.
- **`--start-measure` (default `1`):** reference events are filtered to
  `measure >= start_measure` and their `start_ms` is rebased so that measure's first
  note becomes `0.0 ms` before the score reaches `SessionEvaluator`. `measure`,
  `beat`, `tick`, `duration_ms` and `event_id` are untouched, so the coaching report
  still names real bar numbers. A start measure past the last bar exits 1 with the
  song's real last measure (`--start-measure 40 is past the last measure (2)`), and an
  already-empty audio reference still runs the warn-and-score path.
- **Weak leading blips (`PRE_ROLL_*` constants):** an onset is treated as real playing
  when `onset_strength >= 0.35` and, if the front end reported a note end, its sustain
  is `>= 50 ms`. Leading weak events are skipped only when a real note follows within
  `500 ms`, so a scrape immediately before the riff cannot hijack the anchor while a
  genuinely isolated weak onset (sparse playing, nothing after it) still anchors.
  Blips *before* the anchor are dropped from the judged stream rather than reported as
  `EXTRA_NOTE`, which would otherwise send the coach chasing a phantom technique
  problem. `--verbose` prints how many were ignored and the anchor used.

### 2. Per-measure aggregation verified (`core/evaluator.py`)
`MeasureSummary.mean_timing_error_ms` / `std_timing_error_ms` were confirmed to come
from `_measure_summaries()`: events grouped by `EvaluatedEvent.measure`, filtered by
`_is_judged()` (a matched note that is not `MISSED`), so `MISSED` and `EXTRA_NOTE`
zeros never dilute a bar. They are recomputed per measure and are not copied from
`DiffReport.mean_timing_drift_ms` / `timing_jitter_ms`. Two regression tests added:
measures that drag (+40/+60) and rush (-25/-50) report `50.0/10.0` and `-37.5/12.5`
while the session reads `6.25/~45.2`; a measure holding only a `MISSED` verdict keeps
zero stats. No engine change was needed.

### 3. Real `qwen2.5:14b` output hardening (`core/coach.py`)
- **Float noise:** the payload is now `json.dumps(_round_floats(report.model_dump(), 1))`
  (`PAYLOAD_DECIMALS = 1`). Qwen had been reciting `-1075.788563489914 cents`; it now
  sees `-1075.8`. Integers (measure numbers, event ids) are left untouched.
  `report_json()` is public so tests and log inspection can assert the exact tail.
- **Heading contract + plain English:** `USER_PROMPT_TEMPLATE` is prefixed to the JSON
  in the `user` message and restates `## 1. Take Summary & Score`,
  `## 2. Top Mechanical Bottlenecks`, `## 3. 10-Minute Targeted Drill` plus "nothing
  else". `STATUS_PLAIN_ENGLISH` maps every verdict code (`WRONG_PITCH`, `MISSED`,
  `EARLY`, `LATE`, `EXTRA_NOTE`, `UNDER_BENT`, `OVER_BENT`, `MISSING_PALM_MUTE`) to
  guitar English and is shared by both prompts; the system prompt now also forbids
  printing a code name or a number with more than one decimal place, and states that
  each bar's mean/std describe that bar alone.
- The template carries no braces, so the JSON is the only brace-bearing text in the
  user message and can be recovered from a logged request.

### 4. Step status spinners (`cli.py`)
`_step()` wraps each stage: on a quiet run a Rich spinner shows `Parsing reference...`,
`Transcribing BOSS ME-80 DI audio...`, `Evaluating performance...`,
`Generating Qwen coaching report... (<model>)` (plus a stem-separation line for
`--from-audio`) and then a ticked line; with `--verbose` the line is printed before the
stage and the underlying library chatter stays visible. Failures inside a step exit
without printing the tick line. `basic-pitch` stdout redirection is unchanged and now
sits inside the spinner.

### Verification
- `pytest -W error` → **263 passed**, 0 warnings (evaluator 70, coach/CLI 45, incl.
  `TestPerMeasureStats`, the `--start-measure` rebase/past-the-end/reject-0 tests, the
  stray-scrape and isolated-weak-anchor tests, and the rounded-payload plus prompt
  contract tests).
- `guitar-coach analyze --help` shows `--start-measure` with `[default: 1]`.
- Payload probed directly: no decimal with more than 1 fraction digit in the user
  message; `"measure": 9` stays an integer.

### Assumptions
- The ME-80 DI chain is transcribed by Stage 2, so `onset_strength` is available; an
  onset-only event (`offset_ms=None`) is judged on strength alone, since its duration
  is unknown rather than zero.
- `--start-measure` trims only the *reference*; the recording's own timeline is left
  alone, so a take that starts mid-song is compared against the trimmed bar rather
  than re-timed.

## Real-World Fix — Partial Takes, Low-E Bends, and Coach Telemetry (2026-12-29)

Second live BOSS ME-80 take on `Black_Sabbath_-_Iron_Man.gp --track 1`, starting at
measure 1 with the behind-the-nut low-E bend, recording only part of the song. Four
problems the first fix round did not cover.

### 1. Trailing unplayed measures (`cli.py`)
- **Symptom:** a 45–90 second practice take of a 149-measure (≈6-minute) song scored
  ~115 bars the player never attempted as `MISSED`, dragging `overall_accuracy_pct` to
  0% and filling `worst_measures` with empty bars, so the coach wrote a plan about
  sections nobody played.
- **`--end-measure` (default unset):** reference events with `measure > end_measure`
  are dropped. Validated in the CLI: `< 1` exits 1 (`--end-measure must be >= 1`), and
  `end_measure < start_measure` exits 1 before any audio is read (`--end-measure 2 is
  before --start-measure 3`).
- **Automatic tail trim** when `--end-measure` is not given: `_play_horizon_ms()` maps
  the take's last audible note (max of `offset_ms`, falling back to `onset_ms`) into
  rebased reference time — `(last_ms - anchor + TRAILING_UNPLAYED_MARGIN_MS) *
  tempo_scale` — because the evaluator compares `onset - anchor` against
  `start_ms / tempo_scale`. The margin is `TRAILING_UNPLAYED_MARGIN_MS = 2000.0`, which
  absorbs a held final note, an untranscribed decay tail and the ~15 ms DI onset error.
- **Whole measures only:** `_trim_unplayed_tail()` drops bars whose *first* note starts
  past the horizon, so a bar the player started stays fully graded and its real misses
  and rushes remain visible; partially grading a started bar would invent misses.
- A **silent take is never trimmed** (`_play_horizon_ms` returns `None` with no events):
  the Stage 4 warn-and-score-all path still reports every note `MISSED` so the coach
  gets a plan. `--verbose` prints `Reference trimmed to N measures (K unplayed trailing
  measure(s) dropped)`; quiet runs print nothing.

### 2. Low E (`82.4 Hz`) and behind-the-nut bend attenuation
- **`core/di_transcriber.py`:** `BANDPASS_LOW_HZ` lowered `70.0 → 55.0`, keeping the
  4th-order Butterworth SOS and the 1200 Hz ceiling. Measured gain at 44.1 kHz:
  E2 82.4 Hz `-0.1 dB` (was `-0.87`), D2 73.4 Hz `-0.3 dB`, B1 61.7 Hz `-1.3 dB`,
  30 Hz rumble `-25.4 dB`, 27.5 Hz `-25.4 dB`. The honest trade-off: 50 Hz UK mains hum
  now loses only `-5.2 dB` (was `-12.9 dB`). Accepted because no guitar fundamental sits
  between 40 Hz and B1's 61.7 Hz, and `basic-pitch` reads pitch from the contour rather
  than broadband energy.
- **`cli.py` anchor gate:** `_is_real_onset()` now accepts a soft attack —
  `onset_strength >= 0.35` **or** `confidence >= PRE_ROLL_MIN_CONFIDENCE` (`0.35`), still
  requiring sustain `>= 50 ms` when the front end reported a note end. A slow
  behind-the-nut bend ramps up over hundreds of ms, so its onset probability is low
  while its pitch confidence is high; strength alone skipped it and anchored measure 1
  on the main riff instead. A scrape is weak on both counts and stays rejected; a
  confident but 20 ms blip is still rejected by the sustain rule.

### 3. Coach telemetry instead of raw JSON (`core/coach.py`)
- **Symptom:** the raw `DiffReport` JSON in the `user` message made `qwen2.5:14b` ignore
  the three Markdown headings and output bare `"WRONG_PITCH"` and `"ref-31-960-5-59"`.
- **`report_summary(report)`** renders plain-English telemetry: song, clean score %,
  tempo relative to the tab, mean drift with its guitar reading (ahead/behind/centred),
  drift spread, palm-mute and bend accuracy, then `Worst bars, worst first` with each
  bar's accuracy/mean/spread and issue lines. Verdict enums, `ref_event_id` and JSON
  field names never appear, and notes sharing a moment collapse into one line
  (`CHORD_BUCKET_MS = 30.0`, mirroring `evaluator.CHORD_TIE_MS`) so a chord is narrated
  as one failure; misses and extras are counted, not listed note by note. All numbers
  are rendered at `PAYLOAD_DECIMALS` (`-1075.8 cents low`, never 15 digits).
- **`USER_PROMPT_TEMPLATE`** now gives a literal 3-section skeleton (heading + one-line
  content spec for each) above the telemetry, plus bans on code names, event ids, JSON
  field names and invented bar numbers. It carries no braces, and neither does the
  telemetry, so a logged request contains no machine payload to recite.
- **`SYSTEM_PROMPT`** rewritten to describe the telemetry lines rather than JSON keys;
  diagnosis rules (rushing/dragging/spread/bend undershot/overshot/no palm mute/extra
  note/wrong fretted note/note never played) are unchanged in substance.
- **`report_json()` stays public** for diagnostics and log inspection, with rounding as
  before; it is no longer sent to the model.

### Verification
- `pytest -W error` → **285 passed**, 0 warnings (schemas 29, tab_parser 37,
  di_transcriber 37, evaluator 70, coach/CLI 63, fallback_pipeline 49).
- New tests: `--end-measure` honoured and validated, automatic tail trim (measures
  kept `{1,2}` with accuracy 50% instead of 4/24 notes), started-bar-kept-whole,
  silent take not trimmed, verbose trim line, soft-attack low-E bend anchoring to 100%
  accuracy, `_is_real_onset`/`_play_horizon_ms` unit cases, `55 Hz` low-string retention
  plus rumble/mains-hum attenuation, E2 bend surviving end-to-end transcription at
  44.1 kHz and 48 kHz, telemetry content and grouping, and a user message asserted free
  of braces, event ids and enum names.
- Updated tests: bandpass cases now use `BANDPASS_LOW_HZ`/`BANDPASS_HIGH_HZ` instead of
  hard-coded 70 Hz; payload tests assert telemetry instead of a JSON tail; prompt tests
  assert the skeleton and ban wording; `test_prompt_names_only_fields_the_payload_actually_carries`
  keeps checking that no prompt asks for data the report does not carry.
- `pyflakes cli.py core/coach.py core/di_transcriber.py tests/test_coach.py` clean; the
  one remaining `basic_pitch` unused-import report in `tests/test_di_transcriber.py` is
  pre-existing in the real-model smoke test and carries `# noqa: F401`.

### Assumptions
- `--end-measure` overrides the automatic horizon; both trims run after transcription,
  since the horizon needs the student's last note. `--start-measure` still fails fast
  before any audio work.
- The horizon uses the anchor from `_anchored_events()`, so a count-in or dropped pre-roll
  blip shifts it correctly; `anchor is None` (silent take) means no trim.
- The 2000 ms margin is deliberately generous: it can keep one bar that was started but
  barely touched, which is graded as misses — visible and honest rather than hidden.

## Real-World Fix — DI Harmonic Ring and Pitch-Pattern Anchoring (2026-12-29)

Third live BOSS ME-80 take: `ai.wav`, Measures 1–28 of `Black_Sabbath_-_Iron_Man.gp`, starting
with the behind-the-nut low-E bend. That ~28-bar section holds ~85 reference notes but
`basic-pitch` emitted **226 student events**, and anchoring on `events[0]` landed on one
staircase step of the split bend. Two fixes.

### 1. Harmonic and sympathetic ring filtering (`core/di_transcriber.py`)
- `SIMULTANEOUS_ONSET_WINDOW_MS = 35.0`: onsets inside it are one strum, not two played notes.
  `_has_simultaneous_onset` judges neighbours that already clear the 35 ms duration floor, in
  either order, so a strum split across contour frames (~11.6 ms) is caught whichever pitch
  `basic-pitch` emitted first. Sustaining overlap is deliberately **not** counted: legato rings
  one note into the next, and that must not raise the later note's confidence floor.
- `SIMULTANEOUS_MIN_CONFIDENCE = 0.48`: `_is_ghost(..., simultaneous=True)` raises the gate to
  `max(base, 0.48)` for a second pitch sounding alongside another note, while an isolated
  palm-muted chug keeps the `0.35` sustained gate and short blips keep `0.45`. A sub-35 ms
  squeak is a ghost, so it never acts as a simultaneous partner.
- `HARMONIC_OVERTONE_SEMITONES = (12, 19)`: `_is_harmonic_ring()` drops an octave (+12) or
  octave+fifth (+19) event whose onset sits inside the window and whose confidence is **lower**
  than the fundamental's — regardless of duration, because a dry DI power chord sustains its own
  harmonics for as long as it is held. Equal or higher confidence is kept (a genuinely fretted
  chord note is usually the loudest thing at that moment), and +11/+13 intervals are never touched.
- The short-spike rule now covers +19 as well as +12. `OVERTONE_SEMITONES` (12.0) was folded into
  `HARMONIC_OVERTONE_SEMITONES`, and a duplicated `_is_overtone_spike` definition that had shadowed
  the original (so +19 spikes were never filtered) was removed.
- Ring is judged against notes that survived the ghost gate, so a dropped neighbour can never act
  as the "fundamental" that hides a real note.

### 2. Pitch-pattern cross-correlation anchoring (`cli.py`, `core/evaluator.py`)
- `_find_best_anchor_offset(events, score, tempo_scale)` replaces `events[0]`. Candidate offsets
  are `student.onset_ms - ref.start_ms / tempo_scale` for the first `min(12, len(events))` onsets
  with `onset_strength >= ANCHOR_PATTERN_MIN_STRENGTH` (`0.40`) against the first
  `min(12, len(reference.events))` reference notes.
- Every candidate is scored across the **whole take** by `_score_anchor_offset`: notes whose pitch
  matches a reference within `ANCHOR_PATTERN_MATCH_WINDOW_MS = 120.0` (the evaluator's default
  `hit_window_ms`, so scoring uses the window the matcher will later judge with). Matching is
  **one-to-one in onset order** — each reference note is consumed once. That matters because a
  reference bend explains *any* pitch: without consumption, the split bend staircase keeps matching
  the bend note at the ±120 ms edge and drags the timeline by a frame or two.
- Highest match count wins; ties break toward the smallest total absolute timing error. Offsets with
  fewer than `ANCHOR_PATTERN_MIN_MATCHES = 2` matches are rejected, and the previous onset-only rule
  (skip a weak leading blip, accept a soft-attack bend) takes over when nothing matches — silent
  take, empty audio reference, or no confident onset.
- `_session_alignment()` returns `(offset_ms, anchor_ms, played, pattern_matches)`. The anchor implied
  by a pattern offset is `offset + first reference onset`, so `_play_horizon_ms()` keeps seeing a real
  onset; events before the anchor are still dropped, so an intro ring blip never becomes an `EXTRA_NOTE`.
- `SessionEvaluator.align_to_offset(offset_ms)` sets the offset directly, bypassing the first-note rule;
  `align_count_in()` stays for the onset-only path. `_evaluate()` uses the derived offset.
- `--verbose` prints `Pitch-pattern anchor: offset N ms (K pitch-matched note(s))`.

### Verification
- `pytest -W error` → **298 passed**, 0 warnings (schemas 29, tab_parser 37, di_transcriber 43,
  evaluator 70, coach/CLI 70, fallback_pipeline 49).
- New Stage 2 tests: sustained +12/+19 ring on a power chord suppressed whatever their length; a
  short +19 spike suppressed; a *louder* octave kept as a real chord note; an octave picked 250 ms
  later kept; a 0.42-confidence second pitch at a strum dropped while the same amplitude on its own
  survives; a sub-35 ms squeak cannot raise the floor; 200 BPM 16th alternate picking still preserved.
- New anchoring tests: a split behind-the-nut bend still aligns at 0 ms; a stray ring before a rushed
  start yields offset 400 ms with 4 matches and drops the blip from the judged stream; `tempo_scale`
  2.0 compresses the offset; equal match counts break on timing error; weak onsets and an empty
  reference fall back to the onset anchor; CLI end-to-end rushed start scores 100% and prints the
  verbose anchor line, absent on the fallback path.
- Updated test: `test_analyze_start_measure_rebases_the_reference` now expects 50% accuracy on the
  untrimmed run (2 played notes hit, only the unplayed bar 1 notes missed) instead of the old 0% from
  mis-anchoring; `--start-measure 2` still gives 100%.
- `pyflakes cli.py core/evaluator.py core/di_transcriber.py tests/test_coach.py tests/test_di_transcriber.py`
  is clean apart from the pre-existing `basic_pitch` unused import in the real-model smoke test, which
  carries `# noqa: F401`.

### Assumptions
- Ring filtering is confidence-ordered, not loudness-sorted across the whole take: only the strongest
  simultaneous fundamental suppresses its overtones, so a power chord plus a deliberately fretted
  octave is still graded as two notes.
- The pattern search correlates pitch, not rhythm. A take that plays a different section with the same
  opening pitch pattern can align there, so `--start-measure` remains the explicit override and is
  applied before the search runs.
- Cost is bounded: at most 12 × 12 deduplicated candidate offsets, each scored with a bisect window over
  the reference, so a 226-event take against 85 reference notes scores in milliseconds.
- One-to-one consumption mirrors `SessionEvaluator`, which means the search measures *alignability*, not
  how many notes the student actually played.

## Real-World Calibration — Power-Chord Octaves & `basic-pitch` Timing Jitter (2026-12-29)

Second live BOSS ME-80 `ai.wav` run against `Black_Sabbath_-_Iron_Man.gp` (measures 1–28), anchored by the
pitch pattern at `offset 29992 ms (51 pitch-matched note(s))`. Two calibration findings, both confirmed
against the graded output rather than inferred.

### Finding 1 — 3-string power chords lost their octave (`core/di_transcriber.py`)
- Rock/metal power chords are 3-note shapes: `root + 5th + octave` (`B1 + F#2 + B2` in `Iron Man`). The
  previous ring rule dropped **any** +12 event whose confidence was below the fundamental's, so the
  legitimately fretted octave string was deleted before `SessionEvaluator` ever saw it, and the chord
  graded as a 2-note shape with the octave string reported as missed.
- `OCTAVE_BLEED_MAX_CONFIDENCE = 0.45`: a +12 event is suppressed only when it is faint sympathetic bleed
  (`confidence < 0.45`) **and** a stronger fundamental starts inside `SIMULTANEOUS_ONSET_WINDOW_MS`. At or
  above 0.45 the octave is a played string and passes through.
- `+19` (octave+fifth) keeps the original confidence-ordered rule unchanged — it is never fretted in a
  standard power chord, so a stronger fundamental still suppresses it whatever its length. `+11`/`+13`
  remain untouched.
- `_is_harmonic_ring()` now tests the interval first (`interval == 12` short-circuits on the confidence
  floor) instead of treating +12 and +19 identically.

### Finding 2 — `basic-pitch` frame jitter made tight playing score 0.0% (`core/evaluator.py`)
- `basic-pitch` reports pitch on an `11.6 ms` contour grid (22050 Hz audio, FFT hop 256 samples), and its
  causal filter rings a few frames around each onset. That adds roughly `15–20 ms` of measurement jitter on
  top of human timing, so `HIT_BAND_MS = 35.0` judged a tight take's bar as rushing/dragging purely from
  quantization — bar 10, rushing and dragging by `46–60 ms`, scored `0.0%`.
- `HIT_BAND_MS: 35.0 → 55.0`: playing within ±55 ms of the reference onset registers as `HIT`; genuine
  rushing/dragging beyond it still flags `EARLY`/`LATE`.
- `core/coach.py`'s `CLEAN_BAND_MS` mirrors `HIT_BAND_MS` and was raised to `55.0` in step, otherwise the
  coach would keep saying "rushing by 50 ms" for a verdict the evaluator already called a hit.

### Tuned constants (this calibration)
| Constant | Module | Before | After | Why |
| --- | --- | --- | --- | --- |
| `OCTAVE_BLEED_MAX_CONFIDENCE` | `core/di_transcriber.py` | (new) | `0.45` | Faint-only +12 suppression; fretted power-chord octaves survive |
| `HARMONIC_OVERTONE_SEMITONES` | `core/di_transcriber.py` | `(12, 19)` | `(12, 19)` | Unchanged; +19 stays suppressed beside a stronger fundamental |
| `HIT_BAND_MS` | `core/evaluator.py` | `35.0` | `55.0` | Covers the ~11.6 ms grid plus filter ringing on top of human rush/drag |
| `CLEAN_BAND_MS` | `core/coach.py` | `35.0` | `55.0` | Mirrors `HIT_BAND_MS` so plain-English advice matches the verdict |

### Verification
- `pytest -W error` → **300 passed**, 0 warnings.
- New Stage 2 tests: `test_power_chord_octave_string_survives_the_ring_filter` (fundamental 0.82, fretted
  +12 octave 0.60, +19 ring 0.58 → pitches `[40, 52]`, the +19 dropped) and
  `test_faint_octave_bleed_is_suppressed_but_a_fretted_octave_is_not` (direct helper check: faint +12 at
  0.40 dropped, octave at exactly 0.45 kept, faint +19 dropped, +19 at 0.90 kept, +12 outside the window
  kept, +11/+13 untouched).
- Updated Stage 3 tests: rushing/dragging boundaries moved to ±60 ms, plus
  `test_basic_pitch_jitter_within_55ms_is_a_hit` (±20 and ±50 ms offsets all `HIT`); band-edge, jitter and
  measure-statistics assertions now derive from `HIT_BAND_MS` instead of a hardcoded 35.
- Updated Stage 4 fixtures: `_report()` and the chord-bucket fixture use errors outside the widened band
  (`-62.0`, `-64.0`, `+66.0`, `-60.0`/`-61.2`) so their fabricated `EARLY`/`LATE` verdicts stay consistent
  with what the evaluator would emit.

### Caveats
- The effective floor for a **simultaneous** event is still `SIMULTANEOUS_MIN_CONFIDENCE = 0.48`, applied by
  `_is_ghost()` before the ring filter runs. An octave between 0.45 and 0.48 therefore passes the ring rule
  but is dropped as a ghost; on this rig a fretted octave string measures 0.50+. Lowering the simultaneous
  floor would also weaken suppression of non-octave sympathetic bleed (e.g. an open A at 0.42 ringing beside
  a strummed E2), so it was left alone deliberately.
- `OCTAVE_BLEED_MAX_CONFIDENCE` is calibrated for this DI rig and gain staging (`TARGET_RMS_DBFS`); a
  noisier chain or a different amp model needs it re-checked against a fresh take.
- Widening the band to ±55 ms trades sensitivity for tolerance: rushing by 40–55 ms is now called clean
  rather than early. `mean_timing_drift_ms` and `timing_jitter_ms` still expose the raw offsets, so the
  coach's drift lines keep surfacing systematic rush/drag even when individual verdicts are `HIT`.
- `_is_overtone_spike()` is unchanged: a **sub-50 ms** +12 riding on a longer sustained note is still
  dropped outright, so the octave relief only applies to sustained chord shapes.

## Stage 6 — Positive Feedback: Best-Measure Surfacing (`best_measures`)

Adds the cleanest bars to the report and the coaching prompt, so a take that played
something well is told about it instead of only about its failures.

### 1. Schema (`core/schemas.py`)
- `DiffReport.best_measures: list[MeasureSummary] = Field(default_factory=list)`, added
  after `worst_measures`. The factory default keeps every existing `DiffReport(...)`
  instantiation valid (the coach fixtures build reports by hand), so no other stage or
  test needed a constructor change. `extra="forbid"` and the unconstrained
  `mean_timing_error_ms` are unchanged, so a clean bar may still report a signed mean.
- `tests/test_schemas.py`: `REPORT_PAYLOAD` gained a `best_measures` entry (the field-name
  contract test asserts an exact field set), and the nested round-trip now asserts
  `best_measures[0]` comes back as a typed `MeasureSummary`.

### 2. Ranking (`core/evaluator.py`)
- `BEST_MEASURE_LIMIT = 3`, alongside `WORST_MEASURE_LIMIT = 5`.
- `_best_summaries(summaries, excluded)` drops candidates that (a) share a measure number
  with `worst_measures`, or (b) hold no judged events. The exclusion matters because
  `worst_measures` ranks the whole set and therefore keeps perfect bars: on a 2-3 bar take
  every measure would otherwise appear twice, described both as the best and the worst thing
  in the take. The judged filter uses the existing `_is_judged()`, so a bar the player never
  attempted (all `MISSED`, zero timing measurements, `accuracy_pct = 0.0`) can never be
  presented as well played.
- Order: accuracy descending, ties broken by `abs(mean_timing_error_ms)` ascending (tightest
  pulse wins regardless of rushing vs dragging), then measure number for determinism.
  `generate_report()` feeds the already-ranked `worst` list in, so the two blocks are
  disjoint by construction and `generate_report()` stays idempotent.
- Percentages, clamping and the empty-session guarantees are untouched: an empty summary
  list yields `best_measures=[]`.

### 3. Telemetry and prompts (`core/coach.py`)
- `report_summary()` renders a `Best bars, cleanest first:` block after the headline lines
  and before `Worst bars, worst first:`, one line per bar — `Bar N: A% accurate, M ms` — at
  `PAYLOAD_DECIMALS`. Omitted entirely when `best_measures` is empty, and kept when the
  worst block says "none recorded". No enum names, event ids, JSON field names or braces.
- `SYSTEM_PROMPT`: a bullet explains the new block and states that only bars listed in the
  best/worst blocks exist, so a model cannot invent a clean bar; section 1 now opens by
  naming the top one to three cleanest bars and what they got right — concrete reinforcement
  with the printed numbers, not praise — before moving to the bottlenecks.
- `USER_PROMPT_TEMPLATE`: section 1's content spec carries the same instruction, so the
  reinforcement is the last thing the model reads before the telemetry. The template still
  contains no braces, no enum codes and no field names.

### Verification
- `pytest -W error` → **313 passed**, 0 warnings (schemas 29, tab_parser 37,
  di_transcriber 43, evaluator 79, coach/CLI 75, fallback_pipeline 49).
- New evaluator tests (`TestBestMeasures`): top-3 ranking over an eight-bar fixture,
  accuracy ties broken by tightest mean timing (`2.0 / 12.0 / 30.0`), disjointness from
  `worst_measures`, an all-`MISSED` bar excluded, a 2-bar clean take producing
  `best_measures=[]` while both bars stay in `worst_measures`, the cap on an all-clean
  session, the default empty list, and a typed JSON round-trip.
- New coach tests: best block content and ordering, absence when empty, presence when
  nothing is worst, both prompts naming the cleanest bars in section 1, and a user message
  asserted free of `best_measures`, `accuracy_pct` and event ids.
- `pyflakes` clean on `core/schemas.py`, `core/evaluator.py`, `core/coach.py` and the three
  touched test files.

### Assumptions
- "Best" is measured against the same denominator as `worst_measures` (reference notes in
  that bar), so a partially played bar cannot rank as clean.
- A bar whose only content is `EARLY`/`LATE` verdicts is judged but never has a high enough
  accuracy to reach the top 3 on a normal take; the mean-offset tie-break only decides
  among bars that already scored equal.
- `cli.py` needed no change: the log writes the coach Markdown, and `report_json()` already
  serialises the whole report, so `best_measures` shows up in diagnostics automatically.

## Progressive Difficulty Tiers (`--relaxed`, `normal`, `--strict`) — 2026-12-29

Three judging tiers for the same session engine, so a first pass through a riff and a
perfected run of it are graded differently without becoming two different pipelines.
`normal` becomes the new module default; the previous `55.0 ms` / `25 cent` calibration
is now the `strict` tier.

### Tuned constants (this change)
| Constant | Module | Before | After | Why |
| --- | --- | --- | --- | --- |
| `HIT_BAND_MS` | `core/evaluator.py` | `55.0` | `85.0` | Everyday `normal` tier: shape counts, exact placement does not |
| `BEND_TOLERANCE_CENTS` | `core/evaluator.py` | `25.0` | `40.0` | `normal` tier bend tolerance |
| `DEFAULT_HIT_WINDOW_MS` | `core/evaluator.py` | (literal `120.0`) | `160.0` | Named constant for the `normal` match window |
| `CLEAN_BAND_MS` | `core/coach.py` | `55.0` | `85.0` | Mirrors the `normal` band so plain English matches the verdict |
| `ANCHOR_PATTERN_MATCH_WINDOW_MS` | `cli.py` | `120.0` | `160.0` (`NORMAL_TIER.hit_window_ms`) | Anchor search still correlates with the window the matcher judges |

New tier table in `cli.py`: `DifficultyTier(label, hit_band_ms, hit_window_ms,
bend_tolerance_cents)` with `RELAXED_TIER (120/200/50)`, `NORMAL_TIER (85/160/40)`,
`STRICT_TIER (55/120/25)`.

### 1. Engine (`core/evaluator.py`)
- `SessionEvaluator.__init__` now takes `hit_window_ms`, `hit_band_ms` and
  `bend_tolerance_cents`, each defaulting to the module constant, so all three tiers
  construct cleanly and a v2 live feed can pick a tier without new code paths.
  Verdicts read the instance values, not the module constants.
- Validation: `hit_window_ms > 0`, `0 < hit_band_ms <= hit_window_ms`,
  `bend_tolerance_cents > 0`, all `ValueError`. The band/window rule is what makes a
  tier coherent — a band wider than the match window would be unreachable and score
  everything `HIT`. `hit_window_ms = 0` is now rejected rather than accepted.
- Tests that deliberately used a narrow window (`50`, `40`, `10 ms`) now pass a band
  inside it, which is exactly what the new rule asks for.

### 2. Telemetry and prompts (`core/coach.py`)
- `report_summary(report, hit_band_ms=CLEAN_BAND_MS, difficulty_label="normal")` adds
  two header lines — `Difficulty tier: <label>` and
  `Clean timing window: +/-<band> ms (offsets inside it were scored as clean hits)` —
  and threads the band into `_measure_issues` and `_drift_direction`, so "on the beat"
  and "rushing by N ms" agree with the verdicts the evaluator emitted. A 62 ms rush is
  centred at `normal` and rushing at `strict`, in one report.
- `generate_coaching_report(..., hit_band_ms=CLEAN_BAND_MS, difficulty_label="normal")`
  passes both through `_build_payload`.
- Unknown label or a non-positive band raises `ValueError` before any request.
- `SYSTEM_PROMPT` and `USER_PROMPT_TEMPLATE` now say to judge against the printed
  window, never an imagined one, and to set the plan's demand by tier: relaxed is
  first-pass learning (slow, hands-separate), normal is everyday practice, strict is
  holding the narrow window at tab tempo. Tier names are written plain, not backticked:
  the prompt contract test asserts every backticked name is a real payload field.
- Wording of the window line avoids "rushing"/"dragging" so a clean take's summary
  keeps asserting those words are absent.

### 3. CLI (`cli.py`)
- `--strict` and `--relaxed` are mutually exclusive booleans; both together print
  `Error: --strict and --relaxed are mutually exclusive; choose one difficulty tier`
  and exit **1** (same convention as `--tab`/`--from-audio`), before any tab is parsed.
- The tier reaches `SessionEvaluator` (band, window, bend tolerance), the pitch-pattern
  anchor search (`_session_alignment`/`_find_best_anchor_offset` gained a window
  argument defaulting to the `normal` window), and the coach call.
- `--verbose` prints `Difficulty tier: <label> (clean band +/-N ms, match window
  +/-M ms, bend tolerance C cents)`; quiet runs print nothing about the tier.

### Verification
- `pytest -W error` → **336 passed**, 0 warnings (schemas 29, tab_parser 37,
  di_transcriber 44, evaluator 89, coach/CLI 88, fallback_pipeline 49).
- `pyflakes cli.py core/coach.py core/evaluator.py tests/test_coach.py
  tests/test_evaluator.py` clean.
- New evaluator tests (`TestDifficultyTiers`): every tier constructs cleanly; a
  `100 ms` offset is `HIT` only when relaxed and `EARLY` at normal/strict; a
  `45 cent` bend shortfall is clean only when relaxed and `UNDER_BENT` otherwise;
  `65 ms` is a `normal` hit and a `strict` `EARLY`; a `175 ms` note is `EXTRA_NOTE`
  at normal but matchable when relaxed (the window widens, not just the band);
  plus the new `ValueError` cases (zero/negative band, band above window, zero
  bend tolerance, zero window).
- New coach tests: tier + window header lines, per-tier rephrasing of one verdict,
  unknown tier / dead band rejection, the tier reaching the payload with no braces or
  multi-digit decimals, both prompts naming the tier and the window, and the CLI tier
  table matching the evaluator defaults.
- New CLI tests: `--strict --relaxed` exits 1 without parsing the tab, the verbose
  tier line (absent on quiet runs, asserted with `COLUMNS=200` because Rich wraps it),
  tier kwargs reaching `generate_coaching_report`, and end-to-end scoring where an
  110 ms rush is `EARLY` at normal but `HIT` at relaxed, and a 65 ms rush is `HIT` at
  normal but `EARLY` at strict.
- Updated fixtures: coach's `_report()` and chord-bucket errors moved outside 85 ms
  (`-90/-92/-94/+96`, `-90.0/-91.2`), evaluator rush/drag cases moved to ±90 ms, the
  bend accuracy case to a 45-cent shortfall, and the `last_song_ms` flush to 661 ms
  (the 160 ms window only proves a miss past 660 ms).

### Assumptions
- Widening the default band trades sensitivity for tolerance: `mean_timing_drift_ms`
  and `timing_jitter_ms` still expose raw offsets, so systematic rush/drag stays
  visible in the coach's drift lines even when individual verdicts are `HIT`.
- `strict` stays at 55 ms because `basic-pitch`'s 11.6 ms contour grid plus filter
  ringing (~15-20 ms) is measurement jitter, not player error; anything narrower is
  grading the grid.
- Tiers move bands only: anchoring, chord tie-breaking, tail trimming, palm-mute
  sustain exemption and the report contract are unchanged.
- Pitch-pattern alignment cancels a *uniform* offset, so tier-sensitive CLI fixtures
  rush only some notes; that is why the end-to-end tests use a partial rush rather
  than a uniformly early take.

## v1.5 — Learner-Centered Report Redesign & Progressive Worst-3 Filter (2026-12-29)

Rebuilds the report around what a learner can act on: two separate gauges instead of
one binary score, severity-ranked focus bars instead of an accuracy cliff, the tab
shapes behind each focus bar, cross-bar habits, a tuning check, progress against the
previous take, and an exact next tempo target.

Invariants kept: `core/` still imports no UI/transport library (`coach.py`'s `httpx` is
the only client), `SessionEvaluator` is still strictly causal (nothing above reads
future student events), every model still carries `extra="forbid"`, and every new field
is defaulted so all pre-existing `DiffReport(...)`/`MeasureSummary(...)`/`ReferenceNote(...)`
instantiations stay valid.

### 1. Schema (`core/schemas.py`)
- `ReferenceNote.section_name: Optional[str] = None`.
- `MeasureSummary`: `section_name`, `fret_accuracy_pct` (default `100.0`),
  `rhythm_accuracy_pct` (default `100.0`), `mean_severity` (`ge=0.0`, default `0.0`).
- `DiffReport`: `fret_accuracy_pct`, `rhythm_accuracy_pct` (default `100.0`),
  `effective_pocket_ms` (`ge=0.0`, default `85.0`), `tuning_alert: Optional[str]`,
  `detected_habits: list[str]`, `tab_snippets: dict[int, str]`.
- Percentages stay clamped `0..100`; signedness rules unchanged (`mean_timing_error_ms`
  stays unconstrained, so a clean bar may still report a signed mean).

### 2. Section extraction (`core/tab_parser.py`)
- GPIF `<MasterBar><Section><Text>` (Songsterr / GP6+) and GP5
  `MeasureHeader.marker.title` are read into `_TabMeasure.section_name`.
- The name propagates forward onto every `ReferenceNote.section_name` until a new marker
  appears, and it follows the **unrolled** order, so a repeated bar carries the section on
  every pass with its new measure number.
- GP5's `Marker.title` defaults to the literal string `"Section"`, which names nothing:
  `"Section"`/`"Marker"` are treated as absent (`None`) rather than propagated.

### 3. Evaluator (`core/evaluator.py`)
- **Fret vs rhythm.** `fret_accuracy_pct` counts judged notes whose pitch/bend target was
  right (`status != WRONG_PITCH`, no `UNDER_BENT`/`OVER_BENT`) regardless of timing;
  `rhythm_accuracy_pct` counts judged notes inside the session's band. Denominator is the
  judged set (`_is_judged()`), so `MISSED`/`EXTRA_NOTE` never dilute either gauge, and an
  unattempted bar reads 0% on both — consistent with `accuracy_pct`, not 100%.
- **Continuous severity** (`note_severity`): `MISSED` = 100, `WRONG_PITCH` = 80 + timing/pitch,
  `EXTRA_NOTE` = 40, otherwise timing scales to `SEVERITY_BAND_EDGE` at the band edge then
  1.0/ms beyond it (ceiling 70), pitch scales to 25 at the bend tolerance then 0.2/cent
  (ceiling 85 combined), plus 20 per technique flag. Clamped to `[0, 100]`. Scaling is
  relative to **the session's own band and bend tolerance**, so the same 65 ms offset is
  gentler at `normal` than at `strict`.
- **Progressive worst-3 sweep** (`_worst_summaries`): tolerance starts at `80.0` and steps
  down by `2.5` until at least `WORST_MEASURE_LIMIT` **played** bars exceed it; selected
  bars are ranked `mean_severity` descending, then accuracy ascending, then mean |pitch
  error| descending, then |mean drift| descending, then measure number. Severity clamps at
  100, so several badly fretted bars tie, and the pitch/drift keys keep the order about what
  actually went wrong rather than about file order.
  Unattempted bars always qualify (severity 100). If fewer than 3 bars fail at the tightest
  tolerance (`5.0`), slots are filled from bars carrying *some* trouble (`mean_severity > 0`)
  rather than padding clean bars in as problems.
- `WORST_MEASURE_LIMIT: 5 → 3`, matching the report's "Top 3 Focus Spots" section.
- **Wins cap.** `_best_summaries` ranks by `mean_severity` ascending (accuracy and tightest
  mean as tie-breaks) and now requires `mean_severity <= BEST_WIN_MAX_SEVERITY` (30.0): on a
  rough take the bars that merely survive the sweep are 0% accurate and must not be
  described as well played. Disjointness from `worst_measures` is unchanged.
- **Tuning check** (`_tuning_alert`): mean pitch deviation across judged non-bend notes must
  land within 25 cents of ±100, spread ≤ 35 cents, ≥ 3 notes. `WRONG_PITCH` verdicts *are*
  included — a detuned guitar makes every matched note read a fret off — while bend
  references are excluded because a bend legitimately explains pitch offsets. Phrased as
  "about 1 fret flat/sharp" plus a tune-up instruction.
- **Cross-bar habits** (`_detected_habits`): rushing into chord changes (early verdicts whose
  reference carries a `chord_group_id`), bend undershoot/overshoot, unmuted string bleed
  (`EXTRA_NOTE`), palm mutes not landing, and dragging behind the beat. A pattern needs ≥ 2
  distinct bars, is ordered by note count then bar count, and is capped at 4. Song-wide
  dragging is suppressed when rushing already qualifies, so section 2 never contradicts itself.
- **Effective pocket** (`_effective_pocket_ms`): smallest candidate window (drawn from the
  observed |timing errors|) holding ≥ 80% of judged notes. Zero offsets are not a candidate
  unless *every* note is dead-on, so a 27-of-30 centred take reports the pocket it actually
  needs (12 ms) rather than +/-0 ms. Empty session returns the session band; if no window
  reaches 80% the widest observed offset is returned (the honest floor).
- **ASCII tab renderer** (`render_measure_tab_snippet`): rows `e B G D A E` (tab numbering
  1..6) plus numeric rows below them when the reference has more strings (a 7-string guitar
  gets a `7` row instead of a dropped note or an index error), one slot per distinct `tick`
  so chord notes stack vertically, base slot width 6 widened to fit the widest label,
  `|` between slots, frets as numbers, bends as `3b2`, palm-muted notes as `[5]`, and a
  `^` pointer under the highest-severity note of that bar (`_trouble_note`, which ignores
  `EXTRA_NOTE` verdicts since they carry no reference). Pointer position is derived from the
  actual width, so `E|-------|-22b1.5|` stays aligned. Drop D / drop C render their lower
  open strings correctly (the schema still rejects MIDI below 28). Empty reference → `""`,
  which is correct for Stage 5 audio-derived references that have no shapes.

### 4. Coach telemetry & prompts (`core/coach.py`)
- `report_summary(report, hit_band_ms, difficulty_label, progress_delta=None)` adds:
  `Fretted notes correct`, `Notes on the pulse`, `Timing pocket held`, `Progress vs last take`
  (only when given), `Tuning check`, `Cross-bar habits`, section names on every bar
  (`Main Riff — Bar 10`), per-bar fret/rhythm/trouble-score figures, inline tab shapes under
  each focus bar, and a `Tempo ladder:` line. Header lines 0–5 keep their old positions so
  existing index-based assertions still hold.
- Cents are translated into frets (`_cents_phrase` → "100.0 cents low (about 1 fret flat)")
  and drift into musical feel ("ahead of the beat — rushing", "behind the beat — dragging",
  "centred on the beat").
- **Smart Tempo Ladder** (`tempo_ladder`) is computed in code, not left to the model: clean
  score `< 65%` → `--tempo-scale` × 0.88, `65–85%` → hold for 2 clean runs, `> 85%` → × 1.05,
  floored at `MIN_TEMPO_SCALE = 0.25`. The prompt tells the model to quote it verbatim.
- `generate_coaching_report(..., progress_delta=None)` threads the delta into the payload.
- Four required headings: `## 1. Wins & Progress`, `## 2. Main Habits & Tuning Check`,
  `## 3. Top 3 Focus Spots`, `## 4. 10-Minute Practice Game & Tempo Target`. Both prompts
  were rewritten for them; the bans on code names, event ids, JSON field names and invented
  bars are unchanged, and "no fingering data" became "never invent frets/strings beyond the
  tab shapes shown" because the telemetry now legitimately carries tab shapes. The
  "no code blocks" ban became "the tab shape lines may be reproduced as shown".

### 5. CLI progress tracking (`cli.py`)
- `_telemetry_comment(report)` writes `<!-- telemetry: fret=… rhythm=… overall=…
  tempo_scale=… pocket=… -->` at the bottom of every saved log, including `--out` files.
- `_parse_telemetry` is regex + `key=value`, returning `None` for an absent comment, a
  non-numeric value, or a missing required key — parsing never depends on the report shape.
- `_previous_takes(slug)` reads `practice_logs/*.md` whose name starts with `<slug>-`
  (lexical order is chronological because the stamp is `YYYYMMDD-HHMMSS`), skipping other
  songs, unreadable files and logs with no comment.
- `_progress_delta(report)` compares against the **last** take and awards `Personal Best!`
  only when the current fret accuracy beats every earlier take *and* the current clean score
  is not below the best-ever clean score, so a bounce back up after a bad run does not claim
  a record. `--verbose` prints the line; quiet runs print nothing.
- Nothing about progress or the ladder entered `core/`: the delta is a string the CLI hands to
  `generate_coaching_report`, and the ladder is computed in `core/coach.py`.

### Tuned constants (this stage)
| Constant | Module | Before | After | Why |
| --- | --- | --- | --- | --- |
| `WORST_MEASURE_LIMIT` | `core/evaluator.py` | `5` | `3` | A 10-minute drill can address three focus bars; section 3 is built around that number |
| `SEVERITY_TOLERANCE_MAX/MIN/STEP` | `core/evaluator.py` | (new) | `80.0 / 5.0 / 2.5` | Progressive sweep: loose enough to reject noise, tight enough to stop calling clean bars problems |
| `SEVERITY_MISSED / WRONG_PITCH / EXTRA_NOTE` | `core/evaluator.py` | (new) | `100 / 80 / 40` | Ordering of trouble, with misses heaviest |
| `SEVERITY_BAND_EDGE / MS_OUTSIDE_BAND / TIMING_CEILING` | `core/evaluator.py` | (new) | `30 / 1.0 / 70` | Continuous timing penalty, capped below a miss |
| `SEVERITY_PITCH_AT_TOLERANCE / CENTS_OUTSIDE_TOLERANCE / PITCH_CEILING` | `core/evaluator.py` | (new) | `25 / 0.2 / 60` | Continuous pitch penalty relative to the tier's bend tolerance |
| `SEVERITY_TECHNIQUE_FLAG` | `core/evaluator.py` | (new) | `20` | Per technique failure, additive |
| `POCKET_ACCURACY_PCT` | `core/evaluator.py` | (new) | `80.0` | Pocket definition asked for by the spec |
| `TUNING_BIAS_CENTS / BIAS_TOLERANCE / CONSISTENCY / MIN_NOTES` | `core/evaluator.py` | (new) | `100 / 25 / 35 / 3` | Uniform ~1 fret bias, requires consistency and enough notes |
| `HABIT_MIN_MEASURES / HABIT_LIMIT` | `core/evaluator.py` | (new) | `2 / 4` | "Cross-bar" definition and report brevity |
| `BEST_WIN_MAX_SEVERITY` | `core/evaluator.py` | (new) | `30.0` | Stops a rough take praising its least-bad bars |
| `TAB_STRING_LABELS / TAB_SLOT_WIDTH` | `core/evaluator.py` | (new) | `("e","B","G","D","A","E") / 6` | Snippet layout |
| `TEMPO_LADDER_SLOW_BELOW_PCT / PUSH_ABOVE_PCT / STEP_DOWN / STEP_UP / HOLD_CLEAN_RUNS / MIN_TEMPO_SCALE` | `core/coach.py` | (new) | `65 / 85 / 0.12 / 0.05 / 2 / 0.25` | 10–15% step-down realised as one quotable 12% |
| `TELEMETRY_COMMENT_RE` | `cli.py` | (new) | regex on `<!-- telemetry: … -->` | Deterministic log parsing |

### Verification
- `pytest -W error` → **412 passed**, 0 warnings. Per module: schemas 38, tab_parser 42,
  di_transcriber 44, evaluator 132, coach/CLI 107, fallback_pipeline 49.
- `pyflakes` clean on `cli.py`, `core/schemas.py`, `core/evaluator.py`, `core/coach.py`,
  `core/tab_parser.py` and the four touched test files.
- Import isolation re-checked by AST: `schemas.py` → `typing`/`pydantic`; `evaluator.py` →
  `bisect`/`math`/`typing`/`core.schemas`; `coach.py` → `json`/`typing`/`httpx`/`core.schemas`;
  `tab_parser.py` → stdlib + `guitarpro` + `core.schemas`. No `typer`/`rich`/`argparse`/`print`.
- Real-file check (read-only, `/home/ben/Downloads/Black_Sabbath_-_Iron_Man.gp`, track 1):
  1103 notes over the unrolled timeline, sections `Intro`, `Pre-Verse`, `Verse 1`, `Verse 2`,
  `Bridge`, `Verse 3`, `Break`, `Verse 4` propagating across bars (e.g. bars 3–10 `Intro`,
  11–12 `Pre-Verse`, 13–16 `Verse 1`), and snippets drawn from real shapes — bar 10 renders
  the low-E/A power-chug column, bar 3 renders the intro bend as `E|-0b3--|`.
- Simulated rough take over bars 1–12 of that file: fret gauge 51.2% / rhythm gauge 2.3%,
  pocket 110.0 ms, habits "Rushing into chord changes" (54 notes, 8 bars) and "Bends
  undershoot" (11 bends, 5 bars), worst bars `Pre-Verse — Bar 11`, `Pre-Verse — Bar 12`,
  `Intro — Bar 3` with pointers, **no** best bars (severity cap), tempo ladder
  `--tempo-scale 0.9`.
- No live Ollama call was made (the socket guard from Stage 4 is still active); payload shape,
  heading contract and telemetry content are proven against the mock transport.

### Spec deviations & judgement calls
- The prompt named "step down 10–15%"; a small model cannot pick inside a range reliably, so
  the ladder emits one concrete value (`× 0.88`, i.e. 12%) and the prompt forbids inventing one.
- `fret_accuracy_pct`/`rhythm_accuracy_pct` on a bar the player never attempted read **0.0**,
  not the schema default `100.0`: defaulting to 100 would present an unplayed bar as perfect.
- Worst-3 selection changed the *meaning* of `worst_measures`, so four pre-existing evaluator
  assertions and several CLI assertions that assumed "every graded bar appears in
  `worst_measures`" were updated to read both blocks (`_graded_measures`/`_graded_statuses`).
  A dead-on take now reports `worst_measures == []`, and an all-clean take's best bars are
  `{1, 2, 3}` (severity 0 ties break on measure number) instead of `{6, 7, 8}`.
- `test_schemas.py`'s JSON comparison needed a key normaliser: `dict[int, str]` serialises with
  string keys, so `tab_snippets` round-trips as `{"3": …}` and validates back to `{3: …}`.
- `effective_pocket_ms` for a perfectly centred take is `0.0` — the honest answer ("no pocket
  needed"), and only an empty session falls back to the session band.
- Section names come from the reference, so Stage 5 audio-derived references report `None`;
  bars there are named `Bar N` only.
- Habits and tuning are computed in `core/evaluator.py`, not in the coach, so a v2 live feed
  gets them from the same engine without duplicating the rules.

### Downstream integration notes (v2)
- `DiffReport.tab_snippets` keys are measure numbers of `worst_measures` only; a live UI can
  render them directly under each focus bar without re-deriving frets.
- Severity is defined for a *session* band: any v2 tier change must pass the same
  `hit_band_ms`/`bend_tolerance_cents` to both `note_severity` and the sweep, otherwise the
  coach's trouble scores disagree with the verdicts.
- The `<!-- telemetry: ... -->` comment is the progress contract. Renaming a key there breaks
  `_parse_telemetry` for previously saved logs, so add keys rather than rename them.
- `report_summary` still emits no braces, no enum names, no event ids and no JSON field names;
  `report_json()` remains the diagnostics path and now serialises the v1.5 fields too.
- No v2 code was added: no `sounddevice`, FastAPI/WebSockets, DSP, or Kotlin anywhere in the tree.

### Strict Verification Pass Before the First Live BOSS ME-80 Run (2026-12-29)

- `pytest -W error` → **418 passed**, 0 warnings, 0 network attempts. Per module: schemas 38,
  tab_parser 42, di_transcriber 44, evaluator 137, coach/CLI 108, fallback_pipeline 49.
- Network guard probed directly: `socket.create_connection` raises
  `tests must not make live network calls`, so no Ollama request can be made in-suite.
- AST isolation re-checked on every `core/*.py`: no `typer`/`rich`/`argparse`/`fastapi`/
  `websockets`/`sounddevice` import and no `print()`/`input()` call node anywhere.
- Causality re-probed: one `process_event` consumes only the nearest reference inside
  `±hit_window_ms` (indices beyond the window stay unmatched), and `flush_missed_until(1160)`
  marks only notes older than `cutoff = 1160 - 160 = 1000` while the note *at* 1000 ms stays
  eligible. Batch vs per-event streaming (`process_event` + `flush_missed_until` each tick)
  produces an identical `DiffReport` including the v1.5 severity/habit/pocket/snippet fields,
  so a v2 live feed needs no changes.
- Backwards-compatibility probed by construction: `ReferenceNote`, `MeasureSummary`,
  `EvaluatedEvent` and a v1-era `DiffReport` built with only the original fields still validate,
  with `fret_accuracy_pct`/`rhythm_accuracy_pct` = 100.0, `mean_severity` = 0.0,
  `effective_pocket_ms` = 85.0, `tuning_alert` = None, `detected_habits` = [],
  `tab_snippets` = {}, `section_name` = None.
- Pedagogical sweep probes: a rough 12-bar take where every graded bar scores 0% accuracy
  returns 3 distinct bars ordered by severity and then pitch magnitude; a 30-bar take with
  27 dead-on notes and three offsets of 12/18/30 ms returns its 3 weakest bars
  (severity 10.6 / 6.4 / 4.2) and a 12 ms pocket; short 2, 3 and 4-bar takes (both rough and
  perfect) never overlap `best_measures` with `worst_measures`.
- Tab-snippet probes: standard tuning with chord + bend + palm mute, drop D, a 7-string
  reference, fret 24 plus a fractional `b1.5` label, a single note, and an empty reference.
  No index errors; rows stay the same width and the `^` lands under the trouble note.
- Telemetry leak probe against a report carrying every v1.5 field: the user message contains
  no verdict code, no `ref-...` id, no field name, no brace, no decimal with more than one
  fraction digit, and renders raw cents as frets ("1075.8 cents low (about 11 frets flat)").
  All four headings are demanded in order.
- Three fixes landed in this pass: slot width now grows to fit long labels (previously a
  `22b1.5` slot pushed the pointer off column), strings beyond 6 get their own rows instead of
  being dropped, severity ties now break on pitch magnitude, and `effective_pocket_ms` no
  longer reports +/-0 ms when a minority of notes drift. Regression tests added for each.

## Real-World Fix — False Wins in `best_measures` & Section 1 Hallucinations (2026-12-29)

Found by comparing the pre-1.5 and v1.5 live `ai.wav` runs (BOSS ME-80 DI,
`Black_Sabbath_-_Iron_Man.gp` track 1, measures 1–28). The v1.5 report praised bars the
player never played cleanly and named piano practice methods that mean nothing on a guitar.

### 1. Wins gate — a 0% bar is never a win (`core/evaluator.py`)
- **Symptom:** a bar of palm-muted chugs played open scored `accuracy_pct = 0.0` but
  `mean_severity ≈ 27.8` (`SEVERITY_TECHNIQUE_FLAG` 20 + timing inside the band), which sat
  under `BEST_WIN_MAX_SEVERITY = 30.0`, so it reached `best_measures` and the coach praised it.
- **`BEST_WIN_MIN_ACCURACY_PCT = 50.0`** (new): `_best_summaries` now requires *both*
  `mean_severity <= BEST_WIN_MAX_SEVERITY` and `accuracy_pct >= 50.0`. Severity alone measures
  "how bad", not "how much landed", so the two gates are independent.
- **Strict disjointness:** `generate_report()` computes `worst` **first** and passes
  `{summary.measure for summary in worst}` into `_best_summaries(summaries, excluded)`, which
  now takes measure numbers instead of summaries. The exclusion set therefore reflects the
  *final* worst list, including bars pulled in by the progressive sweep's fallback slot-filling
  (`mean_severity > 0` fills), which previously could re-admit those bars as wins on a short take.
  `tab_snippets` still keys off `worst`, unchanged.

### 2. Section 1 contract, no borrowed praise, no piano terms (`core/coach.py`)
- **Symptom:** `qwen2.5:14b` opened `## 1. Wins & Progress` with invented praise ("Bar 1 was
  clean, practice hands-separate then hands-together") — it recited a bar from the worst block
  when the telemetry carried no `Best bars` block, and skipped the two gauges entirely.
- **Section 1 must quote the header figures:** both prompts now demand the exact printed
  `Fretted notes correct`, `Notes on the pulse`, `Clean score` and `Timing pocket held` values
  up front, then progress-vs-last-take, then the cleanest bars, then which of the **two gauges**
  is the real problem.
- **Only `Best bars, cleanest first:` may be cited as a win.** New bullet in `SYSTEM_PROMPT`:
  when that block is absent, say "no bar cleared the clean-win threshold yet" and do NOT praise
  a bar borrowed from `Worst bars, worst first`. `USER_PROMPT_TEMPLATE` repeats it inside
  section 1 and again in the answer rules, since the last instruction is the one a small model
  follows.
- **Piano terminology banned:** `hands-separate` / `hands-together` (and the spaced forms,
  `hands apart`, right/left-hand drills) appear only inside an explicit ban in both messages,
  replaced by authentic guitar methods — silent fretting-hand chord-shape transitions,
  muted-string picking-hand rhythm drills, slow riff looping, down-up anchoring on the
  bridge/pickup, fret-hand-first changes during the rest. The two pre-existing uses were
  rewritten: the `relaxed` tier description now reads "slow, silent fretting for shape before
  any picking, muted-string picking drills", and the *note never played* diagnosis now prescribes
  rehearsing the fretting shape silently (no picking), then adding muted-string picking on the beat.
- Phrasing kept contiguous across line wraps so the figure names and the ban wording stay
  matchable by the contract tests; no braces, no enum codes, no JSON field names were introduced
  (`test_prompt_names_only_fields_the_payload_actually_carries` still passes).

### Tuned constants (this fix)
| Constant | Module | Before | After | Why |
| --- | --- | --- | --- | --- |
| `BEST_WIN_MIN_ACCURACY_PCT` | `core/evaluator.py` | (new) | `50.0` | A flagged-chug bar lands at ~28 severity with 0% accurate notes; severity cap alone called it a win |
| `_best_summaries(..., excluded)` | `core/evaluator.py` | `list[MeasureSummary]` | `Iterable[int]` | Caller passes the final worst measure numbers, so fallback-filled bars stay excluded |

### Verification
- `pytest -W error` → **422 passed**, 0 warnings. Per module: schemas 38, tab_parser 42,
  di_transcriber 44, evaluator 139, coach/CLI 110, fallback_pipeline 49.
- `pyflakes core/evaluator.py core/coach.py tests/test_evaluator.py tests/test_coach.py` clean.
- New evaluator tests (`TestBestMeasures`):
  `test_zero_percent_bar_with_low_severity_is_not_a_win` — three genuinely worst bars plus a bar
  of unmuted palm-muted chugs (`accuracy_pct 0.0`, severity under the cap, `MISSING_PALM_MUTE`
  on every verdict, `palm_mute_accuracy_pct 0.0`): worst is `[1, 2, 3]`, best is `[5]`, and the
  0% bar appears in neither block as praise;
  `test_best_and_worst_stay_disjoint_after_fallback_slot_filling` — one bar fails the tightest
  tolerance and slots 2 and 3 are filled from bars carrying some trouble, so worst is `[4, 3, 2]`
  and best is `[1]`, with an empty intersection.
- New coach tests: `test_prompts_require_both_gauges_and_the_pocket_in_section_one` (all four
  figure names present in section 1 of both messages, plus the clean-win threshold wording and
  the no-borrowed-praise ban) and `test_prompts_ban_piano_terminology_and_prescribe_guitar_methods`
  (each piano term occurs exactly once — inside the ban line, which contains "never" — and the
  three guitar methods are named in both messages).

### Assumptions
- The accuracy floor is a **win** threshold, not a grading change: `accuracy_pct`,
  `worst_measures`, severity, pocket, habits and tuning are untouched, so a rough take still
  reports its focus bars exactly as before and only the praise block narrows.
- `report_summary()` still omits the `Best bars, cleanest first:` block entirely when
  `best_measures` is empty; the prompt is what tells the model to state "no bar cleared the
  clean-win threshold yet" rather than invent one.
- `DiffReport.best_measures` can still be hand-populated by callers (fixtures, a v2 UI); the
  gates live in `generate_report()`, so a caller that builds its own win list decides its own
  threshold.

## Real-World Calibration — `--relaxed` Tier & Partial-Chord Credit (2026-12-30)

Target: a genuinely clean, musical live BOSS ME-80 take should read as *learned shape,
loose placement* on `--relaxed`, while `--strict` keeps demanding every string, every bend
target and every placement. `ai_good.wav` (BOSS ME-80 dry DI, `Black_Sabbath_-_Iron_Man.gp`
track 1) measured a **133.4 ms timing pocket** and **111 pitch-matched notes** on the
pre-change `relaxed` tier — musical playing the old 120 ms band scored as rushing.

### Tuned constants (this change)
| Constant | Module | Before | After | Why |
| --- | --- | --- | --- | --- |
| `RELAXED_TIER` | `cli.py` | `120 / 200 / 50`, nothing forgiven | `165 / 260 / 85`, technique forgiven + chord credited | Band sits above the take's own 133.4 ms pocket; a flagged bend or a dropped chord octave coaches without costing the score |
| `NORMAL_TIER` | `cli.py` | `85 / 160 / 40` | `95 / 180 / 50`, chord credited | Everyday practice still charges technique flags, but no longer punishes a transcription gap |
| `STRICT_TIER` | `cli.py` | `55 / 120 / 25` | `55 / 120 / 25`, `False / False` stated explicitly | Precision preserved exactly; the new switches are named so a tier cannot inherit credit by accident |
| `CHORD_PARTIAL_MIN_HITS` | `core/evaluator.py` | (new) | `2` | Two landed strings of a chord group prove the player strummed it; the rest is a `basic-pitch` gap |
| `ANCHOR_PATTERN_MATCH_WINDOW_MS` | `cli.py` | `160.0` | `180.0` (`NORMAL_TIER.hit_window_ms`) | Anchor search still correlates with the window the matcher judges |
| `HIT_BAND_MS` / `DEFAULT_HIT_WINDOW_MS` / `BEND_TOLERANCE_CENTS` | `core/evaluator.py` | `85 / 160 / 40` | `85 / 160 / 40` | Kept as the engine's conservative fallback (fixtures, tests, a v2 feed that names no tier); `analyze` always passes its tier explicitly |
| `CLEAN_BAND_MS` | `core/coach.py` | `85.0` | `85.0` | Unchanged: the CLI threads the tier's band into `report_summary`, so coach wording follows the tier actually used |

### 1. Engine (`core/evaluator.py`)
- `SessionEvaluator.__init__` gained `forgive_technique_in_clean_score=False` and
  `chord_partial_credit=False`. Defaults keep every existing caller and every `--strict`
  session byte-identical.
- `_counts_as_clean(verdict)` is the single place accuracy is decided: a `HIT` counts, and a
  technique flag costs it unless the session forgives technique. The flag itself is never
  removed from `EvaluatedEvent.technique_flags`, so `detected_habits`, `bend_accuracy_pct` and
  `palm_mute_accuracy_pct` keep reporting it and the coach still drills it.
- `_forgiven_chord_misses()` collects the `MISSED` notes of a `chord_group_id` once that group
  landed `CHORD_PARTIAL_MIN_HITS` `HIT`s. They leave the **denominator** (`graded_total`), not
  the numerator: a forgiven note is a transcription gap, not a hit. A 2-of-3 power chord now
  reads 100% instead of 66.7%; a chord that lands one note is graded in full.
- `_measure_summaries(forgiven=None)` subtracts forgiven notes per measure (the credit needs two
  hits in the same bar, so a bar can never be emptied; the denominator is floored at 1 anyway).
  Direct callers that omit the argument recompute it from the session's own flag.
- Untouched: verdicts, severity, the fret/rhythm gauges, tuning alert, pocket, habits,
  worst/best ranking and tab snippets. Forgiveness changes what a note *costs*, never what it is.

### 2. CLI (`cli.py`)
- `DifficultyTier` gained `forgive_technique_in_clean_score` and `chord_partial_credit` (both
  defaulted `False`), and `_evaluate` threads them into `SessionEvaluator`.
- Tier table as calibrated above; `--relaxed`/`--strict` help text states the new numbers and what
  is forgiven.
- `--verbose` now prints `technique flags forgiven|scored` and `partial chords credited|scored`
  alongside the band/window/bend figures.
- `normal` no longer equals the evaluator module defaults — deliberate: the engine default stays
  the tighter fallback for fixtures and a v2 feed, the CLI's everyday tier is 95/180/50.

### Verification
- `pytest -W error` → **428 passed, 7 failed** (the 7 are a pre-existing coach-prompt rewrite,
  see below; none touch the tiers). Per module: schemas 38, tab_parser 42, di_transcriber 44,
  evaluator 151, coach/CLI 111, fallback_pipeline 49.
- `pyflakes cli.py core/evaluator.py tests/test_evaluator.py tests/test_coach.py` clean.
- New evaluator tests (`TestPartialChordCredit`): 2-of-3 strings score the chord full (overall and
  per-measure 100%); without credit 66.7%; the credit needs 2 landed strings (1 hit → 33.3%); the
  forgiven miss stays a visible `MISSED` verdict after the terminal flush; a note outside a chord
  group is never credited; credit applies per group (2 chords in one bar → 3 of 5 graded notes);
  `generate_report()` stays idempotent under credit.
- New evaluator tests (`TestTechniqueForgiveness`): a flagged `HIT` costs accuracy by default
  (0.0%) and is counted when forgiven (100%); `OVER_BENT`/`MISSING_PALM_MUTE` stay on the verdicts
  either way; bend/palm-mute gauges and both habit strings are identical with and without
  forgiveness (fret gauge still 50%); forgiveness never excuses a rushed or dragged note (`EARLY`
  still costs).
- Updated tests: `TestDifficultyTiers.TIERS` moved to the calibrated bands; the bend case now uses
  a 55-cent shortfall (clean only at relaxed's 85); the window case uses 210 ms off, which the
  widened `relaxed` window reaches and `normal`'s 180 ms does not.
- Updated coach/CLI tests: the tier-table test asserts the calibrated 6-field tuples plus tier
  coherence (`0 < band <= window`, forgiving tiers never more forgiving than demanding ones) and
  that the engine defaults stay `85/160/40`; `ANCHOR_PATTERN_MATCH_WINDOW_MS` to 180.0; the coach
  kwargs to 95.0 / 165.0; a new end-to-end CLI test credits a 3-note power chord that transcribed
  as 2 pitches at `normal` and `relaxed` (100%) while `--strict` still reads 66.7%, with the dropped
  string still a visible `MISSED`.

### Live measurement — `ai_good.wav`
Same pipeline as `analyze` (pitch-pattern anchor, automatic tail trim), track 1, measures 3–29
kept: 234 reference notes, 199 student events.

| Tier | Clean score | HIT | WRONG_PITCH | EARLY | LATE | MISSED | EXTRA | Chord misses forgiven | Pocket | Fret | Rhythm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `relaxed` before (120/200/50) | 27.8% | 70 | 59 | 12 | 15 | 78 | 42 | 0 | 133.4 ms | 58.3% | 75.0% |
| `relaxed` after (165/260/85) | **35.5%** | 83 | 57 | 20 | 5 | 69 | 34 | 0 | 156.4 ms | 61.2% | 80.6% |
| `normal` before (85/160/40) | 19.2% | 50 | 54 | 14 | 27 | 89 | 53 | 0 | 119.0 ms | — | — |
| `normal` after (95/180/50) | 21.4% | 55 | 55 | 14 | 27 | 83 | 47 | 0 | 121.8 ms | 59.6% | 66.2% |
| `strict` (55/120/25) | **15.4%** | 38 | 46 | 20 | 13 | 117 | 82 | 0 | 87.9 ms | 57.3% | 51.3% |

`--strict` is byte-identical before and after (15.4% both runs), so precision is preserved. The
`relaxed` tier moved 27.8% → 35.5%; the band widening contributed most of it (+5.1), technique
forgiveness +2.6 (only 6 of 83 hits carried a flag), chord credit +0 on this file.

**The ~80% target is not reachable with these two switches alone**, for two measured reasons:
- Songsterr's Iron Man **lead** track stores power chords as **2-note groups** (`root + 5th`; the
  octave is not in the tab). 201 groups, 13 already complete, so `>= 2` hits leaves nothing to
  forgive — the credit fires on genuine 3-string shapes (unit-tested, and on the CLI end-to-end
  fixture) but is inert on this reference.
- The score is dominated by **57 `WRONG_PITCH`** plus **69 `MISSED`**, not technique. The take plays
  a root/5th chug version of the riff while track 1's lead line holds melody notes and bends; the
  `|pitch error|` spread runs 0–35 semitones with 29 high and 28 low, so it is not a uniform detune
  (no tuning alert fired) and no band widening can absorb it. Reaching ~80% needs a tier-aware
  pitch rule (a matched note whose pitch error is inside a relaxed cents band counting as clean, or
  chord credit at 1-of-N), which is a deliberate precision change and was **not** made here.

### Pre-existing failures, not this change
7 `tests/test_coach.py` prompt-contract tests fail (`tab shape`, `two or three bottlenecks`,
piano-terminology ban, gauge/pocket wording in section 1, `prompt_names_only_fields_the_payload_actually_carries`,
four-heading contract). `core/coach.py` was rewritten outside this chat (mtime 22:23 vs
`core/coach.py.old` 22:01) and now says "ASCII tab snippet"/"tab lines" instead of "tab shape".
Proven unrelated: a copy of the tree in `/tmp/proof` with `core/coach.py.old` restored passes
`pytest -W error -k prompt` → 9 passed. No coach file was touched by this calibration.

### Assumptions
- Chord credit keys on `ReferenceNote.chord_group_id` (Stage 1/5 assign it when >1 note shares a
  beat); `EvaluatedEvent` carries no group id, so the lookup goes through `_refs_by_id`.
- Credit is group-scoped, not measure-scoped: two chords in one bar are judged separately, so a
  completed chord is credited while an abandoned one in the same bar still costs its misses.
- Per spec, `>= 2` landed notes forgives **all** remaining misses of that group. A 2-of-4 chord
  therefore reads fully played; tightening that to "hits outnumber misses" would need a new knob.
- Forgiveness applies only to technique flags on a `HIT`; `EARLY`/`LATE`/`WRONG_PITCH` still cost,
  so a relaxed take cannot score clean by being sloppy about placement or fretting.
- The engine module constants deliberately stay below the CLI tiers. A v2 live feed that names no
  tier grades tighter than `normal`; it should pass a tier explicitly to match a CLI run.

## Real-World Calibration Follow-up — Tier-Aware Chord Credit & Relaxed Octave Equivalence (2026-12-30)

Supersedes the "not reachable" caveat in the previous section with the two switches that
live `ai_good.wav` analysis actually pointed at: the Songsterr lead track stores power chords
as **201 two-note `root + 5th` groups** (no octave note in the tab), and `basic-pitch` frequently
reports **1-of-2** strings of a strum, plus occasional **octave-harmonic locks** on low E/A roots.

### Tuned constants (this change)
| Constant | Module | Before | After | Why |
| --- | --- | --- | --- | --- |
| `chord_partial_min_hits` | `core/evaluator.py` | fixed module constant `2` | constructor parameter defaulting to `CHORD_PARTIAL_MIN_HITS` (2), validated `>= 1` | Tier-aware: a 2-note group that lands one pitch is a transcription gap, not an abandoned chord |
| `OCTAVE_EQUIVALENCE_SEMITONES` | `core/evaluator.py` | (new) | `12` | Exact octave only — 11/13 semitones stay wrong notes |
| `allow_octave_equivalence` | `core/evaluator.py` | (new) | parameter, default `False` | `--strict` and `--normal` keep `WRONG_PITCH` on an octave voicing |
| `RELAXED_TIER` | `cli.py` | `165/260/85`, credit needs 2 | `165/260/85`, `chord_partial_min_hits=1`, `allow_octave_equivalence=True` | First-pass learners are not penalised for dry-DI gaps or octave tracking |
| `NORMAL_TIER` | `cli.py` | `95/180/50`, credit on | `95/180/50`, `chord_partial_min_hits=2`, `allow_octave_equivalence=False` | Everyday practice unchanged |
| `STRICT_TIER` | `cli.py` | `55/120/25`, nothing forgiven | `55/120/25`, `2`, `False` | Precision preserved; the new fields are stated explicitly so nothing inherits credit |

### 1. Engine (`core/evaluator.py`)
- `SessionEvaluator.__init__` gained `chord_partial_min_hits` and `allow_octave_equivalence`; both
  keep the old behaviour at their defaults, and `chord_partial_min_hits < 1` raises `ValueError`.
- `_forgiven_chord_misses()` now reads `self.chord_partial_min_hits` instead of the module constant.
- `_pitch_matches()` gained the octave rule (bend reference still explains any base-pitch difference;
  exact pitch still wins). It is the single pitch-match predicate, so the **chord tie-break** and the
  `WRONG_PITCH` verdict agree — an octave event beside a 2-note chord now lands on the octave member
  instead of being reported against the 5th string.
- `process_event` replaced `event.midi_note != ref.midi_note` with `not self._pitch_matches(...)`.
  `pitch_error_cents` still carries the full ±1200-cent deviation, so severity, drift, jitter and the
  focus bars keep showing the octave even though the verdict is a `HIT`.
- Untouched: timing bands, technique flags, `note_severity`, the worst-3 sweep, tuning alert, pocket,
  habits, snippets, and both earlier switches' defaults.

### 2. CLI (`cli.py`)
- `DifficultyTier` gained `chord_partial_min_hits` and `allow_octave_equivalence` (defaults 2 / `False`),
  threaded into `SessionEvaluator` by `_evaluate`.
- `--relaxed` help text now states the 1-string chord credit and octave acceptance; `--strict` states
  that an octave voicing costs accuracy.
- `--verbose` tier line adds `partial chords credited (needs N landed string(s))` and
  `octaves count as played` / `octaves scored as wrong pitch`. Quiet runs still print nothing.
- The pitch-pattern anchor search is unchanged (`_pattern_pitch_matches` has no octave rule), so
  alignment stays pitch-exact; tier forgiveness applies to verdicts, not to anchoring.

### 3. Coach prompt contract tests synced (`tests/test_coach.py`)
`core/coach.py` was rewritten outside the tier work (UK guitar coach wording). The 7 prompt-contract
assertions now match that text instead of the older phrasing, without weakening any ban:
- Raw verdict codes (`WRONG_PITCH`, `MISSED`, `EARLY`, `LATE`, `EXTRA_NOTE`, `UNDER_BENT`,
  `OVER_BENT`, `MISSING_PALM_MUTE`) are asserted **absent from both messages**; the ban is generic
  ("Never output internal verdict codes" / "Never write an internal code name"), so there is nothing
  for `qwen2.5:14b` to recite.
- Focus caps: system `2–3 items max` and `2–3 focus spots in ranked order`; user
  `Two or three items, never more than three` and `Two or THREE bars`.
- Wins: both messages quote the telemetry heading `Best bars, cleanest first` (previously
  "cleanest bars"), and both ban borrowing a worst bar as praise (`never borrow a bar`,
  `praise only bars`).
- Piano ban: each term appears exactly once and inside a sentence containing `never`. The prompt
  wraps, so the sentences are found in **whitespace-normalised** text (`" ".join(prompt.split())`)
  rather than by line, which is what made the old per-line check fail.
- Guitar methods: `silent fretting-hand shape transitions`, `muted-string picking sync`,
  `slow riff looping` (the old `muted-string picking-hand rhythm drills` wording is gone).
- Tab wording: system names the `ASCII tab snippet` and demands "reproduce those tab lines verbatim";
  the user skeleton says "reproduce its tab shape lines"; the invented-data ban is
  "never invent frets, strings, or bars not printed in the summary". `tab_snippets`/`tab shape` in
  the telemetry (`report_summary`) is unchanged.
- Heading contract: `no extra headings` replaces `no fifth heading`; the four
  `REQUIRED_SECTIONS` headings and the tempo ladder / tuning / habits / personal best wording are
  still asserted in both messages.

### Verification
- `pytest -W error` → **445 passed, 0 warnings** (schemas 38, tab_parser 42, di_transcriber 44,
  evaluator 160, coach/CLI 112, fallback_pipeline 49). This is the first green full suite since the
  coach rewrite.
- `pyflakes cli.py core/evaluator.py core/coach.py tests/test_evaluator.py tests/test_coach.py` clean.
- New evaluator tests: one landed string of a 2-note chord is credited at `min_hits=1` (overall and
  per-measure 100%) while `min_hits=2` scores the same strum 50%; `chord_partial_min_hits=0` raises;
  an octave above and below the root is `HIT` only when enabled and always records
  `pitch_error_cents = ±1200`; 11/13 semitones stay `WRONG_PITCH`; the octave rule decides a chord
  tie-break (lands on the octave member, not the 5th); a forgiven octave still lands in
  `worst_measures` with severity > 0 and never in `best_measures`; defaults keep every existing
  verdict.
- New CLI tests: `--relaxed` accepts an octave voicing end-to-end (100%) while `normal` and
  `--strict` read `WRONG_PITCH` (66.7%) with the 1200-cent deviation still recorded; the verbose
  tier line prints the new credit/octave wording for both tiers.
- Updated: tier table test asserts the 8-field tuples plus monotonic forgiveness across tiers
  (`relaxed` min_hits `1` ≤ `normal`/`strict` `2`); the seven prompt-contract tests above.

### Live measurement — `ai_good.wav` (track 1, measures 3–29 after the tail trim, 234 reference notes, 199 events)
| Setting | Clean score | HIT | WRONG_PITCH | MISSED | EXTRA | Chord misses forgiven | Pocket | Fret | Rhythm | Pattern matches |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| old `relaxed` (120/200/50, nothing) | 27.8% | 70 | 59 | 78 | 42 | 0 | 133.4 ms | 58.3% | 75.0% | 111 |
| bands widened (165/260/85) | 32.9% | 83 | 57 | 69 | 34 | 0 | 156.4 ms | 61.2% | 80.6% | 128 |
| + technique + credit(2) | 35.5% | 83 | 57 | 69 | 34 | 0 | 156.4 ms | 61.2% | 80.6% | 128 |
| + `min_hits=1` | 35.8% | 83 | 57 | 69 | 34 | 2 | 156.4 ms | 61.2% | 80.6% | 128 |
| **new `RELAXED_TIER`** | **36.6%** | 85 | 53 | 69 | 34 | 2 | 156.4 ms | 63.6% | 80.6% | 128 |
| `NORMAL_TIER` (unchanged from prior step) | 21.4% | 55 | 55 | 83 | 47 | 0 | 121.8 ms | 59.6% | 66.2% | 107 |
| `STRICT_TIER` (identical to before) | 15.4% | 38 | 46 | 117 | 82 | 0 | 87.9 ms | 57.3% | 51.3% | 73 |

`--strict` and `--normal` are byte-identical to the previous calibration, so precision is preserved.
The 201 two-note groups are real, but on this take **only 2 of them land a `HIT`**: most groups'
single transcribed pitch lands on a different fret and is judged `WRONG_PITCH` (53 verdicts), so the
1-string credit can fire only after that note is a hit. The octave rule converted exactly **2**
verdicts — the `|pitch error|` histogram shows only 2 notes at exactly ±12 semitones; the rest sit at
0, 1, 2, 4, 5, 7, 8 and 10 semitones (a fret/string choice, spread 29 high / 28 low, so it is not a
detune and no tuning alert fires).

Clean score on `--relaxed` therefore moved **27.8% → 36.6%**, not to ~80%. The remaining penalty is
53 `WRONG_PITCH` + 69 `MISSED` + 34 `EXTRA_NOTE` against 234 reference notes: the take plays a
root/5th chug version of the riff while track 1's lead line holds melody notes and bends. Closing
that gap needs either a fret-distance pitch tolerance at `relaxed` or scoring against the rhythm
track the player actually followed — both are precision changes beyond this brief and were not made.

### Assumptions
- `chord_partial_min_hits` is validated only as `>= 1`; a value above a group's size simply never
  credits that group, which is the correct degradation.
- Octave equivalence is **exact** (`== 12` semitones, either direction) and applies to non-bend
  references; a bend reference already explains any base-pitch difference and is judged on magnitude.
- An octave-equivalent `HIT` counts as pitch-correct in `fret_accuracy_pct` (right pitch class, wrong
  voicing) while still charging severity from the 1200-cent deviation, so it cannot become a "win".
- Credit remains group-scoped: `min_hits=1` forgives the other strings of a chord that landed one
  note, but a bar holding notes outside a chord group is graded in full.

## v1.6 — Section-Level Rollups, Exact Note/Beat Callouts & Multi-Note Tab Pointers (2026-12-30)

Turns bar-level data into advice a player can act on as *music*: which section to loop,
which boundary transition to drill, and exactly which fret/string/beat in a focus bar broke.

Invariants kept: `core/` still imports no UI/transport library (`schemas.py` → `typing`/`pydantic`,
`evaluator.py` → `bisect`/`math`/`typing`/`core.schemas`, `coach.py` → `json`/`typing`/`httpx`/`core.schemas`,
verified by AST, and no `print()`/`input()` call node); `SessionEvaluator` is still strictly causal; every
model still carries `extra="forbid"`; and every new field is defaulted, so all 445 pre-existing
`DiffReport(...)`/`MeasureSummary(...)`/`ReferenceNote(...)` instantiations and their assertions stay valid.
`core/di_transcriber.py`, `core/fallback_pipeline.py`, `core/tab_parser.py` and `cli.py` were not touched.

### 1. Schema (`core/schemas.py`)
- `SectionSummary(BaseModel)` with `extra="forbid"`: `section_name: str`, `start_measure`/`end_measure`
  (`ge=1`), `fret_accuracy_pct`/`rhythm_accuracy_pct` (default `100.0`, `0..100`), `mean_severity`
  (`ge=0.0`, default `0.0`), and `trouble_pattern: Literal["CLEAN","TRANSITION_SNAG","WHOLE_SECTION"] = "CLEAN"`.
- `MeasureSummary.focus_callout: Optional[str] = None` — plain-English naming of the exact note, chord
  or phrase that went wrong and the beat position inside the bar.
- `DiffReport.section_summaries: list[SectionSummary] = Field(default_factory=list)`, added after
  `tab_snippets`, so a hand-built v1/v1.5 report still validates.
- `tests/test_schemas.py`: `SUMMARY_PAYLOAD` gained `focus_callout`, `REPORT_PAYLOAD` gained
  `section_summaries` (the exact-field-set contract test) plus `focus_callout: None` on the best-bar
  entry, `SectionSummary` joined `ALL_MODELS` (round-trip + field names), defaults, Literal enforcement
  and constraint/extra-field cases were added, and `test_v16_fields_default_on_a_v15_instantiation`
  proves a v1.5-era report builds with no new arguments.

### 2. Evaluator (`core/evaluator.py`)
- **Contiguous section rollups** (`_section_summaries`): bars sharing a `section_name` and running
  consecutively form one section, clean or not, because the name is the practice unit the player already
  knows. Unnamed bars are rolled up **only when they struggle**, and named by their range
  (`"Bars 14–16"`, or `"Bar 14"` for one bar); an unnamed stretch that went well is not listed, so the
  overview never buries the sections that need work. A name change or a measure gap starts a new rollup.
  The gauges and `mean_severity` are means over the bars in the section, and rollups are in song order.
- **Pattern classification**: `CLEAN` when no bar exceeds `SECTION_TROUBLE_SEVERITY`; `TRANSITION_SNAG`
  when the section spans `>= SECTION_SNAG_MIN_BARS` bars, every middle bar sits at or below
  `BEST_WIN_MAX_SEVERITY`, and the struggling bars are only the first and/or last; otherwise
  `WHOLE_SECTION`. Two-bar sections are never a snag — with no middle to compare, a boundary failure is
  indistinguishable from a bad riff, so they read as whole-section trouble (the honest advice).
- **Exact note/chord/phrase callout** (`SessionEvaluator._describe_measure_trouble`, feeding
  `MeasureSummary.focus_callout` on each `worst_measures` entry via `model_copy`, so shared summary
  objects stay untouched and `generate_report()` stays idempotent): trouble verdicts (`severity > 0`)
  are mapped back through `ref_event_id` to `ReferenceNote`, then described as
  *shape → beat → what happened*:
  - single note: `the 5th-fret D on the A string` / `the open E on the E string` /
    `the 7th-fret bend on the A string`;
  - chord: root fret + chord name + every string, `the 3rd-fret G5 power chord on the E/A/D strings`,
    and a partially played shape reads `dropped the octave string` (a member one octave above the root)
    or `dropped the D string`, with a wholly missed shape reading `the chord never landed`;
  - phrase: `>= PHRASE_MIN_NOTES` troubled notes on one string in consecutive beat slots become
    `the descending 5-4-3 run on the D string` (or `ascending`, or a `repeating 0-0-0 chug`);
  - beat position from within-measure `tick` at 960 PPQ: `tick 0` → `on beat 1`, `480` → `on the 'and' of
    beat 1`, `240`/`720` → the `'e'`/`'a'`, off-grid ticks (tuplets) → `partway through beat N`, and a
    phrase spanning beats → `across beats 1–2`;
  - what happened stays guitar-English: `rushed the entry by 120.0 ms`, `dragged by 120.0 ms`,
    `stopped about 2 frets flat`, `undershot the bend by 350.0 cents`, `rang open with no palm mute`,
    `1 note never played`; anything left over is counted (`(+2 more notes off in this bar)`).
  - `None` when the bar holds no trouble or only `EXTRA_NOTE` verdicts (they carry no reference), so no
    fret or beat is ever invented.
- **Multi-note `^` span** (`render_measure_tab_snippet(..., trouble_notes=)`): the pointer now marks a
  set of columns. One troubled slot still draws a single `^` at the fret label (unchanged for every
  existing assertion and caller); several slots draw one contiguous span (`^^^^^`) from the first
  troubled slot to the last, so a rushed run reads as one shape rather than one unlucky note. Slot
  width still grows to fit long labels, so the span stays aligned. `_trouble_span` only joins notes
  above `SPAN_MIN_SEVERITY` (the sweep's tightest tolerance), keeping a note inside the clean band out
  of the span, and always includes the primary trouble note so a bar is never left without a pointer.

### 3. Coach telemetry & prompts (`core/coach.py`)
- `report_summary()` adds a `Song sections overview:` block (omitted entirely when `section_summaries`
  is empty) after `Cross-bar habits:` and before the win/focus blocks:
  `- Verse 1 (bars 13–20): fretted 45.0%, pulse 30.0%, trouble 62.0 — whole-section trouble — loop this
  section slowly`. `SECTION_PATTERN_PLAIN_ENGLISH` translates all three patterns, so no enum code reaches
  the model, and header line positions 0–5 are unchanged.
- Each focus bar prints `went wrong: <callout>` immediately above its `tab shape (...)` line, so the exact
  note, fret, string and beat sit right next to the ASCII shape.
- `SYSTEM_PROMPT` gained two bullets: one reading the sections overview (clean section → no drilling;
  boundary snag → practise just the join into or out of it; whole-section trouble → loop the named
  section, e.g. `"Loop Verse 1 (bars 13–20)"`), and one naming the `went wrong:` line and explaining that
  a spanning `^` means several beat slots failed and must be reproduced verbatim.
- `USER_PROMPT_TEMPLATE`: Section 3 now demands quoting the exact note, fret, string and beat position
  from the `went wrong:` line alongside the tab shape lines (including a spanning `^`); Section 4 builds
  the game around the section the overview flags. The four headings, the tier/window rules, both gauge
  figures, the tempo-ladder verbatim quote, the bans on codes/event ids/JSON field names/invented bars,
  and the piano-terminology ban (each term still appears exactly once, inside a `never` sentence) are
  unchanged.

### Tuned constants (this stage)
| Constant | Module | Before | After | Why |
| --- | --- | --- | --- | --- |
| `PPQ` | `core/evaluator.py` | (implicit literal 960) | `960` | Beat maths derives from within-measure ticks, named so the callout and tests agree with Stage 1/5 |
| `SECTION_TROUBLE_SEVERITY` | `core/evaluator.py` | (new) | `35.0` | A bar above this is "struggling"; deliberately above `BEST_WIN_MAX_SEVERITY` (30.0) so a middling bar can sit in a section's middle without making a snag |
| `SECTION_SNAG_MIN_BARS` | `core/evaluator.py` | (new) | `3` | A 2-bar section cannot distinguish a boundary failure from a bad riff |
| `SPAN_MIN_SEVERITY` | `core/evaluator.py` | (new) | `SEVERITY_TOLERANCE_MIN` (5.0) | Notes inside the clean band must not stretch the pointer across the bar |
| `PHRASE_MIN_NOTES` | `core/evaluator.py` | (new) | `3` | Below this a run of trouble is still one note, not a phrase |
| `SECTION_PATTERN_PLAIN_ENGLISH` | `core/coach.py` | (new) | 3 phrases | Keeps `CLEAN`/`TRANSITION_SNAG`/`WHOLE_SECTION` out of the prompt |

### Verification
- `pytest -W error` → **507 passed, 0 warnings**. Per module: schemas 57, tab_parser 42,
  di_transcriber 44, evaluator 195, coach/CLI 120, fallback_pipeline 49 (was 445 before this stage).
- `pyflakes cli.py core/schemas.py core/evaluator.py core/coach.py tests/test_schemas.py
  tests/test_evaluator.py tests/test_coach.py` clean.
- AST isolation re-checked: `schemas.py` → `__future__`/`pydantic`/`typing`; `evaluator.py` →
  `__future__`/`bisect`/`math`/`typing`/`core.schemas`; `coach.py` → `__future__`/`core.schemas`/
  `httpx`/`json`/`typing`; no `typer`/`rich`/`argparse`/`fastapi`/`websockets`/`sounddevice` import and
  no `print()`/`input()` call node.
- New evaluator tests (`TestSectionRollups`): named sections in song order with `CLEAN` vs
  `WHOLE_SECTION`, a clean section keeping 100% gauges, first-bar-only and last-bar-only snags, the
  2-bar section that must not read as a snag, middle trouble reading as whole-section, unnamed struggling
  bars falling back to `Bars 4–6`, a single unnamed trouble bar as `Bar 2`, a clean unnamed stretch
  producing no rollup, a name change or measure gap splitting rollups, never-played bars as
  whole-section trouble, an empty session producing `[]`, and `generate_report()` idempotence.
- New evaluator tests (`TestNoteBeatCallouts`): fret/string/pitch + beat phrasing, the `'and'` of a beat,
  beat 4, open-string wording, bend shape plus its cent shortfall, the power-chord shape naming the
  dropped octave string, a wholly missed chord, descending/ascending run callouts with a beat span, a
  partly missed run naming the notes never played, cents translated into frets, `EXTRA_NOTE` verdicts
  producing no callout, a clean take producing none, and a JSON round-trip of both new fields.
- New evaluator tests (`TestMultiNoteTabSpan`): one caret for one slot (existing behaviour), a contiguous
  span for consecutive slots reaching the last troubled fret label, a span limited to the troubled
  columns, a report-level span for a rushed run, one caret when a lone note is bad in an otherwise clean
  bar, sub-threshold notes excluded from the span, and the 960 PPQ beat grid (`0/480/960/1920/2880`,
  `'e'`/`'a'`, off-grid `partway through`, and `across beats 1–2`).
- New coach tests: sections overview content for all three patterns plus the unnamed bar range, no
  pattern code ever printed, the block omitted with no rollups, the `went wrong:` line sitting directly
  above the tab shape line, the old layout preserved when a report carries no callout, both prompts using
  the overview (looping `Verse 1 (bars 13–20)` vs drilling the boundary), both quoting the exact note,
  fret, string and beat in Section 3 and explaining the spanning `^`, and a mock-transport payload check
  that the user message carries the overview and callout with no field name, no brace, no enum code, no
  event id and no decimal beyond one fraction digit.
- Real-file probe (read-only, `/home/ben/Downloads/Black_Sabbath_-_Iron_Man.gp`, track 1, bars 1–24,
  simulated rough take): rollups came out as `Intro (bars 3–10)`, `Pre-Verse (bars 11–12)`,
  `Verse 1 (bars 13–16)`, `Pre-Verse (bars 17–18)`, `Verse 2 (bars 19–22)`, `Bridge (bars 23–24)` with
  per-section fret/pulse/trouble figures, and focus callouts read e.g.
  `the descending 5-4-5-4 run on the D string, across beats 1–2 — 1 note never played, 5 fretted wrong`
  and `the repeating 0-0-0 chug on the E string, across beats 1–3 — 1 note never played, ...`. The intro
  bend bar rendered a three-column span (`   ^^^^^^^^^^^^^^^`) under the `0b2.5`/`0b0.5` slots.
- No live Ollama call was made (the Stage 4 socket guard is still active); prompt text and telemetry
  shape are proven against the mock transport.

### Assumptions & judgement calls
- Unnamed bars are rolled up only when struggling. The brief's fallback name is
  `"Bars {start}–{end}"`, which invites a range even for clean bars; listing every unnamed stretch would
  flood the overview with sections that need nothing, so a clean unnamed stretch reports no line while
  named sections still report `CLEAN`.
- `TRANSITION_SNAG` needs a clean *middle* (`<= BEST_WIN_MAX_SEVERITY`) and struggling ends (`> 35.0`);
  a middle bar between 30 and 35 is neither a win nor trouble, so it makes the section
  whole-section trouble rather than claiming a snag it cannot support.
- Pitch names in callouts are letter-only (`D`, not `D5`) because the fret and string already pin the
  octave; a power chord is named `root + 5` (`G5`), which is how guitarists name the shape.
- Chord and phrase callouts use the *shape*, not per-note lists, matching Stage 3's integration note that
  one strum legitimately produces several verdicts.
- `focus_callout` is attached only to `worst_measures` entries, via `model_copy`; `best_measures` keep
  `None`, and `report_json()` still serialises the whole report for diagnostics.
- `tab_snippets` keys remain the focus-bar measure numbers, so a v2 UI can render the spanned pointer
  directly under each focus bar without re-deriving frets.

### Strict Verification & Audit Pass (2026-12-30)
- `pytest -W error` → **511 passed, 0 warnings**. Per module: schemas 57, tab_parser 42,
  di_transcriber 44, evaluator 198, coach/CLI 120, fallback_pipeline 49.
  `pyflakes core/schemas.py core/evaluator.py core/coach.py cli.py tests/test_schemas.py
  tests/test_evaluator.py tests/test_coach.py` clean.
- Network guard probed directly (throwaway in-suite test, then deleted): `socket.create_connection`
  raises `tests must not make live network calls`, so no Ollama request happens.
- AST isolation re-checked on every `core/*.py`: no `typer`/`rich`/`argparse`/`fastapi`/`websockets`/
  `sounddevice` import and no `print()`/`input()` call node (`coach.py`'s `httpx` stays the only client).
- Causality re-probed: one `process_event` consumes only the nearest reference inside `±hit_window_ms`
  (later notes stay unmatched), and per-event streaming (`process_event` + `flush_missed_until` each tick)
  produces a `DiffReport` equal to the batch run including `section_summaries`, `focus_callout` and the
  spanned `tab_snippets`, so a v2 live feed needs no change.
- Backwards compatibility probed by construction: a minimal `SectionSummary(section_name=…, start_measure=14,
  end_measure=16)` reads `100.0 / 100.0 / 0.0 / "CLEAN"`, a minimal `MeasureSummary` reads
  `focus_callout=None`, and a v1-era `DiffReport` reads `section_summaries=[]`.
- Pattern probes on a 4-bar named section: trouble on the first bar → `TRANSITION_SNAG`; on the last →
  `TRANSITION_SNAG`; on both ends → `TRANSITION_SNAG`; on a middle bar → `WHOLE_SECTION`; on every bar →
  `WHOLE_SECTION`; a 2-bar section with only its first bar bad → `WHOLE_SECTION` (no middle to compare).
  Unnamed struggling bars group as `Bars X–Y`, a lone unnamed trouble bar as `Bar X`, and a clean unnamed
  stretch produces no rollup.
- Callout probes: single note (`the 5th-fret D on the A string, on beat 2 — dragged by 120.0 ms`), open
  string, bend + cent shortfall, power chord naming the dropped octave, wholly missed chord, descending and
  ascending runs with `across beats 1–2`, cents translated into frets, and `EXTRA_NOTE`-only bars producing
  no callout. Beat wording verified against the 960 PPQ grid (`beat 1`, `'and'`, `'e'`, `'a'`,
  `partway through beat 1`).
- Span alignment probes with widened slots: a bar holding `-24`, `-0b1.5` and `-[0]` keeps every row the
  same width (23), the span lands on the first and last fret labels (`3..17`) and never runs past the row
  width; with a `24b1.5` label widening slots to 7 the span still lands on both labels; a single troubled
  slot still draws exactly one `^` on its label.
- Telemetry leak sweep on a report carrying every v1.6 field: the user message contains no verdict code, no
  section pattern code, no `ref-…` id, no field name (`section_summaries`, `focus_callout`,
  `trouble_pattern`, `start_measure`, `section_name`, `tick`, `midi_note`, `chord_group_id`), no brace and
  no decimal beyond one fraction digit.

### Fix landed in this audit — placeholder fingering from Stage 5 audio references
- **Symptom:** `--from-audio` references store `string=1, fret=0` on every note (Stage 5 integration note:
  audio MIDI carries no fingering), so `_describe_measure_trouble` emitted
  `the open A on the e string, on beat 1 — never played` — an invented fret/string claim in prose, which the
  prompt forbids.
- **`_has_fingering(bar_notes)`** (new): the placeholder signature is *every* note in the bar at
  `string == 1` **and** `fret == 0`. A genuine riff built entirely of open strings spans more than one
  string, so it keeps its shape wording.
- With no fingering: single notes read `the A, on beat 1`, runs read
  `the descending A-G#-G run, across beats 1–2`, wrong-pitch detail reads
  `2 played at the wrong pitch`, and `_chord_callout` returns `None` rather than naming a shape that the
  reference never stored. Beat positions still come from `tick`, which Stage 5 does populate.
- Regression tests: `TestAudioReferencePlaceholderFingering` (pitch+beat only, pitch-named run, no chord
  shape claimed, genuine open-string riff keeps `on the E string`).

## v1.7 — Post-Pass `MISSED` + `EXTRA_NOTE` Rescue Pairing, Rigid Phrase-Shift Rescue, Power-Chord 5th Rescue & Extra-Note Classification (2026-12-30)

Stops one physical event being punished twice. A riff entered late, or a dry-DI power
chord where `basic-pitch` tracked only the 5th, leaves the same strum scored as a note
never played **and** a note the tab does not contain. The causal matcher cannot see that
coming, so the repair runs once, after the session closes.

Invariants kept: `core/` still imports no UI/transport library (`evaluator.py` →
`__future__`/`bisect`/`math`/`typing`/`core.schemas`, `coach.py` → `__future__`/`core.schemas`/
`httpx`/`json`/`typing`, AST-verified, no `print()`/`input()` node); `process_event` stays
strictly causal (the rescue reads nothing above the closed session); **no schema change** —
`extra="forbid"` models are untouched, so all 511 pre-existing instantiations and assertions
still pass; progressive worst-3, severity, pocket, tuning alert, section rollups, focus
callouts and tab spans are unchanged. `core/schemas.py`, `core/tab_parser.py`,
`core/di_transcriber.py`, `core/fallback_pipeline.py` and `cli.py` were not touched.

### 1. Rescue pairing inside `generate_report()` (`core/evaluator.py`)
Runs immediately after the terminal `_flush_older_than(math.inf)` and before
`MeasureSummary`/`DiffReport` metrics are computed. `generate_report()` stays idempotent:
a rescued pair is no longer `MISSED`/`EXTRA_NOTE`, so a second call reproduces the first.

- **Student note behind each verdict.** `EvaluatedEvent` carries no pitch or onset, so the
  rescue and the extra-note classification read a private parallel log
  `self._verdict_sources: list[Optional[tuple[float, StudentEvent]]]` (song time + the
  `StudentEvent`, `None` for a flushed miss). No schema field was added, and the log is
  rebuilt alongside `self._evaluated` when pairs are converted.
- **Pass A — rigid phrase shift (`±600.0 ms`).** Contiguous leftover extras within
  `350.0 ms` form a candidate student phrase (`>= 2` notes). The block is slid against
  nearby flushed misses at candidate offsets `student_onset_ms - ref_scaled_start_ms`;
  each slot must hold `self._pitch_matches(student_midi, ref)` and stay within `60.0 ms`
  of its reference slot, consumed one-to-one. The offset locking the most matches wins,
  ties broken on the smallest mean timing error. Matched pairs become one `EARLY`
  (`timing_error_ms < 0`) or `LATE` (`> 0`) verdict with the real `timing_error_ms` and
  `pitch_error_cents`; the extra is dropped, so the run is judged once.
- **Pass B — single note (`±500.0 ms`).** Remaining extras/misses pair nearest-first,
  one-to-one, where `self._pitch_matches` is True (same pitch, or an octave when
  `allow_octave_equivalence` is on), becoming one `EARLY`/`LATE` verdict. Bend references
  keep their `UNDER_BENT`/`OVER_BENT` judgement and reference palm mutes keep
  `MISSING_PALM_MUTE`, exactly as `process_event` would have judged them; status never
  becomes `WRONG_PITCH` because pitch was the pairing precondition.
- **Pass B — power-chord 5th rescue (`+7` semitones).** A `MISSED` note with
  `ref.chord_group_id is not None` whose only surviving pitch is `ref.midi_note + 7`
  rescues that chord entry as `HIT`/`EARLY`/`LATE` on the reference note itself, with
  `pitch_error_cents = 0.0` when `allow_octave_equivalence` or `chord_partial_credit` is
  enabled and `+700.0` cents otherwise (so severity keeps showing the 5th was fretted a
  whole interval away). A 5th already landed on another member of the same shape is a
  genuine stray, not the chord's own 5th, and is left alone — the guard tracks student
  pitches per group and is updated as earlier rescues land.
- **Pass C — classifying surviving extras (`_classify_extra_notes`).** An extra repeating
  the exact `midi_note` within `160.0 ms` of a note already judged in that bar is a
  **double pick / vibrato re-trigger**; everything else (open strings in `tuning_midi`,
  stray frets, lift noise) is **unmuted string bleed**. `_detected_habits` now reports
  them as two habits instead of one lumped line, each needing `>= 2` bars as before.

### Tuned constants (this stage)
| Constant | Module | Before | After | Why |
| --- | --- | --- | --- | --- |
| `PHRASE_SHIFT_RESCUE_WINDOW_MS` | `core/evaluator.py` | (new) | `600.0` | Reaches past the causal match window; a whole riff entry shifted by up to ~1 bar |
| `PHRASE_CLUSTER_GAP_MS` | `core/evaluator.py` | (new) | `350.0` | Groups extras into one phrase without dragging an unmuted open string in |
| `PHRASE_MIN_RESCUE_NOTES` | `core/evaluator.py` | (new) | `2` | One note hundreds of ms out is a stray; several moving together is a late entry |
| `PHRASE_RELATIVE_SPACING_MS` | `core/evaluator.py` | (new) | `60.0` | Covers the ~11.6 ms contour grid plus uneven picking, tight enough to reject a different shape |
| `SINGLE_NOTE_RESCUE_WINDOW_MS` | `core/evaluator.py` | (new) | `500.0` | Reach for a lone late/early note; beyond it the miss and the extra are real |
| `CHORD_FIFTH_RESCUE_SEMITONES` | `core/evaluator.py` | (new) | `7` | The interval `basic-pitch` keeps on a dry DI chug when it loses the root |
| `CHORD_FIFTH_PITCH_ERROR_CENTS` | `core/evaluator.py` | (new) | `700.0` | Keeps the 5th visible in severity when the tier grants no chord/octave credit |
| `RETRIGGER_WINDOW_MS` | `core/evaluator.py` | (new) | `160.0` | Same-pitch repeat inside a note's own sustain is a re-strike, not bleed |

### 2. Coach prompt & telemetry sync (`core/coach.py`)
- `SYSTEM_PROMPT` gained a diagnosis bullet: **`Double-struck notes or vibrato
  re-triggers`** → steady picking control (one clean down-up stroke per note, no re-hit
  inside the note's own sustain, wrist-driven rather than finger-flicking) and a
  narrower, relaxed vibrato width, explicitly *not* answered with open-string muting.
- The bleed bullet is now named exactly as the telemetry prints it, **`Unmuted string
  bleed`**, and keeps palm damping plus fretting-hand index-finger muting; it mentions no
  vibrato, so the two habits cannot be confused.
- Both messages added `double-struck note or vibrato re-trigger` to the plain-language
  vocabulary, and `USER_PROMPT_TEMPLATE` Section 2 states which hand each habit belongs to.
- Contract rules untouched: four `##` headings starting on line 1, bans on internal verdict
  codes, reference event ids, JSON field names, invented bars/frets, and piano terminology
  (each term still appears exactly once, inside a `never` sentence). The new wording is on
  single lines so the contiguous phrase assertions match across wraps.

### Verification
- `pytest -W error` → **536 passed, 0 warnings**. Per module: schemas 57, tab_parser 42,
  di_transcriber 44, evaluator 222, coach/CLI 122, fallback_pipeline 49 (was 511).
- `pyflakes core/evaluator.py core/coach.py tests/test_evaluator.py tests/test_coach.py cli.py` clean.
- AST isolation re-checked on every `core/*.py`; no schema file was modified, so the
  `extra="forbid"` contract and the v1/v1.5/v1.6 field defaults are byte-identical.
- Causality re-probed: a live feed (`process_event` + `flush_missed_until` each tick) yields
  a `DiffReport` equal to the batch run and the same four `LATE` verdicts, so the rescue is
  a terminal pass, not lookahead.
- New evaluator tests (`TestPostPassRescuePairing`): a 4-note 16th run entered `320 ms` late
  streams as `EXTRA_NOTE` × 4 and becomes 4 `LATE` verdicts at `320.0 ms` with `pitch_error_cents
  = 0`, zero misses and zero extras left, and no habit line; the same run entered `320 ms` early
  becomes 4 `EARLY`; a phrase shifted past `600 ms` is left as `MISSED` + `EXTRA_NOTE`; a lone
  extra is not a phrase; a run of different pitches cannot claim one offset; a single note at
  `400 ms` is rescued while `520 ms` is not; an equidistant extra pairs with exactly one miss
  (reference order breaks the tie); an octave is rescued only with `allow_octave_equivalence`
  and still records `±1200` cents; a chord root is rescued onto its transcribed 5th (`LATE`,
  `700.0` cents by default, `0.0` with chord credit or octave equivalence); a 5th already landed
  on the shape is not rescued; a note outside a chord group is never rescued; `generate_report()`
  stays idempotent and both new verdicts survive the JSON round-trip.
- New evaluator tests (`TestExtraNoteClassification`): a same-pitch repeat within `160 ms` in
  two bars reads `Double-struck notes or vibrato re-triggers — 2 extra triggers across 2 bars`
  with no bleed line; different-pitch extras read `Unmuted string bleed — 2 extra notes the tab
  does not contain, across 2 bars`; both appear separately; a repeat past `160 ms` is bleed; a
  same-bar-only repeat produces no habit; a rescued phrase produces no extra-note habit.
- New coach tests: both messages name the re-trigger habit with steady picking control and a
  narrower vibrato width, the system bullet forbids answering it with muting, the bleed bullet
  keeps palm damping and index-finger muting and never mentions vibrato, no verdict code/event
  id/JSON field name appears, and the telemetry prints both habit lines distinctly with no brace
  in the user message.
- Simulated 4-bar rough take (2-note `root + 5th` chord groups, each strum dragged by 180 ms and
  re-struck 70 ms later, plus an open-string bleed): verdicts came out
  `HIT 4 / LATE 4 / MISSED 4 / EXTRA_NOTE 8` — the strum is judged once against the chord's own
  5th, the root stays an honest miss, and the habits read `Double-struck notes or vibrato
  re-triggers — 4 extra triggers across 4 bars`, `Unmuted string bleed — 4 extra notes the tab
  does not contain, across 4 bars`, `Dragging behind the beat — 4 notes late across 4 bars`.
- No live Ollama call was made (the Stage 4 socket guard is still active); prompt text and
  telemetry shape are proven against the mock transport.

### Assumptions & judgement calls
- The rescue is **terminal-only**, so streaming verdicts (`process_event`,
  `flush_missed_until`) are unchanged and a v2 live feed can still show the causal pass;
  the repaired numbers appear in the report the coach reads.
- Pitch matching is the pairing precondition everywhere, so a rescued verdict is never
  `WRONG_PITCH`; the deviation it carries stays in `pitch_error_cents`, which keeps severity,
  drift, jitter and the focus bars honest.
- **Deviation:** the power-chord 5th rescue is bounded by
  `max(hit_window_ms, SINGLE_NOTE_RESCUE_WINDOW_MS)` rather than `hit_window_ms` alone. The
  causal matcher can only leave a chord member `MISSED` once its 5th arrived *past*
  `hit_window_ms` — anything inside it was already matched (as `WRONG_PITCH`) during streaming —
  so a bare `±hit_window_ms` bound would never fire. The session window is honoured as the
  minimum reach and the single-note rescue window as the ceiling.
- Rescue order is phrase → single note → chord 5th, so the tightest evidence wins: a run that
  shifted together is repaired before its individual notes, and a 5th only rescues what the
  pitch rules could not already pair.
- Rescued verdicts take the `MISSED` verdict's position in the emission order and keep the
  student note's own song time, so per-measure grouping, chord buckets and tab pointers stay
  consistent with the reference timeline.
- `MISSING_PALM_MUTE` and bend flags still apply to rescued notes (they are real student
  events), so forgiveness tiers behave the same as for a normally matched note.
- Habits stay capped at `HABIT_LIMIT` and ordered by count then bar count; the two extra-note
  habits compete for slots with the existing five rather than replacing them.

### Strict Verification & Audit Pass (2026-12-30)
- `pytest -W error` → **536 passed, 0 warnings**. Per module: schemas 57, tab_parser 42,
  di_transcriber 44, evaluator 222, coach/CLI 122, fallback_pipeline 49.
  `pyflakes core/evaluator.py core/coach.py tests/test_evaluator.py tests/test_coach.py cli.py` clean.
- Live network probed with a counting wrapper over the Stage 4 socket guard: **0 socket attempts**
  in the whole suite (throwaway plugin, deleted after the run), so no Ollama request happens.
- AST isolation re-checked on every `core/*.py`: `evaluator.py` → `__future__`/`bisect`/`math`/
  `typing`/`core.schemas`; `coach.py` → `__future__`/`core.schemas`/`httpx`/`json`/`typing`;
  `schemas.py` → `__future__`/`pydantic`/`typing`. No `typer`/`rich`/`argparse`/`fastapi`/
  `websockets`/`sounddevice` import and no `print()`/`input()` call node anywhere in `core/`.
- Causality probed directly: feeding the late-phrase take streams 4 `EXTRA_NOTE`s and a
  `flush_missed_until(2100)` alone yields `EXTRA_NOTE` × 4 + `MISSED` × 4 — the rescue changes
  nothing until `generate_report()` turns them into 4 `LATE` at `320.0 ms`. A truncated stream
  (first 3 events) produces verdicts identical to the first 3 of the full stream, so
  `process_event` never depends on later events. `generate_report()` called twice is equal
  (`DiffReport.__eq__`) and the verdict count stays put; `self._evaluated` and
  `self._verdict_sources` stay index-aligned after every conversion.
- Accuracy non-inflation probed: rescued pairs are structurally *outside* `hit_window_ms`
  (a flushed note is only provably missed once song time passes `ref + hit_window`, and the
  causal matcher rejects anything inside it), so every rescued verdict lands past the clean
  band and none becomes `HIT`. Probes confirm `HIT` counts identical with the rescue disabled,
  `overall_accuracy_pct` identical, `rhythm_accuracy_pct` dropping rather than rising, and
  `fret_accuracy_pct` rising because the rescued note is now a real judged pitch-correct note
  instead of an unmeasured extra.
- Stray/cross-bar probes: an extra at `520 ms` from a same-pitch miss stays `MISSED` +
  `EXTRA_NOTE` across bars; a `+7` semitone extra against a melody note with
  `chord_group_id=None` is never rescued; a 5th already landed on another member of the same
  chord shape is left as a stray; a phrase shifted past `600 ms` is untouched.
- Telemetry leak sweep on a rescued report: the summary carries no verdict code, no `ref-…`
  id, no JSON field name, no brace, no section pattern code, and no decimal beyond one
  fraction digit; rescued notes appear as plain `dragging by N ms` lines and the two extra-note
  habits as separate lines.
- All `tests/test_coach.py` prompt-contract tests pass (16 prompt/heading/vocabulary/piano/gauge
  tests, plus the full 122-test coach+CLI suite): four headings from line 1, bans on codes/event
  ids/field names/invented bars, piano terms once each inside a `never` sentence, both gauge
  figures and the clean-win/no-borrowed-praise rules intact.

### Live measurement — `ai_good.wav` (BOSS ME-80 dry DI, `Black_Sabbath_-_Iron_Man.gp` track 1,
pitch-pattern anchor, automatic tail trim → 24 bars graded, 1103 reference notes, 199 events)
Verdict counters with the rescue pass disabled vs enabled:

| Tier | HIT | WRONG_PITCH | EARLY | LATE | MISSED | EXTRA | accuracy | fret | pulse | pocket | drift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `strict` off | 37 | 45 | 17 | 12 | 102 | 88 | 16.4% | 55.9% | 53.2% | 87.9 ms | −18.8 ms |
| `strict` on | 37 | 45 | 44 | 30 | 57 | 43 | 16.4% | 66.0% | 37.8% | 195.0 ms | −35.1 ms |
| `normal` off | 50 | 54 | 13 | 24 | 72 | 56 | 21.6% | 58.2% | 67.4% | 121.8 ms | −3.7 ms |
| `normal` on | 50 | 54 | 26 | 29 | 54 | 38 | 21.6% | 61.6% | 59.7% | 152.0 ms | −25.4 ms |
| `relaxed` off | 77 | 51 | 21 | 6 | 58 | 43 | 36.7% | 62.6% | 79.4% | 165.5 ms | −23.0 ms |
| `relaxed` on | 77 | 51 | 30 | 8 | 47 | 32 | 36.7% | 64.5% | 74.1% | 180.9 ms | −39.7 ms |

Every rescued pair is exactly one removed `MISSED` plus one removed `EXTRA_NOTE` becoming one
`EARLY`/`LATE` (45 / 18 / 11 pairs by tier), `HIT` counts and `overall_accuracy_pct` are identical
to the pre-v1.7 run in all three tiers, and habits split as intended — strict reads
`Unmuted string bleed — 42 extra notes … across 18 bars`, `Rushing into chord changes — 36 chord
notes … across 7 bars`, `Bends overshoot`, `Bends undershoot`, with the focus callouts naming real
dragged strums (e.g. `the open E5 power chord on the E/D strings, on beat 1 — dropped the octave
string, dragged the strum by 234.4 ms`).

### Caveats from this audit
- The rescue **moves** a rescued verdict onto the reference note's measure, so a stray labelled
  against the nearest preceding bar can reappear in the bar the tab actually placed the note in.
- Same-pitch extras within `500 ms` of a miss are read as an early/late entry, so bleed counts
  fall (88 → 43 on `strict`) and the pulse gauge falls with them: the take now exposes 45 real
  timing errors instead of 45 unmeasured extras. That is the intended double-penalty removal, not
  a tolerance change — `HIT`/`WRONG_PITCH` counts and the clean score are untouched.
- Because rescued notes sit past the band by construction, `effective_pocket_ms` widens on takes
  with many late entries; the pocket reports the window the player actually needs.
- `--strict` remains byte-identical in `HIT`/`WRONG_PITCH`/accuracy, so precision is preserved;
  only the miss/extra accounting changes.

## v1.8 — Session-Producer Coaching Tone, Longest Clean Streak & 3-Phase Escalation Routine (2026-12-30)

Adds the one figure a take actually earns by playing *music* rather than by averaging
well — the longest run of reference notes landed back-to-back — and rewrites the coach's
voice as a studio producer addressing a serious player, with the 10-minute game turned
into a three-phase escalation ladder.

Invariants kept: `core/` still imports no UI/transport library (`schemas.py` →
`__future__`/`pydantic`/`typing`, `evaluator.py` → `__future__`/`bisect`/`math`/`typing`/
`core.schemas`, `coach.py` → `__future__`/`core.schemas`/`httpx`/`json`/`typing`, AST-verified,
no `print()`/`input()` node); `process_event` stays strictly causal (the streak is derived in
`generate_report()`, after the session closes); every model still carries `extra="forbid"`;
both new fields are defaulted, so all 536 pre-existing `DiffReport(...)` instantiations and
their assertions stay valid; progressive worst-3, severity, pocket, tuning alert, section
rollups, focus callouts, tab spans and the v1.7 rescue pass are unchanged.
`core/tab_parser.py`, `core/di_transcriber.py`, `core/fallback_pipeline.py` and `cli.py` were
not touched.

### 1. Schema (`core/schemas.py`)
- `DiffReport.longest_clean_streak: int = Field(default=0, ge=0)` and
  `DiffReport.streak_span: Optional[str] = None`, added after `section_summaries`.
- `tests/test_schemas.py`: `REPORT_PAYLOAD` gained both keys (the exact-field-set contract
  test), a round-trip test for them, a stripped-payload defaults test, `longest_clean_streak`
  rejection for `-1` and `4.5`, `streak_span` rejection for a non-string, `clean_streak`/
  `streak_measures` extra-field rejection, and defaults asserted on the v1-era report.

### 2. Engine (`core/evaluator.py`)
- **`CLEAN_STREAK_SPAN_MIN_NOTES = 4`**: four landed notes is a phrase a player can point
  at; below that the count is printed only if it ever reaches the telemetry, and the span
  stays `None`.
- **`SessionEvaluator._longest_clean_streak()`** runs after the v1.7 rescue pass and before
  any metric is derived. It walks verdicts joined to a reference (`ref_event_id is not None`)
  in **reference order**, using the existing `_ref_index_by_id` join, not emission order: a
  flushed `MISSED` is appended last but belongs wherever the tab put it, so a bar the player
  skipped breaks the run in place rather than letting the tail of the take look uninterrupted.
  `EXTRA_NOTE` verdicts carry no `ref_event_id` and are skipped, so string bleed between two
  landed notes does not break the run. A `MISSED`, `WRONG_PITCH`, `EARLY`, `LATE` or an
  un-forgiven technique flag resets it; the clean predicate is the single existing
  `_counts_as_clean()`, so `--relaxed` technique forgiveness keeps a flagged run intact.
- Ties keep the earliest run (deterministic, and the one the player reached first). Span is
  `"Bar {start} to Bar {end}"`, or `"Bar {start}"` when the run sits inside one measure.
- `generate_report()` stays idempotent: the streak is derived from the verdict list, so a
  second call reproduces the same count and span.

### 3. Coach telemetry & prompts (`core/coach.py`)
- **`PEAK_STREAK_MIN_NOTES = 4`** mirrors the evaluator's floor, and
  `peak_streak_line(report)` renders `Peak clean streak: 7 notes in a row (Bar 13 to Bar 16)`.
  `report_summary()` prints it only at or above the floor, as a **header line after
  `Timing pocket held:` and before `Progress vs last take:`**, so the header positions 0–5
  pinned by existing assertions are untouched. A streak with no span (a hand-built report)
  prints the count without the parenthetical.
- **Producer tone:** both messages now cast the coach as an *experienced UK session guitarist
  and studio producer* talking to a *mature, ambitious, self-challenging* player — respectful,
  direct, specific, zero juvenile praise. The old "developing guitarist"/"encouraging" framing
  is gone; encouragement comes from quoted numbers and real mechanics.
- **Section 1** leads with Progress vs last take (when printed), quotes the exact `Clean score`,
  `Fretted notes correct`, `Notes on the pulse` and `Timing pocket held`, quotes the
  `Peak clean streak` count and its bars when the header prints one, names which gauge is the
  priority today, and sets a concrete next-take benchmark. Both messages forbid claiming a
  streak or bar range the header did not print.
- **Section 2** demands the physical *why* on the instrument before the fix: high-gain
  open-string bloom when a chord lifts, picking-hand anticipation when the fretting hand
  hesitates on a shift, and finger joints pushing instead of wrist rotation on bends. The
  bend-undershot and extra bleeding/shift-hesitation bullets name those causes directly.
- **Section 4** is a three-phase pro escalation ladder totalling exactly 10 minutes —
  **Phase 1: Isolation & Tone Check (3 mins)**, **Phase 2: Groove Lock at Sub-Tempo (4 mins)**,
  **Phase 3: Full-Speed Stress Test (3 mins)** — built around the section the
  `Song sections overview:` line flags, finishing on the exact `--tempo-scale` target from the
  `Tempo ladder` line.
- **Section 3** is unchanged: the exact note, fret, string and beat position from
  `went wrong:` plus verbatim ASCII tab lines with the `^` (including a spanning `^`).
- Every existing contract phrase survives: four `##` headings from line 1, `2–3 items max`,
  `2–3 focus spots in ranked order`, `two or three items, never more than three`,
  `two or THREE bars`, the `Best bars, cleanest first`/`clean-win threshold`/`never borrow a
  bar`/`praise only bars` rules, the tier and clean-window rules, the tempo-ladder verbatim
  quote, the piano-terminology ban (each term still once, inside a `never` sentence), the
  guitar-method phrases, and the bans on verdict codes, event ids, JSON field names and
  invented bars/frets. The template still carries no braces and no long-decimal example.

### Tuned constants (this stage)
| Constant | Module | Before | After | Why |
| --- | --- | --- | --- | --- |
| `CLEAN_STREAK_SPAN_MIN_NOTES` | `core/evaluator.py` | (new) | `4` | Four landed notes is a phrase worth naming; below it no bar span |
| `PEAK_STREAK_MIN_NOTES` | `core/coach.py` | (new) | `4` | Mirrors the engine floor so the header line and the span agree |

### Verification
- `pytest -W error` → **562 passed, 0 warnings**. Per module: schemas 63, tab_parser 42,
  di_transcriber 44, evaluator 232, coach/CLI 132, fallback_pipeline 49 (was 536).
- `pyflakes core/schemas.py core/evaluator.py core/coach.py cli.py tests/test_schemas.py
  tests/test_evaluator.py tests/test_coach.py` clean.
- AST isolation re-checked on every `core/*.py`: no `typer`/`rich`/`argparse`/`fastapi`/
  `websockets`/`sounddevice` import and no `print()`/`input()` call node; `coach.py`'s `httpx`
  stays the only client. `extra="forbid"` re-confirmed on all seven models, and a v1-era
  `DiffReport` with only the original fields still reads `longest_clean_streak=0`,
  `streak_span=None`.
- New evaluator tests (`TestLongestCleanStreak`): a full clean take over two bars names
  `Bar 1 to Bar 2`; a run inside one measure names `Bar 1`; a 3-note run reports no span; a
  flushed `MISSED` in bar 3 breaks the run in reference order while bars 4–7 still report
  `Bar 4 to Bar 7`; an `EXTRA_NOTE` landing between two hit notes leaves the streak intact;
  `EARLY`/`LATE`/`WRONG_PITCH`/`MISSED` each reset it; an un-forgiven palm-mute flag costs the
  streak (2) while `forgive_technique_in_clean_score=True` holds it (4); an empty session
  reports `0`/`None`; `generate_report()` stays idempotent; both fields survive a JSON round-trip.
- New coach tests: the header line's exact wording, absence below the floor, its position after
  the pocket line and before the progress line with lines 0–5 unchanged, the no-span variant,
  `peak_streak_line` behaviour, both prompts quoting the streak inside Section 1 plus the
  no-invented-streak bans, a mock-transport payload carrying the line with no field name, no
  brace, no enum code and no multi-digit decimal, producer-tone phrasing in both messages,
  the physical-reason-first rules with all three named causes, and the three phase headings
  budgeting exactly 10 minutes around the flagged section with the tempo-ladder finish.
- Streaming parity probed directly: a batch run and a live feed (`process_event` +
  `flush_missed_until` each tick) produce identical `DiffReport`s including
  `longest_clean_streak=5` and `streak_span="Bar 2 to Bar 4"`, so the streak needs no v2 change.
- No live Ollama call was made (the Stage 4 socket guard is still active); prompt text and
  telemetry shape are proven against the mock transport.

### Assumptions & judgement calls
- The streak is measured against **clean verdicts**, i.e. the same predicate as
  `overall_accuracy_pct`, not raw `HIT`: a forgiven `--relaxed` technique flag stays in the run,
  so the streak means "what this tier counted as landed", consistent with the score.
- Ordering by reference index rather than emission order is deliberate: it keeps a skipped bar
  breaking the run where the music put it. Rescued v1.7 verdicts carry their reference id, so a
  repaired late entry contributes at its real position instead of at the end of the take.
- `streak_span` is `None` below the floor rather than a "Bar N to Bar N" string, so the coach is
  never handed a span for a run too short to be worth drilling.
- `cli.py` needed no change: the log writes the coach Markdown, and `report_json()` already
  serialises the two new fields for diagnostics.

### Strict Verification & Audit Pass (2026-12-30)
- `pytest -W error` → **562 passed, 0 warnings**; the same suite without `-W error` prints no
  warnings summary at all. Per module: schemas 63, tab_parser 42, di_transcriber 44,
  evaluator 232, coach/CLI 132, fallback_pipeline 49.
- Live network probed with a counting wrapper over the Stage 4 guard (throwaway plugin, deleted
  after the run): **0 socket attempts** across the whole suite. Negative control confirmed the
  guard still raises `tests must not make live network calls` on a direct
  `socket.create_connection(("localhost", 11434))`, so no Ollama request happens.
- `pyflakes core/schemas.py core/evaluator.py core/coach.py cli.py tests/test_schemas.py
  tests/test_evaluator.py tests/test_coach.py` clean.
- AST isolation re-checked on every `core/*.py`: no `typer`/`rich`/`argparse`/`fastapi`/
  `websockets`/`sounddevice` import and no `print()`/`input()` call node; `coach.py`'s `httpx`
  stays the only client.
- Backwards compatibility probed three ways: a v1-era `DiffReport(...)` constructor,
  `model_validate()` and `model_validate_json()` of a payload with **neither** v1.8 key all read
  `longest_clean_streak=0` / `streak_span=None`. `extra="forbid"` still rejects lookalike aliases
  (`clean_streak`, `streak_measures`, `peak_streak`), `longest_clean_streak=-1` is rejected by
  `ge=0`, and a non-string `streak_span` is rejected.
- Prompt-contract suite re-run explicitly (`-k "prompt or heading or piano or vocabulary or
  contract or streak or tier"` → 32 passed) and independently swept: both messages carry no raw
  verdict code (including the section pattern names), no `ref-…` id, no snake_case payload field
  name, no brace, no decimal beyond one fraction digit, every backticked lowercase name resolves
  to a real model field, the four `##` headings are demanded with the line-1 rule, and each piano
  term occurs **exactly once** inside a sentence containing `never`. No ban was relaxed to make a
  test pass.
- Telemetry sweep on a report carrying the streak: `Peak clean streak: 7 notes in a row (Bar 13 to
  Bar 16)` prints as a header line, and nothing machine-shaped reaches it — no field name, no
  verdict code, no event id, no brace, no long decimal. At 3 notes the line is absent.
- Causality re-probed: a truncated stream (`process_event` over the first 5 events) produces
  verdicts identical to the first 5 of the full stream, so the streak never feeds back into
  matching; a batch run and a live feed (`process_event` + `flush_missed_until` each tick) yield
  equal `DiffReport`s including `longest_clean_streak=5` / `streak_span="Bar 2 to Bar 4"`;
  `generate_report()` called twice is equal and the verdict count stays at 8.
- Interaction findings, both correct-by-design and asserted above:
  - a v1.7-rescued late phrase streams as `EXTRA_NOTE` and becomes 4 `LATE` verdicts, and reports
    **streak 0**: `EARLY`/`LATE` reset the run, so a repaired entry is coached as timing work
    rather than praised as a clean run;
  - `chord_partial_credit` does not inflate the streak — a forgiven chord miss stays a `MISSED`
    verdict (100% accuracy, streak 3) — the credit changes what a note *costs*, not whether the
    note landed.
- Tier boundary probed: two palm-muted notes that rang open give streak 2 un-forgiven and streak 4
  with `forgive_technique_in_clean_score=True`, while `MISSING_PALM_MUTE` stays on the verdicts in
  both sessions.
