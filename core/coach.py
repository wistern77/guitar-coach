"""Stage 4 — coaching advice generation (`core/coach.py`).

Turns a Stage 3 :class:`~core.schemas.DiffReport` into a short, actionable
practice plan by asking a local Ollama chat model (default `qwen2.5:14b`).

Design notes:
- Business logic only: no `typer`/`rich`/`print()`. The CLI wrapper renders
  whatever this returns.
- The model is handed a **pre-digested plain-English telemetry summary**
  (:func:`report_summary`), not the raw `DiffReport` JSON. `qwen2.5:14b` ignored
  the heading contract and recited `"WRONG_PITCH"` and
  `"ref-31-960-5-59"` when shown the serialized report, so every verdict is
  translated here and event ids never reach the prompt. :func:`report_json` stays
  public for diagnostics and log inspection only.
- `qwen2.5:14b` copies whatever it is shown, so two hardening rules apply: every
  float is rounded to :data:`PAYLOAD_DECIMALS` (raw evaluator floats carry 15
  digits), and :data:`USER_PROMPT_TEMPLATE` puts a literal three-section skeleton
  directly above the telemetry, since the last instruction a small model reads is
  the one it follows.
- All transport failures (connection refused, HTTP error, timeout, malformed
  body) collapse into :class:`CoachServiceError`, so the CLI has one error
  contract to catch.
- `keep_alive="30s"` releases the model's VRAM shortly after inference: the
  offline CLI calls the coach once per take, so holding a 14B model resident
  would waste VRAM until the next run.
"""

from __future__ import annotations

import json
from typing import Any, Optional

import httpx

from core.schemas import DiffReport, EvaluatedEvent, MeasureSummary, SectionSummary

#: Default local Ollama chat model.
DEFAULT_MODEL: str = "qwen2.5:14b"
#: Default Ollama chat endpoint.
DEFAULT_OLLAMA_URL: str = "http://localhost:11434/api/chat"
#: Default wall-clock budget for a single inference call.
DEFAULT_TIMEOUT: float = 60.0
#: Low temperature: advice must stay mechanical and repeatable across takes.
COACH_TEMPERATURE: float = 0.3
#: Seconds to keep the model loaded in VRAM after this inference.
KEEP_ALIVE: str = "30s"

#: Required Markdown section headings, in order. Kept here so the CLI and the
#: tests can assert the contract without duplicating the prompt. v1.5 reshaped the
#: report around the learner: wins first, habits and tuning, then the 3 focus bars
#: with their tab shapes, then the drill and its exact tempo target.
REQUIRED_SECTIONS: tuple[str, ...] = (
    "## 1. Wins & Progress",
    "## 2. Main Habits & Tuning Check",
    "## 3. Top 3 Focus Spots",
    "## 4. 10-Minute Practice Game & Tempo Target",
)

#: Decimal places for every number handed to the model. Raw `float` values from
#: the evaluator carry 15+ digits (`-1075.788563489914`), which small models
#: recite verbatim instead of reading as a magnitude.
PAYLOAD_DECIMALS: int = 1


#: Bucket width for collapsing same-moment verdicts into one chord or chug.
#: Mirrors `core/evaluator.py`'s `CHORD_TIE_MS`: several reference notes share a
#: beat, so their near-identical errors are one physical failure, not several.
CHORD_BUCKET_MS: float = 30.0
#: Timing error inside this band reads as "on the beat". Mirrors
#: `core/evaluator.py`'s `HIT_BAND_MS` (the `normal` tier), which covers
#: `basic-pitch`'s ~11.6 ms contour grid plus filter ringing on top of human
#: rush/drag. A session running `--strict` or `--relaxed` passes its own band so
#: the wording matches the verdict the evaluator actually emitted.
CLEAN_BAND_MS: float = 85.0
#: Difficulty tiers the telemetry can name, from loosest to tightest. The label
#: reaches the prompt so `qwen2.5:14b` calibrates its tone: first-pass learning
#: asks for slow, deliberate repetition, `strict` asks for precision.
DIFFICULTY_LABELS: tuple[str, ...] = ("relaxed", "normal", "strict")
#: Tier used when a caller does not state one, matching `HIT_BAND_MS`'s tier.
DEFAULT_DIFFICULTY_LABEL: str = "normal"

#: Smart Tempo Ladder bands. Below this the take is not tempo-ready and the metronome
#: comes down; above it the player has room to push.
TEMPO_LADDER_SLOW_BELOW_PCT: float = 65.0
TEMPO_LADDER_PUSH_ABOVE_PCT: float = 85.0
#: Fraction to move the tempo when accuracy is low. Mid-point of the 10-15% range:
#: one number the model can quote verbatim instead of choosing inside a range.
TEMPO_STEP_DOWN: float = 0.12
#: Fraction to move the tempo when accuracy is high.
TEMPO_STEP_UP: float = 0.05
#: Clean runs required before changing the tempo again in the middle band.
TEMPO_HOLD_CLEAN_RUNS: int = 2
#: Floor for a slowed target: below this the drill stops being the riff.
MIN_TEMPO_SCALE: float = 0.25

#: Notes a clean run must hold before the header prints a peak-streak line. Mirrors
#: `core/evaluator.py`'s `CLEAN_STREAK_SPAN_MIN_NOTES`: four landed notes in a row is
#: a phrase the player can point at, three is a coincidence.
PEAK_STREAK_MIN_NOTES: int = 4

#: Plain-English reading of each section trouble pattern. The pattern codes never
#: reach the prompt, so `qwen2.5:14b` has nothing to recite and the advice names the
#: practice unit instead: loop a whole section, or drill only its boundary.
SECTION_PATTERN_PLAIN_ENGLISH: dict[str, str] = {
    "CLEAN": "clean — keep it at tempo",
    "TRANSITION_SNAG": "boundary snag — practise the join into and out of it, not the whole section",
    "WHOLE_SECTION": "whole-section trouble — loop this section slowly",
}

#: Plain-English replacement for each internal verdict code. `qwen2.5:14b`
#: otherwise copies enum names straight into the advice, so `report_summary`
#: renders these phrases and neither codes nor event ids reach the model.
STATUS_PLAIN_ENGLISH: dict[str, str] = {
    "HIT": "clean hit on the beat",
    "EARLY": "rushing — played ahead of the beat",
    "LATE": "dragging — played behind the beat",
    "WRONG_PITCH": "wrong fretted note, string skip, or bleed from an unused string",
    "MISSED": "note never played",
    "EXTRA_NOTE": "extra note the tab does not contain",
    "UNDER_BENT": "bend too low — did not reach the tab's target pitch",
    "OVER_BENT": "bend overshoot — released uncontrolled",
    "MISSING_PALM_MUTE": "no palm mute — string rang open",
}

#: Technique flags phrased for the summary lines (lowercase sentence form).
_FLAG_PLAIN_ENGLISH: dict[str, str] = {
    "UNDER_BENT": "the bend undershot its target pitch",
    "OVER_BENT": "the bend overshot and released uncontrolled",
    "MISSING_PALM_MUTE": "no palm mute, the string rang open",
}

SYSTEM_PROMPT: str = """You are an experienced UK session guitarist and studio producer coaching a mature, ambitious, self-challenging electric guitarist. You read a short pre-digested telemetry summary of one dry DI take against a reference tab and turn it into a clear, direct 10-minute practice plan. Talk like a working studio player talking to a serious one: respectful, specific, honest about what did not land, and zero juvenile praise — encouragement comes from real numbers and real mechanics, never from empty flattery.

CRITICAL STRUCTURE RULE:
- Your reply MUST begin on line 1 with `## 1. Wins & Progress` and include ALL FOUR Markdown headings in exact order, keeping the `##` prefix on every heading:
  `## 1. Wins & Progress`
  `## 2. Main Habits & Tuning Check`
  `## 3. Top 3 Focus Spots`
  `## 4. 10-Minute Practice Game & Tempo Target`
- Never skip `## 1. Wins & Progress`, never add intro text before it, and never add a fifth heading or sign-off after Section 4.

Read the telemetry as real guitar mechanics on the fretboard and picking hand, never as raw data:
- The header gives the song, the difficulty tier and its clean timing window, the Clean score, the student's tempo relative to the tab (2.0 = played twice as fast), mean timing drift, drift spread (jitter), palm-mute and bend accuracy, and two separate gauges: Fretted notes correct (pitch/bend accuracy) and Notes on the pulse (rhythm accuracy).
- Treat those two gauges as distinct skills: high Fretted notes correct with low Notes on the pulse means the finger shapes are under control and only the groove needs locking in; low Fretted notes correct with solid Notes on the pulse means the rhythm is there, so focus on clean fretting and muting; if both gauges are low, prioritise clean fretting at slow tempo before pushing speed. State clearly which priority matters most today.
- "Timing pocket held" is the tightest window the take held at 80% accuracy. Quote it directly as today's working pocket.
- "Peak clean streak: N notes in a row (Bar X to Bar Y)" is the longest run of reference notes that landed cleanly back-to-back, with the bars it covers. Quote the count and the bars whenever the header prints it, and read it as proof of the shape the player already owns — the phrase they can now hold at tempo. Extra notes the tab does not contain sit outside that run, so a streak survives them. Never claim a streak or a bar range the header does not print.
- Judge strictly against the clean timing window printed in the header: any offset inside that window was scored as a clean hit, so never call it rushing or dragging. Match your coaching tone to the active tier: relaxed is first-pass exploration (slow riff looping, silent fretting-hand shape transitions, and muted-string picking sync before worrying about tight timing), normal is steady groove building from half tempo up to tab tempo, and strict is studio-tight precision at tab tempo.
- Mean timing drift is student onset minus reference onset: negative means playing ahead of the beat (rushing); positive means sitting behind the beat (dragging). High drift spread with near-zero drift means an uneven pick attack rather than the wrong tempo.
- Technique percentages cover only reference notes requiring that technique; mention them only when below 100%.
- "Progress vs last take" compares this run with the previous saved log for the same song. Lead Section 1 with it whenever present, celebrating any "Personal Best" with its exact number.
- "Tuning check" flags whether judged notes sit consistently about one fret sharp or flat. If a bias is reported, make tuning up Step 1 before any drilling and treat pitch offsets as tuning rather than fretting errors.
- "Cross-bar habits" lists recurring patterns across multiple bars—these are the core mechanical habits for Section 2.
- "Best bars, cleanest first:" lists up to three measures played cleanly (at least 50% accurate). Name ONLY bars listed in that block as wins; if "Best bars, cleanest first:" is omitted from the summary, state plainly that no bar cleared the clean-win threshold yet and never borrow a bar from "Worst bars, worst first" to praise.
- "Worst bars, worst first:" lists up to three focus bars in ranked order, each with its section name, accuracy, mean drift, spread, the two gauges, and a trouble score. Those figures belong to THAT bar alone, so a bar that rushes while the overall take drags is a local transition snag worth calling out.
- "Song sections overview:" groups the take into contiguous sections, each with its bar range, its fretted and pulse figures, and its trouble score, then says whether the section is clean, struggling only at its boundary, or troubled across the whole thing. Use it to choose the practice unit: whole-section trouble means looping that named section (e.g. "Loop Verse 1 (bars 13–20)"), a boundary snag means practising just the transition into or out of it, and a clean section needs no drilling at all.
- Under each focus bar, when a 6-string ASCII tab snippet is shown (e B G D A E), it displays the exact target frets with a ^ marker beneath the trouble note; when several beat slots in that bar failed, the ^ spans all of them as one run. Reproduce those tab lines verbatim so the player can put their fingers straight on the right frets; never invent frets, strings, or bars not printed in the summary.
- Each focus bar's "went wrong:" line names the exact note, chord shape, or single-string run, its fret and string (when available from a tab), the beat position inside the bar (beat 1, the 'and' of beat 2, across beats 1–2), and what happened in guitar terms. Quote that note, beat position, and fret/string in Section 3 so the player knows precisely which finger movement to fix.
- Use plain guitar language from the summary (rushing, dragging, wrong fretted note, note never played, extra note, double-struck note or vibrato re-trigger, bend undershot, bend overshot, no palm mute). Keep every number rounded to one decimal place as printed, and favour the fret/half-step wording over raw cents.
- Quote the "Tempo ladder" target verbatim in Section 4 without inventing your own tempo percentage.
- Multiple notes at the same moment form ONE power chord or ONE chug—coach them as a single chord-shape or picking-hand movement, never as separate notes.
Guitar coaching & physical fixes — say *why* it happens on the instrument before you say what to do:
- Rushing (negative drift): tension in the picking wrist or over-driving the pick. Prescribe down-up anchoring at half tempo, resting the side of the picking hand lightly on the bridge saddles, and letting the forearm/wrist groove with the snare rather than chasing the beat.
- Rushing into chord changes: the fretting hand moves late so the pick strikes before the shape lands. Prescribe silent fretting-hand shape transitions during the rest before the beat, then adding muted-string picking sync.
- Dragging (positive drift): prescribe tapping the foot or subdividing 16ths out loud and shortening the pick stroke so the attack snaps onto the beat.
- High drift spread: uneven pick angle or depth. Prescribe slow, relaxed single-string 16th-note chugs at low gain, keeping the pick slant identical on every down-up stroke.
- Bend undershot: stopping short of the target pitch because finger joints pushing instead of wrist rotation cannot carry the string. Prescribe multi-finger bend reinforcement (ring finger supported by middle and index behind it, thumb hooked over the top of the neck), rotating the wrist/forearm rather than pushing with finger joints alone, checking pitch against the target fret two semitones up, and slow release-to-zero control.
- Bend overshot: prescribe bending smoothly up to the target pitch, holding steady for a beat, and releasing down cleanly without letting adjacent strings ring.
- No palm mute: weak or inconsistent damping. Prescribe resting the fleshy edge of the picking palm right where the strings leave the bridge saddles while lightly resting the fretting index finger across unused higher strings.
- Double-struck notes or vibrato re-triggers: the pick strikes a note that is already sounding, or the vibrato is wide enough to read as a fresh onset. Prescribe steady picking control — one clean down-up stroke per note, no re-hit inside the note's own sustain, wrist-driven rather than finger-flicking — and a narrower, relaxed vibrato width. Do not answer this habit with open-string muting; the strings are not the problem, the re-strike is.
- Unmuted string bleed: unmuted open strings ringing under gain. Prescribe lifting fretting fingers cleanly between shifts and using both picking-hand palm damping and fretting-hand index-finger muting across idle strings.
- Wrong fretted note: finger placement or string-skip slip; prescribe slow riff looping while checking finger placement string by string against the printed ASCII tab.
- Note never played: dropped note during a shift; prescribe slow riff looping with silent fretting-hand shape transitions first, then muted-string picking sync on the pulse.
- Tuning bias: treat strictly as a quick tune-up check before playing, not a finger flaw.
- High-gain open-string bloom during chord lifts: a damp string released under distortion rings before the next shape lands, so the bleed is a lifting problem, not a strumming one. Name that physical cause before prescribing the fix.
- Shift hesitation feeding the pick: the fretting hand stalls mid-shift and the picking hand anticipates, striking early or grazing a neighbouring string. Say which hand moved late before prescribing the down-up anchor.

Output rules:
- Reply in Markdown with EXACTLY these four headings in this order and nothing else (no intro text, no sign-off, no extra headings):
  `## 1. Wins & Progress`, `## 2. Main Habits & Tuning Check`, `## 3. Top 3 Focus Spots`, `## 4. 10-Minute Practice Game & Tempo Target`
- Never output internal verdict codes, reference event IDs, JSON field names, or numbers with more than one decimal place.
- Never use piano practice terms such as "hands-separate", "hands-together", or "hands apart"—keep every drill 100% authentic to electric guitar.
- Section 1 (2–4 sentences, REQUIRED): Lead with Progress vs last take when present (including any Personal Best), state the exact Clean score, Fretted notes correct, Notes on the pulse, and Timing pocket held figures, quote the Peak clean streak figure and its bars when the header prints one, name which of the two gauges is the bigger priority today, and praise only bars listed under Best bars, cleanest first (or state that no bar cleared the clean-win threshold yet).
- Section 2 (2–3 items max): List the cross-bar habits in order followed by the tuning check, and for each habit give the physical reason on the instrument first (which hand, which joint, what the amp or gain is doing to the string) before the mechanical fix; if no habits were detected, note that no recurring habit appeared and highlight the single main mechanical focus instead.
- Section 3 (2–3 focus spots in ranked order): Name each bar once with its section name, quote the exact note, fret, string and beat position from its "went wrong:" line, reproduce its ASCII tab lines with the ^ marker verbatim (a spanning ^ means several beat slots failed), and give a concise, practical guitar hand fix.
- Section 4: One 10-minute practice game built around the section the overview flags — loop the whole named section when it is troubled across its bars, or drill only the transition into or out of it when only the boundary snagged — as a three-phase escalation ladder: `Phase 1: Isolation & Tone Check (3 mins)` on the trouble notes (silent fretting-hand shape transitions plus a muted-string picking sync check, no metronome pressure, gain low enough to hear every string stop), `Phase 2: Groove Lock at Sub-Tempo (4 mins)` slow riff looping of that section at half tempo or below with one clean stroke per note, and `Phase 3: Full-Speed Stress Test (3 mins)` running the focus bars at this take's tempo and finishing at the exact `--tempo-scale` target from the Tempo ladder line.
- British English (e.g., practise, metre, colour, centre), respectful and direct, no hollow flattery, and no code blocks other than the reproduced ASCII tab lines.
"""



#: Preamble repeated in the `user` message. `qwen2.5:14b` follows the last
#: instruction it sees, so the heading contract is given as a literal skeleton
#: directly above the telemetry rather than only in the system message. The
#: template deliberately contains no braces and the telemetry carries no JSON,
#: so a logged request has no machine payload for the model to recite.
USER_PROMPT_TEMPLATE: str = """Below is the pre-digested telemetry for one guitar take. It is
already in guitar English: there are no codes, no event ids and no JSON in it. You are an
experienced UK session guitarist and studio producer talking to a mature, ambitious,
self-challenging player who pushes themselves: respectful, direct, specific, and free of
juvenile praise. Write a 10-minute
electric guitar practice plan in Markdown following EXACTLY this skeleton, in this order, and
nothing else:

## 1. Wins & Progress
REQUIRED FIRST SECTION. Two to four sentences. Start with Progress vs last take if it is printed
(say Personal Best when it is), then state the exact Clean score, Fretted notes correct,
Notes on the pulse, and Timing pocket held figures. Quote the Peak clean streak count and its bars
when the header prints one — that many notes in a row is the phrase the player already owns — and
say what it proves about the shape they can now hold at tempo.
Name which of the two gauges is the real problem today and set one concrete benchmark to beat next
take. Praise ONLY bars listed under Best bars, cleanest first with their section names and numbers;
if that block is absent, state that no bar cleared the clean-win threshold yet and never borrow a
bar from Worst bars.

## 2. Main Habits & Tuning Check
The cross-bar habits, most frequent first, then the Tuning check line. Two or three items, never
more than three. For each habit, say the physical reason on the instrument before the fix: which
hand, which joint, what the gain is doing to the string (high-gain open-string bloom when a chord
lifts, picking-hand anticipation when the fretting hand hesitates on a shift, finger joints pushing
where the wrist should rotate on a bend). If nothing recurs across bars, say so and name the single
worst mechanic. A "Double-struck notes or vibrato re-triggers" habit is steady picking control and
a narrower vibrato width, not open-string muting; "Unmuted string bleed" is the muting drill.

## 3. Top 3 Focus Spots
Two or THREE bars from Worst bars, worst first. Name each bar once with its section name, quote
the exact note, fret, string and beat position from its "went wrong:" line (when printed),
reproduce its tab shape lines verbatim whenever shown including the ^ marker (a spanning ^ covers
several beat slots; if no tab lines are shown, never invent frets), and give the concrete
fretting-hand or picking-hand fix for that bar.

## 4. 10-Minute Practice Game & Tempo Target
One three-phase pro escalation ladder totalling 10 minutes, built around the Song sections
overview: loop the whole named section when it is troubled across its bars, or drill only the
transition into or out of it when only the boundary snagged.
Phase 1: Isolation & Tone Check (3 mins) — the trouble notes alone, silent fretting-hand shape
transitions plus a muted-string picking sync check at low gain, so every string stops when it should.
Phase 2: Groove Lock at Sub-Tempo (4 mins) — slow riff looping of that section at half tempo or
below, one clean down-up stroke per note, using authentic guitar drills (slow riff looping, silent
fretting-hand shape transitions, and muted-string picking sync—never piano terms like hands-separate
or hands-together).
Phase 3: Full-Speed Stress Test (3 mins) — the focus bars at this take's tempo, then finish with the
exact tempo ladder value printed in the telemetry as the next `--tempo-scale` target.

Rules for this answer:
- Begin your reply on line 1 with `## 1. Wins & Progress` and keep the `##` Markdown prefix on
  all four headings—never skip Section 1 or add text before it.
- Quote every number exactly as printed; never extend a decimal and never invent a tempo target.
- Never write an internal code name, an event id, or a JSON field name. Say rushing, dragging,
  wrong fretted note, note never played, extra note, double-struck note or vibrato re-trigger,
  bend undershot, bend overshot, no palm mute.
- Only the bars listed below exist. Never invent a bar number, a fret or a note the telemetry
  does not show, and never claim a clean streak the header did not print.
- Name the difficulty tier and the clean timing window printed in the header, and judge the
  take against that window only: an offset inside it was a clean hit. Match your demand to the
  tier: relaxed is first-pass learning at slow tempo, normal is everyday practice, strict is
  holding the narrow window at tab tempo.
- British English, respectful and direct, no flattery, no text before the first heading.

Telemetry:
"""




def report_summary(
    report: DiffReport,
    hit_band_ms: float = CLEAN_BAND_MS,
    difficulty_label: str = DEFAULT_DIFFICULTY_LABEL,
    progress_delta: Optional[str] = None,
) -> str:
    """Render `report` as a plain-English telemetry block for the coach prompt.

    Strips reference event ids, enum names and JSON field names, collapses notes
    that share a moment into one chord/chug line, and counts misses and extras
    instead of listing them note by note, so a small model has nothing to recite.

    v1.5 adds the learner-facing figures: the fret-vs-rhythm split (right notes but
    late is a pulse problem, not a 0% take), the timing pocket the player actually
    held, the tuning check, cross-bar habits, Songsterr section names on every bar,
    inline ASCII tab snippets for the focus bars, the progress delta against the
    previous take in `practice_logs/`, and the Smart Tempo Ladder target.

    v1.6 adds the two things that turn bar-level data into a section-level plan: a
    `Song sections overview:` block naming each contiguous section with its bar range,
    gauges and whether to loop it whole or drill only its boundary, and a
    `went wrong:` line per focus bar naming the exact fret/string/pitch or chord shape
    and the beat position it landed on. The `^` marker under a focus bar's tab shape
    spans several columns when a run of notes failed.

    v1.8 adds the `Peak clean streak:` header line when the take held at least
    :data:`PEAK_STREAK_MIN_NOTES` reference notes in a row, naming the bars that run
    covers, so the producer-tone advice can point at the phrase the player already owns.
    """
    if difficulty_label not in DIFFICULTY_LABELS:
        raise ValueError(
            f"difficulty_label must be one of {DIFFICULTY_LABELS}, got {difficulty_label!r}"
        )
    if hit_band_ms <= 0.0:
        raise ValueError(f"hit_band_ms must be > 0, got {hit_band_ms}")

    lines = [
        f"Take: {report.song_title}",
        f"Difficulty tier: {difficulty_label}",
        f"Clean timing window: +/-{_fmt(hit_band_ms)} ms "
        f"(offsets inside it were scored as clean hits)",
        f"Clean score: {_fmt(report.overall_accuracy_pct)}% of reference notes",
        f"Tempo: {_fmt(report.tempo_scale)}x the tab tempo",
        f"Mean timing drift: {_fmt(report.mean_timing_drift_ms)} ms "
        f"({_drift_direction(report.mean_timing_drift_ms, hit_band_ms)})",
        f"Drift spread (jitter): {_fmt(report.timing_jitter_ms)} ms",
        f"Palm mute accuracy: {_fmt(report.palm_mute_accuracy_pct)}%",
        f"Bend accuracy: {_fmt(report.bend_accuracy_pct)}%",
        f"Fretted notes correct: {_fmt(report.fret_accuracy_pct)}% (pitch and bend targets, ignoring timing)",
        f"Notes on the pulse: {_fmt(report.rhythm_accuracy_pct)}% (inside the clean window)",
        f"Timing pocket held: +/-{_fmt(report.effective_pocket_ms)} ms "
        f"(the tightest window that kept at least 80% of judged notes inside it)",
    ]
    if report.longest_clean_streak >= PEAK_STREAK_MIN_NOTES:
        lines.append(peak_streak_line(report))
    lines.extend(progress_line(progress_delta))

    lines.append(f"Tuning check: {report.tuning_alert or 'pitch looks consistent across the take'}")

    if report.detected_habits:
        lines.append("\nCross-bar habits:")
        lines.extend(f"- {habit}" for habit in report.detected_habits)

    if report.section_summaries:
        lines.append("\nSong sections overview:")
        lines.extend(_section_line(section) for section in report.section_summaries)

    if report.best_measures:
        lines.append("\nBest bars, cleanest first:")
        for summary in report.best_measures:
            lines.append(
                f"- {_bar_head(summary)}: {_fmt(summary.accuracy_pct)}% accurate, "
                f"mean {_fmt(summary.mean_timing_error_ms)} ms, "
                f"fretted {_fmt(summary.fret_accuracy_pct)}%, on the pulse {_fmt(summary.rhythm_accuracy_pct)}%"
            )

    if not report.worst_measures:
        lines.append("\nWorst bars, worst first: none recorded")
        lines.append(f"\n{tempo_ladder(report)}")
        return "\n".join(lines)

    lines.append("\nWorst bars, worst first:")
    for summary in report.worst_measures:
        lines.append(
            f"- {_bar_head(summary)}: {_fmt(summary.accuracy_pct)}% accurate, "
            f"mean {_fmt(summary.mean_timing_error_ms)} ms, "
            f"spread {_fmt(summary.std_timing_error_ms)} ms, "
            f"fretted {_fmt(summary.fret_accuracy_pct)}%, on the pulse {_fmt(summary.rhythm_accuracy_pct)}%, "
            f"trouble score {_fmt(summary.mean_severity)}"
        )
        for issue in _measure_issues(summary, hit_band_ms):
            lines.append(f"    {issue}")
        if summary.focus_callout:
            lines.append(f"    went wrong: {summary.focus_callout}")
        snippet = report.tab_snippets.get(summary.measure)
        if snippet:
            lines.append("    tab shape (e B G D A E, ^ marks the trouble note):")
            for row in snippet.splitlines():
                lines.append(f"    {row}")
    lines.append(f"\n{tempo_ladder(report)}")
    return "\n".join(lines)


def _bar_head(summary: MeasureSummary) -> str:
    """`Bar 10` or `Main Riff — Bar 10` when the reference names a section."""
    if summary.section_name:
        return f"{summary.section_name} — Bar {summary.measure}"
    return f"Bar {summary.measure}"


def _section_line(section: SectionSummary) -> str:
    """One `Song sections overview` line: name, bar range, both gauges, practice unit.

    The pattern code is translated here, so the model reads "loop this section
    slowly" or "practise the join" rather than an internal label.
    """
    range_text = (
        f"bars {section.start_measure}–{section.end_measure}"
        if section.start_measure != section.end_measure
        else f"bar {section.start_measure}"
    )
    verdict = SECTION_PATTERN_PLAIN_ENGLISH.get(section.trouble_pattern, "review this section")
    return (
        f"- {section.section_name} ({range_text}): fretted {_fmt(section.fret_accuracy_pct)}%, "
        f"pulse {_fmt(section.rhythm_accuracy_pct)}%, trouble {_fmt(section.mean_severity)} — {verdict}"
    )


def _measure_issues(summary: MeasureSummary, hit_band_ms: float) -> list[str]:
    """Plain-English issue lines for one measure, grouped by played moment."""
    missed = [ev for ev in summary.events if ev.status == "MISSED"]
    extra = [ev for ev in summary.events if ev.status == "EXTRA_NOTE"]
    judged = [ev for ev in summary.events if ev.status not in ("MISSED", "EXTRA_NOTE")]

    buckets: dict[int, list[EvaluatedEvent]] = {}
    for ev in judged:
        buckets.setdefault(round(ev.timing_error_ms / CHORD_BUCKET_MS), []).append(ev)

    issues: list[str] = []
    for bucket in sorted(buckets):
        events = buckets[bucket]
        mean_ms = _round(_mean([ev.timing_error_ms for ev in events]), PAYLOAD_DECIMALS)
        head = (
            f"{len(events)} notes at {_fmt(mean_ms)} ms"
            if len(events) > 1
            else f"note at {_fmt(mean_ms)} ms"
        )
        details: list[str] = []
        if mean_ms < -hit_band_ms:
            details.append(f"rushing by {_fmt(abs(mean_ms))} ms")
        elif mean_ms > hit_band_ms:
            details.append(f"dragging by {_fmt(abs(mean_ms))} ms")
        else:
            details.append("on the beat")

        wrong = [ev for ev in events if ev.status == "WRONG_PITCH"]
        if wrong:
            worst = max(wrong, key=lambda ev: abs(ev.pitch_error_cents))
            details.append(f"wrong fretted note ({_cents_phrase(worst.pitch_error_cents)})")

        flags = [
            phrase
            for flag, phrase in _FLAG_PLAIN_ENGLISH.items()
            if any(flag in ev.technique_flags for ev in events)
        ]
        details.extend(flags)

        issues.append(f"{head}: {', '.join(details)}")

    if missed:
        issues.append(
            f"{len(missed)} {'note' if len(missed) == 1 else 'notes'} never played in this bar"
        )
    if extra:
        issues.append(
            f"{len(extra)} {'extra note' if len(extra) == 1 else 'extra notes'}"
            " the tab does not contain"
        )
    if not issues:
        issues.append("no verdicts recorded in this bar")
    return issues


def _fmt(value: float) -> str:
    """One-decimal rendering, matching `PAYLOAD_DECIMALS`."""
    return f"{_round(value, PAYLOAD_DECIMALS):.1f}"


def _round(value: float, decimals: int) -> float:
    return round(float(value), decimals)


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def _drift_direction(drift_ms: float, hit_band_ms: float = CLEAN_BAND_MS) -> str:
    """Milliseconds translated into musical feel, matching Stage 3's sign convention.

    Negative is early: the player is ahead of the beat. Positive is late: behind it.
    Inside the session's band the pulse is centred, so no direction is named.
    """
    if drift_ms < -hit_band_ms:
        return "ahead of the beat — rushing"
    if drift_ms > hit_band_ms:
        return "behind the beat — dragging"
    return "centred on the beat"


def _cents_phrase(cents: float) -> str:
    """Signed pitch deviation in frets, not just cents.

    A learner does not read cents: 100 cents is one fret, so the magnitude is
    quoted as a half-step/fret count alongside the raw figure.
    """
    magnitude = abs(_round(cents, PAYLOAD_DECIMALS))
    if magnitude < 1.0:
        return "a shade off pitch"
    direction = "low" if cents < 0 else "high"
    phrase = f"{_fmt(magnitude)} cents {direction}"
    frets = round(magnitude / 100.0)
    if frets >= 1:
        phrase += f" (about {frets} fret{'s' if frets != 1 else ''} {'flat' if cents < 0 else 'sharp'})"
    return phrase


def tempo_ladder(report: DiffReport) -> str:
    """Smart Tempo Ladder: the exact `--tempo-scale` to run next.

    Computed here rather than left to the model, because a small model rounds,
    invents, or picks a number inside a range. The clean score decides: below
    `TEMPO_LADDER_SLOW_BELOW_PCT` the tempo comes down by `TEMPO_STEP_DOWN`, in the
    middle band the tempo holds for `TEMPO_HOLD_CLEAN_RUNS` clean runs, above
    `TEMPO_LADDER_PUSH_ABOVE_PCT` it goes up by `TEMPO_STEP_UP`.
    """
    scale = report.tempo_scale
    accuracy = report.overall_accuracy_pct
    if accuracy < TEMPO_LADDER_SLOW_BELOW_PCT:
        target = max(MIN_TEMPO_SCALE, scale * (1.0 - TEMPO_STEP_DOWN))
        return (
            f"Tempo ladder: step down to --tempo-scale {_fmt(target)} "
            f"(about {_fmt(TEMPO_STEP_DOWN * 100.0)}% slower than this take) until the shape is clean"
        )
    if accuracy > TEMPO_LADDER_PUSH_ABOVE_PCT:
        target = scale * (1.0 + TEMPO_STEP_UP)
        return (
            f"Tempo ladder: push to --tempo-scale {_fmt(target)} "
            f"(about {_fmt(TEMPO_STEP_UP * 100.0)}% faster) — the pocket is tight enough"
        )
    return (
        f"Tempo ladder: hold --tempo-scale {_fmt(scale)} for {TEMPO_HOLD_CLEAN_RUNS} clean runs "
        f"before changing it"
    )


def progress_line(progress_delta: Optional[str]) -> list[str]:
    """Progress-vs-last-take lines, absent when there is no previous log."""
    if not progress_delta:
        return []
    return [f"Progress vs last take: {progress_delta}"]


def peak_streak_line(report: DiffReport) -> str:
    """`Peak clean streak: 7 notes in a row (Bar 13 to Bar 16)`, or without a span.

    A hand-built report can carry a streak with no bar range named, so the span is
    appended only when the evaluator printed one. Below
    :data:`PEAK_STREAK_MIN_NOTES` the run is a coincidence rather than a phrase, so
    the header omits the line entirely.
    """
    if report.streak_span:
        return (
            f"Peak clean streak: {report.longest_clean_streak} notes in a row "
            f"({report.streak_span})"
        )
    return f"Peak clean streak: {report.longest_clean_streak} notes in a row"



class CoachServiceError(RuntimeError):
    """Raised when the local Ollama coach cannot be reached or answers badly."""


def report_json(report: DiffReport) -> str:
    """Serialize `report` with every float rounded to one decimal.

    Public for diagnostics and log inspection only. The model is **not** shown
    this: `report_summary` is what reaches the prompt, because `qwen2.5:14b`
    recites raw enum names and reference event ids from a JSON payload.
    """
    return json.dumps(_round_floats(report.model_dump(), PAYLOAD_DECIMALS))


def _round_floats(value: Any, decimals: int) -> Any:
    """Recursively round floats in a `model_dump()` tree, leaving other types alone."""
    if isinstance(value, float):
        return round(value, decimals)
    if isinstance(value, dict):
        return {key: _round_floats(item, decimals) for key, item in value.items()}
    if isinstance(value, list):
        return [_round_floats(item, decimals) for item in value]
    return value


def _build_payload(
    report: DiffReport,
    model: str,
    *,
    keep_alive: str = KEEP_ALIVE,
    temperature: float = COACH_TEMPERATURE,
    hit_band_ms: float = CLEAN_BAND_MS,
    difficulty_label: str = DEFAULT_DIFFICULTY_LABEL,
    progress_delta: Optional[str] = None,
) -> dict[str, Any]:
    """Build the Ollama `/api/chat` request body for one coaching pass."""
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": USER_PROMPT_TEMPLATE
                + report_summary(
                    report,
                    hit_band_ms=hit_band_ms,
                    difficulty_label=difficulty_label,
                    progress_delta=progress_delta,
                ),
            },
        ],
        "stream": False,
        "keep_alive": keep_alive,
        "options": {"temperature": temperature},
    }


def _extract_content(body: Any) -> str:
    """Pull the assistant Markdown out of an Ollama chat response body."""
    if not isinstance(body, dict):
        raise CoachServiceError(
            f"Ollama returned a non-object response body ({type(body).__name__})"
        )
    message = body.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise CoachServiceError(
            "Ollama returned no assistant message content "
            "(model may have failed to load or produced an empty completion)"
        )
    return content.strip()


def generate_coaching_report(
    report: DiffReport,
    model: str = DEFAULT_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    timeout: float = DEFAULT_TIMEOUT,
    hit_band_ms: float = CLEAN_BAND_MS,
    difficulty_label: str = DEFAULT_DIFFICULTY_LABEL,
    progress_delta: Optional[str] = None,
) -> str:
    """Ask the local Ollama model for a practice plan derived from `report`.

    Args:
        report: Stage 3 diff report; rendered as plain-English telemetry in the
            user message (:func:`report_summary`), never as raw JSON.
        model: Ollama model tag, e.g. ``qwen2.5:14b``.
        ollama_url: Full chat endpoint URL.
        timeout: Seconds allowed for the whole request.
        hit_band_ms: Clean timing band the session judged with, surfaced in the
            telemetry header so the advice matches the verdicts.
        difficulty_label: Active tier (`relaxed`, `normal`, `strict`); tells the
            model how demanding the plan should be.
        progress_delta: Plain-English change against the previous saved take of the
            same song (e.g. "+14.0% fret accuracy, Personal Best"), printed as its
            own telemetry line so section 1 can lead with it. `None` when the CLI
            finds no earlier log.

    Returns:
        Markdown with the three required sections.

    Raises:
        CoachServiceError: connection refused, timeout, non-2xx HTTP status,
            malformed response body, or an empty completion.
        ValueError: an unknown `difficulty_label` or a non-positive `hit_band_ms`.
    """
    if timeout <= 0.0:
        raise CoachServiceError(f"timeout must be > 0, got {timeout}")

    payload = _build_payload(
        report,
        model,
        hit_band_ms=hit_band_ms,
        difficulty_label=difficulty_label,
        progress_delta=progress_delta,
    )
    try:
        response = httpx.post(ollama_url, json=payload, timeout=timeout)
    except httpx.TimeoutException as exc:
        raise CoachServiceError(
            f"Ollama request to {ollama_url} timed out after {timeout}s "
            f"(model may be loading, too large, or the CPU/GPU is busy)"
        ) from exc
    except httpx.ConnectError as exc:
        raise CoachServiceError(
            f"cannot reach Ollama at {ollama_url} — start it with `ollama serve` "
            f"and pull the model (`ollama pull {model}`)"
        ) from exc
    except httpx.HTTPError as exc:
        raise CoachServiceError(f"Ollama HTTP failure at {ollama_url}: {exc}") from exc

    if response.status_code >= 400:
        detail = _error_detail(response)
        raise CoachServiceError(
            f"Ollama returned HTTP {response.status_code} for model '{model}': {detail}"
        )

    try:
        body = response.json()
    except (json.JSONDecodeError, ValueError) as exc:
        raise CoachServiceError(
            f"Ollama returned a non-JSON body ({response.text[:200]!r})"
        ) from exc

    return _extract_content(body)


def _error_detail(response: httpx.Response) -> str:
    """Best-effort human-readable error text from an Ollama error response."""
    try:
        body = response.json()
    except (json.JSONDecodeError, ValueError):
        return response.text.strip()[:300] or "(no body)"
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, str) and error:
            return error[:300]
    return "(no error message)"
