"""Unit tests for Stage 4 (`core/coach.py` and `cli.py`).

The Ollama transport is mocked at `core.coach.httpx.post`, so no model or
network is touched. CLI tests patch the core stage entry points on `cli`
themselves, which keeps them deterministic and fast while still exercising the
real evaluator pipeline.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

import httpx
import pytest
from typer.testing import CliRunner

import cli
import core.coach as coach
from core.coach import (
    COACH_TEMPERATURE,
    DEFAULT_MODEL,
    DEFAULT_OLLAMA_URL,
    DEFAULT_TIMEOUT,
    KEEP_ALIVE,
    CoachServiceError,
    REQUIRED_SECTIONS,
    SYSTEM_PROMPT,
    generate_coaching_report,
)
from core.di_transcriber import DiTranscriptionError
from core.evaluator import (
    BEND_TOLERANCE_CENTS,
    DEFAULT_HIT_WINDOW_MS,
    HIT_BAND_MS,
)
from core.schemas import (
    DiffReport,
    EvaluatedEvent,
    MeasureSummary,
    ReferenceNote,
    ReferenceScore,
    SectionSummary,
    StudentEvent,
)
from core.tab_parser import TabParseError

runner = CliRunner()


# ---------------------------------------------------------------- fixtures


def _report() -> DiffReport:
    """A messy take: rushing measure 3, under-bent measure 5, sloppy muting.

    Errors sit outside `core/evaluator.py`'s `normal`-tier `HIT_BAND_MS` (85 ms) so
    the fabricated `EARLY`/`LATE` verdicts stay consistent with what the evaluator
    would actually produce at everyday difficulty.
    """
    return DiffReport(
        song_title="Master of Puppets",
        tempo_scale=1.0,
        overall_accuracy_pct=62.5,
        mean_timing_drift_ms=-90.0,
        timing_jitter_ms=18.7,
        palm_mute_accuracy_pct=70.0,
        bend_accuracy_pct=50.0,
        worst_measures=[
            MeasureSummary(
                measure=3,
                accuracy_pct=40.0,
                mean_timing_error_ms=-92.0,
                std_timing_error_ms=12.0,
                events=[
                    EvaluatedEvent(
                        ref_event_id="ref-3-0-6-40",
                        measure=3,
                        status="EARLY",
                        timing_error_ms=-94.0,
                        technique_flags=["MISSING_PALM_MUTE"],
                    ),
                    EvaluatedEvent(
                        ref_event_id="ref-3-480-5-45",
                        measure=3,
                        status="LATE",
                        timing_error_ms=96.0,
                    ),
                    EvaluatedEvent(
                        ref_event_id=None,
                        measure=3,
                        status="EXTRA_NOTE",
                        timing_error_ms=0.0,
                    ),
                ],
            ),
            MeasureSummary(
                measure=5,
                accuracy_pct=55.0,
                mean_timing_error_ms=6.0,
                std_timing_error_ms=4.0,
                events=[
                    EvaluatedEvent(
                        ref_event_id="ref-5-0-3-55",
                        measure=5,
                        status="HIT",
                        timing_error_ms=6.0,
                        pitch_error_cents=-60.0,
                        technique_flags=["UNDER_BENT"],
                    ),
                    EvaluatedEvent(
                        ref_event_id="ref-5-0-2-60",
                        measure=5,
                        status="MISSED",
                        timing_error_ms=0.0,
                    ),
                ],
            ),
        ],
        best_measures=[
            MeasureSummary(
                measure=7,
                accuracy_pct=100.0,
                mean_timing_error_ms=-2.0,
                std_timing_error_ms=1.5,
                events=[
                    EvaluatedEvent(
                        ref_event_id="ref-7-0-6-40",
                        measure=7,
                        status="HIT",
                        timing_error_ms=-2.0,
                    )
                ],
            ),
            MeasureSummary(
                measure=12,
                accuracy_pct=100.0,
                mean_timing_error_ms=4.5,
                std_timing_error_ms=0.0,
                events=[
                    EvaluatedEvent(
                        ref_event_id="ref-12-0-5-45",
                        measure=12,
                        status="HIT",
                        timing_error_ms=4.5,
                    )
                ],
            ),
        ],
    )


def _chat_response(content: str = "## 1. Take Summary & Score\nok") -> httpx.Response:
    return httpx.Response(
        200,
        json={"model": DEFAULT_MODEL, "done": True, "message": {"role": "assistant", "content": content}},
    )


class _Recorder:
    """Stand-in for `httpx.post` that captures the request and replays a response."""

    def __init__(self, response: httpx.Response | None = None, error: Exception | None = None):
        self.response = response or _chat_response()
        self.error = error
        self.calls: list[dict] = []

    def __call__(self, url: str, *, json: dict, timeout: float) -> httpx.Response:
        self.calls.append({"url": url, "json": json, "timeout": timeout})
        if self.error is not None:
            raise self.error
        return self.response


def _score(notes: list[ReferenceNote]) -> ReferenceScore:
    return ReferenceScore(
        title="Test Song",
        artist="Metallica",
        default_bpm=120.0,
        time_signature="4/4",
        tuning_midi=[40, 45, 50, 55, 59, 64],
        events=notes,
    )


def _log_body(text: str) -> str:
    """Saved-log Markdown with the trailing telemetry comment removed."""
    return text.split("<!-- telemetry:")[0].strip()


def _graded_statuses(report: DiffReport) -> set[str]:
    """Verdict codes across every measure the report surfaces.

    v1.5 ranks focus bars by continuous severity, so a take that played nothing
    wrong contributes no `worst_measures` at all — its bars appear in
    `best_measures` instead. Reading both blocks keeps these CLI assertions about
    what was judged, rather than about how badly it was judged.
    """
    return {
        ev.status
        for summary in (*report.worst_measures, *report.best_measures)
        for ev in summary.events
    }


def _graded_measures(report: DiffReport) -> set[int]:
    """Measure numbers the report names in either block."""
    return {summary.measure for summary in (*report.worst_measures, *report.best_measures)}


def _note(
    measure: int,
    start_ms: float,
    midi: int,
    *,
    string: int = 1,
    is_bend: bool = False,
    chord_group_id: str | None = None,
) -> ReferenceNote:
    return ReferenceNote(
        event_id=f"ref-{measure}-{int(start_ms)}-{string}-{midi}",
        measure=measure,
        beat=0.0,
        tick=0,
        start_ms=start_ms,
        duration_ms=100.0,
        bpm=120.0,
        midi_note=midi,
        string=string,
        fret=3,
        chord_group_id=chord_group_id,
        is_bend=is_bend,
        bend_semitones=2.0 if is_bend else 0.0,
    )


# ---------------------------------------------------------------- coach core


def test_payload_matches_ollama_chat_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = _Recorder()
    monkeypatch.setattr(coach.httpx, "post", recorder)

    generate_coaching_report(_report())

    assert len(recorder.calls) == 1
    call = recorder.calls[0]
    assert call["url"] == DEFAULT_OLLAMA_URL
    assert call["timeout"] == DEFAULT_TIMEOUT

    payload = call["json"]
    assert payload["model"] == DEFAULT_MODEL
    assert payload["stream"] is False
    # VRAM must be released after inference: the CLI calls the coach once per take.
    assert payload["keep_alive"] == KEEP_ALIVE == "30s"
    assert payload["options"] == {"temperature": COACH_TEMPERATURE}
    assert COACH_TEMPERATURE == 0.3

    roles = [message["role"] for message in payload["messages"]]
    assert roles == ["system", "user"]

    system = payload["messages"][0]["content"]
    user = payload["messages"][1]["content"]
    assert system == SYSTEM_PROMPT
    # The skeleton comes first, the digested telemetry second, and no JSON at all.
    assert user.startswith(coach.USER_PROMPT_TEMPLATE)
    assert user.endswith(coach.report_summary(_report()))
    assert "{" not in user
    assert "DiffReport" not in user


def test_user_message_carries_no_raw_json_or_event_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    """`qwen2.5:14b` recited `"ref-31-960-5-59"` from the JSON payload; none may appear."""
    recorder = _Recorder()
    monkeypatch.setattr(coach.httpx, "post", recorder)

    generate_coaching_report(_report())

    user = recorder.calls[0]["json"]["messages"][1]["content"]
    for event_id in ("ref-3-0-6-40", "ref-3-480-5-45", "ref-5-0-3-55", "ref-5-0-2-60"):
        assert event_id not in user
    for field in (
        "overall_accuracy_pct",
        "mean_timing_drift_ms",
        "timing_jitter_ms",
        "worst_measures",
        "ref_event_id",
        "technique_flags",
        "accuracy_pct",
    ):
        assert field not in user


def test_payload_floats_are_rounded_to_one_decimal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Qwen must never see 15-digit floats from the evaluator."""
    recorder = _Recorder()
    monkeypatch.setattr(coach.httpx, "post", recorder)

    messy = DiffReport(
        song_title="Iron Man",
        tempo_scale=1.0,
        overall_accuracy_pct=61.53846153846154,
        mean_timing_drift_ms=-19.23076923076923,
        timing_jitter_ms=8.752941176470588,
        palm_mute_accuracy_pct=100.0,
        bend_accuracy_pct=66.66666666666666,
        worst_measures=[
            MeasureSummary(
                measure=9,
                accuracy_pct=72.72727272727273,
                mean_timing_error_ms=-10.7654321,
                std_timing_error_ms=3.141592653589793,
                events=[
                    EvaluatedEvent(
                        ref_event_id="ref-9-0-3-55",
                        measure=9,
                        status="WRONG_PITCH",
                        timing_error_ms=0.0,
                        pitch_error_cents=-1075.788563489914,
                    ),
                ],
            ),
        ],
    )

    generate_coaching_report(messy)

    user = recorder.calls[0]["json"]["messages"][1]["content"]
    assert coach.PAYLOAD_DECIMALS == 1
    assert "-1075.788563489914" not in user
    assert "1075.8 cents low" in user
    assert re.search(r"\d+\.\d{2,}", user) is None
    # Measure numbers stay integers, quoted as "Bar 9".
    assert "Bar 9:" in user


def test_both_prompts_restate_the_headings_and_plain_english() -> None:
    for heading in REQUIRED_SECTIONS:
        assert heading in SYSTEM_PROMPT
        assert heading in coach.USER_PROMPT_TEMPLATE
    lowered_user = coach.USER_PROMPT_TEMPLATE.lower()
    assert "exactly this skeleton" in lowered_user
    assert "nothing else" in lowered_user
    assert "no text before the first heading" in lowered_user
    # Neither message names a raw verdict code at all: the ban is generic, so
    # `qwen2.5:14b` has nothing in the prompt to recite.
    codes = (
        "WRONG_PITCH",
        "MISSED",
        "EARLY",
        "LATE",
        "EXTRA_NOTE",
        "UNDER_BENT",
        "OVER_BENT",
        "MISSING_PALM_MUTE",
    )
    for code in codes:
        assert code not in SYSTEM_PROMPT
        assert code not in coach.USER_PROMPT_TEMPLATE
    assert "never output internal verdict codes" in SYSTEM_PROMPT.lower()
    lowered_system = SYSTEM_PROMPT.lower()
    for phrase in ("rushing", "dragging", "wrong fretted note", "note never played", "extra note"):
        assert phrase in lowered_system
        assert phrase in lowered_user
    assert "never write an internal code name" in lowered_user
    assert "palm mute" in lowered_user
    assert "rushing" in lowered_user
    assert "one decimal" in lowered_user or "as printed" in lowered_user
    assert "{" not in coach.USER_PROMPT_TEMPLATE
    assert "15" not in coach.USER_PROMPT_TEMPLATE  # no example of a long float


def test_status_vocabulary_covers_every_verdict_code() -> None:
    assert set(coach.STATUS_PLAIN_ENGLISH) == {
        "HIT",
        "EARLY",
        "LATE",
        "WRONG_PITCH",
        "MISSED",
        "EXTRA_NOTE",
        "UNDER_BENT",
        "OVER_BENT",
        "MISSING_PALM_MUTE",
    }
    assert coach.STATUS_PLAIN_ENGLISH["WRONG_PITCH"].startswith("wrong fretted note")
    assert coach.STATUS_PLAIN_ENGLISH["MISSED"] == "note never played"


def test_system_prompt_describes_the_telemetry_and_diagnoses_issues() -> None:
    for heading in REQUIRED_SECTIONS:
        assert heading in SYSTEM_PROMPT
    for vocabulary in ("Worst bars, worst first", "bend undershot", "no palm mute", "extra note"):
        assert vocabulary in SYSTEM_PROMPT
    # Biomechanical translation, not JSON recitation.
    for phrase in ("picking-hand", "multi-finger", "chord", "rushing"):
        assert phrase in SYSTEM_PROMPT.lower()


def test_prompt_focus_caps_at_two_or_three_bottlenecks() -> None:
    """At most three habits and three focus bars, in both messages.

    Both prompts wrap, so the phrases are matched on whitespace-normalised text: the
    contract is the wording, not the line breaks.
    """
    flattened_system = " ".join(SYSTEM_PROMPT.split())
    flattened_user = " ".join(coach.USER_PROMPT_TEMPLATE.split())
    assert "2–3 items max" in flattened_system
    assert "2–3 focus spots in ranked order" in flattened_system
    assert "two or three items, never more than three" in flattened_user.lower()
    assert "two or three bars" in flattened_user.lower()
    assert "never output internal verdict codes" in flattened_system.lower()
    assert "json field name" in flattened_system.lower()
    assert "json field name" in flattened_user.lower()
    assert "never invent a bar number" in flattened_user.lower()


def test_summary_reports_every_headline_metric_in_plain_english() -> None:
    summary = coach.report_summary(_report())
    lines = summary.splitlines()
    assert lines[0] == "Take: Master of Puppets"
    # The tier and its clean window come first, so the coach calibrates its tone
    # before it reads the numbers.
    assert lines[1] == "Difficulty tier: normal"
    assert lines[2] == "Clean timing window: +/-85.0 ms (offsets inside it were scored as clean hits)"
    assert coach.CLEAN_BAND_MS == 85.0
    assert coach.DEFAULT_DIFFICULTY_LABEL == "normal"
    assert "Clean score: 62.5% of reference notes" in lines
    assert "Tempo: 1.0x the tab tempo" in lines
    assert "Mean timing drift: -90.0 ms (ahead of the beat — rushing)" in lines
    assert "Drift spread (jitter): 18.7 ms" in lines
    assert "Palm mute accuracy: 70.0%" in lines
    assert "Bend accuracy: 50.0%" in lines
    for code in coach.STATUS_PLAIN_ENGLISH:
        assert code not in summary
    assert "ref-" not in summary
    assert "{" not in summary


def test_summary_drift_direction_reads_the_sign() -> None:
    def drifted(drift: float, hit_band_ms: float = coach.CLEAN_BAND_MS) -> str:
        return coach.report_summary(
            _report().model_copy(update={"mean_timing_drift_ms": drift}),
            hit_band_ms=hit_band_ms,
        ).splitlines()[5]

    assert "behind the beat — dragging" in drifted(90.0)
    assert "ahead of the beat — rushing" in drifted(-90.0)
    assert "centred on the beat" in drifted(0.0)
    # The same drift reads differently per tier: 62 ms is centred at `normal`
    # (band 85) but rushing at `strict` (band 55).
    assert "centred on the beat" in drifted(-62.0)
    assert "ahead of the beat — rushing" in drifted(-62.0, hit_band_ms=55.0)


def test_summary_groups_chord_notes_at_one_moment() -> None:
    """Three reference notes sharing a beat are one chord, not three failures."""
    report = DiffReport(
        song_title="Iron Man",
        tempo_scale=1.0,
        overall_accuracy_pct=40.0,
        mean_timing_drift_ms=-90.0,
        timing_jitter_ms=2.0,
        palm_mute_accuracy_pct=0.0,
        bend_accuracy_pct=100.0,
        worst_measures=[
            MeasureSummary(
                measure=31,
                accuracy_pct=33.333333333333336,
                mean_timing_error_ms=-90.0,
                std_timing_error_ms=1.0,
                events=[
                    EvaluatedEvent(
                        ref_event_id="ref-31-960-5-59",
                        measure=31,
                        status="EARLY",
                        timing_error_ms=-90.0,
                        technique_flags=["MISSING_PALM_MUTE"],
                    ),
                    EvaluatedEvent(
                        ref_event_id="ref-31-960-4-55",
                        measure=31,
                        status="EARLY",
                        timing_error_ms=-91.2,
                    ),
                    EvaluatedEvent(
                        ref_event_id="ref-31-960-3-50",
                        measure=31,
                        status="MISSED",
                        timing_error_ms=0.0,
                    ),
                ],
            ),
        ],
    )

    summary = coach.report_summary(report)
    assert "3 notes at" not in summary  # two played notes plus one miss
    assert "2 notes at -90.6 ms: rushing by 90.6 ms, no palm mute, the string rang open" in summary
    assert "1 note never played in this bar" in summary
    assert "ref-31-960-5-59" not in summary


def test_summary_of_a_clean_bar_says_so() -> None:
    report = DiffReport(
        song_title="Clean Take",
        tempo_scale=1.0,
        overall_accuracy_pct=100.0,
        mean_timing_drift_ms=0.0,
        timing_jitter_ms=0.0,
        palm_mute_accuracy_pct=100.0,
        bend_accuracy_pct=100.0,
        worst_measures=[
            MeasureSummary(
                measure=1,
                accuracy_pct=100.0,
                mean_timing_error_ms=0.0,
                std_timing_error_ms=0.0,
                events=[
                    EvaluatedEvent(
                        ref_event_id="ref-1-0-1-40", measure=1, status="HIT", timing_error_ms=0.0
                    )
                ],
            )
        ],
    )
    summary = coach.report_summary(report)
    assert "- Bar 1: 100.0% accurate, mean 0.0 ms, spread 0.0 ms" in summary
    assert "note at 0.0 ms: on the beat" in summary
    assert "rushing" not in summary
    assert "dragging" not in summary


def test_summary_of_no_worst_measures_is_still_readable() -> None:
    report = DiffReport(
        song_title="Empty",
        overall_accuracy_pct=0.0,
        mean_timing_drift_ms=0.0,
        timing_jitter_ms=0.0,
        palm_mute_accuracy_pct=100.0,
        bend_accuracy_pct=100.0,
    )
    assert "Worst bars, worst first: none recorded" in coach.report_summary(report)


def test_summary_of_a_bar_with_no_verdicts_says_so() -> None:
    report = DiffReport(
        song_title="Sparse",
        overall_accuracy_pct=0.0,
        mean_timing_drift_ms=0.0,
        timing_jitter_ms=0.0,
        palm_mute_accuracy_pct=100.0,
        bend_accuracy_pct=100.0,
        worst_measures=[
            MeasureSummary(
                measure=7, accuracy_pct=0.0, mean_timing_error_ms=0.0, std_timing_error_ms=0.0
            )
        ],
    )
    assert "no verdicts recorded in this bar" in coach.report_summary(report)


def test_summary_lists_best_bars_cleanest_first() -> None:
    """Positive reinforcement: the cleanest bars get their own telemetry block."""
    summary = coach.report_summary(_report())
    assert "Best bars, cleanest first:" in summary
    assert "- Bar 7: 100.0% accurate, mean -2.0 ms" in summary
    assert "- Bar 12: 100.0% accurate, mean 4.5 ms" in summary
    # Best bars come before the problems, so section 1 opens on what landed.
    assert summary.index("Best bars") < summary.index("Worst bars")
    for code in coach.STATUS_PLAIN_ENGLISH:
        assert code not in summary
    assert "ref-" not in summary
    assert "{" not in summary
    assert re.search(r"\d+\.\d{2,}", summary) is None


def test_summary_omits_the_best_block_when_no_bar_is_clean() -> None:
    report = _report().model_copy(update={"best_measures": []})
    assert "Best bars" not in coach.report_summary(report)
    assert "Worst bars, worst first:" in coach.report_summary(report)


def test_summary_keeps_best_bars_when_nothing_is_worst() -> None:
    report = DiffReport(
        song_title="Clean Take",
        overall_accuracy_pct=100.0,
        mean_timing_drift_ms=0.0,
        timing_jitter_ms=0.0,
        palm_mute_accuracy_pct=100.0,
        bend_accuracy_pct=100.0,
        best_measures=[
            MeasureSummary(
                measure=4, accuracy_pct=100.0, mean_timing_error_ms=-3.0, std_timing_error_ms=0.0
            )
        ],
    )
    summary = coach.report_summary(report)
    assert "- Bar 4: 100.0% accurate, mean -3.0 ms" in summary
    assert "Worst bars, worst first: none recorded" in summary


def test_both_prompts_ask_for_the_cleanest_bars_in_section_one() -> None:
    assert "Best bars, cleanest first" in SYSTEM_PROMPT
    assert "Best bars" in coach.USER_PROMPT_TEMPLATE
    lowered_system = " ".join(SYSTEM_PROMPT.split()).lower()
    lowered_user = " ".join(coach.USER_PROMPT_TEMPLATE.split()).lower()
    # The praise block is quoted by its telemetry heading in both messages, so the
    # model cannot invent a bar name it was never given.
    assert "best bars, cleanest first" in lowered_system
    assert "best bars, cleanest first" in lowered_user
    # Section 1 is where the reinforcement belongs, before the bottlenecks.
    section_one = coach.USER_PROMPT_TEMPLATE.split("## 2.")[0]
    assert "Best bars" in section_one
    assert "{" not in coach.USER_PROMPT_TEMPLATE
    for code in ("WRONG_PITCH", "MISSED", "EARLY", "LATE", "EXTRA_NOTE"):
        assert code not in coach.USER_PROMPT_TEMPLATE


def test_user_message_names_best_bars_without_leaking_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = _Recorder()
    monkeypatch.setattr(coach.httpx, "post", recorder)

    generate_coaching_report(_report())

    user = recorder.calls[0]["json"]["messages"][1]["content"]
    assert "- Bar 7: 100.0% accurate, mean -2.0 ms" in user
    assert "best_measures" not in user
    assert "accuracy_pct" not in user
    assert "ref-7-0-6-40" not in user


def test_prompts_require_both_gauges_and_the_pocket_in_section_one() -> None:
    """Section 1 must open with the exact printed figures, not a vague summary.

    The live `ai.wav` run had `qwen2.5:14b` inventing a win ("Bar 1 was clean") from
    telemetry that named no clean bar, so the two gauges, the clean score and the
    pocket are demanded by name in Section 1 of both messages, and borrowing a worst
    bar as praise is forbidden in both.
    """
    system_section_one = SYSTEM_PROMPT.split("- Section 1")[1].split("- Section 2")[0]
    user_section_one = coach.USER_PROMPT_TEMPLATE.split("## 2.")[0]
    for block in (system_section_one, user_section_one):
        for figure in (
            "Fretted notes correct",
            "Notes on the pulse",
            "Clean score",
            "Timing pocket held",
        ):
            assert figure in block
    assert (
        "which of the two gauges is the real problem"
        in " ".join(coach.USER_PROMPT_TEMPLATE.split()).lower()
    )

    lowered_system = " ".join(SYSTEM_PROMPT.split()).lower()
    lowered_user = " ".join(coach.USER_PROMPT_TEMPLATE.split()).lower()
    assert "clean-win threshold" in lowered_system
    assert "clean-win threshold" in lowered_user
    # Borrowing praise from the focus block is banned in both messages, and only the
    # printed win block may be cited.
    assert "never borrow a bar" in lowered_system
    assert "never borrow a bar" in lowered_user
    assert "praise only bars" in lowered_system
    assert "praise only bars" in lowered_user


def test_prompts_ban_piano_terminology_and_prescribe_guitar_methods() -> None:
    """Piano practice vocabulary has no meaning on a guitar rig.

    `qwen2.5:14b` answered a live take with "practice hands-separate then
    hands-together", which describes two independent practice voices that do not
    exist on electric guitar. Both messages now name the terms only inside a ban and
    list authentic guitar methods instead.
    """
    for prompt in (SYSTEM_PROMPT, coach.USER_PROMPT_TEMPLATE):
        # Both messages wrap, so the ban sentence is found in whitespace-normalised
        # text: each term appears once, and only inside a sentence that says "never".
        flattened = " ".join(prompt.split())
        assert "piano" in flattened.lower()
        for term in ("hands-separate", "hands-together"):
            assert prompt.count(term) == 1
            ban_sentence = next(
                sentence for sentence in re.split(r"[.;]\s+", flattened) if term in sentence
            )
            assert "never" in ban_sentence.lower()
        assert "silent fretting-hand shape transitions" in flattened.lower()
        assert "muted-string picking sync" in flattened.lower()
        assert "slow riff looping" in flattened.lower()


def test_prompts_handle_double_struck_notes_and_vibrato_apart_from_bleed() -> None:
    """v1.7 splits surviving extra notes into two habits with opposite fixes.

    The evaluator reports `Double-struck notes or vibrato re-triggers` when a pitch is
    struck again inside its own sustain, and `Unmuted string bleed` when the pitch is not
    in the tab at all. Answering both with muting would send the player to the wrong hand,
    so both messages name the re-trigger habit and prescribe steady picking control and a
    narrower vibrato width, while bleed keeps palm and index-finger muting.
    """
    for prompt in (SYSTEM_PROMPT, coach.USER_PROMPT_TEMPLATE):
        lowered = " ".join(prompt.split()).lower()
        assert "double-struck notes or vibrato re-triggers" in lowered
        assert "steady picking control" in lowered
        assert "vibrato width" in lowered
        assert "unmuted string bleed" in lowered
        assert "double-struck note or vibrato re-trigger" in lowered

    retrigger_line = next(
        line for line in SYSTEM_PROMPT.splitlines() if line.startswith("- Double-struck")
    )
    assert "one clean down-up stroke per note" in retrigger_line
    assert "vibrato width" in retrigger_line
    assert "Do not answer this habit with open-string muting" in retrigger_line

    bleed_line = next(
        line for line in SYSTEM_PROMPT.splitlines()
        if line.startswith("- Unmuted string bleed")
    )
    assert "palm damping" in bleed_line
    assert "index-finger muting" in bleed_line
    assert "vibrato" not in bleed_line

    # The new wording carries no internal code, event id or JSON field name.
    for code in ("EXTRA_NOTE", "MISSED", "EARLY", "LATE", "detected_habits"):
        assert code not in SYSTEM_PROMPT
        assert code not in coach.USER_PROMPT_TEMPLATE


def test_summary_prints_the_retrigger_habit_and_keeps_bleed_separate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both extra-note habits reach the model as distinct lines, nothing else changes."""
    report = _learner_report().model_copy(
        update={
            "detected_habits": [
                "Double-struck notes or vibrato re-triggers — 6 extra triggers across 4 bars.",
                "Unmuted string bleed — 5 extra notes the tab does not contain, across 3 bars.",
            ]
        }
    )
    summary = coach.report_summary(report)
    lines = summary.splitlines()
    assert "- Double-struck notes or vibrato re-triggers — 6 extra triggers across 4 bars." in lines
    assert "- Unmuted string bleed — 5 extra notes the tab does not contain, across 3 bars." in lines
    assert lines.index("- Double-struck notes or vibrato re-triggers — 6 extra triggers across 4 bars.") < lines.index(
        "- Unmuted string bleed — 5 extra notes the tab does not contain, across 3 bars."
    )

    recorder = _Recorder()
    monkeypatch.setattr(coach.httpx, "post", recorder)
    coach.generate_coaching_report(report)
    user = recorder.calls[0]["json"]["messages"][1]["content"]
    assert "Double-struck notes or vibrato re-triggers" in user
    assert "EXTRA_NOTE" not in user
    assert "{" not in user


def test_report_json_remains_available_for_diagnostics() -> None:
    """The rounded JSON stays public for log inspection, but is never the prompt body."""
    dumped = json.loads(coach.report_json(_report()))
    assert dumped["worst_measures"][0]["mean_timing_error_ms"] == -92.0
    assert dumped["worst_measures"][0]["measure"] == 9 or dumped["worst_measures"][0]["measure"] == 3


def test_prompt_names_only_fields_the_payload_actually_carries() -> None:
    """Nothing in the prompts may ask the model for data the telemetry does not show.

    `EvaluatedEvent` deliberately carries no `chord_group_id` (it lives on
    `ReferenceNote`), and the telemetry shows no onset time, raw MIDI number or
    reference field names, so a prompt that implied those exist would invite invented
    data. v1.5 does show fingering, but only inside the ASCII tab shapes of the focus
    bars, which the prompt says explicitly.
    """
    payload_fields = (
        set(DiffReport.model_fields)
        | set(MeasureSummary.model_fields)
        | set(EvaluatedEvent.model_fields)
    )
    mentioned = set(re.findall(r"`([a-z][a-z0-9_]*)`", SYSTEM_PROMPT))
    assert mentioned - payload_fields == set()
    assert {"status", "technique_flags", "timing_error_ms", "pitch_error_cents"} <= payload_fields
    summary = coach.report_summary(_report())
    for absent in ("chord_group_id", "midi_note", "start_ms", "onset time", "string number"):
        assert absent not in summary
    # Frets and strings exist only inside the ASCII tab lines the prompts point at.
    assert "never invent frets, strings, or bars not printed in the summary" in SYSTEM_PROMPT
    assert "ascii tab snippet" in SYSTEM_PROMPT.lower()
    assert "tab shape" in coach.USER_PROMPT_TEMPLATE


def test_serialized_report_contains_no_reference_only_fields() -> None:
    """The report handed to the CLI is a verdict summary, not a reference dump."""
    dumped = _report().model_dump_json()
    for field in ("chord_group_id", "midi_note", "start_ms", "tick", "duration_ms", "bpm"):
        assert field not in dumped
    # v1.5 adds fret/rhythm gauges as percentages; they are not fingering data.
    assert "fret_accuracy_pct" in dumped


def test_model_and_url_are_overridable(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = _Recorder()
    monkeypatch.setattr(coach.httpx, "post", recorder)

    generate_coaching_report(_report(), model="qwen2.5:7b", ollama_url="http://host:1234/api/chat")

    call = recorder.calls[0]
    assert call["url"] == "http://host:1234/api/chat"
    assert call["json"]["model"] == "qwen2.5:7b"


def test_returns_stripped_markdown_content(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        coach.httpx, "post", _Recorder(_chat_response("  ## 1. Take Summary & Score\n\nbody\n  "))
    )

    assert generate_coaching_report(_report()) == "## 1. Take Summary & Score\n\nbody"


@pytest.mark.parametrize(
    "error, expected",
    [
        (httpx.ConnectError("connection refused"), "cannot reach Ollama"),
        (httpx.TimeoutException("slow"), "timed out"),
        (httpx.HTTPError("boom"), "HTTP failure"),
    ],
)
def test_transport_errors_become_coach_service_error(
    monkeypatch: pytest.MonkeyPatch, error: Exception, expected: str
) -> None:
    monkeypatch.setattr(coach.httpx, "post", _Recorder(error=error))

    with pytest.raises(CoachServiceError) as excinfo:
        generate_coaching_report(_report())
    assert expected in str(excinfo.value)
    assert excinfo.value.__cause__ is error


def test_connection_error_names_the_recovery_commands(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(coach.httpx, "post", _Recorder(error=httpx.ConnectError("refused")))

    with pytest.raises(CoachServiceError) as excinfo:
        generate_coaching_report(_report(), model="qwen2.5:14b")
    message = str(excinfo.value)
    assert "ollama serve" in message
    assert "ollama pull qwen2.5:14b" in message


def test_http_error_status_surfaces_ollama_error_field(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        coach.httpx,
        "post",
        _Recorder(httpx.Response(500, json={"error": "model not found: qwen2.5:99b"})),
    )

    with pytest.raises(CoachServiceError) as excinfo:
        generate_coaching_report(_report())
    assert "HTTP 500" in str(excinfo.value)
    assert "model not found" in str(excinfo.value)


def test_http_error_status_with_plain_body_is_still_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(coach.httpx, "post", _Recorder(httpx.Response(502, text="bad gateway")))

    with pytest.raises(CoachServiceError) as excinfo:
        generate_coaching_report(_report())
    assert "bad gateway" in str(excinfo.value)


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, text="not json"),
        httpx.Response(200, json=[1, 2, 3]),
        httpx.Response(200, json={"message": {"content": ""}}),
        httpx.Response(200, json={"message": None}),
        httpx.Response(200, json={"done": True}),
    ],
)
def test_malformed_or_empty_bodies_raise(monkeypatch: pytest.MonkeyPatch, response: httpx.Response) -> None:
    monkeypatch.setattr(coach.httpx, "post", _Recorder(response))

    with pytest.raises(CoachServiceError):
        generate_coaching_report(_report())


def test_non_positive_timeout_is_rejected_without_a_request(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = _Recorder()
    monkeypatch.setattr(coach.httpx, "post", recorder)

    with pytest.raises(CoachServiceError):
        generate_coaching_report(_report(), timeout=0.0)
    assert recorder.calls == []


def test_core_modules_stay_cli_free() -> None:
    import ast

    tree = ast.parse(Path("core/coach.py").read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])

    assert imported == {"__future__", "json", "typing", "httpx", "core"}
    assert not any(node for node in ast.walk(tree) if isinstance(node, ast.Call)
                   and getattr(node.func, "id", None) in {"print", "input"})


# ---------------------------------------------------------------- CLI


@pytest.fixture()
def tab_file(tmp_path: Path) -> Path:
    path = tmp_path / "song.gp5"
    path.write_bytes(b"not a real tab, the parser is patched")
    return path


@pytest.fixture()
def di_file(tmp_path: Path) -> Path:
    path = tmp_path / "take.wav"
    path.write_bytes(b"RIFF stub")
    return path


def _track_entries() -> list[dict]:
    return [
        {"index": 0, "name": "Lead Guitar", "instrument": "Guitar (Standard)",
         "tuning_midi": [40, 45, 50, 55, 59, 64], "string_count": 6, "measure_count": 32,
         "is_percussion": False},
        {"index": 1, "name": "Drums", "instrument": "Drums", "tuning_midi": [],
         "string_count": 0, "measure_count": 32, "is_percussion": True},
    ]


def test_tracks_renders_table(monkeypatch: pytest.MonkeyPatch, tab_file: Path) -> None:
    # Rich crops cells to the terminal width; give the table room to show tuning.
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setattr(cli, "list_tracks", lambda _path: _track_entries())

    result = runner.invoke(cli.app, ["tracks", str(tab_file)])

    assert result.exit_code == 0
    assert "Lead Guitar" in result.stdout
    assert "Guitar (Standard)" in result.stdout
    assert "32" in result.stdout
    assert "Drums" in result.stdout
    # Tuning is shown low→high, matching the schema convention.
    assert "40, 45, 50, 55, 59, 64" in result.stdout


def test_tracks_reports_parse_error_and_exits_1(monkeypatch: pytest.MonkeyPatch, tab_file: Path) -> None:
    def boom(_path: Path) -> list[dict]:
        raise TabParseError("unsupported tab format '.gp5'")

    monkeypatch.setattr(cli, "list_tracks", boom)

    result = runner.invoke(cli.app, ["tracks", str(tab_file)])
    assert result.exit_code == 1
    assert "unsupported tab format" in result.stdout


def test_analyze_aligns_count_in_and_scores_every_note(
    monkeypatch: pytest.MonkeyPatch, tab_file: Path, di_file: Path, tmp_path: Path
) -> None:
    captured: list[DiffReport] = []

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "list_tracks", lambda _path: _track_entries())
    monkeypatch.setattr(
        cli, "parse_tab", lambda _path, track_index=0: _score([_note(1, 0.0, 40), _note(1, 250.0, 45), _note(1, 500.0, 50)])
    )
    # Onsets start after a count-in: 200 ms of silence before the first pick.
    monkeypatch.setattr(
        cli,
        "transcribe_di",
        lambda _path: [StudentEvent(onset_ms=200.0, offset_ms=300.0, midi_note=40),
                       StudentEvent(onset_ms=450.0, offset_ms=550.0, midi_note=45),
                       StudentEvent(onset_ms=700.0, offset_ms=800.0, midi_note=50)],
    )

    def fake_coach(report: DiffReport, **_kwargs: object) -> str:
        captured.append(report)
        return "\n".join(REQUIRED_SECTIONS)

    monkeypatch.setattr(cli, "generate_coaching_report", fake_coach)

    result = runner.invoke(cli.app, ["analyze", "--tab", str(tab_file), "--track", "0", "--di", str(di_file)])

    assert result.exit_code == 0
    assert len(captured) == 1
    report = captured[0]
    assert report.overall_accuracy_pct == 100.0
    assert report.mean_timing_drift_ms == 0.0
    assert report.song_title == "Test Song"
    assert "Wins & Progress" in result.stdout

    logs = list((tmp_path / "practice_logs").glob("*.md"))
    assert len(logs) == 1
    assert logs[0].name.startswith("test-song-")
    assert re.search(r"test-song-\d{8}-\d{6}\.md", logs[0].name)
    assert _log_body(logs[0].read_text(encoding="utf-8")) == "\n".join(REQUIRED_SECTIONS)
    # The telemetry comment at the bottom is what the next take of the same song
    # reads back to compute a progress delta.
    assert cli._parse_telemetry(logs[0].read_text(encoding="utf-8")) is not None
    assert str(logs[0]) in result.stdout or logs[0].name in result.stdout


def test_analyze_flushes_unplayed_notes_as_missed(
    monkeypatch: pytest.MonkeyPatch, tab_file: Path, di_file: Path, tmp_path: Path
) -> None:
    captured: list[DiffReport] = []

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "list_tracks", lambda _path: _track_entries())
    monkeypatch.setattr(
        cli, "parse_tab", lambda _path, track_index=0: _score([_note(1, 0.0, 40), _note(1, 250.0, 45)])
    )
    monkeypatch.setattr(cli, "transcribe_di", lambda _path: [StudentEvent(onset_ms=0.0, offset_ms=100.0, midi_note=40)])
    monkeypatch.setattr(
        cli, "generate_coaching_report", lambda report, **_k: captured.append(report) or "# ok"
    )

    result = runner.invoke(cli.app, ["analyze", "--tab", str(tab_file), "--di", str(di_file)])

    assert result.exit_code == 0
    statuses = _graded_statuses(captured[0])
    # `generate_report()` flushes the note the student never played.
    assert statuses == {"HIT", "MISSED"}
    assert captured[0].overall_accuracy_pct == 50.0


def test_analyze_honours_tempo_scale(
    monkeypatch: pytest.MonkeyPatch, tab_file: Path, di_file: Path, tmp_path: Path
) -> None:
    captured: list[DiffReport] = []

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "list_tracks", lambda _path: _track_entries())
    # Student played twice as fast: 125 ms apart where the tab says 250 ms.
    monkeypatch.setattr(
        cli, "parse_tab", lambda _path, track_index=0: _score([_note(1, 0.0, 40), _note(1, 250.0, 45)])
    )
    monkeypatch.setattr(
        cli, "transcribe_di", lambda _path: [StudentEvent(onset_ms=0.0, offset_ms=50.0, midi_note=40),
                                             StudentEvent(onset_ms=125.0, offset_ms=175.0, midi_note=45)]
    )
    monkeypatch.setattr(
        cli, "generate_coaching_report", lambda report, **_k: captured.append(report) or "# ok"
    )

    result = runner.invoke(cli.app, ["analyze", "--tab", str(tab_file), "--di", str(di_file), "--tempo-scale", "2.0"])

    assert result.exit_code == 0
    assert captured[0].tempo_scale == 2.0
    assert captured[0].overall_accuracy_pct == 100.0


def test_analyze_passes_model_to_the_coach(
    monkeypatch: pytest.MonkeyPatch, tab_file: Path, di_file: Path, tmp_path: Path
) -> None:
    seen: dict[str, object] = {}

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "list_tracks", lambda _path: _track_entries())
    monkeypatch.setattr(cli, "parse_tab", lambda _path, track_index=0: _score([_note(1, 0.0, 40)]))
    monkeypatch.setattr(cli, "transcribe_di", lambda _path: [StudentEvent(onset_ms=0.0, offset_ms=50.0, midi_note=40)])

    def fake_coach(_report: DiffReport, **kwargs: object) -> str:
        seen.update(kwargs)
        return "# ok"

    monkeypatch.setattr(cli, "generate_coaching_report", fake_coach)

    result = runner.invoke(cli.app, ["analyze", "--tab", str(tab_file), "--di", str(di_file), "--model", "qwen2.5:7b"])

    assert result.exit_code == 0
    assert seen["model"] == "qwen2.5:7b"


def test_analyze_silences_transcriber_chatter_unless_verbose(
    monkeypatch: pytest.MonkeyPatch, tab_file: Path, di_file: Path, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "list_tracks", lambda _path: _track_entries())
    monkeypatch.setattr(cli, "parse_tab", lambda _path, track_index=0: _score([_note(1, 0.0, 40)]))

    def chatty(_path: Path) -> list[StudentEvent]:
        print("Predicting MIDI for /tmp/x.wav...")
        return [StudentEvent(onset_ms=0.0, offset_ms=50.0, midi_note=40)]

    monkeypatch.setattr(cli, "transcribe_di", chatty)
    monkeypatch.setattr(cli, "generate_coaching_report", lambda *_a, **_k: "# ok")

    quiet = runner.invoke(cli.app, ["analyze", "--tab", str(tab_file), "--di", str(di_file)])
    assert quiet.exit_code == 0
    assert "Predicting MIDI" not in quiet.stdout

    loud = runner.invoke(cli.app, ["analyze", "--tab", str(tab_file), "--di", str(di_file), "--verbose"])
    assert loud.exit_code == 0
    assert "Predicting MIDI" in loud.stdout


def test_analyze_writes_explicit_out_path(monkeypatch: pytest.MonkeyPatch, tab_file: Path, di_file: Path, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "list_tracks", lambda _path: _track_entries())
    monkeypatch.setattr(cli, "parse_tab", lambda _path, track_index=0: _score([_note(1, 0.0, 40)]))
    monkeypatch.setattr(cli, "transcribe_di", lambda _path: [StudentEvent(onset_ms=0.0, offset_ms=50.0, midi_note=40)])
    monkeypatch.setattr(cli, "generate_coaching_report", lambda *_a, **_k: "# drilled")

    out = tmp_path / "reports" / "my-report.md"
    result = runner.invoke(cli.app, ["analyze", "--tab", str(tab_file), "--di", str(di_file), "--out", str(out)])

    assert result.exit_code == 0
    assert _log_body(out.read_text(encoding="utf-8")) == "# drilled"
    assert cli._parse_telemetry(out.read_text(encoding="utf-8")) is not None
    assert not (tmp_path / "practice_logs").exists()


def test_analyze_reports_log_write_failure_and_still_shows_the_report(
    monkeypatch: pytest.MonkeyPatch, tab_file: Path, di_file: Path, tmp_path: Path
) -> None:
    """A blocked log path must not crash after the advice is on screen."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "practice_logs").write_text("not a directory", encoding="utf-8")
    monkeypatch.setattr(cli, "list_tracks", lambda _path: _track_entries())
    monkeypatch.setattr(cli, "parse_tab", lambda _path, track_index=0: _score([_note(1, 0.0, 40)]))
    monkeypatch.setattr(cli, "transcribe_di", lambda _path: [StudentEvent(onset_ms=0.0, offset_ms=50.0, midi_note=40)])
    monkeypatch.setattr(cli, "generate_coaching_report", lambda *_a, **_k: "\n".join(REQUIRED_SECTIONS))

    result = runner.invoke(cli.app, ["analyze", "--tab", str(tab_file), "--di", str(di_file)])

    assert result.exit_code == 1
    assert "Wins & Progress" in result.stdout
    assert "could not write the practice log" in result.stdout


def test_analyze_drops_trailing_measures_the_take_never_reached(
    monkeypatch: pytest.MonkeyPatch, tab_file: Path, di_file: Path, tmp_path: Path
) -> None:
    """A 45-second practice take of a long song must not be scored as 0%."""
    captured: list[DiffReport] = []

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "list_tracks", lambda _path: _track_entries())
    # Six measures at 500 ms per note; the take stops partway through measure 2.
    monkeypatch.setattr(
        cli,
        "parse_tab",
        lambda _path, track_index=0: _score(
            [_note(m, (m - 1) * 2000.0 + offset, 40 + offset // 250)
             for m in range(1, 7)
             for offset in (0.0, 500.0, 1000.0, 1500.0)]
        ),
    )
    monkeypatch.setattr(
        cli,
        "transcribe_di",
        lambda _path: [
            StudentEvent(onset_ms=0.0, offset_ms=100.0, midi_note=40, onset_strength=0.9),
            StudentEvent(onset_ms=500.0, offset_ms=600.0, midi_note=42, onset_strength=0.9),
            StudentEvent(onset_ms=1000.0, offset_ms=1100.0, midi_note=44, onset_strength=0.9),
            StudentEvent(onset_ms=1500.0, offset_ms=1600.0, midi_note=46, onset_strength=0.9),
        ],
    )
    monkeypatch.setattr(
        cli, "generate_coaching_report", lambda report, **_k: captured.append(report) or "# ok"
    )

    result = runner.invoke(cli.app, ["analyze", "--tab", str(tab_file), "--di", str(di_file)])

    assert result.exit_code == 0
    report = captured[0]
    # The take's last audible note ends at 1600 ms, so the grace horizon is 3600 ms:
    # measure 2 was started late and stays graded, measures 3..6 never were.
    assert _graded_measures(report) == {1, 2}
    # v1.5 ranks focus bars by severity, so bar 1 (played cleanly) is a win, not a
    # focus spot; the unattempted tail of bar 2 is the only trouble bar.
    assert {summary.measure for summary in report.worst_measures} == {2}
    # 4 clean hits out of the 8 notes in the two attempted bars, not 4 of 24.
    assert report.overall_accuracy_pct == 50.0
    assert report.mean_timing_drift_ms == pytest.approx(0.0)


def test_analyze_keeps_a_started_bar_whole_when_trimming_the_tail(
    monkeypatch: pytest.MonkeyPatch, tab_file: Path, di_file: Path, tmp_path: Path
) -> None:
    """A bar the player started stays fully graded, so its misses remain visible."""
    captured: list[DiffReport] = []

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "list_tracks", lambda _path: _track_entries())
    monkeypatch.setattr(
        cli,
        "parse_tab",
        lambda _path, track_index=0: _score(
            [_note(1, 0.0, 40), _note(1, 500.0, 45), _note(2, 1000.0, 50), _note(3, 4000.0, 55)]
        ),
    )
    # Only measure 1's first note is played; measure 2 begins inside the grace margin.
    monkeypatch.setattr(
        cli,
        "transcribe_di",
        lambda _path: [StudentEvent(onset_ms=0.0, offset_ms=100.0, midi_note=40, onset_strength=0.9)],
    )
    monkeypatch.setattr(
        cli, "generate_coaching_report", lambda report, **_k: captured.append(report) or "# ok"
    )

    result = runner.invoke(cli.app, ["analyze", "--tab", str(tab_file), "--di", str(di_file)])

    assert result.exit_code == 0
    measures = _graded_measures(captured[0])
    assert measures == {1, 2}
    assert 3 not in measures
    statuses = _graded_statuses(captured[0])
    assert statuses == {"HIT", "MISSED"}
    assert captured[0].overall_accuracy_pct == pytest.approx(100.0 / 3.0)


def test_analyze_honours_explicit_end_measure(
    monkeypatch: pytest.MonkeyPatch, tab_file: Path, di_file: Path, tmp_path: Path
) -> None:
    captured: list[DiffReport] = []

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "list_tracks", lambda _path: _track_entries())
    monkeypatch.setattr(
        cli,
        "parse_tab",
        lambda _path, track_index=0: _score(
            [_note(1, 0.0, 40), _note(2, 1000.0, 45), _note(3, 2000.0, 50)]
        ),
    )
    # A short note leaves a huge tail that the auto trim would also cut; the flag
    # is what decides, so the horizon never applies alongside it.
    monkeypatch.setattr(
        cli,
        "transcribe_di",
        lambda _path: [
            StudentEvent(onset_ms=0.0, offset_ms=100.0, midi_note=40, onset_strength=0.9),
            StudentEvent(onset_ms=1000.0, offset_ms=1100.0, midi_note=45, onset_strength=0.9),
        ],
    )
    monkeypatch.setattr(
        cli, "generate_coaching_report", lambda report, **_k: captured.append(report) or "# ok"
    )

    result = runner.invoke(
        cli.app,
        ["analyze", "--tab", str(tab_file), "--di", str(di_file), "--end-measure", "2"],
    )

    assert result.exit_code == 0
    assert _graded_measures(captured[0]) == {1, 2}
    assert captured[0].overall_accuracy_pct == 100.0


def test_analyze_end_measure_below_start_measure_exits_1(
    monkeypatch: pytest.MonkeyPatch, tab_file: Path, di_file: Path
) -> None:
    result = runner.invoke(
        cli.app,
        ["analyze", "--tab", str(tab_file), "--di", str(di_file),
         "--start-measure", "3", "--end-measure", "2"],
    )

    assert result.exit_code == 1
    assert "--end-measure 2 is before --start-measure 3" in result.stdout


def test_analyze_rejects_end_measure_below_one(
    monkeypatch: pytest.MonkeyPatch, tab_file: Path, di_file: Path
) -> None:
    result = runner.invoke(
        cli.app, ["analyze", "--tab", str(tab_file), "--di", str(di_file), "--end-measure", "0"]
    )

    assert result.exit_code == 1
    assert "--end-measure must be >= 1" in result.stdout


def test_analyze_silent_take_is_not_tail_trimmed(
    monkeypatch: pytest.MonkeyPatch, tab_file: Path, di_file: Path, tmp_path: Path
) -> None:
    """With no horizon to derive, every note stays MISSED rather than vanishing."""
    captured: list[DiffReport] = []

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "list_tracks", lambda _path: _track_entries())
    monkeypatch.setattr(
        cli,
        "parse_tab",
        lambda _path, track_index=0: _score([_note(1, 0.0, 40), _note(2, 1000.0, 45), _note(3, 2000.0, 50)]),
    )
    monkeypatch.setattr(cli, "transcribe_di", lambda _path: [])
    monkeypatch.setattr(
        cli, "generate_coaching_report", lambda report, **_k: captured.append(report) or "# ok"
    )

    result = runner.invoke(cli.app, ["analyze", "--tab", str(tab_file), "--di", str(di_file)])

    assert result.exit_code == 0
    assert "No notes were transcribed" in result.stdout
    assert captured[0].overall_accuracy_pct == 0.0
    assert {summary.measure for summary in captured[0].worst_measures} == {1, 2, 3}


def test_analyze_reports_tail_trimming_only_when_verbose(
    monkeypatch: pytest.MonkeyPatch, tab_file: Path, di_file: Path, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "list_tracks", lambda _path: _track_entries())
    monkeypatch.setattr(
        cli,
        "parse_tab",
        lambda _path, track_index=0: _score([_note(1, 0.0, 40), _note(2, 2500.0, 45), _note(3, 5000.0, 50)]),
    )
    monkeypatch.setattr(
        cli, "transcribe_di", lambda _path: [StudentEvent(onset_ms=0.0, offset_ms=50.0, midi_note=40)]
    )
    monkeypatch.setattr(cli, "generate_coaching_report", lambda *_a, **_k: "# ok")

    quiet = runner.invoke(cli.app, ["analyze", "--tab", str(tab_file), "--di", str(di_file)])
    assert quiet.exit_code == 0
    assert "trailing measure" not in quiet.stdout

    loud = runner.invoke(cli.app, ["analyze", "--tab", str(tab_file), "--di", str(di_file), "--verbose"])
    assert loud.exit_code == 0
    assert "Reference trimmed to 1 measures" in loud.stdout
    assert "2 unplayed trailing measure(s) dropped" in loud.stdout


def test_analyze_anchors_a_soft_attack_low_e_bend(
    monkeypatch: pytest.MonkeyPatch, tab_file: Path, di_file: Path, tmp_path: Path
) -> None:
    """A behind-the-nut bend has a soft attack but a confident pitch, so it anchors."""
    captured: list[DiffReport] = []

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "list_tracks", lambda _path: _track_entries())
    monkeypatch.setattr(
        cli,
        "parse_tab",
        lambda _path, track_index=0: _score([_note(1, 0.0, 40), _note(1, 500.0, 45), _note(1, 1000.0, 50)]),
    )
    monkeypatch.setattr(
        cli,
        "transcribe_di",
        lambda _path: [
            # Intro bend on E2: gentle attack, confident fundamental.
            StudentEvent(onset_ms=120.0, offset_ms=500.0, midi_note=40,
                         pitch_cents_offset=190.0, confidence=0.62, onset_strength=0.22),
            StudentEvent(onset_ms=620.0, offset_ms=700.0, midi_note=45, onset_strength=0.85),
            StudentEvent(onset_ms=1120.0, offset_ms=1200.0, midi_note=50, onset_strength=0.85),
        ],
    )
    monkeypatch.setattr(
        cli, "generate_coaching_report", lambda report, **_k: captured.append(report) or "# ok"
    )

    result = runner.invoke(cli.app, ["analyze", "--tab", str(tab_file), "--di", str(di_file)])

    assert result.exit_code == 0
    # Anchoring on the bend lines the riff up; anchoring on the second note would
    # leave measure 1's downbeat unmatched and every later note off by 1280 ms.
    assert captured[0].overall_accuracy_pct == 100.0
    assert captured[0].mean_timing_drift_ms == pytest.approx(0.0)


def test_analyze_anchored_events_keep_a_soft_attack_onset() -> None:
    assert cli._is_real_onset(
        StudentEvent(onset_ms=10.0, offset_ms=900.0, midi_note=40,
                     confidence=0.4, onset_strength=0.1)
    )
    # Weak on both counts is still a scrape.
    assert not cli._is_real_onset(
        StudentEvent(onset_ms=10.0, offset_ms=20.0, midi_note=40,
                     confidence=0.2, onset_strength=0.1)
    )
    # Confident pitch but a 20 ms blip is still rejected as too short.
    assert not cli._is_real_onset(
        StudentEvent(onset_ms=10.0, offset_ms=30.0, midi_note=40,
                     confidence=0.9, onset_strength=0.1)
    )
    assert cli.PRE_ROLL_MIN_CONFIDENCE == 0.35


# ---------------------------------------------------------------- pitch-pattern anchoring


def test_pitch_pattern_aligns_a_split_behind_the_nut_bend() -> None:
    """The bend splits into staircase notes; the pattern still anchors at 0 ms.

    Live BOSS ME-80 finding: the Iron Man intro bend transcribes as several
    separate MIDI notes, so `events[0]` is only one step of it. Cross-correlating
    the pitch pattern keeps the correct alignment instead of drifting to whichever
    candidate happens to match first.
    """
    score = _score(
        [
            _note(1, 0.0, 40, is_bend=True),
            _note(1, 500.0, 40),
            _note(1, 750.0, 45),
            _note(1, 1000.0, 52),
        ]
    )
    events = [
        StudentEvent(onset_ms=0.0, offset_ms=120.0, midi_note=40, onset_strength=0.45),
        StudentEvent(onset_ms=120.0, offset_ms=240.0, midi_note=41, onset_strength=0.50),
        StudentEvent(onset_ms=240.0, offset_ms=360.0, midi_note=42, onset_strength=0.55),
        StudentEvent(onset_ms=500.0, offset_ms=600.0, midi_note=40, onset_strength=0.90),
        StudentEvent(onset_ms=750.0, offset_ms=850.0, midi_note=45, onset_strength=0.90),
        StudentEvent(onset_ms=1000.0, offset_ms=1100.0, midi_note=52, onset_strength=0.90),
    ]
    offset, matches = cli._find_best_anchor_offset(events, score, 1.0)
    assert offset == 0.0
    assert matches >= 4


def test_pitch_pattern_recovers_a_rushed_start_with_a_stray_first_event() -> None:
    """A harmonic blip before the riff must not anchor the whole take."""
    score = _score([_note(1, 0.0, 40), _note(1, 500.0, 45), _note(1, 1000.0, 52), _note(1, 1500.0, 57)])
    events = [
        # Ring on the open E that `basic-pitch` reports as its own octave event.
        StudentEvent(onset_ms=0.0, offset_ms=60.0, midi_note=52, onset_strength=0.55, confidence=0.5),
        StudentEvent(onset_ms=400.0, offset_ms=500.0, midi_note=40, onset_strength=0.85),
        StudentEvent(onset_ms=900.0, offset_ms=1000.0, midi_note=45, onset_strength=0.85),
        StudentEvent(onset_ms=1400.0, offset_ms=1500.0, midi_note=52, onset_strength=0.85),
        StudentEvent(onset_ms=1900.0, offset_ms=2000.0, midi_note=57, onset_strength=0.85),
    ]
    assert cli._find_best_anchor_offset(events, score, 1.0) == (400.0, 4)

    alignment = cli._session_alignment(events, score, 1.0)
    assert alignment.anchor_ms == 400.0
    # The stray ring sits before the anchor and is never judged as an extra note.
    assert [event.onset_ms for event in alignment.played] == [400.0, 900.0, 1400.0, 1900.0]
    assert cli.ANCHOR_PATTERN_MIN_STRENGTH == 0.40
    # The anchor search correlates with the tier's match window (`normal` default).
    assert cli.ANCHOR_PATTERN_MATCH_WINDOW_MS == cli.NORMAL_TIER.hit_window_ms == 180.0


def test_pitch_pattern_respects_tempo_scale() -> None:
    """Played twice as fast, the reference compresses, so the offset is smaller."""
    score = _score([_note(1, 0.0, 40), _note(1, 500.0, 45), _note(1, 1000.0, 52)])
    events = [
        StudentEvent(onset_ms=250.0, offset_ms=300.0, midi_note=40, onset_strength=0.8),
        StudentEvent(onset_ms=500.0, offset_ms=550.0, midi_note=45, onset_strength=0.8),
        StudentEvent(onset_ms=750.0, offset_ms=800.0, midi_note=52, onset_strength=0.8),
    ]
    assert cli._find_best_anchor_offset(events, score, 2.0) == (250.0, 3)
    assert cli._find_best_anchor_offset(events, score, 1.0) is None


def test_pitch_pattern_needs_confident_onsets_and_reference_notes() -> None:
    """Soft playing or an empty reference falls back to the onset-only anchor."""
    score = _score([_note(1, 0.0, 40), _note(1, 500.0, 45)])
    weak = [StudentEvent(onset_ms=200.0, offset_ms=300.0, midi_note=40, onset_strength=0.2, confidence=0.5)]
    assert cli._find_best_anchor_offset(weak, score, 1.0) is None

    alignment = cli._session_alignment(weak, score, 1.0)
    assert alignment.pattern_matches == 0
    assert alignment.anchor_ms == 200.0
    assert alignment.offset_ms == 200.0

    assert cli._find_best_anchor_offset(weak, _score([]), 1.0) is None
    empty = cli._session_alignment(weak, _score([]), 1.0)
    assert empty.offset_ms == 0.0
    assert empty.anchor_ms == 200.0
    assert cli._session_alignment([], score, 1.0).anchor_ms is None


def test_pitch_pattern_breaks_ties_on_timing_error() -> None:
    """Equal match counts pick the offset that lands closest to the reference."""
    score = _score([_note(1, 0.0, 40), _note(1, 500.0, 45)])
    events = [
        StudentEvent(onset_ms=100.0, offset_ms=200.0, midi_note=40, onset_strength=0.8),
        StudentEvent(onset_ms=600.0, offset_ms=700.0, midi_note=45, onset_strength=0.8),
    ]
    assert cli._find_best_anchor_offset(events, score, 1.0) == (100.0, 2)


def test_analyze_scores_a_rushed_start_after_pattern_alignment(
    monkeypatch: pytest.MonkeyPatch, tab_file: Path, di_file: Path, tmp_path: Path
) -> None:
    captured: list[DiffReport] = []

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "list_tracks", lambda _path: _track_entries())
    monkeypatch.setattr(
        cli,
        "parse_tab",
        lambda _path, track_index=0: _score(
            [_note(1, 0.0, 40), _note(1, 500.0, 45), _note(1, 1000.0, 52)]
        ),
    )
    monkeypatch.setattr(
        cli,
        "transcribe_di",
        lambda _path: [
            StudentEvent(onset_ms=0.0, offset_ms=60.0, midi_note=52, onset_strength=0.55, confidence=0.5),
            StudentEvent(onset_ms=300.0, offset_ms=400.0, midi_note=40, onset_strength=0.85),
            StudentEvent(onset_ms=800.0, offset_ms=900.0, midi_note=45, onset_strength=0.85),
            StudentEvent(onset_ms=1300.0, offset_ms=1400.0, midi_note=52, onset_strength=0.85),
        ],
    )
    monkeypatch.setattr(
        cli, "generate_coaching_report", lambda report, **_k: captured.append(report) or "# ok"
    )

    quiet = runner.invoke(cli.app, ["analyze", "--tab", str(tab_file), "--di", str(di_file)])
    assert quiet.exit_code == 0
    # Anchoring on the stray ring would leave every riff note ~300 ms late; the
    # pattern offset lines the take up and drops the ring from the judged stream.
    assert captured[0].overall_accuracy_pct == 100.0
    assert captured[0].mean_timing_drift_ms == pytest.approx(0.0)
    statuses = _graded_statuses(captured[0])
    assert statuses == {"HIT"}

    loud = runner.invoke(cli.app, ["analyze", "--tab", str(tab_file), "--di", str(di_file), "--verbose"])
    assert loud.exit_code == 0
    assert "Pitch-pattern anchor: offset 300 ms (3 pitch-matched note(s))" in loud.stdout


def test_analyze_without_a_pattern_falls_back_to_the_onset_anchor(
    monkeypatch: pytest.MonkeyPatch, tab_file: Path, di_file: Path, tmp_path: Path
) -> None:
    captured: list[DiffReport] = []

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "list_tracks", lambda _path: _track_entries())
    monkeypatch.setattr(
        cli, "parse_tab", lambda _path, track_index=0: _score([_note(1, 0.0, 40)])
    )
    monkeypatch.setattr(
        cli,
        "transcribe_di",
        lambda _path: [StudentEvent(onset_ms=250.0, offset_ms=350.0, midi_note=40, onset_strength=0.15, confidence=0.5)],
    )
    monkeypatch.setattr(
        cli, "generate_coaching_report", lambda report, **_k: captured.append(report) or "# ok"
    )

    result = runner.invoke(cli.app, ["analyze", "--tab", str(tab_file), "--di", str(di_file), "--verbose"])

    assert result.exit_code == 0
    assert captured[0].overall_accuracy_pct == 100.0
    assert "Pitch-pattern anchor" not in result.stdout


def test_play_horizon_accounts_for_anchor_and_tempo() -> None:
    events = [StudentEvent(onset_ms=500.0, offset_ms=900.0, midi_note=40)]
    assert cli._play_horizon_ms(events, anchor=500.0, tempo_scale=1.0) == 2400.0
    # Played twice as fast: the reference timeline compresses, so the horizon stretches.
    assert cli._play_horizon_ms(events, anchor=500.0, tempo_scale=2.0) == 4800.0
    assert cli._play_horizon_ms([], anchor=None, tempo_scale=1.0) is None
    assert cli.TRAILING_UNPLAYED_MARGIN_MS == 2000.0


def test_analyze_warns_on_silent_take(
    monkeypatch: pytest.MonkeyPatch, tab_file: Path, di_file: Path, tmp_path: Path
) -> None:
    captured: list[DiffReport] = []

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "list_tracks", lambda _path: _track_entries())
    monkeypatch.setattr(cli, "parse_tab", lambda _path, track_index=0: _score([_note(1, 0.0, 40)]))
    monkeypatch.setattr(cli, "transcribe_di", lambda _path: [])
    monkeypatch.setattr(
        cli, "generate_coaching_report", lambda report, **_k: captured.append(report) or "# ok"
    )

    result = runner.invoke(cli.app, ["analyze", "--tab", str(tab_file), "--di", str(di_file)])

    assert result.exit_code == 0
    assert "No notes were transcribed" in result.stdout
    assert captured[0].overall_accuracy_pct == 0.0
    statuses = _graded_statuses(captured[0])
    assert statuses == {"MISSED"}


@pytest.mark.parametrize(
    "patch_target, error, expected",
    [
        ("parse_tab", TabParseError("track index 9 not present"), "track index 9"),
        ("transcribe_di", DiTranscriptionError("DI file unreadable"), "DI file unreadable"),
        ("generate_coaching_report", CoachServiceError("cannot reach Ollama"), "cannot reach Ollama"),
    ],
)
def test_analyze_reports_each_failure_and_exits_1(
    monkeypatch: pytest.MonkeyPatch, patch_target: str, error: Exception, expected: str,
    tab_file: Path, di_file: Path, tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "list_tracks", lambda _path: _track_entries())
    monkeypatch.setattr(cli, "parse_tab", lambda _path, track_index=0: _score([_note(1, 0.0, 40)]))
    monkeypatch.setattr(cli, "transcribe_di", lambda _path: [StudentEvent(onset_ms=0.0, offset_ms=50.0, midi_note=40)])
    monkeypatch.setattr(cli, "generate_coaching_report", lambda *_a, **_k: "# ok")

    def raiser(*_args: object, **_kwargs: object) -> object:
        raise error

    monkeypatch.setattr(cli, patch_target, raiser)

    result = runner.invoke(cli.app, ["analyze", "--tab", str(tab_file), "--di", str(di_file)])

    assert result.exit_code == 1
    assert expected in result.stdout
    assert not list((tmp_path / "practice_logs").glob("*.md"))


def test_analyze_rejects_percussion_track(
    monkeypatch: pytest.MonkeyPatch, tab_file: Path, di_file: Path, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "list_tracks", lambda _path: _track_entries())
    monkeypatch.setattr(cli, "parse_tab", lambda _path, track_index=0: _score([]))

    result = runner.invoke(cli.app, ["analyze", "--tab", str(tab_file), "--track", "1", "--di", str(di_file)])

    assert result.exit_code == 1
    assert "percussion" in result.stdout


def test_analyze_rejects_non_positive_tempo_scale(
    monkeypatch: pytest.MonkeyPatch, tab_file: Path, di_file: Path
) -> None:
    result = runner.invoke(cli.app, ["analyze", "--tab", str(tab_file), "--di", str(di_file), "--tempo-scale", "0"])

    assert result.exit_code == 1
    assert "tempo-scale must be > 0" in result.stdout


def test_analyze_rejects_start_measure_below_one(
    monkeypatch: pytest.MonkeyPatch, tab_file: Path, di_file: Path
) -> None:
    result = runner.invoke(
        cli.app, ["analyze", "--tab", str(tab_file), "--di", str(di_file), "--start-measure", "0"]
    )

    assert result.exit_code == 1
    assert "--start-measure must be >= 1" in result.stdout


def test_analyze_start_measure_rebases_the_reference(
    monkeypatch: pytest.MonkeyPatch, tab_file: Path, di_file: Path, tmp_path: Path
) -> None:
    """A take that starts on measure 2 is scored against measure 2, not measure 1."""
    captured: list[DiffReport] = []

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "list_tracks", lambda _path: _track_entries())
    monkeypatch.setattr(
        cli,
        "parse_tab",
        lambda _path, track_index=0: _score(
            [_note(1, 0.0, 40), _note(1, 250.0, 45), _note(2, 500.0, 50), _note(2, 750.0, 55)]
        ),
    )
    # The player counts in and starts on measure 2: onsets 0 and 250 in the recording.
    monkeypatch.setattr(
        cli,
        "transcribe_di",
        lambda _path: [StudentEvent(onset_ms=0.0, offset_ms=100.0, midi_note=50, onset_strength=0.8),
                       StudentEvent(onset_ms=250.0, offset_ms=350.0, midi_note=55, onset_strength=0.8)],
    )
    monkeypatch.setattr(
        cli, "generate_coaching_report", lambda report, **_k: captured.append(report) or "# ok"
    )

    untrimmed = runner.invoke(
        cli.app, ["analyze", "--tab", str(tab_file), "--di", str(di_file)]
    )
    assert untrimmed.exit_code == 0
    # Pitch-pattern cross-correlation lines the take up on measure 2 even without
    # `--start-measure`, so the played notes hit and only the unplayed bar 1 notes
    # are missed (2 of 4 accurate). Onset-only anchoring scored this as 0%.
    assert captured[0].overall_accuracy_pct == 50.0
    assert captured[0].mean_timing_drift_ms == pytest.approx(0.0)
    statuses = _graded_statuses(captured[0])
    assert statuses == {"HIT", "MISSED"}

    trimmed = runner.invoke(
        cli.app,
        ["analyze", "--tab", str(tab_file), "--di", str(di_file), "--start-measure", "2"],
    )
    assert trimmed.exit_code == 0
    report = captured[1]
    assert report.overall_accuracy_pct == 100.0
    assert report.mean_timing_drift_ms == pytest.approx(0.0)
    # Measures before the start bar are dropped, and their numbers survive unchanged.
    assert _graded_measures(report) == {2}


def test_analyze_start_measure_past_the_last_measure_exits_1(
    monkeypatch: pytest.MonkeyPatch, tab_file: Path, di_file: Path, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "list_tracks", lambda _path: _track_entries())
    monkeypatch.setattr(
        cli, "parse_tab", lambda _path, track_index=0: _score([_note(1, 0.0, 40), _note(2, 500.0, 45)])
    )
    monkeypatch.setattr(cli, "transcribe_di", lambda _path: [StudentEvent(onset_ms=0.0, offset_ms=50.0, midi_note=40)])
    monkeypatch.setattr(cli, "generate_coaching_report", lambda *_a, **_k: "# ok")

    result = runner.invoke(
        cli.app, ["analyze", "--tab", str(tab_file), "--di", str(di_file), "--start-measure", "40"]
    )

    assert result.exit_code == 1
    assert "past the last measure (2)" in result.stdout
    assert not list((tmp_path / "practice_logs").glob("*.md"))


def test_analyze_ignores_a_stray_pick_scrape_before_the_riff(
    monkeypatch: pytest.MonkeyPatch, tab_file: Path, di_file: Path, tmp_path: Path
) -> None:
    """A weak blip right before playing must not hijack measure 1's anchor."""
    captured: list[DiffReport] = []

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "list_tracks", lambda _path: _track_entries())
    monkeypatch.setattr(
        cli,
        "parse_tab",
        lambda _path, track_index=0: _score([_note(1, 0.0, 40), _note(1, 250.0, 45), _note(1, 500.0, 50)]),
    )
    monkeypatch.setattr(
        cli,
        "transcribe_di",
        lambda _path: [
            # Accidental string touch: weak and 12 ms long.
            StudentEvent(onset_ms=20.0, offset_ms=32.0, midi_note=40, onset_strength=0.15, confidence=0.2),
            StudentEvent(onset_ms=300.0, offset_ms=400.0, midi_note=40, onset_strength=0.85),
            StudentEvent(onset_ms=550.0, offset_ms=650.0, midi_note=45, onset_strength=0.8),
            StudentEvent(onset_ms=800.0, offset_ms=900.0, midi_note=50, onset_strength=0.9),
        ],
    )
    monkeypatch.setattr(
        cli, "generate_coaching_report", lambda report, **_k: captured.append(report) or "# ok"
    )

    result = runner.invoke(cli.app, ["analyze", "--tab", str(tab_file), "--di", str(di_file)])

    assert result.exit_code == 0
    assert captured[0].mean_timing_drift_ms == pytest.approx(0.0)
    assert captured[0].overall_accuracy_pct == 100.0
    statuses = _graded_statuses(captured[0])
    assert statuses == {"HIT"}


def test_analyze_keeps_an_isolated_weak_onset_as_the_anchor(
    monkeypatch: pytest.MonkeyPatch, tab_file: Path, di_file: Path, tmp_path: Path
) -> None:
    """With nothing following it, a weak onset is still the best available anchor."""
    captured: list[DiffReport] = []

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "list_tracks", lambda _path: _track_entries())
    monkeypatch.setattr(
        cli, "parse_tab", lambda _path, track_index=0: _score([_note(1, 0.0, 40)])
    )
    monkeypatch.setattr(
        cli,
        "transcribe_di",
        lambda _path: [StudentEvent(onset_ms=200.0, offset_ms=220.0, midi_note=40, onset_strength=0.2)],
    )
    monkeypatch.setattr(
        cli, "generate_coaching_report", lambda report, **_k: captured.append(report) or "# ok"
    )

    result = runner.invoke(cli.app, ["analyze", "--tab", str(tab_file), "--di", str(di_file)])

    assert result.exit_code == 0
    assert captured[0].overall_accuracy_pct == 100.0


def test_analyze_reports_step_status_messages(
    monkeypatch: pytest.MonkeyPatch, tab_file: Path, di_file: Path, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "list_tracks", lambda _path: _track_entries())
    monkeypatch.setattr(cli, "parse_tab", lambda _path, track_index=0: _score([_note(1, 0.0, 40)]))

    def chatty(_path: Path) -> list[StudentEvent]:
        print("Predicting MIDI for /tmp/x.wav...")
        return [StudentEvent(onset_ms=0.0, offset_ms=50.0, midi_note=40)]

    monkeypatch.setattr(cli, "transcribe_di", chatty)
    monkeypatch.setattr(cli, "generate_coaching_report", lambda *_a, **_k: "# ok")

    steps = [
        "Parsing reference...",
        "Transcribing BOSS ME-80 DI audio...",
        "Evaluating performance...",
        "Generating Qwen coaching report...",
    ]

    quiet = runner.invoke(cli.app, ["analyze", "--tab", str(tab_file), "--di", str(di_file)])
    assert quiet.exit_code == 0
    for step in steps:
        assert step in quiet.stdout
    assert "Predicting MIDI" not in quiet.stdout

    loud = runner.invoke(
        cli.app, ["analyze", "--tab", str(tab_file), "--di", str(di_file), "--verbose"]
    )
    assert loud.exit_code == 0
    for step in steps:
        assert step in loud.stdout
    assert "Predicting MIDI" in loud.stdout


def test_cli_exposes_two_commands_and_matches_entry_point() -> None:
    help_text = runner.invoke(cli.app, ["--help"]).stdout
    assert "tracks" in help_text
    assert "analyze" in help_text
    assert "--tempo-scale" in runner.invoke(cli.app, ["analyze", "--help"]).stdout
    assert "--verbose" in runner.invoke(cli.app, ["analyze", "--help"]).stdout
    assert "--start-measure" in runner.invoke(cli.app, ["analyze", "--help"]).stdout
    assert "--end-measure" in runner.invoke(cli.app, ["analyze", "--help"]).stdout

    declared = Path("pyproject.toml").read_text(encoding="utf-8")
    assert 'guitar-coach = "cli:app"' in declared


# ---------------------------------------------------------------- difficulty tiers


def test_summary_header_names_the_tier_and_its_clean_window() -> None:
    """Qwen must know how forgiving the verdicts were before it phrases the plan."""
    relaxed = coach.report_summary(_report(), hit_band_ms=120.0, difficulty_label="relaxed")
    strict = coach.report_summary(_report(), hit_band_ms=55.0, difficulty_label="strict")

    assert "Difficulty tier: relaxed" in relaxed.splitlines()
    assert "Clean timing window: +/-120.0 ms" in relaxed
    assert "Difficulty tier: strict" in strict.splitlines()
    assert "Clean timing window: +/-55.0 ms" in strict
    # Default stays the everyday tier.
    assert "Difficulty tier: normal" in coach.report_summary(_report())


def test_summary_rephrases_the_same_verdict_per_tier() -> None:
    """A 62 ms rush is clean at `normal` and rushing at `strict`, in the same report."""
    rushed = _report().model_copy(
        update={
            "mean_timing_drift_ms": -62.0,
            "worst_measures": [
                MeasureSummary(
                    measure=4,
                    accuracy_pct=0.0,
                    mean_timing_error_ms=-62.0,
                    std_timing_error_ms=0.0,
                    events=[
                        EvaluatedEvent(
                            ref_event_id="ref-4-0-6-40",
                            measure=4,
                            status="EARLY",
                            timing_error_ms=-62.0,
                        )
                    ],
                )
            ],
        }
    )

    normal = coach.report_summary(rushed, hit_band_ms=85.0)
    strict = coach.report_summary(rushed, hit_band_ms=55.0)
    assert "note at -62.0 ms: on the beat" in normal
    assert "note at -62.0 ms: rushing by 62.0 ms" in strict


def test_summary_rejects_an_unknown_tier_and_a_dead_band() -> None:
    with pytest.raises(ValueError, match="difficulty_label"):
        coach.report_summary(_report(), difficulty_label="expert")
    with pytest.raises(ValueError, match="hit_band_ms"):
        coach.report_summary(_report(), hit_band_ms=0.0)


def test_coaching_payload_carries_the_active_tier(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = _Recorder()
    monkeypatch.setattr(coach.httpx, "post", recorder)

    generate_coaching_report(
        _report(), hit_band_ms=55.0, difficulty_label="strict"
    )

    user = recorder.calls[0]["json"]["messages"][1]["content"]
    assert "Difficulty tier: strict" in user
    assert "Clean timing window: +/-55.0 ms" in user
    # Still nothing machine-shaped for the model to recite.
    assert "{" not in user
    assert "hit_band_ms" not in user
    assert re.search(r"\d+\.\d{2,}", user) is None


def test_both_prompts_tell_the_model_to_calibrate_to_the_tier() -> None:
    lowered_system = SYSTEM_PROMPT.lower()
    lowered_user = coach.USER_PROMPT_TEMPLATE.lower()
    assert "difficulty tier" in lowered_system
    assert "difficulty tier" in lowered_user
    assert "clean timing window" in lowered_system
    assert "clean timing window" in lowered_user
    for tier in coach.DIFFICULTY_LABELS:
        assert tier in lowered_system
        assert tier in lowered_user
    assert coach.DIFFICULTY_LABELS == ("relaxed", "normal", "strict")
    assert "{" not in coach.USER_PROMPT_TEMPLATE


def test_cli_tier_table_is_the_live_boss_me80_calibration() -> None:
    """The tier table is tuned against `ai_good.wav`, not against the engine defaults.

    That take held a 133.4 ms timing pocket across 111 pitch-matched notes, so the
    `relaxed` band sits above the pocket it actually played; `strict` keeps the
    tightest window `basic-pitch` can honestly support.
    """
    assert cli.NORMAL_TIER.label == "normal"
    assert cli.NORMAL_TIER == (
        "normal",
        95.0,
        180.0,
        50.0,
        False,
        True,
        2,
        False,
    )
    assert cli.STRICT_TIER == (
        "strict",
        55.0,
        120.0,
        25.0,
        False,
        False,
        2,
        False,
    )
    assert cli.RELAXED_TIER == (
        "relaxed",
        165.0,
        260.0,
        85.0,
        True,
        True,
        1,
        True,
    )
    # Every tier stays coherent: the band never exceeds the match window, and the
    # forgiving tiers never forgive less than the demanding ones.
    for tier in (cli.RELAXED_TIER, cli.NORMAL_TIER, cli.STRICT_TIER):
        assert 0.0 < tier.hit_band_ms <= tier.hit_window_ms
        assert tier.bend_tolerance_cents > 0.0
    assert cli.RELAXED_TIER.hit_band_ms > cli.NORMAL_TIER.hit_band_ms
    assert cli.NORMAL_TIER.hit_band_ms > cli.STRICT_TIER.hit_band_ms
    assert cli.STRICT_TIER.forgive_technique_in_clean_score is False
    assert cli.STRICT_TIER.chord_partial_credit is False
    assert cli.STRICT_TIER.allow_octave_equivalence is False
    assert cli.NORMAL_TIER.allow_octave_equivalence is False
    # Chord credit tightens as the tier tightens: relaxed forgives a 1-of-2 strum,
    # normal/strict need two landed strings, strict forgives nothing at all.
    assert cli.RELAXED_TIER.chord_partial_min_hits == 1
    assert cli.NORMAL_TIER.chord_partial_min_hits == 2
    assert cli.STRICT_TIER.chord_partial_min_hits == 2
    assert cli.RELAXED_TIER.chord_partial_min_hits <= cli.NORMAL_TIER.chord_partial_min_hits
    # The engine's own defaults stay the conservative fallback for fixtures and a v2
    # feed that names no tier; `analyze` always passes its tier explicitly.
    assert (HIT_BAND_MS, DEFAULT_HIT_WINDOW_MS, BEND_TOLERANCE_CENTS) == (
        85.0,
        160.0,
        40.0,
    )


def test_analyze_rejects_strict_and_relaxed_together(
    monkeypatch: pytest.MonkeyPatch, tab_file: Path, di_file: Path
) -> None:
    called = False

    monkeypatch.setattr(cli, "parse_tab", lambda *_a, **_k: called or _score([_note(1, 0.0, 40)]))

    result = runner.invoke(
        cli.app,
        ["analyze", "--tab", str(tab_file), "--di", str(di_file), "--strict", "--relaxed"],
    )

    assert result.exit_code == 1
    assert "--strict and --relaxed are mutually exclusive" in result.stdout
    assert not called


def test_analyze_prints_the_active_tier_only_when_verbose(
    monkeypatch: pytest.MonkeyPatch, tab_file: Path, di_file: Path, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    # Rich wraps a long line; give it room so the tier figures assert as written.
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setattr(cli, "list_tracks", lambda _path: _track_entries())
    monkeypatch.setattr(
        cli, "parse_tab", lambda _path, track_index=0: _score([_note(1, 0.0, 40)])
    )
    monkeypatch.setattr(
        cli, "transcribe_di", lambda _path: [StudentEvent(onset_ms=0.0, offset_ms=50.0, midi_note=40)]
    )
    monkeypatch.setattr(cli, "generate_coaching_report", lambda *_a, **_k: "# ok")

    quiet = runner.invoke(cli.app, ["analyze", "--tab", str(tab_file), "--di", str(di_file)])
    assert quiet.exit_code == 0
    assert "Difficulty tier" not in quiet.stdout

    loud = runner.invoke(
        cli.app, ["analyze", "--tab", str(tab_file), "--di", str(di_file), "--verbose", "--strict"]
    )
    assert loud.exit_code == 0
    assert "Difficulty tier: strict" in loud.stdout
    assert "clean band +/-55 ms" in loud.stdout
    assert "match window +/-120 ms" in loud.stdout
    assert "bend tolerance 25 cents" in loud.stdout
    assert "technique flags scored" in loud.stdout
    assert "partial chords scored" in loud.stdout
    assert "octaves scored as wrong pitch" in loud.stdout

    relaxed = runner.invoke(
        cli.app, ["analyze", "--tab", str(tab_file), "--di", str(di_file), "--verbose", "--relaxed"]
    )
    assert relaxed.exit_code == 0
    assert "Difficulty tier: relaxed" in relaxed.stdout
    assert "clean band +/-165 ms" in relaxed.stdout
    assert "match window +/-260 ms" in relaxed.stdout
    assert "bend tolerance 85 cents" in relaxed.stdout
    assert "technique flags forgiven" in relaxed.stdout
    assert "partial chords credited (needs 1 landed string(s))" in relaxed.stdout
    assert "octaves count as played" in relaxed.stdout


def test_analyze_passes_the_tier_to_the_coach(
    monkeypatch: pytest.MonkeyPatch, tab_file: Path, di_file: Path, tmp_path: Path
) -> None:
    seen: dict[str, object] = {}

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "list_tracks", lambda _path: _track_entries())
    monkeypatch.setattr(
        cli, "parse_tab", lambda _path, track_index=0: _score([_note(1, 0.0, 40)])
    )
    monkeypatch.setattr(
        cli, "transcribe_di", lambda _path: [StudentEvent(onset_ms=0.0, offset_ms=50.0, midi_note=40)]
    )

    def fake_coach(_report: DiffReport, **kwargs: object) -> str:
        seen.update(kwargs)
        return "# ok"

    monkeypatch.setattr(cli, "generate_coaching_report", fake_coach)

    runner.invoke(cli.app, ["analyze", "--tab", str(tab_file), "--di", str(di_file)])
    assert seen["difficulty_label"] == "normal"
    assert seen["hit_band_ms"] == 95.0

    runner.invoke(cli.app, ["analyze", "--tab", str(tab_file), "--di", str(di_file), "--relaxed"])
    assert seen["difficulty_label"] == "relaxed"
    assert seen["hit_band_ms"] == 165.0


def _score_with_a_late_rush() -> tuple[ReferenceScore, list[StudentEvent]]:
    """On time for the first two notes, 110 ms ahead of the third.

    The pitch-pattern search keeps offset 0 here (the alternative shift costs more
    total error), so the rush survives alignment and the tier decides the verdict.
    """
    score = _score([_note(1, 0.0, 40), _note(1, 500.0, 45), _note(1, 1000.0, 50)])
    events = [
        StudentEvent(onset_ms=0.0, offset_ms=100.0, midi_note=40, onset_strength=0.85),
        StudentEvent(onset_ms=500.0, offset_ms=600.0, midi_note=45, onset_strength=0.85),
        StudentEvent(onset_ms=890.0, offset_ms=990.0, midi_note=50, onset_strength=0.85),
    ]
    return score, events


@pytest.mark.parametrize(
    "flag, expected_accuracy, expected_statuses",
    [
        (None, 66.7, {"HIT", "EARLY"}),
        ("--relaxed", 100.0, {"HIT"}),
    ],
)
def test_analyze_scores_a_rush_per_tier(
    monkeypatch: pytest.MonkeyPatch,
    tab_file: Path,
    di_file: Path,
    tmp_path: Path,
    flag: Optional[str],
    expected_accuracy: float,
    expected_statuses: set[str],
) -> None:
    captured: list[DiffReport] = []

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "list_tracks", lambda _path: _track_entries())
    score, events = _score_with_a_late_rush()
    monkeypatch.setattr(cli, "parse_tab", lambda _path, track_index=0: score)
    monkeypatch.setattr(cli, "transcribe_di", lambda _path: events)
    monkeypatch.setattr(
        cli, "generate_coaching_report", lambda report, **_k: captured.append(report) or "# ok"
    )

    args = ["analyze", "--tab", str(tab_file), "--di", str(di_file)]
    if flag:
        args.append(flag)
    result = runner.invoke(cli.app, args)

    assert result.exit_code == 0
    assert captured[0].overall_accuracy_pct == pytest.approx(expected_accuracy, abs=0.4)
    statuses = _graded_statuses(captured[0])
    assert statuses == expected_statuses


def test_analyze_strict_turns_a_normal_hit_into_early(
    monkeypatch: pytest.MonkeyPatch, tab_file: Path, di_file: Path, tmp_path: Path
) -> None:
    """65 ms off is everyday-clean and a defect in a perfected section."""
    captured: list[DiffReport] = []

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "list_tracks", lambda _path: _track_entries())
    score = _score([_note(1, 0.0, 40), _note(1, 500.0, 45), _note(1, 1000.0, 50)])
    events = [
        StudentEvent(onset_ms=0.0, offset_ms=100.0, midi_note=40, onset_strength=0.85),
        StudentEvent(onset_ms=500.0, offset_ms=600.0, midi_note=45, onset_strength=0.85),
        StudentEvent(onset_ms=935.0, offset_ms=1035.0, midi_note=50, onset_strength=0.85),
    ]
    monkeypatch.setattr(cli, "parse_tab", lambda _path, track_index=0: score)
    monkeypatch.setattr(cli, "transcribe_di", lambda _path: events)
    monkeypatch.setattr(
        cli, "generate_coaching_report", lambda report, **_k: captured.append(report) or "# ok"
    )

    normal = runner.invoke(cli.app, ["analyze", "--tab", str(tab_file), "--di", str(di_file)])
    assert normal.exit_code == 0
    assert captured[0].overall_accuracy_pct == 100.0

    strict = runner.invoke(
        cli.app, ["analyze", "--tab", str(tab_file), "--di", str(di_file), "--strict"]
    )
    assert strict.exit_code == 0
    assert captured[1].overall_accuracy_pct == pytest.approx(66.7, abs=0.4)
    statuses = _graded_statuses(captured[1])
    assert statuses == {"HIT", "EARLY"}


def test_analyze_credits_a_power_chord_string_the_transcriber_dropped(
    monkeypatch: pytest.MonkeyPatch, tab_file: Path, di_file: Path, tmp_path: Path
) -> None:
    """A 3-string power chord that transcribed as 2 pitches is a played chord.

    Live BOSS ME-80 finding: the fretted octave string of `root + 5th + octave`
    disappears on dry DI, so scoring it as a miss punished a chord the player
    actually hit. `relaxed` and `normal` credit it; `strict` still counts it.
    """
    captured: list[DiffReport] = []

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "list_tracks", lambda _path: _track_entries())
    score = _score(
        [
            _note(1, 0.0, 40, string=6, chord_group_id="m1_t0"),
            _note(1, 0.0, 47, string=4, chord_group_id="m1_t0"),
            _note(1, 0.0, 52, string=2, chord_group_id="m1_t0"),
        ]
    )
    events = [
        StudentEvent(onset_ms=0.0, offset_ms=200.0, midi_note=40, onset_strength=0.85),
        StudentEvent(onset_ms=0.0, offset_ms=200.0, midi_note=47, onset_strength=0.60),
    ]
    monkeypatch.setattr(cli, "parse_tab", lambda _path, track_index=0: score)
    monkeypatch.setattr(cli, "transcribe_di", lambda _path: events)
    monkeypatch.setattr(
        cli, "generate_coaching_report", lambda report, **_k: captured.append(report) or "# ok"
    )

    for flag, expected in ((None, 100.0), ("--relaxed", 100.0), ("--strict", pytest.approx(66.7, abs=0.4))):
        args = ["analyze", "--tab", str(tab_file), "--di", str(di_file)]
        if flag:
            args.append(flag)
        result = runner.invoke(cli.app, args)
        assert result.exit_code == 0
        assert captured[-1].overall_accuracy_pct == expected

    # The dropped string stays a visible MISSED verdict for the coach to mention.
    assert _graded_statuses(captured[-1]) == {"HIT", "MISSED"}


def test_analyze_accepts_an_octave_voicing_only_when_relaxed(
    monkeypatch: pytest.MonkeyPatch, tab_file: Path, di_file: Path, tmp_path: Path
) -> None:
    """A dry DI octave-harmonic lock on a low root is not a wrong fretted note.

    Live BOSS ME-80 finding: `basic-pitch` can report the octave of a strummed low
    E/A instead of the fundamental. `--relaxed` accepts that pitch class; `normal` and
    `--strict` still read it as `WRONG_PITCH`, so precision is preserved.
    """
    captured: list[DiffReport] = []

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "list_tracks", lambda _path: _track_entries())
    score = _score([_note(1, 0.0, 40), _note(1, 500.0, 45), _note(1, 1000.0, 50)])
    events = [
        StudentEvent(onset_ms=0.0, offset_ms=200.0, midi_note=52, onset_strength=0.85),
        StudentEvent(onset_ms=500.0, offset_ms=700.0, midi_note=45, onset_strength=0.85),
        StudentEvent(onset_ms=1000.0, offset_ms=1200.0, midi_note=50, onset_strength=0.85),
    ]
    monkeypatch.setattr(cli, "parse_tab", lambda _path, track_index=0: score)
    monkeypatch.setattr(cli, "transcribe_di", lambda _path: events)
    monkeypatch.setattr(
        cli, "generate_coaching_report", lambda report, **_k: captured.append(report) or "# ok"
    )

    for flag, expected, expected_status in (
        ("--relaxed", 100.0, "HIT"),
        (None, pytest.approx(66.7, abs=0.4), "WRONG_PITCH"),
        ("--strict", pytest.approx(66.7, abs=0.4), "WRONG_PITCH"),
    ):
        args = ["analyze", "--tab", str(tab_file), "--di", str(di_file)]
        if flag:
            args.append(flag)
        result = runner.invoke(cli.app, args)
        assert result.exit_code == 0
        assert captured[-1].overall_accuracy_pct == expected

    # Every run records the 1200-cent deviation, so the octave is never hidden.
    deviations = [
        abs(ev.pitch_error_cents)
        for summary in (*captured[-1].worst_measures, *captured[-1].best_measures)
        for ev in summary.events
        if ev.status == expected_status or abs(ev.pitch_error_cents) >= 1200.0
    ]
    assert max(deviations) == pytest.approx(1200.0)


def test_cli_help_lists_both_tier_flags() -> None:
    help_text = runner.invoke(cli.app, ["analyze", "--help"]).stdout
    assert "--strict" in help_text
    assert "--relaxed" in help_text


# ---------------------------------------------------------------- v1.5 telemetry


def _learner_report() -> DiffReport:
    """A report carrying the v1.5 learner fields: gauges, pocket, habits, tab shapes."""
    return DiffReport(
        song_title="Iron Man",
        tempo_scale=1.0,
        overall_accuracy_pct=60.0,
        mean_timing_drift_ms=-95.0,
        timing_jitter_ms=22.0,
        palm_mute_accuracy_pct=50.0,
        bend_accuracy_pct=40.0,
        fret_accuracy_pct=95.0,
        rhythm_accuracy_pct=45.0,
        effective_pocket_ms=110.0,
        tuning_alert=(
            "Guitar looks out of tune: 12 judged notes sit a consistent 101.5 cents flat "
            "(about 1 fret flat). Tune up before practising this riff."
        ),
        detected_habits=[
            "Rushing into chord changes — 6 chord notes played ahead of the beat across 4 bars.",
            "Unmuted string bleed — 5 extra notes the tab does not contain, across 3 bars.",
        ],
        worst_measures=[
            MeasureSummary(
                measure=10,
                accuracy_pct=25.0,
                fret_accuracy_pct=100.0,
                rhythm_accuracy_pct=0.0,
                mean_severity=45.0,
                mean_timing_error_ms=-95.0,
                std_timing_error_ms=14.0,
                section_name="Main Riff",
                events=[
                    EvaluatedEvent(
                        ref_event_id="ref-10-0-6-40",
                        measure=10,
                        status="EARLY",
                        timing_error_ms=-95.0,
                        technique_flags=["MISSING_PALM_MUTE"],
                    )
                ],
            )
        ],
        best_measures=[
            MeasureSummary(
                measure=14,
                accuracy_pct=100.0,
                fret_accuracy_pct=100.0,
                rhythm_accuracy_pct=100.0,
                mean_severity=1.0,
                mean_timing_error_ms=-2.0,
                std_timing_error_ms=0.0,
                section_name="Verse",
                events=[
                    EvaluatedEvent(
                        ref_event_id="ref-14-0-5-45", measure=14, status="HIT", timing_error_ms=-2.0
                    )
                ],
            )
        ],
        tab_snippets={
            10: "e|------|\nB|------|\nG|------|\nD|------|\nA|------|\nE|-3----|\n     ^"
        },
    )


def test_summary_prints_the_two_gauges_and_the_timing_pocket() -> None:
    summary = coach.report_summary(_learner_report())
    assert "Fretted notes correct: 95.0% (pitch and bend targets, ignoring timing)" in summary
    assert "Notes on the pulse: 45.0% (inside the clean window)" in summary
    assert "Timing pocket held: +/-110.0 ms" in summary
    assert "{" not in summary
    assert re.search(r"\d+\.\d{2,}", summary) is None


def test_summary_names_songsterr_sections_on_every_bar() -> None:
    summary = coach.report_summary(_learner_report())
    assert "- Main Riff — Bar 10: 25.0% accurate" in summary
    assert "- Verse — Bar 14: 100.0% accurate" in summary


def test_summary_shows_the_tab_shape_of_a_focus_bar_with_its_pointer() -> None:
    summary = coach.report_summary(_learner_report())
    assert "tab shape (e B G D A E, ^ marks the trouble note):" in summary
    assert "E|-3----|" in summary
    lines = summary.splitlines()
    low_e = next(index for index, line in enumerate(lines) if line.strip().startswith("E|-3"))
    # The `^` pointer line follows the six rows, under the trouble note's fret.
    assert lines[low_e + 1].strip() == "^"


def test_summary_prints_tuning_check_and_cross_bar_habits() -> None:
    summary = coach.report_summary(_learner_report())
    assert "Tuning check: Guitar looks out of tune" in summary
    assert "about 1 fret flat" in summary
    assert "Cross-bar habits:" in summary
    assert "- Rushing into chord changes" in summary
    assert "- Unmuted string bleed" in summary


def test_summary_says_pitch_is_consistent_when_no_tuning_alert_is_set() -> None:
    summary = coach.report_summary(_report())
    assert "Tuning check: pitch looks consistent across the take" in summary
    assert "Cross-bar habits" not in summary


def test_tempo_ladder_slow_holds_and_pushes() -> None:
    slow = coach.tempo_ladder(_learner_report().model_copy(update={"overall_accuracy_pct": 40.0}))
    assert "--tempo-scale 0.9" in slow
    assert "step down" in slow
    hold = coach.tempo_ladder(_learner_report().model_copy(update={"overall_accuracy_pct": 75.0}))
    assert "hold --tempo-scale 1.0" in hold
    assert "2 clean runs" in hold
    push = coach.tempo_ladder(_learner_report().model_copy(update={"overall_accuracy_pct": 95.0}))
    assert "--tempo-scale 1.1" in push
    assert "push" in push


def test_tempo_ladder_never_slows_below_the_floor() -> None:
    ladder = coach.tempo_ladder(
        _learner_report().model_copy(update={"overall_accuracy_pct": 10.0, "tempo_scale": 0.3})
    )
    assert "--tempo-scale 0.3" in ladder


def test_summary_appends_the_tempo_ladder() -> None:
    summary = coach.report_summary(_learner_report())
    assert "Tempo ladder:" in summary
    assert summary.rstrip().startswith("Tempo ladder:") or "Tempo ladder:" in summary.splitlines()[-1]


def test_summary_progress_line_is_optional() -> None:
    plain = coach.report_summary(_report())
    assert "Progress vs last take" not in plain
    with_delta = coach.report_summary(_report(), progress_delta="Personal Best! +14.0% fret accuracy")
    assert "Progress vs last take: Personal Best! +14.0% fret accuracy" in with_delta


def test_generate_coaching_report_threads_the_progress_delta(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = _Recorder()
    monkeypatch.setattr(coach.httpx, "post", recorder)

    generate_coaching_report(_report(), progress_delta="+9.0% fret accuracy")

    user = recorder.calls[0]["json"]["messages"][1]["content"]
    assert "Progress vs last take: +9.0% fret accuracy" in user
    assert "tempo_scale" not in user


def test_prompts_require_the_four_learner_sections() -> None:
    assert coach.REQUIRED_SECTIONS == (
        "## 1. Wins & Progress",
        "## 2. Main Habits & Tuning Check",
        "## 3. Top 3 Focus Spots",
        "## 4. 10-Minute Practice Game & Tempo Target",
    )
    for heading in coach.REQUIRED_SECTIONS:
        assert heading in SYSTEM_PROMPT
        assert heading in coach.USER_PROMPT_TEMPLATE
    lowered_system = " ".join(SYSTEM_PROMPT.split()).lower()
    lowered_user = " ".join(coach.USER_PROMPT_TEMPLATE.split()).lower()
    assert "tempo ladder" in lowered_system and "tempo ladder" in lowered_user
    assert "tuning" in lowered_system and "tuning" in lowered_user
    assert "habits" in lowered_system and "habits" in lowered_user
    # The system message points at the ASCII tab snippet; the user skeleton calls the
    # same thing a tab shape, and both demand it be reproduced verbatim.
    assert "ascii tab" in lowered_system and "reproduce those tab lines verbatim" in lowered_system
    assert "tab shape" in lowered_user and "reproduce its tab shape lines" in lowered_user
    assert "personal best" in lowered_system and "personal best" in lowered_user
    assert "no extra headings" in lowered_system
    assert "two gauges" in lowered_user


def test_progress_delta_parsing_is_deterministic(tmp_path: Path) -> None:
    """The telemetry comment is the only contract the next take reads back."""
    report = _learner_report()
    text = "\n".join(coach.REQUIRED_SECTIONS) + "\n\n" + cli._telemetry_comment(report) + "\n"
    parsed = cli._parse_telemetry(text)
    assert parsed is not None
    assert parsed.fret_accuracy_pct == 95.0
    assert parsed.rhythm_accuracy_pct == 45.0
    assert parsed.overall_accuracy_pct == 60.0
    assert parsed.tempo_scale == 1.0
    assert parsed.effective_pocket_ms == 110.0


@pytest.mark.parametrize(
    "text",
    [
        "no comment at all",
        "<!-- telemetry: fret=abc rhythm=1 -->",
        "<!-- telemetry: rhythm=80.0 -->",
    ],
)
def test_malformed_or_absent_telemetry_parses_to_none(text: str) -> None:
    assert cli._parse_telemetry(text) is None


def test_progress_requires_an_earlier_log_of_the_same_song(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert cli._progress_delta(_learner_report()) is None

    other_song = tmp_path / "practice_logs"
    other_song.mkdir()
    (other_song / "enter-sandman-20260101-000000.md").write_text(
        "# old\n\n<!-- telemetry: fret=10.0 rhythm=10.0 overall=10.0 -->\n", encoding="utf-8"
    )
    assert cli._progress_delta(_learner_report()) is None

    (other_song / "iron-man-20260101-000000.md").write_text(
        "# old\n\n<!-- telemetry: fret=80.0 rhythm=30.0 overall=55.0 -->\n", encoding="utf-8"
    )
    delta = cli._progress_delta(_learner_report())
    assert delta is not None
    assert "+15.0% fret accuracy" in delta
    assert "Personal Best!" in delta


def test_personal_best_compares_against_every_earlier_take(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    logs = tmp_path / "practice_logs"
    logs.mkdir()
    (logs / "iron-man-20260101-000000.md").write_text(
        "# best\n\n<!-- telemetry: fret=97.0 rhythm=90.0 overall=92.0 -->\n", encoding="utf-8"
    )
    (logs / "iron-man-20260102-000000.md").write_text(
        "# worse\n\n<!-- telemetry: fret=60.0 rhythm=50.0 overall=55.0 -->\n", encoding="utf-8"
    )
    delta = cli._progress_delta(_learner_report())
    assert delta is not None
    assert "+35.0% fret accuracy" in delta  # vs the last take
    assert "Personal Best!" not in delta  # 95.0 is below the earlier 97.0


def test_analyze_reports_progress_against_the_previous_take(
    monkeypatch: pytest.MonkeyPatch, tab_file: Path, di_file: Path, tmp_path: Path
) -> None:
    captured: list[dict] = []

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "list_tracks", lambda _path: _track_entries())

    def coach_stub(report: DiffReport, **kwargs: object) -> str:
        captured.append({"report": report, "kwargs": kwargs})
        return "\n".join(REQUIRED_SECTIONS)

    monkeypatch.setattr(cli, "generate_coaching_report", coach_stub)
    notes = [_note(1, 0.0, 40), _note(1, 250.0, 45), _note(1, 500.0, 50)]
    monkeypatch.setattr(cli, "parse_tab", lambda _path, track_index=0: _score(notes))
    # First take: one note right, two wrong.
    monkeypatch.setattr(
        cli,
        "transcribe_di",
        lambda _path: [
            StudentEvent(onset_ms=0.0, offset_ms=100.0, midi_note=40, onset_strength=0.9),
            StudentEvent(onset_ms=250.0, offset_ms=350.0, midi_note=42, onset_strength=0.9),
            StudentEvent(onset_ms=500.0, offset_ms=600.0, midi_note=52, onset_strength=0.9),
        ],
    )
    first = runner.invoke(cli.app, ["analyze", "--tab", str(tab_file), "--di", str(di_file)])
    assert first.exit_code == 0
    assert captured[0]["kwargs"]["progress_delta"] is None

    # Second take: everything right, so the fret gauge jumps and progress appears.
    monkeypatch.setattr(
        cli,
        "transcribe_di",
        lambda _path: [
            StudentEvent(onset_ms=0.0, offset_ms=100.0, midi_note=40, onset_strength=0.9),
            StudentEvent(onset_ms=250.0, offset_ms=350.0, midi_note=45, onset_strength=0.9),
            StudentEvent(onset_ms=500.0, offset_ms=600.0, midi_note=50, onset_strength=0.9),
        ],
    )
    second = runner.invoke(cli.app, ["analyze", "--tab", str(tab_file), "--di", str(di_file), "--verbose"])
    assert second.exit_code == 0
    assert captured[1]["kwargs"]["progress_delta"].startswith("Personal Best!")
    assert "+66.7% fret accuracy" in captured[1]["kwargs"]["progress_delta"]
    assert "Progress vs last take: Personal Best!" in second.stdout


def test_analyze_saved_log_carries_the_telemetry_comment(
    monkeypatch: pytest.MonkeyPatch, tab_file: Path, di_file: Path, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "list_tracks", lambda _path: _track_entries())
    monkeypatch.setattr(cli, "parse_tab", lambda _path, track_index=0: _score([_note(1, 0.0, 40)]))
    monkeypatch.setattr(
        cli, "transcribe_di", lambda _path: [StudentEvent(onset_ms=0.0, offset_ms=50.0, midi_note=40, onset_strength=0.9)]
    )
    monkeypatch.setattr(cli, "generate_coaching_report", lambda *_a, **_k: "\n".join(REQUIRED_SECTIONS))

    result = runner.invoke(cli.app, ["analyze", "--tab", str(tab_file), "--di", str(di_file)])
    assert result.exit_code == 0
    log = list((tmp_path / "practice_logs").glob("*.md"))[0]
    take = cli._parse_telemetry(log.read_text(encoding="utf-8"))
    assert take is not None
    assert take.fret_accuracy_pct == 100.0
    assert take.rhythm_accuracy_pct == 100.0
    assert take.effective_pocket_ms == 0.0


def test_summary_never_leaks_codes_ids_or_v15_field_names() -> None:
    """The adversarial report exercises every v1.5 field; none of them may appear verbatim."""
    report = DiffReport(
        song_title="Iron Man",
        tempo_scale=1.0,
        overall_accuracy_pct=61.53846153846154,
        mean_timing_drift_ms=-19.23076923076923,
        timing_jitter_ms=8.752941176470588,
        palm_mute_accuracy_pct=0.0,
        bend_accuracy_pct=66.66666666666666,
        fret_accuracy_pct=41.666666666666664,
        rhythm_accuracy_pct=91.66666666666666,
        effective_pocket_ms=90.75,
        tuning_alert=(
            "Guitar looks out of tune: 12 judged notes sit a consistent 101.5 cents flat "
            "(about 1 fret flat). Tune up before practising this riff."
        ),
        detected_habits=[
            "Rushing into chord changes — 6 chord notes played ahead of the beat across 4 bars."
        ],
        worst_measures=[
            MeasureSummary(
                measure=31,
                accuracy_pct=33.333333333333336,
                fret_accuracy_pct=0.0,
                rhythm_accuracy_pct=100.0,
                mean_severity=88.88888888888889,
                mean_timing_error_ms=-10.7654321,
                std_timing_error_ms=3.141592653589793,
                section_name="Main Riff",
                events=[
                    EvaluatedEvent(
                        ref_event_id="ref-31-960-5-59",
                        measure=31,
                        status="WRONG_PITCH",
                        timing_error_ms=0.0,
                        pitch_error_cents=-1075.788563489914,
                    ),
                    EvaluatedEvent(
                        ref_event_id=None, measure=31, status="EXTRA_NOTE", timing_error_ms=0.0
                    ),
                    EvaluatedEvent(
                        ref_event_id="ref-31-0-6-40", measure=31, status="MISSED", timing_error_ms=0.0
                    ),
                ],
            ),
            MeasureSummary(
                measure=12,
                accuracy_pct=0.0,
                mean_severity=100.0,
                mean_timing_error_ms=0.0,
                std_timing_error_ms=0.0,
                events=[
                    EvaluatedEvent(
                        ref_event_id="ref-12-0-6-40", measure=12, status="LATE", timing_error_ms=120.0
                    )
                ],
            ),
        ],
        best_measures=[
            MeasureSummary(
                measure=14,
                accuracy_pct=100.0,
                mean_severity=0.5,
                mean_timing_error_ms=-2.0,
                std_timing_error_ms=0.0,
                section_name="Verse",
                events=[
                    EvaluatedEvent(
                        ref_event_id="ref-14-0-5-45", measure=14, status="HIT", timing_error_ms=-2.0
                    )
                ],
            )
        ],
        tab_snippets={31: "e|------|\nB|------|\nG|-2----|\nD|-2----|\nA|------|\nE|-3----|\n     ^"},
    )

    summary = coach.report_summary(
        report, progress_delta="Personal Best! +14.0% fret accuracy better than your last take"
    )
    user = coach.USER_PROMPT_TEMPLATE + summary

    for code in coach.STATUS_PLAIN_ENGLISH:
        assert code not in user
    for event_id in re.findall(r"ref-\d+", report.model_dump_json()):
        assert event_id not in user
    for field in (
        "overall_accuracy_pct",
        "fret_accuracy_pct",
        "rhythm_accuracy_pct",
        "mean_severity",
        "effective_pocket_ms",
        "detected_habits",
        "tab_snippets",
        "section_name",
        "worst_measures",
        "best_measures",
        "ref_event_id",
        "technique_flags",
        "tempo_scale",
    ):
        assert field not in user
    assert "{" not in user
    assert re.search(r"\d+\.\d{2,}", user) is None
    # Raw cents are translated into frets for a learner.
    assert "1075.8 cents low" in user
    assert "about 11 frets flat" in user
    assert "1075.788563489914" not in user
    # All four headings are demanded, in order, with nothing else.
    positions = [coach.USER_PROMPT_TEMPLATE.index(heading) for heading in coach.REQUIRED_SECTIONS]
    assert positions == sorted(positions)


# ---------------------------------------------------------------- v1.6 telemetry


def _sectioned_report() -> DiffReport:
    """A report carrying v1.6's section rollups and exact per-bar callouts."""
    return DiffReport(
        song_title="Iron Man",
        tempo_scale=1.0,
        overall_accuracy_pct=58.0,
        mean_timing_drift_ms=-95.0,
        timing_jitter_ms=24.0,
        palm_mute_accuracy_pct=60.0,
        bend_accuracy_pct=50.0,
        fret_accuracy_pct=90.0,
        rhythm_accuracy_pct=40.0,
        effective_pocket_ms=110.0,
        detected_habits=["Rushing into chord changes — 6 chord notes across 4 bars."],
        section_summaries=[
            SectionSummary(
                section_name="Intro",
                start_measure=3,
                end_measure=10,
                fret_accuracy_pct=100.0,
                rhythm_accuracy_pct=95.0,
                mean_severity=4.0,
                trouble_pattern="CLEAN",
            ),
            SectionSummary(
                section_name="Verse 1",
                start_measure=13,
                end_measure=20,
                fret_accuracy_pct=45.0,
                rhythm_accuracy_pct=30.0,
                mean_severity=62.0,
                trouble_pattern="WHOLE_SECTION",
            ),
            SectionSummary(
                section_name="Pre-Verse",
                start_measure=11,
                end_measure=12,
                fret_accuracy_pct=90.0,
                rhythm_accuracy_pct=50.0,
                mean_severity=38.0,
                trouble_pattern="TRANSITION_SNAG",
            ),
            SectionSummary(
                section_name="Bars 24–27",
                start_measure=24,
                end_measure=27,
                fret_accuracy_pct=20.0,
                rhythm_accuracy_pct=15.0,
                mean_severity=88.0,
                trouble_pattern="WHOLE_SECTION",
            ),
        ],
        worst_measures=[
            MeasureSummary(
                measure=14,
                accuracy_pct=25.0,
                fret_accuracy_pct=100.0,
                rhythm_accuracy_pct=0.0,
                mean_severity=45.0,
                mean_timing_error_ms=-95.0,
                std_timing_error_ms=14.0,
                section_name="Verse 1",
                focus_callout=(
                    "the descending 5-4-3 run on the D string, across beats 1–2 — "
                    "dragged the run by 95.0 ms"
                ),
                events=[
                    EvaluatedEvent(
                        ref_event_id="ref-14-0-4-45",
                        measure=14,
                        status="LATE",
                        timing_error_ms=-95.0,
                    )
                ],
            )
        ],
        best_measures=[
            MeasureSummary(
                measure=7,
                accuracy_pct=100.0,
                mean_severity=2.0,
                mean_timing_error_ms=-2.0,
                std_timing_error_ms=0.0,
                section_name="Intro",
                events=[
                    EvaluatedEvent(
                        ref_event_id="ref-7-0-6-40", measure=7, status="HIT", timing_error_ms=-2.0
                    )
                ],
            )
        ],
        tab_snippets={
            14: "e|------|\nB|------|\nG|------|\nD|-5----|-4----|-3----|\nA|------|\nE|------|\n   ^^^^^^^^^^^^^"
        },
    )


def test_summary_prints_the_song_sections_overview() -> None:
    summary = coach.report_summary(_sectioned_report())
    assert "Song sections overview:" in summary
    assert "- Verse 1 (bars 13–20): fretted 45.0%, pulse 30.0%, trouble 62.0" in summary
    assert "loop this section slowly" in summary
    assert "- Intro (bars 3–10): fretted 100.0%, pulse 95.0%, trouble 4.0 — clean" in summary
    assert "- Pre-Verse (bars 11–12): fretted 90.0%, pulse 50.0%, trouble 38.0" in summary
    assert "practise the join into and out of it" in summary
    assert "- Bars 24–27 (bars 24–27)" in summary


def test_summary_never_prints_a_section_pattern_code() -> None:
    summary = coach.report_summary(_sectioned_report())
    for code in ("CLEAN", "TRANSITION_SNAG", "WHOLE_SECTION"):
        assert code not in summary


def test_summary_omits_the_sections_block_when_there_are_no_rollups() -> None:
    assert "Song sections overview" not in coach.report_summary(_report())


def test_summary_prints_the_focus_callout_above_the_tab_shape() -> None:
    summary = coach.report_summary(_sectioned_report())
    lines = summary.splitlines()
    callout = next(index for index, line in enumerate(lines) if "went wrong:" in line)
    caption = next(index for index, line in enumerate(lines) if line.strip().startswith("tab shape"))
    assert callout == caption - 1
    assert "the descending 5-4-3 run on the D string" in lines[callout]
    assert "across beats 1–2" in lines[callout]


def test_summary_without_a_callout_keeps_the_old_layout() -> None:
    summary = coach.report_summary(_learner_report())
    assert "went wrong:" not in summary
    assert "tab shape (e B G D A E, ^ marks the trouble note):" in summary


def test_both_prompts_use_the_sections_overview() -> None:
    lowered_system = " ".join(SYSTEM_PROMPT.split()).lower()
    lowered_user = " ".join(coach.USER_PROMPT_TEMPLATE.split()).lower()
    assert "song sections overview" in lowered_system
    assert "song sections overview" in lowered_user
    assert "loop verse 1 (bars 13–20)" in lowered_system
    assert "loop the whole named section" in lowered_user
    assert "boundary" in lowered_system and "boundary" in lowered_user


def test_both_prompts_quote_the_exact_note_and_beat_in_section_three() -> None:
    lowered_system = " ".join(SYSTEM_PROMPT.split()).lower()
    lowered_user = " ".join(coach.USER_PROMPT_TEMPLATE.split()).lower()
    assert "went wrong:" in SYSTEM_PROMPT
    assert "went wrong:" in coach.USER_PROMPT_TEMPLATE
    assert "exact note, fret, string and beat position" in lowered_system
    assert "exact note, fret, string and beat position" in lowered_user
    # The spanning marker is explained, so the model does not "fix" it into one caret.
    assert "spanning ^" in lowered_system
    assert "spanning ^" in lowered_user


def test_sections_and_callouts_reach_the_payload_without_leaking_field_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = _Recorder()
    monkeypatch.setattr(coach.httpx, "post", recorder)

    generate_coaching_report(_sectioned_report())

    user = recorder.calls[0]["json"]["messages"][1]["content"]
    assert "Song sections overview:" in user
    assert "- Verse 1 (bars 13–20)" in user
    assert "went wrong: the descending 5-4-3 run on the D string" in user
    for field in ("section_summaries", "focus_callout", "trouble_pattern", "start_measure"):
        assert field not in user
    assert "{" not in user
    assert re.search(r"\d+\.\d{2,}", user) is None
    for code in coach.STATUS_PLAIN_ENGLISH:
        assert code not in user


def _streak_report(streak: int = 7, span: str | None = "Bar 13 to Bar 16") -> DiffReport:
    """A learner report carrying the v1.8 peak clean streak."""
    return _learner_report().model_copy(
        update={"longest_clean_streak": streak, "streak_span": span}
    )


def test_summary_prints_the_peak_clean_streak_line() -> None:
    summary = coach.report_summary(_streak_report())
    assert "Peak clean streak: 7 notes in a row (Bar 13 to Bar 16)" in summary.splitlines()


def test_summary_omits_the_streak_line_below_the_floor() -> None:
    assert "Peak clean streak" not in coach.report_summary(_streak_report(3))
    assert "Peak clean streak" not in coach.report_summary(_learner_report())


def test_streak_line_keeps_the_header_positions_and_order() -> None:
    summary = coach.report_summary(_streak_report(), progress_delta="Personal Best! +14.0% fret accuracy")
    lines = summary.splitlines()
    # Lines 0–5 are the tier/window/score/drift lines v1.5 pinned; the streak is a
    # header line, so it sits after the pocket and before the progress line.
    assert lines[0] == "Take: Iron Man"
    assert lines[1] == "Difficulty tier: normal"
    assert lines[2] == "Clean timing window: +/-85.0 ms (offsets inside it were scored as clean hits)"
    assert lines[5].startswith("Mean timing drift:")
    assert lines.index("Peak clean streak: 7 notes in a row (Bar 13 to Bar 16)") > lines.index(
        "Timing pocket held: +/-110.0 ms (the tightest window that kept at least 80% of judged notes inside it)"
    )
    assert lines.index("Peak clean streak: 7 notes in a row (Bar 13 to Bar 16)") < lines.index(
        "Progress vs last take: Personal Best! +14.0% fret accuracy"
    )


def test_streak_line_without_a_span_still_names_the_count() -> None:
    summary = coach.report_summary(_streak_report(5, None))
    assert "Peak clean streak: 5 notes in a row" in summary.splitlines()


def test_peak_streak_line_is_built_by_the_helper() -> None:
    assert coach.PEAK_STREAK_MIN_NOTES == 4
    assert coach.peak_streak_line(_streak_report(4, "Bar 9")) == "Peak clean streak: 4 notes in a row (Bar 9)"
    assert coach.peak_streak_line(_streak_report(4, None)) == "Peak clean streak: 4 notes in a row"


def test_both_prompts_quote_the_peak_clean_streak_in_section_one() -> None:
    system_section_one = SYSTEM_PROMPT.split("- Section 1")[1].split("- Section 2")[0]
    user_section_one = coach.USER_PROMPT_TEMPLATE.split("## 2.")[0]
    for block in (system_section_one, user_section_one):
        assert "Peak clean streak" in block
    lowered_system = " ".join(SYSTEM_PROMPT.split()).lower()
    lowered_user = " ".join(coach.USER_PROMPT_TEMPLATE.split()).lower()
    assert "notes in a row" in lowered_system
    assert "notes in a row" in lowered_user
    # The model must not invent a run the header did not print.
    assert "never claim a clean streak" in lowered_user
    assert "never claim a streak" in lowered_system


def test_peak_streak_reaches_the_payload_without_leaking_field_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = _Recorder()
    monkeypatch.setattr(coach.httpx, "post", recorder)

    generate_coaching_report(_streak_report())

    user = recorder.calls[0]["json"]["messages"][1]["content"]
    assert "Peak clean streak: 7 notes in a row (Bar 13 to Bar 16)" in user
    for field in ("longest_clean_streak", "streak_span"):
        assert field not in user
    assert "{" not in user
    assert re.search(r"\d+\.\d{2,}", user) is None
    for code in coach.STATUS_PLAIN_ENGLISH:
        assert code not in user


def test_prompts_speak_as_a_session_guitarist_producer_without_juvenile_praise() -> None:
    """v1.8 tone: a working studio player addressing a serious, self-challenging one."""
    lowered_system = " ".join(SYSTEM_PROMPT.split()).lower()
    lowered_user = " ".join(coach.USER_PROMPT_TEMPLATE.split()).lower()
    for phrase in ("session guitarist", "studio producer", "self-challenging"):
        assert phrase in lowered_system
        assert phrase in lowered_user
    assert "juvenile praise" in lowered_system
    assert "juvenile praise" in lowered_user
    assert "hollow flattery" in lowered_system
    assert "no flattery" in lowered_user
    # The old "developing guitarist" framing is gone: the tone is peer-to-peer.
    assert "developing guitarist" not in lowered_system


def test_section_two_demands_the_physical_reason_before_the_fix() -> None:
    lowered_system = " ".join(SYSTEM_PROMPT.split()).lower()
    lowered_user = " ".join(coach.USER_PROMPT_TEMPLATE.split()).lower()
    assert "physical reason on the instrument" in lowered_system
    assert "physical reason on the instrument" in lowered_user
    for phrase in (
        "high-gain open-string bloom",
        "picking-hand anticipation",
        "fretting hand hesitates",
        "wrist should rotate",
    ):
        assert phrase in lowered_user
    assert "high-gain open-string bloom during chord lifts" in lowered_system
    assert "finger joints pushing" in lowered_system
    assert "rotating the wrist/forearm" in lowered_system
    assert "shift hesitation feeding the pick" in lowered_system


def test_section_four_is_a_three_phase_escalation_ladder() -> None:
    phases = (
        "Phase 1: Isolation & Tone Check (3 mins)",
        "Phase 2: Groove Lock at Sub-Tempo (4 mins)",
        "Phase 3: Full-Speed Stress Test (3 mins)",
    )
    assert coach.PEAK_STREAK_MIN_NOTES == 4
    for phase in phases:
        assert phase in SYSTEM_PROMPT
        assert phase in coach.USER_PROMPT_TEMPLATE
    flattened_user = " ".join(coach.USER_PROMPT_TEMPLATE.split())
    # The three phases budget exactly ten minutes.
    assert sum(int(match) for match in re.findall(r"\((\d) mins\)", flattened_user)) == 10
    # The ladder is built around the flagged section and ends on the tempo target.
    assert "Song sections overview" in flattened_user.split("## 4.")[1]
    assert "--tempo-scale" in flattened_user.split("## 4.")[1]
    assert "tempo ladder" in flattened_user.split("## 4.")[1].lower()
    assert "three-phase escalation ladder" in " ".join(SYSTEM_PROMPT.split()).lower()
