"""Unit tests for `core.tab_parser` (Stage 1).

The fixtures are generated programmatically with `guitarpro` (GP5 writer) and a
synthetic GPIF zip, so no binary tab assets are checked into the repo.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import guitarpro as gp
import pytest

from core.schemas import ReferenceNote, ReferenceScore
from core.tab_parser import PPQ, TabParseError, list_tracks, parse_tab

STANDARD_TUNING: list[tuple[int, int]] = [
    (1, 64),  # high E
    (2, 59),
    (3, 55),
    (4, 50),
    (5, 45),
    (6, 40),  # low E
]


def _beat(
    measure: gp.Measure,
    offset: int,
    duration: gp.Duration,
    notes: list[tuple[int, int, gp.NoteEffect]],
    tempo: int | None = None,
) -> gp.Beat:
    voice = measure.voices[0]
    beat = gp.Beat(
        voice,
        duration=duration,
        start=measure.header.start + offset,
        status=gp.BeatStatus.normal,
    )
    if tempo is not None:
        beat.effect.mixTableChange = gp.MixTableChange(tempo=gp.MixTableItem(tempo))
    voice.beats.append(beat)
    for string, fret, effect in notes:
        beat.notes.append(
            gp.Note(
                beat,
                value=fret,
                string=string,
                type=gp.NoteType.normal,
                effect=effect,
            )
        )
    return beat


def _song(tempo: int = 120, headers: list[gp.MeasureHeader] | None = None) -> gp.Song:
    song = gp.Song(
        versionTuple=(5, 0, 0),
        title="Metal Chug Test",
        subtitle="Synthetic fixture",
        artist="Test Artist",
        tempo=tempo,
        tempoName="Moderate",
    )
    song.tracks = [
        gp.Track(
            song,
            number=1,
            name="Rhythm Guitar",
            strings=[gp.GuitarString(number, value) for number, value in STANDARD_TUNING],
        )
    ]
    song.measureHeaders = []
    for header in headers or []:
        song.addMeasureHeader(header)
    track = song.tracks[0]
    track.measures = [gp.Measure(track, header) for header in song.measureHeaders]
    return song


def _four_four(start: int, number: int, **flags: object) -> gp.MeasureHeader:
    return gp.MeasureHeader(
        number=number,
        start=start,
        timeSignature=gp.TimeSignature(4, gp.Duration(gp.Duration.quarter)),
        **flags,
    )


def _write_gp5(path: Path, song: gp.Song) -> Path:
    buffer = io.BytesIO()
    gp.write(song, buffer, version=(5, 0, 0))
    path.write_bytes(buffer.getvalue())
    return path


def _riff_song(tempo: int = 120) -> gp.Song:
    """Four file measures: [M1, M2] repeated twice, then M3, M4 -> 6 measures.

    M1: four palm-muted E2 chugs (string 6, fret 3 = MIDI 43) in eighth notes.
    M2: a quarter-note full-step bend (100 GP units) on the same fret, then a
        quarter-note E5 power chord (open high E 64 + B5 71) with vibrato and
        palm mute on the two chord notes.
    M3: one vibrato note (string 5, fret 5 = MIDI 50).
    M4: one palm-muted chug.
    """
    headers = [
        _four_four(PPQ, 1, isRepeatOpen=True),
        _four_four(PPQ + 3840, 2, repeatClose=1),
        _four_four(PPQ + 7680, 3),
        _four_four(PPQ + 11520, 4),
    ]
    song = _song(tempo=tempo, headers=headers)
    m1, m2, m3, m4 = song.tracks[0].measures

    palm_mute = gp.NoteEffect(palmMute=True)
    vibrato = gp.NoteEffect(vibrato=True)
    bend = gp.NoteEffect(
        bend=gp.BendEffect(
            gp.BendType.bend,
            100,
            [gp.BendPoint(0, 0, False), gp.BendPoint(gp.BendEffect.maxPosition, 100, False)],
        )
    )

    for offset in (0, 480, 960, 1440):
        _beat(m1, offset, gp.Duration(gp.Duration.eighth), [(6, 3, palm_mute)])
    _beat(m2, 0, gp.Duration(gp.Duration.quarter), [(6, 3, bend)])
    _beat(m2, 960, gp.Duration(gp.Duration.quarter), [(1, 0, vibrato), (2, 12, palm_mute)])
    _beat(m3, 0, gp.Duration(gp.Duration.quarter), [(5, 5, vibrato)])
    _beat(m4, 0, gp.Duration(gp.Duration.quarter), [(6, 3, palm_mute)])
    return song


@pytest.fixture()
def riff_tab(tmp_path: Path) -> Path:
    return _write_gp5(tmp_path / "riff.gp5", _riff_song())


def _by_measure(score: ReferenceScore) -> dict[int, list[ReferenceNote]]:
    grouped: dict[int, list[ReferenceNote]] = {}
    for event in score.events:
        grouped.setdefault(event.measure, []).append(event)
    return grouped


class TestGp5Parse:
    def test_metadata_and_tuning(self, riff_tab: Path) -> None:
        score = parse_tab(riff_tab)
        assert score.title == "Metal Chug Test"
        assert score.artist == "Test Artist"
        assert score.default_bpm == 120.0
        assert score.time_signature == "4/4"
        assert score.tuning_midi == [40, 45, 50, 55, 59, 64]

    def test_repeat_unrolls_to_six_linear_measures(self, riff_tab: Path) -> None:
        score = parse_tab(riff_tab)
        assert score.measures() == [1, 2, 3, 4, 5, 6]
        grouped = _by_measure(score)
        assert len(grouped) == 6
        # M1 chugs appear in measures 1 and 3, M2 in measures 2 and 4.
        assert len(grouped[1]) == 4
        assert len(grouped[2]) == 3
        assert len(grouped[3]) == 4
        assert len(grouped[4]) == 3
        assert len(grouped[5]) == 1
        assert len(grouped[6]) == 1
        assert score.note_count() == 16

    def test_timestamps_follow_unrolled_timeline(self, riff_tab: Path) -> None:
        score = parse_tab(riff_tab)
        grouped = _by_measure(score)
        quarter_ms = 60_000.0 / 120.0  # 500 ms
        eighth_ms = quarter_ms / 2.0

        assert [event.tick for event in grouped[1]] == [0, 480, 960, 1440]
        assert [event.start_ms for event in grouped[1]] == [0.0, 250.0, 500.0, 750.0]
        assert [event.duration_ms for event in grouped[1]] == [eighth_ms] * 4

        assert grouped[2][0].tick == 0
        assert grouped[2][0].start_ms == 2000.0
        assert grouped[2][0].duration_ms == quarter_ms
        assert grouped[2][1].tick == 960
        assert grouped[2][1].start_ms == 2500.0

        # Second play of the repeat starts at 4000 ms, not 2000 ms.
        assert grouped[3][0].start_ms == 4000.0
        assert grouped[3][-1].start_ms == 4750.0
        assert grouped[4][0].start_ms == 6000.0
        assert grouped[4][1].start_ms == 6500.0
        assert grouped[5][0].start_ms == 8000.0
        assert grouped[6][0].start_ms == 10000.0

    def test_beat_field_is_quarter_beat_index(self, riff_tab: Path) -> None:
        score = parse_tab(riff_tab)
        grouped = _by_measure(score)
        assert [event.beat for event in grouped[1]] == [0.0, 0.5, 1.0, 1.5]
        assert grouped[2][1].beat == 1.0

    def test_palm_mute_flags_on_chugs(self, riff_tab: Path) -> None:
        score = parse_tab(riff_tab)
        grouped = _by_measure(score)
        assert all(event.is_palm_mute for event in grouped[1])
        assert all(event.midi_note == 43 for event in grouped[1])
        assert all(event.string == 6 and event.fret == 3 for event in grouped[1])
        assert grouped[6][0].is_palm_mute is True

    def test_full_step_bend_is_two_semitones(self, riff_tab: Path) -> None:
        score = parse_tab(riff_tab)
        grouped = _by_measure(score)
        bend_note = grouped[2][0]
        assert bend_note.is_bend is True
        assert bend_note.bend_semitones == 2.0
        assert grouped[4][0].is_bend is True
        assert grouped[4][0].bend_semitones == 2.0
        assert grouped[1][0].is_bend is False
        assert grouped[1][0].bend_semitones == 0.0

    def test_power_chord_shares_chord_group(self, riff_tab: Path) -> None:
        score = parse_tab(riff_tab)
        grouped = _by_measure(score)
        chord = grouped[2][1:]
        assert [note.midi_note for note in chord] == [64, 71]
        assert chord[0].chord_group_id == chord[1].chord_group_id
        assert chord[0].chord_group_id == "m2_t960"
        assert chord[0].is_vibrato is True
        assert chord[1].is_palm_mute is True
        assert grouped[2][0].chord_group_id is None
        assert grouped[4][1].chord_group_id == "m4_t960"
        assert grouped[4][1].chord_group_id != grouped[2][1].chord_group_id

    def test_events_are_causally_ordered_and_unique(self, riff_tab: Path) -> None:
        score = parse_tab(riff_tab)
        starts = [event.start_ms for event in score.events]
        assert starts == sorted(starts)
        assert len(set(event.event_id for event in score.events)) == len(score.events)

    def test_track_index_out_of_range_raises(self, riff_tab: Path) -> None:
        with pytest.raises(TabParseError, match="track index 3"):
            parse_tab(riff_tab, track_index=3)

    def test_list_tracks(self, riff_tab: Path) -> None:
        tracks = list_tracks(riff_tab)
        assert len(tracks) == 1
        track = tracks[0]
        assert track["index"] == 0
        assert track["name"] == "Rhythm Guitar"
        assert track["tuning_midi"] == [40, 45, 50, 55, 59, 64]
        assert track["string_count"] == 6
        assert track["measure_count"] == 4
        assert track["is_percussion"] is False


class TestTempoAutomation:
    def test_mid_song_bpm_change_scales_ms(self, tmp_path: Path) -> None:
        headers = [
            _four_four(PPQ, 1),
            _four_four(PPQ + 3840, 2),
            _four_four(PPQ + 7680, 3),
        ]
        song = _song(tempo=120, headers=headers)
        m1, m2, m3 = song.tracks[0].measures
        palm_mute = gp.NoteEffect(palmMute=True)
        _beat(m1, 0, gp.Duration(gp.Duration.quarter), [(6, 3, palm_mute)])
        _beat(m2, 0, gp.Duration(gp.Duration.quarter), [(6, 5, palm_mute)], tempo=160)
        _beat(m3, 0, gp.Duration(gp.Duration.quarter), [(6, 7, palm_mute)])
        path = _write_gp5(tmp_path / "tempo.gp5", song)

        score = parse_tab(path)
        assert score.default_bpm == 120.0
        grouped = _by_measure(score)
        assert grouped[1][0].bpm == 120.0
        assert grouped[1][0].start_ms == 0.0
        assert grouped[1][0].duration_ms == 500.0
        assert grouped[2][0].bpm == 160.0
        assert grouped[2][0].start_ms == 2000.0
        assert grouped[2][0].duration_ms == pytest.approx(375.0)
        assert grouped[3][0].bpm == 160.0
        assert grouped[3][0].start_ms == pytest.approx(3500.0)

    def test_tempo_change_inside_a_repeat_carries_forward(self, tmp_path: Path) -> None:
        headers = [
            _four_four(PPQ, 1, isRepeatOpen=True),
            _four_four(PPQ + 3840, 2, repeatClose=1),
        ]
        song = _song(tempo=120, headers=headers)
        m1, m2 = song.tracks[0].measures
        palm_mute = gp.NoteEffect(palmMute=True)
        _beat(m1, 0, gp.Duration(gp.Duration.quarter), [(6, 3, palm_mute)])
        _beat(m2, 0, gp.Duration(gp.Duration.quarter), [(6, 3, palm_mute)], tempo=80)
        path = _write_gp5(tmp_path / "tempo-repeat.gp5", song)

        score = parse_tab(path)
        grouped = _by_measure(score)
        assert grouped[1][0].start_ms == 0.0
        assert grouped[1][0].bpm == 120.0
        assert grouped[2][0].start_ms == 2000.0
        assert grouped[2][0].duration_ms == pytest.approx(750.0)
        # The tempo change carries into the repeated section from its bar onward.
        assert grouped[3][0].start_ms == pytest.approx(5000.0)
        assert grouped[3][0].bpm == 80.0
        assert grouped[4][0].start_ms == pytest.approx(8000.0)


class TestAlternateEndings:
    def test_endings_play_on_their_own_pass(self, tmp_path: Path) -> None:
        headers = [
            _four_four(PPQ, 1, isRepeatOpen=True),
            _four_four(PPQ + 3840, 2, repeatAlternative=0b01),
            _four_four(PPQ + 7680, 3, repeatClose=1, repeatAlternative=0b10),
        ]
        song = _song(tempo=120, headers=headers)
        m1, m2, m3 = song.tracks[0].measures
        _beat(m1, 0, gp.Duration(gp.Duration.quarter), [(6, 3, gp.NoteEffect())])
        _beat(m2, 0, gp.Duration(gp.Duration.quarter), [(6, 5, gp.NoteEffect())])
        _beat(m3, 0, gp.Duration(gp.Duration.quarter), [(6, 7, gp.NoteEffect())])
        path = _write_gp5(tmp_path / "endings.gp5", song)

        score = parse_tab(path)
        # pass 1: M1 + ending 1; pass 2: M1 + ending 2.
        assert score.measures() == [1, 2, 3, 4]
        frets = [event.fret for event in score.events]
        assert frets == [3, 5, 3, 7]
        assert score.events[1].start_ms == 2000.0
        assert score.events[3].start_ms == 6000.0


class TestGpifContainer:
    def _gpif_xml(self) -> str:
        """Three bars: [bar 0, bar 1] repeated twice, then bar 2 with tempo up."""
        return """<?xml version="1.0" encoding="UTF-8"?>
<GPIF version="1.0">
  <Parts>
    <Part Type="MasterTrack">
      <Element id="0">
        <Tempo>120 2</Tempo>
        <Automations>
          <Automation>
            <Type>Tempo</Type>
            <Bar>2</Bar>
            <Position>0</Position>
            <Linear/>
            <Value>160 2</Value>
          </Automation>
        </Automations>
      </Element>
    </Part>
    <Part Type="Tracks">
      <Element id="0">
        <Name>Rhythm Guitar</Name>
        <InstrumentSet><Type>electricGuitar</Type></InstrumentSet>
        <Staves><Staff>
          <Properties><Tuning><Pitches>40 45 50 55 59 64</Pitches></Tuning></Properties>
        </Staff></Staves>
      </Element>
    </Part>
    <Part Type="MasterBars">
      <Element id="0"><Time>4/4</Time><Bars>0</Bars><Repeat start="0" end="1" count="2"/></Element>
      <Element id="1"><Time>4/4</Time><Bars>1</Bars></Element>
      <Element id="2"><Time>4/4</Time><Bars>2</Bars></Element>
    </Part>
    <Part Type="Bars">
      <Element id="0"><Voices>0 -1 -1 -1</Voices></Element>
      <Element id="1"><Voices>1 -1 -1 -1</Voices></Element>
      <Element id="2"><Voices>2 -1 -1 -1</Voices></Element>
    </Part>
    <Part Type="Voices">
      <Element id="0"><Beats>0 1 2 3</Beats></Element>
      <Element id="1"><Beats>4 5</Beats></Element>
      <Element id="2"><Beats>6</Beats></Element>
    </Part>
    <Part Type="Beats">
      <Element id="0" Rhythm="0"><Notes>0</Notes></Element>
      <Element id="1" Rhythm="0"><Notes>1</Notes></Element>
      <Element id="2" Rhythm="0"><Notes>2</Notes></Element>
      <Element id="3" Rhythm="0"><Notes>3</Notes></Element>
      <Element id="4" Rhythm="1"><Notes>4</Notes></Element>
      <Element id="5" Rhythm="1"><Notes>5 6</Notes></Element>
      <Element id="6" Rhythm="1"><Notes>7</Notes></Element>
    </Part>
    <Part Type="Rhythms">
      <Element id="0"><NoteValue>8</NoteValue></Element>
      <Element id="1"><NoteValue>4</NoteValue></Element>
    </Part>
    <Part Type="Notes">
      <Element id="0">
        <Properties><String>0</String><Fret>3</Fret><Midi>43</Midi></Properties>
        <PalmMuted><Enable/></PalmMuted>
      </Element>
      <Element id="1">
        <Properties><String>0</String><Fret>3</Fret><Midi>43</Midi></Properties>
        <PalmMuted><Enable/></PalmMuted>
      </Element>
      <Element id="2">
        <Properties><String>0</String><Fret>3</Fret><Midi>43</Midi></Properties>
        <PalmMuted><Enable/></PalmMuted>
      </Element>
      <Element id="3">
        <Properties><String>0</String><Fret>3</Fret><Midi>43</Midi></Properties>
        <PalmMuted><Enable/></PalmMuted>
      </Element>
      <Element id="4">
        <Properties><String>0</String><Fret>3</Fret><Midi>43</Midi></Properties>
        <Bended><Enable/></Bended>
        <BendOriginValue><Float>0</Float></BendOriginValue>
        <BendDestinationValue><Float>100</Float></BendDestinationValue>
      </Element>
      <Element id="5">
        <Properties><String>5</String><Fret>0</Fret><Midi>64</Midi></Properties>
        <WideVibrato><Enable/></WideVibrato>
      </Element>
      <Element id="6">
        <Properties><String>4</String><Fret>12</Fret><Midi>71</Midi></Properties>
        <PalmMuted><Enable/></PalmMuted>
      </Element>
      <Element id="7">
        <Properties><String>0</String><Fret>8</Fret><Midi>48</Midi></Properties>
      </Element>
    </Part>
  </Parts>
</GPIF>
"""

    def _write_gpx(self, tmp_path: Path, name: str = "song.gpx") -> Path:
        path = tmp_path / name
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("Content/score.gpif", self._gpif_xml())
        return path

    def test_gpif_unrolls_repeats_with_timestamps(self, tmp_path: Path) -> None:
        score = parse_tab(self._write_gpx(tmp_path))
        assert score.title == ""
        assert score.default_bpm == 120.0
        assert score.tuning_midi == [40, 45, 50, 55, 59, 64]
        assert score.measures() == [1, 2, 3, 4, 5]
        grouped = _by_measure(score)
        assert len(grouped[1]) == 4
        assert len(grouped[2]) == 3
        assert [event.tick for event in grouped[1]] == [0, 480, 960, 1440]
        assert [event.start_ms for event in grouped[1]] == [0.0, 250.0, 500.0, 750.0]
        assert grouped[1][0].midi_note == 43
        assert grouped[1][0].is_palm_mute is True
        assert grouped[2][0].is_bend is True
        assert grouped[2][0].bend_semitones == 2.0
        assert grouped[2][0].start_ms == 2000.0
        assert grouped[2][1].midi_note == 64
        assert grouped[2][1].is_vibrato is True
        assert grouped[2][2].midi_note == 71
        assert grouped[2][1].chord_group_id == grouped[2][2].chord_group_id
        assert grouped[2][0].chord_group_id is None
        assert grouped[3][0].start_ms == 4000.0
        assert grouped[4][1].start_ms == 6500.0
        # Tempo automation raises BPM from bar 2 onward.
        assert grouped[5][0].start_ms == 8000.0
        assert grouped[5][0].bpm == 160.0
        assert grouped[5][0].duration_ms == pytest.approx(375.0)
        assert grouped[5][0].midi_note == 48

    def test_gpif_list_tracks(self, tmp_path: Path) -> None:
        tracks = list_tracks(self._write_gpx(tmp_path))
        assert tracks[0]["name"] == "Rhythm Guitar"
        assert tracks[0]["instrument"] == "electricGuitar"
        assert tracks[0]["tuning_midi"] == [40, 45, 50, 55, 59, 64]
        assert tracks[0]["measure_count"] == 3

    def test_gpif_without_score_entry_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "empty.gpx"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("Preferences.json", "{}")
        with pytest.raises(TabParseError, match="no Content/score.gpif"):
            parse_tab(path)


class TestTimelineInvariants:
    """Monotonicity and conversion checks across formats."""

    def _assert_monotonic(self, score: ReferenceScore) -> None:
        assert score.measures() == list(range(1, len(score.measures()) + 1))
        starts = [event.start_ms for event in score.events]
        assert starts == sorted(starts)
        for measure, events in _by_measure(score).items():
            ticks = [event.tick for event in events]
            assert ticks == sorted(ticks), f"measure {measure} ticks not ordered"
            assert ticks[0] >= 0
            for event in events:
                assert event.beat == pytest.approx(event.tick / PPQ)
                assert event.duration_ms >= 0.0
                assert event.start_ms + event.duration_ms >= event.start_ms

    def test_gp5_fixture_is_monotonic(self, riff_tab: Path) -> None:
        self._assert_monotonic(parse_tab(riff_tab))

    def test_beats_overflowing_the_declared_bar_length_stay_monotonic(
        self, tmp_path: Path
    ) -> None:
        """A 2/4 header filled with four quarter beats must not overlap the next bar."""
        headers = [
            gp.MeasureHeader(
                number=1, start=PPQ, timeSignature=gp.TimeSignature(2, gp.Duration(gp.Duration.quarter))
            ),
            gp.MeasureHeader(
                number=2, start=PPQ + 1920, timeSignature=gp.TimeSignature(4, gp.Duration(gp.Duration.quarter))
            ),
        ]
        song = _song(tempo=120, headers=headers)
        m1, m2 = song.tracks[0].measures
        for offset in (0, 960, 1920, 2880):
            _beat(m1, offset, gp.Duration(gp.Duration.quarter), [(6, 1, gp.NoteEffect())])
        _beat(m2, 0, gp.Duration(gp.Duration.quarter), [(6, 2, gp.NoteEffect())])
        score = parse_tab(_write_gp5(tmp_path / "overflow.gp5", song))

        self._assert_monotonic(score)
        assert [event.midi_note for event in score.events] == [41, 41, 41, 41, 42]
        assert [event.start_ms for event in score.events] == [0.0, 500.0, 1000.0, 1500.0, 2000.0]

    def test_chained_repeats_number_measures_strictly(self, tmp_path: Path) -> None:
        """Two consecutive repeat groups, one with alternate endings."""
        headers = [
            _four_four(PPQ, 1, isRepeatOpen=True),
            _four_four(PPQ + 3840, 2, repeatAlternative=0b01),
            _four_four(PPQ + 7680, 3, repeatClose=1, repeatAlternative=0b10),
            _four_four(PPQ + 11520, 4, isRepeatOpen=True),
            _four_four(PPQ + 15360, 5),
            _four_four(PPQ + 19200, 6, repeatClose=2),
        ]
        song = _song(tempo=120, headers=headers)
        for index, measure in enumerate(song.tracks[0].measures):
            _beat(measure, 0, gp.Duration(gp.Duration.quarter), [(6, index + 1, gp.NoteEffect())])
        score = parse_tab(_write_gp5(tmp_path / "chain.gp5", song))

        self._assert_monotonic(score)
        # Group 1 (2 plays with endings) then group 2 (repeatClose=2 -> 3 plays).
        assert [event.fret for event in score.events] == [
            1, 2, 1, 3, 4, 5, 6, 4, 5, 6, 4, 5, 6
        ]
        assert score.measures() == list(range(1, 14))
        assert [event.start_ms for event in score.events] == [
            index * 2000.0 for index in range(13)
        ]

    def test_repeat_open_without_close_still_emits_measures_once(self, tmp_path: Path) -> None:
        headers = [_four_four(PPQ, 1, isRepeatOpen=True), _four_four(PPQ + 3840, 2)]
        song = _song(tempo=120, headers=headers)
        for index, measure in enumerate(song.tracks[0].measures):
            _beat(measure, 0, gp.Duration(gp.Duration.quarter), [(6, index + 1, gp.NoteEffect())])
        score = parse_tab(_write_gp5(tmp_path / "unclosed.gp5", song))
        assert [event.fret for event in score.events] == [1, 2]
        assert [event.start_ms for event in score.events] == [0.0, 2000.0]

    def test_bend_units_map_50_to_one_semitone(self, tmp_path: Path) -> None:
        headers = [_four_four(PPQ, 1)]
        song = _song(tempo=120, headers=headers)
        bend = gp.BendEffect(
            gp.BendType.bend,
            50,
            [gp.BendPoint(0, 0, False), gp.BendPoint(gp.BendEffect.maxPosition, 50, False)],
        )
        _beat(
            song.tracks[0].measures[0],
            0,
            gp.Duration(gp.Duration.quarter),
            [(6, 3, gp.NoteEffect(bend=bend))],
        )
        event = parse_tab(_write_gp5(tmp_path / "half.gp5", song)).events[0]
        assert event.is_bend is True
        assert event.bend_semitones == 1.0

    @pytest.mark.parametrize("version", [3, 4])
    def test_gp3_and_gp4_paths_parse_with_repeats(self, tmp_path: Path, version: int) -> None:
        headers = [
            _four_four(PPQ, 1, isRepeatOpen=True),
            _four_four(PPQ + 3840, 2, repeatClose=1),
        ]
        song = _song(tempo=140, headers=headers)
        for index, measure in enumerate(song.tracks[0].measures):
            _beat(
                measure,
                0,
                gp.Duration(gp.Duration.quarter),
                [(6, index + 1, gp.NoteEffect(palmMute=True))],
            )
        buffer = io.BytesIO()
        gp.write(song, buffer, version=(version, 0, 0))
        path = tmp_path / f"riff.gp{version}"
        path.write_bytes(buffer.getvalue())

        score = parse_tab(path)
        assert score.default_bpm == 140.0
        assert [event.measure for event in score.events] == [1, 2, 3, 4]
        assert [event.midi_note for event in score.events] == [41, 42, 41, 42]
        assert [event.start_ms for event in score.events] == [
            0.0, pytest.approx(1714.2857), pytest.approx(3428.5714), pytest.approx(5142.8571)
        ]
        # GP3 stores no per-note palm mute flag (only GP4+ do), so the flag is
        # expected to survive for version 4 and be absent for version 3.
        assert all(event.is_palm_mute for event in score.events) is (version == 4)
        assert len(list_tracks(path)) == 1


class TestGpifMissingAndEmptyTags:
    """The GPIF reader must degrade instead of raising on sparse XML."""

    def _write(self, tmp_path: Path, xml: str) -> Path:
        path = tmp_path / "sparse.gpx"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("Content/score.gpif", xml)
        return path

    def test_empty_root_yields_empty_score(self, tmp_path: Path) -> None:
        score = parse_tab(self._write(tmp_path, "<?xml version='1.0'?><GPIF/>"))
        assert score.events == []
        assert score.measures() == []
        assert score.default_bpm == 120.0
        assert score.time_signature == "4/4"
        assert score.tuning_midi == [40, 45, 50, 55, 59, 64]

    def test_parts_without_elements(self, tmp_path: Path) -> None:
        score = parse_tab(
            self._write(
                tmp_path,
                "<?xml version='1.0'?><GPIF><Parts><Part Type='MasterBars'/><Part Type='Notes'/></Parts></GPIF>",
            )
        )
        assert score.events == []

    def test_bar_without_time_repeat_or_rhythm(self, tmp_path: Path) -> None:
        xml = (
            "<?xml version='1.0'?><GPIF><Parts>"
            "<Part Type='MasterBars'><Element id='0'><Bars>0</Bars></Element></Part>"
            "<Part Type='Bars'><Element id='0'><Voices>0 -1 -1 -1</Voices></Element></Part>"
            "<Part Type='Voices'><Element id='0'><Beats>0</Beats></Element></Part>"
            "<Part Type='Beats'><Element id='0'/></Part>"
            "<Part Type='Notes'><Element id='0'><Properties><String>0</String><Fret>3</Fret></Properties></Element></Part>"
            "</Parts></GPIF>"
        )
        score = parse_tab(self._write(tmp_path, xml))
        assert score.time_signature == "4/4"
        # A beat without a `<Notes>` reference is a rest, so nothing is emitted.
        assert score.events == []
        assert list_tracks(self._write(tmp_path, xml))[0]["measure_count"] == 1

    def test_note_without_pitch_properties_is_skipped(self, tmp_path: Path) -> None:
        xml = (
            "<?xml version='1.0'?><GPIF><Parts>"
            "<Part Type='MasterBars'><Element id='0'><Time>4/4</Time><Bars>0</Bars></Element></Part>"
            "<Part Type='Bars'><Element id='0'><Voices>0</Voices></Element></Part>"
            "<Part Type='Voices'><Element id='0'><Beats>0 1</Beats></Element></Part>"
            "<Part Type='Beats'>"
            "<Element id='0' Rhythm='0'><Notes>0</Notes></Element>"
            "<Element id='1' Rhythm='0'><Notes/></Element>"
            "</Part>"
            "<Part Type='Rhythms'><Element id='0'><NoteValue>8</NoteValue></Element></Part>"
            "<Part Type='Notes'><Element id='0'><Properties/></Element></Part>"
            "</Parts></GPIF>"
        )
        assert parse_tab(self._write(tmp_path, xml)).events == []

    def test_bend_marker_without_values_is_zero(self, tmp_path: Path) -> None:
        xml = (
            "<?xml version='1.0'?><GPIF><Parts>"
            "<Part Type='MasterBars'><Element id='0'><Time>4/4</Time><Bars>0</Bars></Element></Part>"
            "<Part Type='Bars'><Element id='0'><Voices>0</Voices></Element></Part>"
            "<Part Type='Voices'><Element id='0'><Beats>0</Beats></Element></Part>"
            "<Part Type='Beats'><Element id='0' Rhythm='0'><Notes>0</Notes></Element></Part>"
            "<Part Type='Rhythms'><Element id='0'><NoteValue>4</NoteValue></Element></Part>"
            "<Part Type='Notes'>"
            "<Element id='0'><Properties><String>0</String><Fret>3</Fret><Midi>43</Midi></Properties>"
            "<Bended><Enable/></Bended><BendOriginValue/><BendDestinationValue/>"
            "</Element></Part>"
            "</Parts></GPIF>"
        )
        event = parse_tab(self._write(tmp_path, xml)).events[0]
        assert event.bend_semitones == 0.0
        assert event.is_bend is False

    def test_repeat_element_without_attributes_does_not_loop(self, tmp_path: Path) -> None:
        xml = (
            "<?xml version='1.0'?><GPIF><Parts>"
            "<Part Type='MasterBars'>"
            "<Element id='0'><Time>4/4</Time><Bars>0</Bars><Repeat/></Element>"
            "<Element id='1'><Time>4/4</Time><Bars>1</Bars></Element>"
            "</Part>"
            "<Part Type='Bars'>"
            "<Element id='0'><Voices>0</Voices></Element>"
            "<Element id='1'><Voices>1</Voices></Element>"
            "</Part>"
            "<Part Type='Voices'>"
            "<Element id='0'><Beats>0</Beats></Element>"
            "<Element id='1'><Beats>1</Beats></Element>"
            "</Part>"
            "<Part Type='Beats'>"
            "<Element id='0' Rhythm='0'><Notes>0</Notes></Element>"
            "<Element id='1' Rhythm='0'><Notes>1</Notes></Element>"
            "</Part>"
            "<Part Type='Rhythms'><Element id='0'><NoteValue>4</NoteValue></Element></Part>"
            "<Part Type='Notes'>"
            "<Element id='0'><Properties><String>0</String><Fret>3</Fret></Properties></Element>"
            "<Element id='1'><Properties><String>1</String><Fret>5</Fret></Properties></Element>"
            "</Part>"
            "</Parts></GPIF>"
        )
        score = parse_tab(self._write(tmp_path, xml))
        assert score.measures() == [1, 2]
        assert [event.start_ms for event in score.events] == [0.0, 2000.0]

    def test_drum_track_is_reported_not_parsed_as_pitch(self, tmp_path: Path) -> None:
        xml = (
            "<?xml version='1.0'?><GPIF><Parts>"
            "<Part Type='Tracks'>"
            "<Element id='0'><Name>Drums</Name><GeneralMidi><Table>Percussion</Table><PrimaryChannel>9</PrimaryChannel></GeneralMidi>"
            "</Element></Part>"
            "</Parts></GPIF>"
        )
        tracks = list_tracks(self._write(tmp_path, xml))
        assert tracks[0]["is_percussion"] is True
        assert tracks[0]["instrument"] == "Percussion"


class TestSongsterrGpifLayout:
    """Regression test for real Guitar Pro 6 / Songsterr `Content/score.gpif`.

    Downloaded files (verified against `Black_Sabbath_-_Iron_Man.gp`) use a
    different XML shape than the older `<Parts><Part Type=…><Element>` layout:

    * every collection is a direct child of `<GPIF>` (`<Tracks>`,
      `<MasterBars>`, `<Bars>`, `<Voices>`, `<Beats>`, `<Rhythms>`, `<Notes>`)
      and items carry an `id` attribute (`<MasterBar>` has none);
    * references are `ref` attributes / id lists (`<Bar><Voices>1</Voices>`,
      `<Voice><Beats>2 3 4</Beats>`, `<Beat><Rhythm ref="0"/></Beat>`,
      `<Beat><Notes>5 6</Notes></Beat>`);
    * `<MasterBars>` lists **one bar id per track** (`<Bars>1 150 299 448 597`),
      so a track's measures live in the bar at its own index;
    * durations are written as names (`<NoteValue>Quarter</NoteValue>`) with
      attribute dots/tuplets (`<AugmentationDot count="1"/>`,
      `<PrimaryTuplet num="3" den="2"/>`);
    * note data is wrapped in `<Property name="…">` (`String`/`Fret`/`Midi`,
      `Bended` + `Float` bend points, `PalmMuted` with an empty `<Enable/>`),
      tuning and capo live on the **staff** properties, tempo changes only on
      `<MasterTrack><Automations>`, vibrato on the **beat**, and drum notes have
      no pitch/string properties at all.
    """

    XML = """<?xml version="1.0" encoding="UTF-8"?>
<GPIF version="1.0">
  <GPVersion>8.1.3</GPVersion>
  <GPRevision>13007</GPRevision>
  <Score>
    <Title>Iron Man</Title>
    <SubTitle></SubTitle>
    <Artist>Black Sabbath</Artist>
    <Album>Paranoid</Album>
  </Score>
  <MasterTrack>
    <Tracks></Tracks>
    <Automations>
      <Automation>
        <Type>Tempo</Type>
        <Linear>false</Linear>
        <Bar>0</Bar>
        <Position>0</Position>
        <Visible>true</Visible>
        <Value>80 2</Value>
      </Automation>
      <Automation>
        <Type>Tempo</Type>
        <Linear>false</Linear>
        <Bar>2</Bar>
        <Position>0</Position>
        <Visible>true</Visible>
        <Value>160 2</Value>
      </Automation>
    </Automations>
  </MasterTrack>
  <Tracks>
    <Track id="0">
      <Name>Bill Ward | Drums</Name>
      <InstrumentSet><Type>drumKit</Type><LineCount>5</LineCount></InstrumentSet>
      <Staves><Staff><Properties>
        <Property name="CapoFret"><Fret>0</Fret></Property>
        <Property name="FretCount"><Fret>24</Fret></Property>
      </Properties></Staff></Staves>
    </Track>
    <Track id="1">
      <Name>Tony Iommi | Rhythm Guitar</Name>
      <InstrumentSet><Type>electricGuitar</Type><LineCount>6</LineCount></InstrumentSet>
      <MidiConnection><Port>0</Port><PrimaryChannel>1</PrimaryChannel></MidiConnection>
      <Staves><Staff><Properties>
        <Property name="CapoFret"><Fret>0</Fret></Property>
        <Property name="FretCount"><Fret>24</Fret></Property>
        <Property name="Tuning">
          <Pitches>40 45 50 55 59 64</Pitches>
          <Label>Standard</Label>
          <LabelVisible>true</LabelVisible>
          <Flat></Flat>
          <Instrument>Guitar</Instrument>
        </Property>
      </Properties></Staff></Staves>
    </Track>
    <Track id="2">
      <Name>Geezer Butler | Bass</Name>
      <InstrumentSet><Type>electricBass</Type><LineCount>4</LineCount></InstrumentSet>
      <Staves><Staff><Properties>
        <Property name="Tuning">
          <Pitches>28 33 38 43</Pitches>
          <Label>Custom</Label>
          <Instrument>Bass</Instrument>
        </Property>
      </Properties></Staff></Staves>
    </Track>
  </Tracks>
  <MasterBars>
    <MasterBar>
      <Key><AccidentalCount>0</AccidentalCount><Mode>0</Mode><Sharps>0</Sharps></Key>
      <Time>4/4</Time>
      <Bars>1 2 3</Bars>
      <Section><Letter>A</Letter><Text>Intro</Text></Section>
    </MasterBar>
    <MasterBar>
      <Key><AccidentalCount>0</AccidentalCount><Mode>0</Mode><Sharps>0</Sharps></Key>
      <Time>4/4</Time>
      <Bars>4 5 6</Bars>
    </MasterBar>
    <MasterBar>
      <Key><AccidentalCount>0</AccidentalCount><Mode>0</Mode><Sharps>0</Sharps></Key>
      <Time>3/4</Time>
      <Bars>7 8 9</Bars>
    </MasterBar>
  </MasterBars>
  <Bars>
    <Bar id="1"><Voices>10</Voices><Clef>G2</Clef></Bar>
    <Bar id="2"><Voices>11</Voices><Clef>G2</Clef></Bar>
    <Bar id="3"><Voices>12</Voices><Clef>F4</Clef></Bar>
    <Bar id="4"><Voices>13</Voices><Clef>G2</Clef></Bar>
    <Bar id="5"><Voices>14</Voices><Clef>G2</Clef></Bar>
    <Bar id="6"><Voices>15</Voices><Clef>F4</Clef></Bar>
    <Bar id="7"><Voices>16</Voices><Clef>G2</Clef></Bar>
    <Bar id="8"><Voices>17</Voices><Clef>G2</Clef></Bar>
    <Bar id="9"><Voices>18</Voices><Clef>F4</Clef></Bar>
  </Bars>
  <Voices>
    <Voice id="10"><Beats>20</Beats></Voice>
    <Voice id="11"><Beats>30 31 32</Beats></Voice>
    <Voice id="12"><Beats>53</Beats></Voice>
    <Voice id="13"><Beats>21</Beats></Voice>
    <Voice id="14"><Beats>34</Beats></Voice>
    <Voice id="15"><Beats>54</Beats></Voice>
    <Voice id="16"><Beats>22</Beats></Voice>
    <Voice id="17"><Beats>36 37</Beats></Voice>
    <Voice id="18"><Beats>55</Beats></Voice>
  </Voices>
  <Beats>
    <Beat id="20"><Dynamic>F</Dynamic><Rhythm ref="0"/><Notes>40</Notes></Beat>
    <Beat id="21"><Dynamic>F</Dynamic><Rhythm ref="1"/><Notes>41</Notes></Beat>
    <Beat id="22"><Dynamic>F</Dynamic><Rhythm ref="0"/><Notes>42</Notes></Beat>
    <Beat id="30"><Dynamic>F</Dynamic><Rhythm ref="0"/><ConcertPitchStemOrientation>Undefined</ConcertPitchStemOrientation><Notes></Notes></Beat>
    <Beat id="31"><Dynamic>F</Dynamic><Rhythm ref="1"/><Notes>31 32</Notes></Beat>
    <Beat id="32"><Dynamic>F</Dynamic><Rhythm ref="2"/><Notes>33</Notes></Beat>
    <Beat id="34"><Dynamic>F</Dynamic><Rhythm ref="0"/><Notes>34</Notes></Beat>
    <Beat id="36"><Dynamic>F</Dynamic><Rhythm ref="2"/><Properties><Property name="VibratoWTremBar"><Strength>Wide</Strength></Property></Properties><Notes>37</Notes></Beat>
    <Beat id="37"><Dynamic>F</Dynamic><Rhythm ref="3"/><Notes>38</Notes></Beat>
    <Beat id="53"><Dynamic>F</Dynamic><Rhythm ref="0"/><Notes>50</Notes></Beat>
    <Beat id="54"><Dynamic>F</Dynamic><Rhythm ref="0"/><Notes>51</Notes></Beat>
    <Beat id="55"><Dynamic>F</Dynamic><Rhythm ref="0"/><Notes>52</Notes></Beat>
  </Beats>
  <Rhythms>
    <Rhythm id="0"><NoteValue>Quarter</NoteValue></Rhythm>
    <Rhythm id="1"><NoteValue>Eighth</NoteValue></Rhythm>
    <Rhythm id="2"><PrimaryTuplet num="3" den="2"/><NoteValue>Eighth</NoteValue></Rhythm>
    <Rhythm id="3"><AugmentationDot count="1"/><NoteValue>Quarter</NoteValue></Rhythm>
    <Rhythm id="4"><NoteValue>Half</NoteValue></Rhythm>
  </Rhythms>
  <Notes>
    <Note id="31">
      <Properties>
        <Property name="ConcertPitch"><Pitch><Step>E</Step><Accidental/><Octave>3</Octave></Pitch></Property>
        <Property name="TransposedPitch"><Pitch><Step>E</Step><Accidental/><Octave>3</Octave></Pitch></Property>
        <Property name="String"><String>0</String></Property>
        <Property name="Fret"><Fret>3</Fret></Property>
        <Property name="Midi"><Number>43</Number></Property>
      </Properties>
      <InstrumentArticulation>0</InstrumentArticulation>
    </Note>
    <Note id="32">
      <Properties>
        <Property name="ConcertPitch"><Pitch><Step>B</Step><Accidental/><Octave>4</Octave></Pitch></Property>
        <Property name="String"><String>4</String></Property>
        <Property name="Fret"><Fret>2</Fret></Property>
        <Property name="Midi"><Number>61</Number></Property>
      </Properties>
      <InstrumentArticulation>0</InstrumentArticulation>
    </Note>
    <Note id="33">
      <Properties>
        <Property name="String"><String>2</String></Property>
        <Property name="Fret"><Fret>0</Fret></Property>
        <Property name="Midi"><Number>50</Number></Property>
      </Properties>
      <InstrumentArticulation>0</InstrumentArticulation>
    </Note>
    <Note id="34">
      <Properties>
        <Property name="String"><String>0</String></Property>
        <Property name="Fret"><Fret>3</Fret></Property>
        <Property name="Midi"><Number>43</Number></Property>
        <Property name="PalmMuted"><Enable/></Property>
        <Property name="Bended"><Enable/></Property>
        <Property name="BendOriginValue"><Float>0</Float></Property>
        <Property name="BendMiddleValue"><Float>125</Float></Property>
        <Property name="BendDestinationValue"><Float>150</Float></Property>
      </Properties>
      <InstrumentArticulation>0</InstrumentArticulation>
    </Note>
    <Note id="50">
      <Properties>
        <Property name="String"><String>0</String></Property>
        <Property name="Fret"><Fret>2</Fret></Property>
        <Property name="Midi"><Number>30</Number></Property>
      </Properties>
      <InstrumentArticulation>0</InstrumentArticulation>
    </Note>
    <Note id="51">
      <Properties>
        <Property name="String"><String>3</String></Property>
        <Property name="Fret"><Fret>5</Fret></Property>
        <Property name="Midi"><Number>48</Number></Property>
      </Properties>
      <InstrumentArticulation>0</InstrumentArticulation>
    </Note>
    <Note id="37">
      <Properties>
        <Property name="String"><String>4</String></Property>
        <Property name="Fret"><Fret>2</Fret></Property>
        <Property name="Midi"><Number>61</Number></Property>
      </Properties>
      <InstrumentArticulation>0</InstrumentArticulation>
    </Note>
    <Note id="38">
      <Properties>
        <Property name="String"><String>1</String></Property>
        <Property name="Fret"><Fret>7</Fret></Property>
        <Property name="Midi"><Number>52</Number></Property>
        <Property name="Slide"><Enable/></Property>
      </Properties>
      <InstrumentArticulation>0</InstrumentArticulation>
    </Note>
    <Note id="52">
      <Properties>
        <Property name="String"><String>1</String></Property>
        <Property name="Fret"><Fret>3</Fret></Property>
        <Property name="Midi"><Number>36</Number></Property>
      </Properties>
      <InstrumentArticulation>0</InstrumentArticulation>
    </Note>
    <!-- Drum hit: no String/Fret/Midi, pitch is a placeholder (Songsterr). -->
    <Note id="40">
      <Properties>
        <Property name="ConcertPitch"><Pitch><Step>C</Step><Accidental/><Octave>-1</Octave></Pitch></Property>
      </Properties>
      <InstrumentArticulation>8</InstrumentArticulation>
    </Note>
    <Note id="41">
      <Properties>
        <Property name="ConcertPitch"><Pitch><Step>C</Step><Accidental/><Octave>-1</Octave></Pitch></Property>
      </Properties>
      <InstrumentArticulation>3</InstrumentArticulation>
    </Note>
    <Note id="42">
      <Properties>
        <Property name="ConcertPitch"><Pitch><Step>C</Step><Accidental/><Octave>-1</Octave></Pitch></Property>
      </Properties>
      <InstrumentArticulation>0</InstrumentArticulation>
    </Note>
  </Notes>
</GPIF>
"""

    def _write(self, tmp_path: Path, name: str = "iron_man.gp") -> Path:
        path = tmp_path / name
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("VERSION", "8.1.3")
            archive.writestr("Content/score.gpif", self.XML)
        return path

    def test_lists_every_track_with_real_measure_counts(self, tmp_path: Path) -> None:
        tracks = list_tracks(self._write(tmp_path))
        assert [track["index"] for track in tracks] == [0, 1, 2]
        assert tracks[0]["instrument"] == "drumKit"
        assert tracks[0]["is_percussion"] is True
        assert tracks[0]["tuning_midi"] == []
        assert tracks[1]["tuning_midi"] == [40, 45, 50, 55, 59, 64]
        assert tracks[2]["tuning_midi"] == [28, 33, 38, 43]
        # One bar per track per master bar: every track spans all three bars.
        assert [track["measure_count"] for track in tracks] == [3, 3, 3]

    def test_guitar_track_parses_named_rhythms_property_notes(self, tmp_path: Path) -> None:
        score = parse_tab(self._write(tmp_path), track_index=1)
        assert score.title == "Iron Man"
        assert score.artist == "Black Sabbath"
        # No `<Tempo>` element: the opening `<Automation>` value is the BPM.
        assert score.default_bpm == 80.0
        assert score.time_signature == "4/4"
        assert score.tuning_midi == [40, 45, 50, 55, 59, 64]

        grouped = _by_measure(score)
        assert sorted(grouped) == [1, 2, 3]
        # The rest beat occupies the first quarter of bar 1, so the notes that
        # follow keep their real offsets instead of collapsing to tick 0.
        assert [event.tick for event in grouped[1]] == [960, 960, 1440]
        assert [event.midi_note for event in grouped[1]] == [43, 61, 50]
        assert [event.string for event in grouped[1]] == [6, 2, 4]
        assert [event.fret for event in grouped[1]] == [3, 2, 0]
        assert grouped[1][0].chord_group_id == grouped[1][1].chord_group_id
        assert grouped[1][2].chord_group_id is None
        assert [event.start_ms for event in grouped[1]] == [
            pytest.approx(750.0), pytest.approx(750.0), pytest.approx(1125.0)
        ]
        assert [event.duration_ms for event in grouped[1]] == [
            pytest.approx(375.0), pytest.approx(375.0), pytest.approx(562.5)
        ]

        assert len(grouped[2]) == 1
        assert grouped[2][0].tick == 0
        assert grouped[2][0].start_ms == pytest.approx(3000.0)
        assert grouped[2][0].duration_ms == pytest.approx(750.0)
        assert grouped[2][0].is_palm_mute is True
        assert grouped[2][0].is_bend is True
        assert grouped[2][0].bend_semitones == pytest.approx(3.0)

        # Beat-level vibrato and dotted/tuplet durations, after the tempo change.
        assert len(grouped[3]) == 2
        assert grouped[3][0].is_vibrato is True
        assert grouped[3][0].bpm == 160.0
        assert grouped[3][0].start_ms == pytest.approx(6000.0)
        assert grouped[3][0].duration_ms == pytest.approx(281.25)  # triplet eighth @160
        assert grouped[3][1].tick == 720
        assert grouped[3][1].start_ms == pytest.approx(6281.25)
        assert grouped[3][1].duration_ms == pytest.approx(562.5)  # dotted quarter @160

        starts = [event.start_ms for event in score.events]
        assert starts == sorted(starts)

    def test_second_track_reads_its_own_bars(self, tmp_path: Path) -> None:
        bass = parse_tab(self._write(tmp_path), track_index=2)
        assert bass.tuning_midi == [28, 33, 38, 43]
        assert [(event.midi_note, event.string, event.fret) for event in bass.events] == [
            (30, 4, 2),
            (48, 1, 5),
            (36, 3, 3),
        ]
        assert bass.measures() == [1, 2, 3]
        assert all(event.chord_group_id is None for event in bass.events)

    def test_percussion_track_reads_no_pitch(self, tmp_path: Path) -> None:
        drums = parse_tab(self._write(tmp_path), track_index=0)
        assert drums.events == []
        assert drums.tuning_midi == []

    def test_real_downloaded_songsterr_file(self, tmp_path: Path) -> None:
        """Skip when the downloaded reference file is not present on this machine."""
        source = Path("/home/ben/Downloads/Black_Sabbath_-_Iron_Man.gp")
        if not source.is_file():
            pytest.skip("downloaded Songsterr reference file not available")

        tracks = list_tracks(source)
        assert len(tracks) == 5
        assert all(track["measure_count"] == 149 for track in tracks)
        assert [track["instrument"] for track in tracks] == [
            "drumKit",
            "electricGuitar",
            "electricGuitar",
            "electricBass",
            "saxophone",
        ]
        assert tracks[3]["tuning_midi"] == [28, 33, 38, 43]

        score = parse_tab(source, track_index=1)
        assert score.title == "Iron Man"
        assert score.artist == "Black Sabbath"
        assert score.default_bpm == 65.0
        assert len(score.events) > 1000
        # Empty intro/bridge bars carry no notes, so the emitted measure numbers
        # are sparse but strictly increasing and never exceed the file's bars.
        measures = score.measures()
        assert measures == sorted(set(measures))
        assert measures[0] >= 1
        assert measures[-1] <= 149
        starts = [event.start_ms for event in score.events]
        assert starts == sorted(starts)


class TestUnsupportedFormats:
    def test_unknown_suffix_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "tab.txt"
        path.write_text("e|---|")
        with pytest.raises(TabParseError, match="unsupported tab format"):
            parse_tab(path)
        with pytest.raises(TabParseError, match="unsupported tab format"):
            list_tracks(path)

    def test_truncated_binary_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "broken.gp5"
        path.write_bytes(b"GGTP/5.0.0\x00\x00")
        with pytest.raises(TabParseError, match="cannot read Guitar Pro file"):
            parse_tab(path)


class TestSectionNames:
    """v1.5: a section marker names a stretch of bars, not just the bar it sits on."""

    def test_gp5_marker_titles_propagate_forward(self, tmp_path: Path) -> None:
        headers = [
            _four_four(PPQ, 1, marker=gp.Marker(title="Main Riff")),
            _four_four(PPQ + 3840, 2),
            _four_four(PPQ + 7680, 3, marker=gp.Marker(title="Solo")),
            _four_four(PPQ + 11520, 4),
        ]
        song = _song(headers=headers)
        for measure, header in zip(song.tracks[0].measures, headers):
            _beat(measure, 0, gp.Duration(gp.Duration.quarter), [(6, 3, gp.NoteEffect())])
        score = parse_tab(_write_gp5(tmp_path / "sections.gp5", song))
        assert [event.section_name for event in score.events] == [
            "Main Riff",
            "Main Riff",
            "Solo",
            "Solo",
        ]

    def test_placeholder_marker_names_no_section(self, tmp_path: Path) -> None:
        """`Marker` defaults its title to "Section", which names nothing."""
        headers = [_four_four(PPQ, 1, marker=gp.Marker()), _four_four(PPQ + 3840, 2)]
        song = _song(headers=headers)
        for measure in song.tracks[0].measures:
            _beat(measure, 0, gp.Duration(gp.Duration.quarter), [(6, 3, gp.NoteEffect())])
        score = parse_tab(_write_gp5(tmp_path / "placeholder.gp5", song))
        assert [event.section_name for event in score.events] == [None, None]

    def test_gpif_section_text_propagates_until_a_new_marker(self, tmp_path: Path) -> None:
        xml = """<?xml version="1.0" encoding="UTF-8"?>
<GPIF version="1.0">
  <Score><Title>Sectioned</Title><Artist>Tester</Artist></Score>
  <MasterTrack><Automations><Automation><Type>Tempo</Type><Bar>0</Bar><Position>0</Position><Value>120 2</Value></Automation></Automations></MasterTrack>
  <Tracks>
    <Track id="0"><Name>Guitar</Name><InstrumentSet><Type>electricGuitar</Type></InstrumentSet></Track>
  </Tracks>
  <MasterBars>
    <MasterBar><Time>4/4</Time><Bars>1</Bars><Section><Letter>A</Letter><Text>Intro</Text></Section></MasterBar>
    <MasterBar><Time>4/4</Time><Bars>2</Bars></MasterBar>
    <MasterBar><Time>4/4</Time><Bars>3</Bars><Section><Letter>B</Letter><Text>Main Riff</Text></Section></MasterBar>
  </MasterBars>
  <Bars><Bar id="1"><Voices>1</Voices></Bar><Bar id="2"><Voices>2</Voices></Bar><Bar id="3"><Voices>3</Voices></Bar></Bars>
  <Voices>
    <Voice id="1"><Beats>1</Beats></Voice>
    <Voice id="2"><Beats>2</Beats></Voice>
    <Voice id="3"><Beats>3</Beats></Voice>
  </Voices>
  <Beats>
    <Beat id="1"><Rhythm ref="0"/><Notes>1</Notes></Beat>
    <Beat id="2"><Rhythm ref="0"/><Notes>2</Notes></Beat>
    <Beat id="3"><Rhythm ref="0"/><Notes>3</Notes></Beat>
  </Beats>
  <Rhythms><Rhythm id="0"><NoteValue>Quarter</NoteValue></Rhythm></Rhythms>
  <Notes>
    <Note id="1"><Properties><Property name="String"><String>0</String></Property><Property name="Fret"><Fret>3</Fret></Property><Property name="Midi"><Number>43</Number></Property></Properties></Note>
    <Note id="2"><Properties><Property name="String"><String>1</String></Property><Property name="Fret"><Fret>0</Fret></Property><Property name="Midi"><Number>45</Number></Property></Properties></Note>
    <Note id="3"><Properties><Property name="String"><String>2</String></Property><Property name="Fret"><Fret>1</Fret></Property><Property name="Midi"><Number>51</Number></Property></Properties></Note>
  </Notes>
</GPIF>
"""
        path = tmp_path / "sections.gp"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("Content/score.gpif", xml)
        score = parse_tab(path)
        assert [event.section_name for event in score.events] == [
            "Intro",
            "Intro",
            "Main Riff",
        ]

    def test_section_survives_repeat_unrolling(self, tmp_path: Path) -> None:
        """A repeated bar keeps its section name on every pass, with new measure numbers."""
        headers = [
            _four_four(PPQ, 1, isRepeatOpen=True, marker=gp.Marker(title="Verse")),
            _four_four(PPQ + 3840, 2, repeatClose=1),
            _four_four(PPQ + 7680, 3, marker=gp.Marker(title="Chorus")),
        ]
        song = _song(headers=headers)
        for measure in song.tracks[0].measures:
            _beat(measure, 0, gp.Duration(gp.Duration.quarter), [(6, 3, gp.NoteEffect())])
        score = parse_tab(_write_gp5(tmp_path / "repeat_sections.gp5", song))
        assert [(event.measure, event.section_name) for event in score.events] == [
            (1, "Verse"),
            (2, "Verse"),
            (3, "Verse"),
            (4, "Verse"),
            (5, "Chorus"),
        ]

    def test_songsterr_section_reaches_every_note_of_the_score(self, tmp_path: Path) -> None:
        """The real Songsterr layout marks only its opening bar; later bars inherit it."""
        fixture = TestSongsterrGpifLayout()
        score = parse_tab(fixture._write(tmp_path), track_index=1)
        assert score.events
        assert {event.section_name for event in score.events} == {"Intro"}
