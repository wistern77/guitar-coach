"""Tab reader for Guitar Pro files: `.gp3`/`.gp4`/`.gp5` (binary) and `.gp`/`.gpx` (GPIF XML).

The parser normalises every format into the same intermediate model and then
produces a flat, causally ordered list of :class:`core.schemas.ReferenceNote`.

Key behaviours:

* **Repeat unrolling.** ``RepeatOpen`` / ``RepeatClose`` / ``AlternateEndings``
  are flattened into a linear measure sequence *before* 1-indexed ``measure``
  numbers, ``tick`` and ``start_ms`` are computed, so downstream stages never
  have to reason about loops.
* **Tempo automation.** Guitar Pro stores tempo changes on beats (GP3-5 mix
  table) and on the master track (GPIF ``Automation``). They are collected as
  ``(linear_tick, bpm)`` events and applied piecewise, so ``start_ms``,
  ``duration_ms`` and ``bpm`` reflect the tempo actually in force at that tick.
* **Metal techniques.** Palm mute, bend (max curve value, converted with
  ``semitones = gp_value / 50`` where 50 GP units = 1 semitone and 100 = 2)
  and vibrato are extracted per note.
* **Chord groups.** Notes sounding at the same linear measure/tick share a
  ``chord_group_id``.
* **Section names.** ``<MasterBar><Section><Text>`` (Songsterr / GP6+) and GP5's
  ``MeasureHeader.marker.title`` are read during unrolling and propagated forward
  onto each ``ReferenceNote.section_name`` until a new marker appears, so coaching
  can say "Main Riff — Bar 10" instead of a bare bar number.

Assumptions (documented, not guessed silently):

* The PyPI distribution is named ``pyguitarpro`` but imports as ``guitarpro``;
  it only reads GP3/GP4/GP5 binary files, so GPIF containers are parsed here.
* ``MeasureHeader.repeatClose`` as stored by ``guitarpro`` is the number of
  *extra* plays after the first pass, i.e. ``total_plays = repeatClose + 1``
  (the writer round-trips it as ``repeatClose + 1`` in the raw byte).
* GPIF (``Content/score.gpif``) is not an official public schema; element
  lookups are tolerant of both the ``<Part><Element>value</Element></Part>``
  shape and ``name``/``value`` attribute shapes. Nested repeats are flattened
  outermost-first; a repeat group spans ``open .. close`` inclusive.
"""

from __future__ import annotations

import bisect
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import guitarpro as gp

from core.schemas import ReferenceNote, ReferenceScore

#: Guitar Pro / MIDI standard resolution: pulses per quarter note.
PPQ: int = 960

#: Guitar Pro bend units are hundredths of a whole tone: 50 units = 1 semitone.
GP_BEND_UNITS_PER_SEMITONE: float = 50.0

#: GPIF collections: container tag -> item tag. Real Guitar Pro 6+/Songsterr
#: exports index every playable element by an ``id`` attribute inside these
#: containers and reference each other with ``ref`` attributes / id lists.
_GPIF_COLLECTIONS: dict[str, str] = {
    "Tracks": "Track",
    "MasterBars": "MasterBar",
    "Bars": "Bar",
    "Voices": "Voice",
    "Beats": "Beat",
    "Rhythms": "Rhythm",
    "Notes": "Note",
}

#: GPIF ``<NoteValue>`` names, as written by Guitar Pro 6+ (``Whole``..``256th``).
_GPIF_NOTE_NAME_TICKS: dict[str, float] = {
    "whole": PPQ * 4,
    "half": PPQ * 2,
    "quarter": PPQ,
    "fourth": PPQ,
    "eighth": PPQ / 2,
    "8th": PPQ / 2,
    "16th": PPQ / 4,
    "32nd": PPQ / 8,
    "64th": PPQ / 16,
    "128th": PPQ / 32,
    "256th": PPQ / 64,
}

_BINARY_SUFFIXES: frozenset[str] = frozenset({".gp3", ".gp4", ".gp5"})
_GPIF_SUFFIXES: frozenset[str] = frozenset({".gp", ".gpx"})

# GPIF rhythm names -> denominator in quarter-note fractions (NoteValue 1..256).
_GPIF_NOTE_VALUE_TICKS: dict[int, float] = {
    value: PPQ * 4 / value for value in (1, 2, 4, 8, 16, 32, 64, 128, 256)
}

# GPIF tempo automation unit codes: 1 eighth, 2 quarter, 3 dotted quarter,
# 4 half, 5 dotted half. Only used to place automation points inside a bar.
_GPIF_AUTOMATION_UNIT_TICKS: dict[int, float] = {
    1: PPQ / 2,
    2: PPQ,
    3: PPQ * 1.5,
    4: PPQ * 2,
    5: PPQ * 3,
}


class TabParseError(ValueError):
    """Raised when a tab file cannot be read or has an unsupported format."""


# ---------------------------------------------------------------------------
# Intermediate model (internal only; the public contract is core.schemas)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _TabNote:
    """One fretted note before timing is resolved."""

    midi: int
    string: int
    fret: int
    is_palm_mute: bool
    is_bend: bool
    bend_semitones: float
    is_vibrato: bool


@dataclass(frozen=True)
class _TabBeat:
    """A beat within a measure: offset from measure start, in ticks."""

    tick_offset: float
    duration_ticks: float
    notes: tuple[_TabNote, ...]
    tempo_change: float | None = None


@dataclass(frozen=True)
class _TabMeasure:
    """A measure as stored in the file, before repeat unrolling."""

    number: int
    ticks: float
    time_signature: str
    is_repeat_open: bool
    is_repeat_close: bool
    repeat_plays: int
    alternate_endings: tuple[int, ...]
    beats: tuple[_TabBeat, ...]
    #: Section marker text on this bar (`None` when the bar names no section).
    section_name: str | None = None


@dataclass(frozen=True)
class _TabTrack:
    index: int
    name: str
    tuning_midi: tuple[int, ...]  # lowest string first
    measure_count: int
    is_percussion: bool
    instrument: str


# ---------------------------------------------------------------------------
# Tempo map
# ---------------------------------------------------------------------------


class _TempoMap:
    """Piecewise tick -> ms conversion honouring mid-song BPM changes.

    ``start_ms`` is derived by integrating over tempo segments, so a tempo
    change at tick *t* affects every event from *t* onward and durations of
    notes that straddle the change are split at the correct boundary.
    """

    def __init__(self, default_bpm: float, changes: Iterable[tuple[float, float]]) -> None:
        if default_bpm <= 0:
            raise TabParseError(f"invalid default tempo {default_bpm}")
        self.default_bpm = default_bpm
        ticks: list[float] = [0.0]
        bpms: list[float] = [default_bpm]
        for tick, bpm in sorted(changes):
            if bpm <= 0:
                continue
            if tick <= ticks[-1]:
                # A change at or before the current segment start still wins.
                bpms[-1] = bpm
                continue
            ticks.append(float(tick))
            bpms.append(bpm)
        self._ticks = ticks
        self._bpms = bpms
        self._ms: list[float] = [0.0]
        for i in range(1, len(ticks)):
            self._ms.append(self._ms[-1] + self._ticks_to_ms(ticks[i] - ticks[i - 1], bpms[i - 1]))

    @staticmethod
    def _ticks_to_ms(ticks: float, bpm: float) -> float:
        # ticks / PPQ quarter notes * (60_000 ms per minute / bpm)
        return ticks / PPQ * 60_000.0 / bpm

    def bpm_at(self, tick: float) -> float:
        """Tempo in force at ``tick`` (a change exactly at ``tick`` applies)."""
        i = bisect.bisect_right(self._ticks, tick) - 1
        return self._bpms[max(i, 0)]

    def ms_at(self, tick: float) -> float:
        """Wall-clock offset of ``tick`` from the start of the song."""
        if tick <= 0:
            return 0.0
        i = bisect.bisect_right(self._ticks, tick) - 1
        i = max(i, 0)
        return self._ms[i] + self._ticks_to_ms(tick - self._ticks[i], self._bpms[i])


# ---------------------------------------------------------------------------
# Repeat unrolling
# ---------------------------------------------------------------------------


def _unroll_repeats(measures: list[_TabMeasure]) -> list[tuple[_TabMeasure, int]]:
    """Flatten repeats and alternate endings into a linear play sequence.

    Returns ``(measure, pass_number)`` pairs in playback order. Measures with
    alternate endings only play on their own pass; when the repeat runs more
    times than there are numbered endings, the highest-numbered ending repeats
    for the remaining passes (Guitar Pro's behaviour for extra repeats).
    """
    plan: list[tuple[_TabMeasure, int]] = []
    open_index: int | None = None
    index = 0

    while index < len(measures):
        measure = measures[index]
        if measure.is_repeat_open:
            open_index = index

        if measure.is_repeat_close and open_index is not None:
            region = measures[open_index : index + 1]
            plays = max(measure.repeat_plays, 1)
            endings = sorted({ending for item in region for ending in item.alternate_endings})
            highest = endings[-1] if endings else 0

            for play in range(1, plays + 1):
                for item in region:
                    if not item.alternate_endings:
                        plan.append((item, play))
                    elif play in item.alternate_endings:
                        plan.append((item, play))
                    elif play > highest and max(item.alternate_endings) == highest:
                        plan.append((item, play))
            open_index = None
            index += 1
            continue

        # Measures inside an unresolved repeat group are deferred until the
        # closing measure defines the region.
        if open_index is None:
            plan.append((measure, 1))
        index += 1

    if open_index is not None:  # repeat opened but never closed
        for measure in measures[open_index:]:
            plan.append((measure, 1))

    return plan


# ---------------------------------------------------------------------------
# Binary GP3/GP4/GP5 reader
# ---------------------------------------------------------------------------


def _read_binary_song(tab_path: Path) -> gp.Song:
    with tab_path.open("rb") as stream:
        try:
            return gp.parse(stream)
        except Exception as exc:  # guitarpro raises GPException on truncated files
            raise TabParseError(f"cannot read Guitar Pro file {tab_path.name}: {exc}") from exc


def _bend_semitones(bend: gp.BendEffect | None) -> float:
    """Convert Guitar Pro bend units to semitones, taking the curve maximum."""
    if bend is None or bend.type is gp.BendType.none:
        return 0.0
    values = [bend.value]
    values.extend(point.value for point in bend.points)
    return max(max(values), 0) / GP_BEND_UNITS_PER_SEMITONE


def _guitar_tuning(track: gp.Track) -> tuple[int, ...]:
    """Open-string MIDI pitches, lowest string first."""
    return tuple(sorted(string.value for string in track.strings))


def _binary_track(song: gp.Song, track: gp.Track) -> _TabTrack:
    return _TabTrack(
        index=track.number - 1,
        name=track.name or f"Track {track.number}",
        tuning_midi=_guitar_tuning(track),
        measure_count=len(track.measures),
        is_percussion=track.isPercussionTrack,
        instrument=f"GM {track.channel.instrument}",
    )


def _binary_measure(header: gp.MeasureHeader, measure: gp.Measure) -> _TabMeasure:
    beats: list[_TabBeat] = []
    for voice in measure.voices:
        for beat in voice.beats:
            tab_notes = _binary_beat_notes(beat)
            if not tab_notes and beat.effect.mixTableChange is None:
                continue
            tempo = (
                float(beat.effect.mixTableChange.tempo.value)
                if beat.effect.mixTableChange is not None and beat.effect.mixTableChange.tempo is not None
                else None
            )
            ticks = float(beat.duration.time)
            beats.append(
                _TabBeat(
                    tick_offset=float(beat.startInMeasure),
                    duration_ticks=ticks,
                    notes=tab_notes,
                    tempo_change=tempo,
                )
            )
    beats.sort(key=lambda item: item.tick_offset)

    # A bar must be at least as long as its content: files whose beats overflow
    # the declared time signature (or whose voice 1 is longer than voice 0)
    # would otherwise make the next measure start before this one ends.
    content_ticks = max(
        (beat.tick_offset + beat.duration_ticks for beat in beats),
        default=0.0,
    )

    repeat_close = header.repeatClose
    return _TabMeasure(
        number=header.number,
        ticks=max(float(header.length), content_ticks),
        time_signature=f"{header.timeSignature.numerator}/{header.timeSignature.denominator.value}",
        is_repeat_open=header.isRepeatOpen,
        is_repeat_close=repeat_close > 0,
        repeat_plays=repeat_close + 1,
        alternate_endings=_ending_flags(header.repeatAlternative),
        beats=tuple(beats),
        section_name=_binary_section(header),
    )


def _binary_section(header: gp.MeasureHeader) -> str | None:
    """Marker text of a binary (GP3-5) measure header.

    `Marker.title` defaults to the placeholder string ``"Section"``, which names
    nothing, so it is treated as absent rather than propagated as a section.
    """
    marker = header.marker
    if marker is None:
        return None
    title = (marker.title or "").strip()
    if not title or title.lower() in {"section", "marker"}:
        return None
    return title


def _binary_beat_notes(beat: gp.Beat) -> tuple[_TabNote, ...]:
    notes: list[_TabNote] = []
    beat_vibrato = beat.effect.vibrato
    for note in beat.notes:
        if note.type in (gp.NoteType.rest, gp.NoteType.dead):
            continue
        midi = note.realValue
        if not 28 <= midi <= 121:
            continue
        bend_semitones = _bend_semitones(note.effect.bend)
        notes.append(
            _TabNote(
                midi=midi,
                string=note.string,
                fret=note.value,
                is_palm_mute=note.effect.palmMute,
                is_bend=bend_semitones > 0,
                bend_semitones=bend_semitones,
                is_vibrato=note.effect.vibrato or beat_vibrato,
            )
        )
    return tuple(notes)


def _ending_flags(mask: int) -> tuple[int, ...]:
    """Decode Guitar Pro's alternate-ending bitmask (bit 0 = ending 1)."""
    return tuple(bit + 1 for bit in range(8) if mask & (1 << bit))


# ---------------------------------------------------------------------------
# GPIF (.gp / .gpx) XML reader
# ---------------------------------------------------------------------------


def _read_gpif(tab_path: Path) -> ET.Element:
    """Extract ``Content/score.gpif`` from the container and parse it."""
    try:
        with zipfile.ZipFile(tab_path) as archive:
            candidates = [
                name
                for name in archive.namelist()
                if name.replace("\\", "/").lower().endswith("score.gpif")
            ]
            if not candidates:
                raise TabParseError(f"{tab_path.name} has no Content/score.gpif entry")
            raw = archive.read(sorted(candidates)[0])
    except zipfile.BadZipFile as exc:
        raise TabParseError(
            f"{tab_path.name} is not a readable container archive; Guitar Pro 6 BCFZ/BCFS "
            "containers are not supported by this stage"
        ) from exc
    try:
        return ET.fromstring(raw.decode("utf-8"))
    except (UnicodeDecodeError, ET.ParseError) as exc:
        raise TabParseError(f"cannot parse score.gpif in {tab_path.name}: {exc}") from exc


def _parts(root: ET.Element) -> dict[str, dict[str, ET.Element]]:
    """Index the element collections of a GPIF score by kind and id.

    Two shapes are supported:

    * Guitar Pro 6+ / Songsterr: ``<Tracks><Track id="0">…</Track></Tracks>``,
      ``<MasterBars><MasterBar>…</MasterBar></MasterBars>`` (items directly
      under the container; items without an ``id`` get a positional one).
    * Older ``<Parts><Part Type="Tracks"><Element id="0">…</Element></Part>``.
    """
    parts: dict[str, dict[str, ET.Element]] = {}
    for part in root.findall(".//Part"):
        kind = part.get("Type") or part.get("name") or ""
        elements: dict[str, ET.Element] = {}
        for element in part.findall("Element"):
            element_id = element.get("id") or element.get("Id")
            if element_id is None:
                element_id = str(len(elements))
            elements[element_id] = element
        if elements:
            parts.setdefault(kind, {}).update(elements)

    for kind, item_tag in _GPIF_COLLECTIONS.items():
        elements: dict[str, ET.Element] = {}
        for container in root.findall(kind):
            for item in container:
                if item.tag != item_tag:
                    continue
                element_id = item.get("id") or item.get("Id")
                if element_id is None:
                    element_id = str(len(elements))
                elements[element_id] = item
        if elements:
            parts.setdefault(kind, {}).update(elements)
    return parts


def _named_property(element: ET.Element | None, name: str) -> ET.Element | None:
    """Find ``<Property name="X">`` on an element (own properties, then subtree)."""
    if element is None:
        return None
    containers = [element.find("Properties"), element]
    for container in containers:
        if container is None:
            continue
        for prop in container.findall("Property"):
            if prop.get("name") == name or prop.get("Name") == name:
                return prop
    for prop in element.iter("Property"):
        if prop.get("name") == name or prop.get("Name") == name:
            return prop
    return None


def _reference(element: ET.Element | None, name: str) -> str | None:
    """Resolve a referenced id: ``<Rhythm ref="0"/>`` or ``Rhythm="0"``."""
    if element is None:
        return None
    child = element.find(name)
    if child is not None:
        for key in ("ref", "id", "Ref", "Id"):
            value = child.get(key)
            if value:
                return value
        text = (child.text or "").strip()
        if text:
            return text.split()[0]
    for key in (name, "ref"):
        value = element.get(key)
        if value:
            return value.split()[0]
    return None


def _child_text(element: ET.Element | None, name: str) -> str | None:
    if element is None:
        return None
    child = element.find(name)
    if child is None:
        return None
    text = (child.text or "").strip()
    return text or None


def _prop(element: ET.Element | None, name: str, default: Any = None) -> Any:
    """Read a GPIF property, tolerating element-text and attribute shapes.

    Accepts ``<Fret>3</Fret>``, ``<Fret value="3"/>``,
    ``<Property name="Fret" value="3"/>`` and the Guitar Pro 6+ shape
    ``<Property name="Fret"><Fret>3</Fret></Property>`` (value nested in a
    ``<Fret>``/``<Number>``/``<Float>`` child).
    """
    if element is None:
        return default
    for container in (element.find("Properties"), element):
        if container is None:
            continue
        child = container.find(name)
        if child is not None:
            text = (child.text or "").strip()
            if text:
                return text
            for value_child in child:
                nested = (value_child.text or "").strip()
                if nested:
                    return nested
                if value_child.get("value") is not None:
                    return value_child.get("value")
            if child.get("value") is not None:
                return child.get("value")
        if container.get(name) is not None:
            return container.get(name)
        if container.get("name") == name and container.get("value") is not None:
            return container.get("value")

    prop = _named_property(element, name)
    if prop is not None:
        text = (prop.text or "").strip()
        if text:
            return text
        for value_child in prop:
            nested = (value_child.text or "").strip()
            if nested:
                return nested
            if value_child.get("value") is not None:
                return value_child.get("value")
        if prop.get("value") is not None:
            return prop.get("value")
    return default


def _as_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        return float(str(value).split()[0])
    except (ValueError, IndexError):
        return default


def _as_int(value: Any, default: int = 0) -> int:
    return int(_as_float(value, float(default)))


def _id_list(element: ET.Element | None, name: str) -> list[str]:
    """Parse a whitespace-separated list of referenced element ids (`-1` = unused)."""
    text = _child_text(element, name)
    if not text:
        return []
    return [token for token in text.split() if token and token != "-1"]


def _gpif_rhythm_ticks(rhythm: ET.Element | None) -> float:
    """Duration of a GPIF rhythm in PPQ ticks.

    Guitar Pro 6+ writes ``<NoteValue>Quarter</NoteValue>`` (a name); older
    exports write a denominator number (``1``=whole … ``256``). Dots come from
    ``<AugmentationDot count="1"/>`` and triplets from
    ``<PrimaryTuplet num="3" den="2"/>``.
    """
    if rhythm is None:
        return float(PPQ)
    raw = _prop(rhythm, "NoteValue", None)
    ticks: float | None = None
    if raw is not None:
        token = str(raw).split()[0]
        if token.isdigit():
            ticks = _GPIF_NOTE_VALUE_TICKS.get(int(token))
        else:
            ticks = _GPIF_NOTE_NAME_TICKS.get(token.lower())
    if ticks is None:
        ticks = float(PPQ)

    dot_element = rhythm.find("AugmentationDot")
    dots = _as_int(_prop(rhythm, "AugmentationDot", 0), 0)
    if dot_element is not None:
        dots = _as_int(dot_element.get("count") or dots, dots)
    ticks *= 1.0 + 0.5 * dots

    tuplet_element = rhythm.find("PrimaryTuplet")
    ratio: tuple[str, str] | None = None
    if tuplet_element is not None:
        num = tuplet_element.get("num")
        den = tuplet_element.get("den")
        if num and den:
            ratio = (num, den)
    if ratio is None:
        tuplet_text = _child_text(rhythm, "PrimaryTuplet")
        if tuplet_text:
            parts = tuplet_text.split()
            if len(parts) >= 2:
                ratio = (parts[0], parts[1])
    if ratio is not None and _as_float(ratio[1], 1.0) > 0:
        ticks *= _as_float(ratio[0], 1.0) / _as_float(ratio[1], 1.0)
    return ticks


def _gpif_track_tuning(track: ET.Element, percussion: bool = False) -> tuple[int, ...]:
    """Open-string MIDI pitches, lowest string first.

    Guitar Pro 6+ stores the tuning on the staff as
    ``<Staff><Properties><Property name="Tuning"><Pitches>40 45 …</Pitches>``.
    Percussion instruments have no strings, so they report an empty tuning.
    """
    pitches: list[int] = []
    candidates = [
        track.find("Tuning"),
        _named_property(track, "Tuning"),
        track.find("./Staves/Staff/Tuning"),
    ]
    for candidate in candidates:
        if candidate is None:
            continue
        pitches = [_as_int(token) for token in _id_list(candidate, "Pitches")]
        if pitches:
            break
    if not pitches:
        for staff in track.findall("./Staves/Staff"):
            properties = staff.find("Properties")
            container = properties if properties is not None else staff
            staff_pitches = _id_list(container, "Pitches")
            if staff_pitches:
                pitches = [_as_int(token) for token in staff_pitches]
                break
    if not pitches and not percussion:
        pitches = [40, 45, 50, 55, 59, 64]  # default Guitar Pro tuning, lowest first
    return tuple(pitches)


def _gpif_is_enabled(element: ET.Element, name: str) -> bool:
    marker = element.find(name)
    if marker is None:
        marker = _named_property(element, name)
    if marker is None:
        return False
    text = (marker.text or "").strip()
    if text and text.lower() in {"false", "0", "off", "none"}:
        return False
    enable = marker.find("Enable")
    if enable is not None:
        enable_text = (enable.text or "").strip()
        return not (enable_text and enable_text.lower() in {"false", "0", "off"})
    return True


def _gpif_bend_semitones(note: ET.Element) -> float:
    if not _gpif_is_enabled(note, "Bended"):
        return 0.0
    values = [
        _as_float(_prop(note, name, 0.0))
        for name in ("BendOriginValue", "BendMiddleValue", "BendDestinationValue")
    ]
    return max(value for value in values if value >= 0) / GP_BEND_UNITS_PER_SEMITONE


def _gpif_notes(
    note_ids: list[str],
    notes: dict[str, ET.Element],
    tuning: tuple[int, ...],
    capo: int = 0,
    beat: ET.Element | None = None,
) -> tuple[_TabNote, ...]:
    out: list[_TabNote] = []
    # Guitar Pro 6+ marks tremolo/vibrato on the beat, not on each note.
    beat_vibrato = beat is not None and (
        _gpif_is_enabled(beat, "VibratoWTremBar") or _gpif_is_enabled(beat, "Vibrato")
    )
    for note_id in note_ids:
        element = notes.get(note_id)
        if element is None:
            continue
        string_index = _as_int(_prop(element, "String", None), -1)
        fret = _as_int(_prop(element, "Fret", 0), 0) + capo
        midi = _as_int(_prop(element, "Midi", None), -1)
        if midi < 0 and 0 <= string_index < len(tuning):
            midi = tuning[string_index] + fret
        if midi < 28 or midi > 121:
            continue
        # GPIF numbers strings from the lowest; ReferenceNote uses 1 = highest.
        string_number = len(tuning) - string_index if 0 <= string_index < len(tuning) else 1
        bend_semitones = _gpif_bend_semitones(element)
        out.append(
            _TabNote(
                midi=midi,
                string=string_number,
                fret=fret,
                is_palm_mute=_gpif_is_enabled(element, "PalmMuted"),
                is_bend=bend_semitones > 0,
                bend_semitones=bend_semitones,
                is_vibrato=(
                    beat_vibrato
                    or _gpif_is_enabled(element, "WideVibrato")
                    or _gpif_is_enabled(element, "Vibrato")
                ),
            )
        )
    return tuple(out)


def _gpif_song(
    root: ET.Element, track_index: int = 0
) -> tuple[str, str, float, list[_TabTrack], list[_TabMeasure], list[tuple[int, float, float]]]:
    """Read a GPIF score; note pitches use the selected track's tuning/capo."""
    parts = _parts(root)
    # `<Part Type="MasterTrack"><Element>…` — the playable data lives on the
    # element, not on the part wrapper. Guitar Pro 6+ writes a plain
    # `<MasterTrack>` element as a direct child of `<GPIF>`.
    master_track = next(iter(parts.get("MasterTrack", {}).values()), None)
    if master_track is None:
        wrapper = root.find("MasterTrack")
        if wrapper is None:
            wrapper = root.find(".//MasterTrack")
        if wrapper is not None:
            master_track = wrapper.find("Element") if wrapper.find("Element") is not None else wrapper

    score = root.find("Score")
    title = (
        _child_text(score, "Title")
        or _child_text(root, "Title")
        or _child_text(root.find(".//Common"), "Title")
        or ""
    )
    artist = (
        _child_text(score, "Artist")
        or _child_text(root, "Artist")
        or _child_text(root.find(".//Common"), "Artist")
        or ""
    )

    master_track_tempo = _as_float(_child_text(master_track, "Tempo"), 0.0) if master_track is not None else 0.0
    default_bpm = master_track_tempo or _as_float(_prop(score, "Tempo", 0.0), 0.0)

    # Tempo automation is anchored to a file bar plus a position inside it; the
    # linear tick is resolved during repeat unrolling, so a change stays glued
    # to its bar even when that bar is played again.
    automations: list[ET.Element] = []
    if master_track is not None:
        automations = [
            automation
            for automation in master_track.findall("./Automations/Automation")
            if (_child_text(automation, "Type") or "").lower() == "tempo"
        ]
    if not default_bpm and automations:
        # A GPIF score without an explicit tempo carries the opening BPM in the
        # earliest `<Automation>` (e.g. `<Value>65 2</Value>`).
        earliest = min(automations, key=lambda item: _as_int(_child_text(item, "Bar"), 0))
        default_bpm = _as_float(_child_text(earliest, "Value"), 0.0)
    if not default_bpm:
        default_bpm = 120.0

    track_elements = list(parts.get("Tracks", {}).values())
    tracks: list[_TabTrack] = []
    for track in track_elements:
        instrument_element = track.find("InstrumentSet")
        general_midi = track.find("GeneralMidi")
        midi_connection = track.find("MidiConnection")
        instrument = (
            _child_text(instrument_element, "Type")
            or _child_text(general_midi, "Table")
            or track.get("instrument")
            or "guitar"
        )
        channel = _as_int(
            _prop(track, "PrimaryChannel", None)
            or _child_text(general_midi, "PrimaryChannel")
            or _child_text(midi_connection, "PrimaryChannel")
            or _child_text(midi_connection, "Channel"),
            1,
        )
        table = (_child_text(general_midi, "Table") or "").lower()
        is_percussion = (
            instrument.lower().startswith("drum")
            or "drumkit" in instrument.lower()
            or table in {"percussion", "drums"}
            or channel % 16 == 9
        )
        tracks.append(
            _TabTrack(
                index=len(tracks),
                name=_child_text(track, "Name") or track.get("name") or f"Track {len(tracks) + 1}",
                tuning_midi=_gpif_track_tuning(track, is_percussion),
                measure_count=0,
                is_percussion=is_percussion,
                instrument=instrument,
            )
        )
    if not tracks:
        tracks.append(_TabTrack(index=0, name="Track 1", tuning_midi=(40, 45, 50, 55, 59, 64), measure_count=0, is_percussion=False, instrument="guitar"))
    if track_index >= len(tracks):
        raise TabParseError(f"track index {track_index} not present in '{title or root.get('Title') or 'score'}'")
    selected_tuning = tracks[track_index].tuning_midi
    selected_capo = _gpif_track_capo(track_elements[track_index] if track_index < len(track_elements) else None)

    master_bars = list(parts.get("MasterBars", {}).values())
    master_bars.sort(key=lambda element: _as_int(element.get("id"), 0))
    bars = parts.get("Bars", {})
    voices = parts.get("Voices", {})
    beats = parts.get("Beats", {})
    rhythms = parts.get("Rhythms", {})
    notes = parts.get("Notes", {})

    # `<MasterBar><Bars>` lists one bar id per track, in track order, so each
    # track's own measure count comes from how many master bars reference it.
    bar_ids_per_master_bar = [_id_list(master_bar, "Bars") for master_bar in master_bars]
    for index, track in enumerate(tracks):
        tracks[index] = _TabTrack(
            index=track.index,
            name=track.name,
            tuning_midi=track.tuning_midi,
            measure_count=sum(len(ids) > index for ids in bar_ids_per_master_bar),
            is_percussion=track.is_percussion,
            instrument=track.instrument,
        )

    # A `<Repeat>` element lives on its opening bar but names the closing bar,
    # so collect the regions first and stamp open/close on both ends.
    repeats: dict[int, tuple[int, int, int]] = {}
    for bar_index, master_bar in enumerate(master_bars):
        repeat = master_bar.find("Repeat")
        if repeat is not None:
            repeats[bar_index] = (
                _as_int(repeat.get("start"), bar_index),
                _as_int(repeat.get("end"), bar_index),
                _as_int(repeat.get("count") or _prop(repeat, "Count", 1), 1),
            )
    closing_plays: dict[int, tuple[int, int]] = {}
    for start, end, count in repeats.values():
        closing_plays[end] = (start, count)

    measures: list[_TabMeasure] = []
    for bar_index, master_bar in enumerate(master_bars):
        time_text = _child_text(master_bar, "Time") or "4/4"
        numerator, _, denominator = time_text.partition("/")
        numerator = _as_int(numerator, 4)
        denominator = _as_int(denominator, 4)

        endings = tuple(int(token) for token in (_id_list(master_bar, "AlternateEndings") or []) if token.isdigit())

        bar_beats: list[_TabBeat] = []
        bar_ticks = 0.0
        for voice_id in _voice_ids_for(master_bar, bars, voices, bar_ids_per_master_bar[bar_index], track_index):
            voice = voices.get(voice_id)
            if voice is None:
                continue
            offset = 0.0
            for beat_id in _id_list(voice, "Beats"):
                beat = beats.get(beat_id)
                if beat is None:
                    continue
                rhythm_id = _reference(beat, "Rhythm")
                duration = _gpif_rhythm_ticks(rhythms.get(rhythm_id or ""))
                tab_notes = _gpif_notes(
                    _id_list(beat, "Notes"), notes, selected_tuning, selected_capo, beat
                )
                # A beat without a resolvable rhythm contributes no length and
                # no notes; a rest (rhythm present, notes empty) still advances
                # the offset, so later beats keep their real positions.
                if rhythm_id is None and not tab_notes:
                    continue
                bar_beats.append(_TabBeat(tick_offset=offset, duration_ticks=duration, notes=tab_notes))
                offset += duration
            bar_ticks = max(bar_ticks, offset)

        expected_ticks = numerator * PPQ * 4 / max(denominator, 1)
        measures.append(
            _TabMeasure(
                number=bar_index + 1,
                ticks=max(bar_ticks, expected_ticks),
                time_signature=f"{numerator}/{denominator}",
                is_repeat_open=bar_index in repeats,
                is_repeat_close=bar_index in closing_plays,
                repeat_plays=closing_plays[bar_index][1] if bar_index in closing_plays else 1,
                alternate_endings=endings,
                beats=tuple(sorted(bar_beats, key=lambda item: item.tick_offset)),
                section_name=_gpif_section(master_bar),
            )
        )

    tempo_anchors: list[tuple[int, float, float]] = []
    for automation in automations:
        value_text = _child_text(automation, "Value") or ""
        tokens = value_text.split()
        if not tokens:
            continue
        bpm = _as_float(tokens[0], 0.0)
        if bpm <= 0:
            continue
        bar_index = _as_int(_child_text(automation, "Bar"), 0)
        position = _as_float(_child_text(automation, "Position"), 0.0)
        if 0 <= bar_index < len(measures):
            tempo_anchors.append((bar_index + 1, position, bpm))

    return title, artist, default_bpm, tracks, measures, tempo_anchors


def _gpif_section(master_bar: ET.Element) -> str | None:
    """Section text of a GPIF `<MasterBar>`.

    Songsterr / Guitar Pro 6+ write `<Section><Text>Main Riff</Text></Section>`;
    older exports put the name in a `Section` property or attribute. Blank text
    names nothing, so it stays absent and the previous section keeps propagating.
    """
    section = master_bar.find("Section")
    if section is None:
        section = _named_property(master_bar, "Section")
    if section is None:
        return None
    text = _child_text(section, "Text") or (section.text or "").strip() or section.get("text")
    text = text.strip()
    return text or None


def _voice_ids_for(
    master_bar: ET.Element,
    bars: dict[str, ET.Element],
    voices: dict[str, ET.Element],
    bar_ids: list[str] | None = None,
    track_index: int = 0,
) -> list[str]:
    """Resolve the voice ids of the master bar's bar for one track.

    `<MasterBar><Bars>` holds one bar id per track; older single-track exports
    hold just the first one.
    """
    ids = bar_ids if bar_ids is not None else _id_list(master_bar, "Bars")
    if track_index < len(ids):
        bar = bars.get(ids[track_index])
    elif len(ids) == 1:
        bar = bars.get(ids[0])
    else:
        bar = None
    if bar is None:
        return []
    return _id_list(bar, "Voices")


def _gpif_track_capo(track: ET.Element | None) -> int:
    return _as_int(_prop(track, "CapoFret", 0), 0)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _load_gpif(
    root: ET.Element, track_index: int
) -> tuple[str, str, float, _TabTrack, list[_TabMeasure], list[tuple[int, float, float]]]:
    title, artist, default_bpm, tracks, measures, tempo_anchors = _gpif_song(root, track_index)
    track = tracks[track_index]
    track = _TabTrack(
        index=track.index,
        name=track.name,
        tuning_midi=track.tuning_midi,
        measure_count=len(measures),
        is_percussion=track.is_percussion,
        instrument=track.instrument,
    )
    return title, artist, default_bpm, track, measures, tempo_anchors


def list_tracks(tab_path: Path) -> list[dict]:
    """Describe the tracks of a tab file without building the full score.

    Each entry is a plain dict: ``index``, ``name``, ``instrument``,
    ``tuning_midi`` (lowest string first), ``string_count``, ``measure_count``
    and ``is_percussion``.
    """
    tab_path = Path(tab_path)
    suffix = tab_path.suffix.lower()

    if suffix in _BINARY_SUFFIXES:
        song = _read_binary_song(tab_path)
        return [
            {
                "index": track.index,
                "name": track.name,
                "instrument": track.instrument,
                "tuning_midi": list(track.tuning_midi),
                "string_count": len(track.tuning_midi),
                "measure_count": track.measure_count,
                "is_percussion": track.is_percussion,
            }
            for track in (_binary_track(song, raw_track) for raw_track in song.tracks)
        ]

    if suffix in _GPIF_SUFFIXES:
        root = _read_gpif(tab_path)
        _, _, _, tracks, measures, _ = _gpif_song(root)
        return [
            {
                "index": track.index,
                "name": track.name,
                "instrument": track.instrument,
                "tuning_midi": list(track.tuning_midi),
                "string_count": len(track.tuning_midi),
                "measure_count": len(measures),
                "is_percussion": track.is_percussion,
            }
            for track in tracks
        ]

    raise TabParseError(f"unsupported tab format '{suffix}' (expected .gp3/.gp4/.gp5/.gp/.gpx)")


def parse_tab(tab_path: Path, track_index: int = 0) -> ReferenceScore:
    """Parse a tab file into a linear :class:`ReferenceScore`."""
    tab_path = Path(tab_path)
    suffix = tab_path.suffix.lower()

    if suffix in _BINARY_SUFFIXES:
        song = _read_binary_song(tab_path)
        if track_index >= len(song.tracks):
            raise TabParseError(f"track index {track_index} not present in '{song.title}'")
        raw_track = song.tracks[track_index]
        track = _binary_track(song, raw_track)
        measures: list[_TabMeasure] = []
        for header, measure in zip(song.measureHeaders, raw_track.measures):
            measures.append(_binary_measure(header, measure))
        tempo_anchors: list[tuple[int, float, float]] = []
        default_bpm = float(song.tempo)
        title = song.title or tab_path.stem
        artist = song.artist or ""
    elif suffix in _GPIF_SUFFIXES:
        root = _read_gpif(tab_path)
        title, artist, default_bpm, track, measures, tempo_anchors = _load_gpif(root, track_index)
    else:
        raise TabParseError(f"unsupported tab format '{suffix}' (expected .gp3/.gp4/.gp5/.gp/.gpx)")

    plan = _unroll_repeats(measures)

    # Second pass: absolute linear ticks + tempo events. Bar-anchored automation
    # (GPIF) is resolved against the first occurrence of its bar; beat-level mix
    # table changes (GP3-5) land exactly on the beat that carries them.
    tempo_changes: list[tuple[float, float]] = []
    linear_measures: list[tuple[_TabMeasure, int, float]] = []
    tick_cursor = 0.0
    for measure, play in plan:
        # Bar-anchored automation applies whenever its bar is played, matching
        # Guitar Pro's mix changes inside a repeated section.
        for bar_number, position, bpm in tempo_anchors:
            if bar_number == measure.number:
                tempo_changes.append((tick_cursor + position * measure.ticks, bpm))
        for beat in measure.beats:
            if beat.tempo_change is not None:
                tempo_changes.append((tick_cursor + beat.tick_offset, beat.tempo_change))
        linear_measures.append((measure, play, tick_cursor))
        tick_cursor += measure.ticks
    tempo_map = _TempoMap(default_bpm, tempo_changes)

    events: list[ReferenceNote] = []

    # Section markers name a stretch of bars, not one bar: the marker stays in
    # force for every later measure until a new one appears, so a bar inside a
    # section carries that section's name even when only the first bar is marked.
    active_section: str | None = None

    # Every occurrence in the unrolled plan is a distinct 1-indexed measure, so
    # a repeated bar contributes new measure numbers rather than reusing one.
    for linear_measure, (measure, _play, base_tick) in enumerate(linear_measures, start=1):
        if measure.section_name:
            active_section = measure.section_name

        for beat in measure.beats:
            if not beat.notes:
                continue
            tick = base_tick + beat.tick_offset
            tick_in_measure = int(round(beat.tick_offset))
            start_ms = tempo_map.ms_at(tick)
            end_ms = tempo_map.ms_at(tick + beat.duration_ticks)
            bpm = tempo_map.bpm_at(tick)
            chord_group_id = (
                f"m{linear_measure}_t{tick_in_measure}" if len(beat.notes) > 1 else None
            )
            for note in beat.notes:
                events.append(
                    ReferenceNote(
                        event_id=f"ref-{linear_measure}-{tick_in_measure}-{note.string}-{note.midi}",
                        measure=linear_measure,
                        beat=beat.tick_offset / PPQ,
                        tick=tick_in_measure,
                        start_ms=start_ms,
                        duration_ms=max(end_ms - start_ms, 0.0),
                        bpm=bpm,
                        midi_note=note.midi,
                        string=note.string,
                        fret=note.fret,
                        chord_group_id=chord_group_id,
                        is_palm_mute=note.is_palm_mute,
                        is_bend=note.is_bend,
                        bend_semitones=note.bend_semitones,
                        is_vibrato=note.is_vibrato,
                        section_name=active_section,
                    )
                )

    first_signature = measures[0].time_signature if measures else "4/4"
    return ReferenceScore(
        title=title,
        artist=artist,
        default_bpm=default_bpm,
        time_signature=first_signature,
        tuning_midi=list(track.tuning_midi),
        events=events,
    )
