"""Convert MIDI sequences to AST nodes for import."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass

from ..ast_nodes import (
    ASTNode,
    ChordNode,
    DurationNode,
    EventSequenceNode,
    LispListNode,
    LispNumberNode,
    LispSymbolNode,
    NoteLengthNode,
    NoteNode,
    OctaveSetNode,
    PartDeclarationNode,
    PartNode,
    RestNode,
    RootNode,
    VoiceGroupNode,
    VoiceNode,
)
from ..constants import MIDI_DRUM_CHANNEL
from .types import MidiNote, MidiSequence, canonical_name

# MIDI pitch to note letter and accidental
# We use sharps for black keys
PITCH_CLASS_TO_NOTE: list[tuple[str, list[str]]] = [
    ("c", []),  # 0
    ("c", ["+"]),  # 1 (C#)
    ("d", []),  # 2
    ("d", ["+"]),  # 3 (D#)
    ("e", []),  # 4
    ("f", []),  # 5
    ("f", ["+"]),  # 6 (F#)
    ("g", []),  # 7
    ("g", ["+"]),  # 8 (G#)
    ("a", []),  # 9
    ("a", ["+"]),  # 10 (A#)
    ("b", []),  # 11
]


# Standard note duration values and their lengths in quarter notes
# (duration_value, length_in_quarters)
DURATION_VALUES: list[tuple[int, float]] = [
    (1, 4.0),  # whole note
    (2, 2.0),  # half note
    (4, 1.0),  # quarter note
    (6, 0.6666666667),  # two-thirds beat (used for swing)
    (8, 0.5),  # eighth note
    (12, 0.3333333333),  # triplet eighth (12th note)
    (16, 0.25),  # sixteenth note
    (20, 0.2),  # quintuplet eighth (20th note)
    (24, 0.1666666667),  # triplet sixteenth (24th note)
    (32, 0.125),  # thirty-second note
    (40, 0.1),  # quintuplet sixteenth
    (48, 0.0833333333),  # triplet thirty-second
    (64, 0.0625),  # sixty-fourth note
    (80, 0.05),  # quintuplet thirty-second
]

# Dotted versions add 50% more
DOTTED_DURATION_VALUES: list[tuple[int, int, float]] = [
    (1, 1, 6.0),  # dotted whole
    (2, 1, 3.0),  # dotted half
    (4, 1, 1.5),  # dotted quarter
    (8, 1, 0.75),  # dotted eighth
    (12, 1, 0.5),  # dotted triplet eighth
    (16, 1, 0.375),  # dotted sixteenth
    (24, 1, 0.25),  # dotted triplet sixteenth
]


# Reverse mapping from GM program to its canonical Alda instrument name
PROGRAM_TO_INSTRUMENT: dict[int, str] = {
    program: canonical_name(program) for program in range(128)
}


@dataclass
class _QuantizedNote:
    """A note with quantized timing and duration."""

    pitch: int
    velocity: int
    start_beat: float
    duration_beats: float
    channel: int
    start_seconds: float
    duration_seconds: float


def midi_pitch_to_note(pitch: int) -> tuple[str, int, list[str]]:
    """Convert a MIDI pitch number to note name, octave, and accidentals.

    Args:
        pitch: MIDI pitch number (0-127, where 60 = middle C = C4).

    Returns:
        Tuple of (letter, octave, accidentals).
    """
    # MIDI note 60 = C4
    # octave = pitch // 12 - 1
    # C0 = MIDI 12
    octave = (pitch // 12) - 1
    pitch_class = pitch % 12

    letter, accidentals = PITCH_CLASS_TO_NOTE[pitch_class]
    return letter, octave, accidentals


def seconds_to_beats(seconds: float, bpm: float) -> float:
    """Convert seconds to beats at a given tempo."""
    return seconds * bpm / 60.0


def _make_duration_node(denominator: int, dots: int = 0) -> DurationNode:
    """Create a DurationNode with the given note length and dots."""
    return DurationNode(
        components=[NoteLengthNode(denominator=denominator, dots=dots, position=None)],
        position=None,
    )


def _make_tempo_node(bpm: float, global_: bool = False) -> LispListNode:
    """Create a tempo or tempo! lisp node."""
    symbol = "tempo!" if global_ else "tempo"
    return LispListNode(
        elements=[
            LispSymbolNode(name=symbol, position=None),
            LispNumberNode(value=int(round(bpm)), position=None),
        ],
        position=None,
    )


def beats_to_duration(beats: float) -> tuple[int, int]:
    """Convert beats to the closest duration value and dots.

    Args:
        beats: Duration in beats (quarter notes).

    Returns:
        Tuple of (duration_value, dots). Duration value is Alda's notation
        where 4 = quarter, 8 = eighth, etc.
    """
    beats = float(beats)

    if beats <= 0:
        return 4, 0  # Default to quarter note

    # Try exact matches first
    for duration_value, length in DURATION_VALUES:
        if abs(beats - length) < 0.01:
            return duration_value, 0

    # Try dotted values
    for duration_value, dots, length in DOTTED_DURATION_VALUES:
        if abs(beats - length) < 0.01:
            return duration_value, dots

    # Find closest match
    best_duration = 4
    best_dots = 0
    best_diff = float("inf")

    for duration_value, length in DURATION_VALUES:
        diff = abs(beats - length)
        if diff < best_diff:
            best_diff = diff
            best_duration = duration_value
            best_dots = 0

    for duration_value, dots, length in DOTTED_DURATION_VALUES:
        diff = abs(beats - length)
        if diff < best_diff:
            best_diff = diff
            best_duration = duration_value
            best_dots = dots

    return best_duration, best_dots


def duration_value_to_beats(denominator: int, dots: int = 0) -> float:
    """Convert a duration value back to beats."""
    if denominator <= 0:
        return 0.0
    base = 4.0 / denominator
    total = base
    addition = base / 2.0
    for _ in range(dots):
        total += addition
        addition /= 2.0
    return total


def quantize_to_grid(value: float, grid: float) -> float:
    """Quantize a value to the nearest grid point."""
    if grid <= 0:
        return value
    return round(value / grid) * grid


def midi_to_ast(
    sequence: MidiSequence,
    *,
    quantize_grid: float = 0.25,  # Quantize to sixteenth notes by default
    default_bpm: float = 120.0,
) -> RootNode:
    """Convert a MidiSequence to an AST RootNode.

    Each channel becomes a part. Notes that overlap without starting together
    are split across voices; lengths no single note value covers are tied.

    Args:
        sequence: The MIDI sequence to convert.
        quantize_grid: Grid size in beats for quantization (0.25 = 16th notes).
        default_bpm: Default tempo if none specified in the sequence.

    Returns:
        A RootNode representing the imported MIDI.
    """
    tempo_changes = sorted(sequence.tempo_changes, key=lambda t: t.time)
    bpm = tempo_changes[0].bpm if tempo_changes else default_bpm
    tempo_map = _TempoMap(bpm, [(tc.time, tc.bpm) for tc in tempo_changes[1:]])
    # Later tempo changes, placed on the beat grid every part shares.
    tempo_beats = [
        (quantize_to_grid(tempo_map.beats(t), quantize_grid), b)
        for t, b in tempo_map.changes
    ]

    # Group notes by channel
    channels: dict[int, list[MidiNote]] = {}
    for note in sequence.notes:
        channels.setdefault(note.channel, []).append(note)

    # Get program changes to determine instruments
    channel_programs: dict[int, int] = {}
    for pc in sequence.program_changes:
        if pc.channel not in channel_programs:
            channel_programs[pc.channel] = pc.program

    children: list = []

    # Add tempo if not default
    if abs(bpm - 120.0) > 0.1:
        children.append(_make_tempo_node(bpm, global_=True))

    for channel in sorted(channels.keys()):
        notes = channels[channel]
        if not notes:
            continue

        # Determine instrument. Channel 9 is the General MIDI drum channel:
        # its note numbers name drums, not pitches.
        if channel == MIDI_DRUM_CHANNEL:
            instrument_name = "midi-percussion"
        else:
            program = channel_programs.get(channel, 0)
            instrument_name = canonical_name(program)

        declaration = PartDeclarationNode(
            names=[instrument_name],
            alias=None,
            position=None,
        )

        quantized = _quantize_notes(notes, tempo_map, quantize_grid)
        lanes = [_lane_to_events(lane, tempo_beats) for lane in _split_lanes(quantized)]
        events: list[ASTNode]
        if len(lanes) == 1:
            events = lanes[0]
        else:
            events = [
                VoiceGroupNode(
                    voices=[
                        VoiceNode(
                            number=number,
                            events=EventSequenceNode(events=lane, position=None),
                            position=None,
                        )
                        for number, lane in enumerate(lanes, start=1)
                    ],
                    position=None,
                )
            ]

        # Wrap declaration and events in a PartNode. A bare PartDeclarationNode
        # is not an executable event, so emitting the two as siblings would
        # leave the generator with no part to attach the notes to.
        children.append(
            PartNode(
                declaration=declaration,
                events=EventSequenceNode(events=events, position=None),
                position=None,
            )
        )

    return RootNode(children=children, position=None)


class _TempoMap:
    """Seconds to beats across tempo changes."""

    def __init__(self, bpm: float, changes: list[tuple[float, float]]) -> None:
        self.changes = changes
        # (seconds, bpm, beats at seconds), from time 0.
        self._points = [(0.0, bpm, 0.0)]
        for time, new_bpm in changes:
            last_time, last_bpm, last_beats = self._points[-1]
            beats = last_beats + seconds_to_beats(max(0.0, time - last_time), last_bpm)
            self._points.append((max(time, last_time), new_bpm, beats))

    def beats(self, seconds: float) -> float:
        index = bisect_right(self._points, seconds, key=lambda p: p[0]) - 1
        time, bpm, beats = self._points[max(0, index)]
        return beats + seconds_to_beats(seconds - time, bpm)


def _quantize_notes(
    notes: list[MidiNote], tempo_map: _TempoMap, grid: float
) -> list[_QuantizedNote]:
    """Quantize note starts and ends to a grid of beats."""
    result = []

    for note in notes:
        start_beats = quantize_to_grid(tempo_map.beats(note.start_time), grid)
        end_beats = quantize_to_grid(
            tempo_map.beats(note.start_time + note.duration), grid
        )
        duration_beats = (
            max(grid, end_beats - start_beats)
            if grid > 0
            else (end_beats - start_beats)
        )

        result.append(
            _QuantizedNote(
                pitch=note.pitch,
                velocity=note.velocity,
                start_beat=start_beats,
                duration_beats=duration_beats,
                channel=note.channel,
                start_seconds=note.start_time,
                duration_seconds=note.duration,
            )
        )

    # Sort by start time, then by pitch
    result.sort(key=lambda n: (n.start_beat, n.pitch))
    return result


_EPSILON_BEATS = 0.01

# Every note value, longest first, for splitting a length into tied notes.
_TIE_VALUES: list[tuple[int, int, float]] = sorted(
    [(d, 0, length) for d, length in DURATION_VALUES] + DOTTED_DURATION_VALUES,
    key=lambda v: -v[2],
)


def _tied_duration(beats: float) -> DurationNode:
    """A duration of ``beats``, tying note values when no single one fits."""
    denominator, dots = beats_to_duration(beats)
    if abs(duration_value_to_beats(denominator, dots) - beats) < _EPSILON_BEATS:
        return _make_duration_node(denominator, dots)
    components = []
    remaining = beats
    while remaining > _EPSILON_BEATS:
        fit = next((v for v in _TIE_VALUES if v[2] <= remaining + _EPSILON_BEATS), None)
        if fit is None:
            break  # shorter than any note value; within quantization error
        components.append(
            NoteLengthNode(denominator=fit[0], dots=fit[1], position=None)
        )
        remaining -= fit[2]
    if not components:
        return _make_duration_node(denominator, dots)
    return DurationNode(components=components, position=None)


def _split_lanes(notes: list[_QuantizedNote]) -> list[list[list[_QuantizedNote]]]:
    """Group notes into chords, and chords into lanes that never overlap.

    A lane plays one chord at a time, so it can be written as a sequence; a
    chord starting while every lane still sounds opens a new lane (a voice).
    """
    chords: list[list[_QuantizedNote]] = []
    for note in notes:
        if chords and abs(note.start_beat - chords[-1][0].start_beat) < _EPSILON_BEATS:
            chords[-1].append(note)
        else:
            chords.append([note])

    lanes: list[list[list[_QuantizedNote]]] = []
    lane_ends: list[float] = []
    for chord in chords:
        start = chord[0].start_beat
        end = start + max(n.duration_beats for n in chord)
        for index, lane_end in enumerate(lane_ends):
            if lane_end <= start + _EPSILON_BEATS:
                lanes[index].append(chord)
                lane_ends[index] = end
                break
        else:
            lanes.append([chord])
            lane_ends.append(end)
    return lanes


def _lane_to_events(
    chords: list[list[_QuantizedNote]], tempo_beats: list[tuple[float, float]]
) -> list:
    """Convert one lane of chords to AST events.

    Tempo changes are placed at their beat, splitting rests around them. One
    that falls inside a note waits for the note to end: a tempo cannot change
    in the middle of an Alda note.
    """
    events: list = []
    current_beat = 0.0
    current_octave = 4  # Default octave
    tempo_index = 0

    def emit_tempos_until(beat: float) -> None:
        nonlocal tempo_index
        while (
            tempo_index < len(tempo_beats)
            and tempo_beats[tempo_index][0] <= beat + _EPSILON_BEATS
        ):
            events.append(_make_tempo_node(tempo_beats[tempo_index][1]))
            tempo_index += 1

    def rest_until(beat: float) -> None:
        nonlocal current_beat
        emit_tempos_until(current_beat)
        while beat - current_beat > _EPSILON_BEATS:
            stop = beat
            if (
                tempo_index < len(tempo_beats)
                and tempo_beats[tempo_index][0] < beat - _EPSILON_BEATS
            ):
                stop = tempo_beats[tempo_index][0]
            if stop - current_beat > _EPSILON_BEATS:
                events.append(RestNode(duration=_tied_duration(stop - current_beat)))
            current_beat = stop
            emit_tempos_until(current_beat)

    for chord in chords:
        start = chord[0].start_beat
        rest_until(start)
        current_beat = max(current_beat, start)

        elements: list = []
        for note in chord:
            letter, octave, accidentals = midi_pitch_to_note(note.pitch)
            if octave != current_octave:
                elements.append(OctaveSetNode(octave=octave, position=None))
                current_octave = octave
            elements.append(
                NoteNode(
                    letter=letter,
                    accidentals=accidentals,
                    duration=_tied_duration(note.duration_beats),
                    slurred=False,
                    position=None,
                )
            )
        if len(chord) == 1:
            events.extend(elements)
        else:
            # An octave change before the first note sits outside the chord.
            while elements and isinstance(elements[0], OctaveSetNode):
                events.append(elements.pop(0))
            events.append(ChordNode(notes=elements, position=None))
        # The next event follows the chord's shortest note.
        current_beat = start + min(n.duration_beats for n in chord)

    emit_tempos_until(float("inf"))
    return events
