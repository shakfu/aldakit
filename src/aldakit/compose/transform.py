"""AST-level transformers for musical sequences.

These transformers operate on the symbolic representation (notes, intervals,
durations) and can be exported back to Alda source code.

For MIDI-level transformers (timing, velocity), see aldakit.midi.transform.
"""

from __future__ import annotations

import random
from dataclasses import replace
from typing import TYPE_CHECKING, Callable, TypeVar

from .attributes import OctaveDown, OctaveSet, OctaveUp
from .core import Chord, Cram, Note, Repeat, Rest, Seq, Variable, Voice, VoiceGroup
from .duration import DEFAULT_DENOMINATOR

if TYPE_CHECKING:
    pass

T = TypeVar("T")


# =============================================================================
# Pitch Transformers
# =============================================================================


def _rebuild(elem: object, walk: Callable[[list], list]) -> object:
    """``elem`` with ``walk`` applied to each element list it contains.

    Returns None for an element that contains none.
    """
    if isinstance(elem, Seq):
        # A plain Seq: a parsed one's stored AST would no longer match.
        return Seq(elements=walk(list(elem.elements)), metadata=dict(elem.metadata))
    if isinstance(elem, Repeat):
        return replace(elem, element=walk([elem.element])[0])
    if isinstance(elem, (Cram, Voice, Variable)):
        return replace(elem, elements=walk(list(elem.elements)))
    if isinstance(elem, VoiceGroup):
        return replace(elem, voices=[_rebuild(v, walk) for v in elem.voices])
    return None


def _resolve_octaves(elements: list, octave: int | None) -> tuple[list, int | None]:
    """Give each note the octave it plays in, where that is known.

    Alda octaves are stateful, so a note without one plays in the octave the
    notes before it left. Transforms read ``Note.midi_pitch``, which assumes 4
    for such a note. Notes before any known octave are left as they are.

    Returns:
        The elements, and the octave in effect after them (None if unknown).
    """

    def place(note: Note) -> Note:
        nonlocal octave
        if note.octave is not None:
            octave = note.octave
            return note
        return note.with_octave(octave) if octave is not None else note

    out: list = []
    for elem in elements:
        if isinstance(elem, Note):
            elem = place(elem)
        elif isinstance(elem, Chord):
            elem = replace(elem, notes=tuple(place(n) for n in elem.notes))
        elif isinstance(elem, OctaveSet):
            octave = elem.value
        elif isinstance(elem, (OctaveUp, OctaveDown)):
            step = 1 if isinstance(elem, OctaveUp) else -1
            octave = octave + step if octave is not None else None
        elif isinstance(elem, (Seq, Cram)):
            inner, octave = _resolve_octaves(list(elem.elements), octave)
            elem = _rebuild(elem, lambda _, inner=inner: inner)
        elif isinstance(elem, Repeat):
            inner, after = _resolve_octaves([elem.element], octave)
            if after != octave:
                # Later passes start where the body ends, not where it began.
                inner, after = _resolve_octaves([elem.element], None)
            elem, octave = replace(elem, element=inner[0]), after
        elif isinstance(elem, VoiceGroup):
            start = octave
            elem = replace(
                elem,
                voices=[
                    replace(v, elements=_resolve_octaves(list(v.elements), start)[0])
                    for v in elem.voices
                ],
            )
            octave = None  # depends on which voice ends last
        elif isinstance(elem, Variable):
            # Played wherever it is referenced, so from an unknown octave.
            elem = replace(
                elem, elements=_resolve_octaves(list(elem.elements), None)[0]
            )
        out.append(elem)
    return out, octave


def _map_notes(sequence: Seq, change: Callable[[Note], Note]) -> Seq:
    """Apply ``change`` to every note, at any depth, after resolving octaves."""

    def walk(elements: list) -> list:
        out = []
        for elem in elements:
            if isinstance(elem, Note):
                out.append(change(elem))
            elif isinstance(elem, Chord):
                out.append(replace(elem, notes=tuple(change(n) for n in elem.notes)))
            else:
                rebuilt = _rebuild(elem, walk)
                out.append(elem if rebuilt is None else rebuilt)
        return out

    elements, _ = _resolve_octaves(list(sequence.elements), None)
    return Seq(elements=walk(elements), metadata=dict(sequence.metadata))


def _first_pitch(elements: list) -> int | None:
    for elem in elements:
        if isinstance(elem, Note):
            return elem.midi_pitch
        if isinstance(elem, Chord) and elem.notes:
            return elem.notes[0].midi_pitch
        if isinstance(elem, Seq):
            found = _first_pitch(list(elem.elements))
            if found is not None:
                return found
    return None


def transpose(sequence: Seq, semitones: int) -> Seq:
    """Transpose all notes in a sequence by the given number of semitones.

    Notes inside chords, repeats, crams, voices and nested sequences are
    transposed too. A note without an octave is read in the octave the notes
    before it set, as Alda plays it.

    Args:
        sequence: The sequence to transpose.
        semitones: Number of semitones to transpose (positive = up, negative = down).

    Returns:
        A new sequence with all notes transposed.

    Examples:
        >>> melody = seq(note("c"), note("d"), note("e"))
        >>> transposed = transpose(melody, 5)  # Up a perfect fourth
        >>> transposed.to_alda()
        'f g a'
    """
    return _map_notes(sequence, lambda n: n.transpose(semitones))


def invert(sequence: Seq, axis: int | None = None) -> Seq:
    """Invert intervals in a sequence around an axis pitch.

    Each note is reflected around the axis: if a note is N semitones above
    the axis, the inverted note will be N semitones below, and vice versa.

    Args:
        sequence: The sequence to invert.
        axis: The MIDI pitch number to invert around. If None, uses the
              first note's pitch as the axis.

    Returns:
        A new sequence with inverted intervals.

    Examples:
        >>> melody = seq(note("c"), note("e"), note("g"))  # C E G (major)
        >>> inverted = invert(melody)  # Invert around C
        >>> # C stays C, E (4 semitones up) becomes Ab (4 down), G (7 up) becomes F (7 down)
    """
    resolved, _ = _resolve_octaves(list(sequence.elements), None)
    pivot = axis if axis is not None else _first_pitch(resolved)
    if pivot is None:
        return Seq(elements=list(sequence.elements), metadata=dict(sequence.metadata))
    return _map_notes(sequence, lambda n: n.transpose(2 * (pivot - n.midi_pitch)))


def reverse(sequence: Seq) -> Seq:
    """Reverse the order of elements in a sequence (retrograde).

    Args:
        sequence: The sequence to reverse.

    Returns:
        A new sequence with elements in reverse order.

    Examples:
        >>> melody = seq(note("c"), note("d"), note("e"))
        >>> reversed_melody = reverse(melody)
        >>> reversed_melody.to_alda()
        'e d c'
    """
    return Seq(elements=list(reversed(sequence.elements)))


def shuffle(sequence: Seq, seed: int | None = None) -> Seq:
    """Randomly shuffle the elements in a sequence.

    Args:
        sequence: The sequence to shuffle.
        seed: Optional random seed for reproducibility.

    Returns:
        A new sequence with elements in random order.

    Examples:
        >>> melody = seq(note("c"), note("d"), note("e"), note("f"))
        >>> shuffled = shuffle(melody, seed=42)  # Reproducible shuffle
    """
    if seed is not None:
        rng = random.Random(seed)
    else:
        rng = random.Random()

    elements = list(sequence.elements)
    rng.shuffle(elements)
    return Seq(elements=elements)


def retrograde_inversion(sequence: Seq, axis: int | None = None) -> Seq:
    """Apply both retrograde (reverse) and inversion.

    This is a common 12-tone technique that combines both transformations.

    Args:
        sequence: The sequence to transform.
        axis: The MIDI pitch to invert around (defaults to first note).

    Returns:
        A new sequence that is both reversed and inverted.
    """
    return reverse(invert(sequence, axis))


# =============================================================================
# Structural Transformers
# =============================================================================


def _scale_length(
    duration: int | None, dots: int, factor: float
) -> tuple[int | float, int]:
    """The note value and dots ``factor`` times as long as ``duration``/``dots``.

    Raises:
        ValueError: If no single note value with up to three dots has that
            length. Rounding to the nearest one would change the rhythm.
    """
    denominator = duration if duration is not None else DEFAULT_DENOMINATOR
    target = 4 / denominator * (2 - 0.5**dots) * factor
    for new_dots in range(4):
        candidate = 4 / (target / (2 - 0.5**new_dots))
        if abs(candidate - round(candidate)) < 1e-9 and round(candidate) >= 1:
            return round(candidate), new_dots
        if candidate in (0.5, 0.25):  # double and quadruple whole notes
            return candidate, new_dots
    raise ValueError(
        f"Scaling a {denominator}{'.' * dots} note by {factor:g} gives no "
        "single note value"
    )


def _scale_durations(sequence: Seq, factor: float) -> Seq:
    """Multiply every length in ``sequence``, at any depth, by ``factor``."""

    def scale(elem):
        if elem.ms is not None:
            return replace(elem, ms=elem.ms * factor)
        if elem.seconds is not None:
            return replace(elem, seconds=elem.seconds * factor)
        if elem.duration is None and not elem.dots:
            return elem  # inherits the default length, which is unknown
        duration, dots = _scale_length(elem.duration, elem.dots, factor)
        return replace(elem, duration=duration, dots=dots)

    def walk(elements: list) -> list:
        out = []
        for elem in elements:
            if isinstance(elem, (Note, Rest)):
                out.append(scale(elem))
            elif isinstance(elem, Chord):
                notes = tuple(scale(n) for n in elem.notes)
                if elem.duration is not None or elem.dots:
                    duration, dots = _scale_length(elem.duration, elem.dots, factor)
                    out.append(replace(elem, notes=notes, duration=duration, dots=dots))
                else:
                    out.append(replace(elem, notes=notes))
            elif isinstance(elem, Cram) and (elem.duration is not None or elem.dots):
                # The cram's own length scales; its contents keep proportions.
                duration, dots = _scale_length(elem.duration, elem.dots, factor)
                out.append(replace(elem, duration=duration, dots=dots))
            else:
                rebuilt = _rebuild(elem, walk)
                out.append(elem if rebuilt is None else rebuilt)
        return out

    return Seq(elements=walk(list(sequence.elements)), metadata=dict(sequence.metadata))


def augment(sequence: Seq, factor: int = 2) -> Seq:
    """Augment (lengthen) all durations in a sequence.

    Args:
        sequence: The sequence to augment.
        factor: The factor to multiply durations by (default 2 = double).

    Returns:
        A new sequence with longer note values.

    Raises:
        ValueError: If a scaled length is no single note value, such as an
            eighth note times 11.

    Examples:
        >>> melody = seq(note("c", duration=8), note("d", duration=8))
        >>> augmented = augment(melody, 2)  # 8th notes become quarter notes
        >>> augmented.to_alda()
        'c4 d4'
    """
    return _scale_durations(sequence, factor)


def diminish(sequence: Seq, factor: int = 2) -> Seq:
    """Diminish (shorten) all durations in a sequence.

    Args:
        sequence: The sequence to diminish.
        factor: The factor to divide durations by (default 2 = halve).

    Returns:
        A new sequence with shorter note values.

    Raises:
        ValueError: If a scaled length is no single note value.

    Examples:
        >>> melody = seq(note("c", duration=4), note("d", duration=4))
        >>> diminished = diminish(melody, 2)  # Quarter notes become 8th notes
        >>> diminished.to_alda()
        'c8 d8'
    """
    return _scale_durations(sequence, 1 / factor)


def fragment(sequence: Seq, length: int) -> Seq:
    """Take the first N elements from a sequence.

    Args:
        sequence: The sequence to fragment.
        length: Number of elements to take.

    Returns:
        A new sequence with only the first N elements.

    Examples:
        >>> melody = seq(note("c"), note("d"), note("e"), note("f"))
        >>> frag = fragment(melody, 2)
        >>> frag.to_alda()
        'c d'
    """
    return Seq(elements=list(sequence.elements[:length]))


def loop(sequence: Seq, times: int) -> Seq:
    """Repeat a sequence a specified number of times.

    Unlike the `*` operator which creates a Repeat node, this function
    explicitly duplicates the elements, which can be useful when you
    want to modify individual repetitions.

    Args:
        sequence: The sequence to repeat.
        times: Number of times to repeat.

    Returns:
        A new sequence with elements repeated.

    Examples:
        >>> motif = seq(note("c"), note("d"))
        >>> looped = loop(motif, 3)
        >>> looped.to_alda()
        'c d c d c d'
    """
    elements = list(sequence.elements) * times
    return Seq(elements=elements)


def interleave(*sequences: Seq) -> Seq:
    """Interleave elements from multiple sequences.

    Takes elements alternately from each sequence until the shortest
    is exhausted.

    Args:
        *sequences: Two or more sequences to interleave.

    Returns:
        A new sequence with interleaved elements.

    Examples:
        >>> melody1 = seq(note("c"), note("e"), note("g"))
        >>> melody2 = seq(note("d"), note("f"), note("a"))
        >>> interleaved = interleave(melody1, melody2)
        >>> interleaved.to_alda()
        'c d e f g a'
    """
    if not sequences:
        return Seq(elements=[])

    result = []
    iterators = [iter(s.elements) for s in sequences]

    while True:
        exhausted = 0
        for it in iterators:
            try:
                result.append(next(it))
            except StopIteration:
                exhausted += 1
        if exhausted == len(iterators):
            break

    return Seq(elements=result)


def rotate(sequence: Seq, positions: int) -> Seq:
    """Rotate elements in a sequence by a number of positions.

    Positive positions rotate left (first element moves to end),
    negative positions rotate right (last element moves to front).

    Args:
        sequence: The sequence to rotate.
        positions: Number of positions to rotate (positive = left, negative = right).

    Returns:
        A new sequence with rotated elements.

    Examples:
        >>> melody = seq(note("c"), note("d"), note("e"), note("f"))
        >>> rotated = rotate(melody, 1)  # c d e f -> d e f c
        >>> rotated.to_alda()
        'd e f c'
    """
    if not sequence.elements:
        return Seq(elements=[])

    n = len(sequence.elements)
    positions = positions % n  # Handle positions > length
    elements = list(sequence.elements)
    rotated = elements[positions:] + elements[:positions]
    return Seq(elements=rotated)


def take_every(sequence: Seq, n: int, offset: int = 0) -> Seq:
    """Take every Nth element from a sequence.

    Args:
        sequence: The sequence to sample from.
        n: Take every Nth element.
        offset: Starting offset (0-indexed).

    Returns:
        A new sequence with sampled elements.

    Examples:
        >>> scale = seq(note("c"), note("d"), note("e"), note("f"),
        ...             note("g"), note("a"), note("b"))
        >>> thirds = take_every(scale, 2)  # c e g b (every other note)
    """
    elements = list(sequence.elements[offset::n])
    return Seq(elements=elements)


def split(sequence: Seq, size: int) -> list[Seq]:
    """Split a sequence into chunks of a given size.

    Args:
        sequence: The sequence to split.
        size: Maximum size of each chunk.

    Returns:
        A list of sequences, each with at most `size` elements.

    Examples:
        >>> melody = seq(note("c"), note("d"), note("e"), note("f"))
        >>> chunks = split(melody, 2)
        >>> [c.to_alda() for c in chunks]
        ['c d', 'e f']
    """
    elements = list(sequence.elements)
    return [Seq(elements=elements[i : i + size]) for i in range(0, len(elements), size)]


def concat(*sequences: Seq) -> Seq:
    """Concatenate multiple sequences into one.

    Args:
        *sequences: Sequences to concatenate.

    Returns:
        A new sequence with all elements combined.

    Examples:
        >>> intro = seq(note("c"), note("d"))
        >>> verse = seq(note("e"), note("f"))
        >>> full = concat(intro, verse)
        >>> full.to_alda()
        'c d e f'
    """
    elements = []
    for s in sequences:
        elements.extend(s.elements)
    return Seq(elements=elements)


# =============================================================================
# Helper Functions
# =============================================================================


def pipe(sequence: Seq, *transforms: Callable[[Seq], Seq]) -> Seq:
    """Apply a series of transformations to a sequence.

    This is a convenience function for chaining multiple transformers.

    Args:
        sequence: The initial sequence.
        *transforms: Functions that take a Seq and return a Seq.

    Returns:
        The sequence after all transformations have been applied.

    Examples:
        >>> melody = seq(note("c"), note("d"), note("e"))
        >>> result = pipe(
        ...     melody,
        ...     lambda s: transpose(s, 5),
        ...     reverse,
        ...     lambda s: augment(s, 2),
        ... )
    """
    result = sequence
    for transform in transforms:
        result = transform(result)
    return result


def identity(sequence: Seq) -> Seq:
    """Return the sequence unchanged.

    Useful as a placeholder in conditional transformation chains.

    Args:
        sequence: The sequence.

    Returns:
        The same sequence (actually a copy with same elements).
    """
    return Seq(elements=list(sequence.elements))
