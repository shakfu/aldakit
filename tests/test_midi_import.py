"""Tests for MIDI file import functionality."""

import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

from aldakit import Score
from aldakit.ast_nodes import LispListNode, PartNode
from aldakit.midi.smf_reader import read_midi_file, MidiParseError
from aldakit.midi.midi_to_ast import (
    midi_pitch_to_note,
    seconds_to_beats,
    beats_to_duration,
    duration_value_to_beats,
    quantize_to_grid,
    midi_to_ast,
)
from aldakit.midi.types import MidiSequence, MidiNote, MidiTempoChange


# =============================================================================
# MIDI Pitch Conversion Tests
# =============================================================================


class TestMidiPitchToNote:
    """Tests for midi_pitch_to_note function."""

    def test_middle_c(self):
        """Middle C (MIDI 60) is C4."""
        letter, octave, accidentals = midi_pitch_to_note(60)
        assert letter == "c"
        assert octave == 4
        assert accidentals == []

    def test_a440(self):
        """A440 (MIDI 69) is A4."""
        letter, octave, accidentals = midi_pitch_to_note(69)
        assert letter == "a"
        assert octave == 4
        assert accidentals == []

    def test_c_sharp(self):
        """MIDI 61 is C#4."""
        letter, octave, accidentals = midi_pitch_to_note(61)
        assert letter == "c"
        assert octave == 4
        assert accidentals == ["+"]

    def test_low_c(self):
        """MIDI 24 is C1."""
        letter, octave, accidentals = midi_pitch_to_note(24)
        assert letter == "c"
        assert octave == 1
        assert accidentals == []

    def test_high_c(self):
        """MIDI 84 is C6."""
        letter, octave, accidentals = midi_pitch_to_note(84)
        assert letter == "c"
        assert octave == 6
        assert accidentals == []


# =============================================================================
# Timing Conversion Tests
# =============================================================================


class TestSecondsToBeats:
    """Tests for seconds_to_beats function."""

    def test_one_second_at_120bpm(self):
        """At 120 BPM, 1 second = 2 beats."""
        result = seconds_to_beats(1.0, 120.0)
        assert result == pytest.approx(2.0)

    def test_half_second_at_120bpm(self):
        """At 120 BPM, 0.5 seconds = 1 beat."""
        result = seconds_to_beats(0.5, 120.0)
        assert result == pytest.approx(1.0)

    def test_one_second_at_60bpm(self):
        """At 60 BPM, 1 second = 1 beat."""
        result = seconds_to_beats(1.0, 60.0)
        assert result == pytest.approx(1.0)


class TestBeatsToDuration:
    """Tests for beats_to_duration function."""

    def test_quarter_note(self):
        """1 beat = quarter note (duration 4)."""
        duration, dots = beats_to_duration(1.0)
        assert duration == 4
        assert dots == 0

    def test_half_note(self):
        """2 beats = half note (duration 2)."""
        duration, dots = beats_to_duration(2.0)
        assert duration == 2
        assert dots == 0

    def test_whole_note(self):
        """4 beats = whole note (duration 1)."""
        duration, dots = beats_to_duration(4.0)
        assert duration == 1
        assert dots == 0

    def test_eighth_note(self):
        """0.5 beats = eighth note (duration 8)."""
        duration, dots = beats_to_duration(0.5)
        assert duration == 8
        assert dots == 0

    def test_dotted_quarter(self):
        """1.5 beats = dotted quarter note."""
        duration, dots = beats_to_duration(1.5)
        assert duration == 4
        assert dots == 1

    def test_triplet_eighth_duration(self):
        """Triplet subdivision uses denominator 12."""
        duration, dots = beats_to_duration(1 / 3)
        assert duration == 12
        assert dots == 0

    def test_quintuplet_duration(self):
        """Quintuplet subdivision uses denominator 20."""
        duration, dots = beats_to_duration(0.2)
        assert duration == 20
        assert dots == 0


class TestDurationValueToBeats:
    """Tests for duration_value_to_beats helper."""

    def test_round_trip_quarter(self):
        beats = duration_value_to_beats(4, 0)
        assert beats == pytest.approx(1.0)

    def test_round_trip_dotted_eighth(self):
        beats = duration_value_to_beats(8, 1)
        assert beats == pytest.approx(0.75)

    def test_twelfth_note(self):
        beats = duration_value_to_beats(12, 0)
        assert beats == pytest.approx(1 / 3)


class TestQuantizeToGrid:
    """Tests for quantize_to_grid function."""

    def test_quantize_to_quarter(self):
        """Quantize to quarter note grid."""
        result = quantize_to_grid(1.1, 1.0)
        assert result == pytest.approx(1.0)

    def test_quantize_to_sixteenth(self):
        """Quantize to sixteenth note grid."""
        result = quantize_to_grid(0.3, 0.25)
        assert result == pytest.approx(0.25)

    def test_quantize_rounds_up(self):
        """Quantize rounds to nearest."""
        result = quantize_to_grid(0.6, 0.5)
        assert result == pytest.approx(0.5)

    def test_no_quantize_with_zero_grid(self):
        """Grid of 0 disables quantization."""
        result = quantize_to_grid(1.234, 0)
        assert result == pytest.approx(1.234)


# =============================================================================
# MIDI to AST Conversion Tests
# =============================================================================


class TestMidiToAst:
    """Tests for midi_to_ast function."""

    def test_empty_sequence(self):
        """Empty sequence produces minimal AST."""
        seq = MidiSequence()
        ast = midi_to_ast(seq)
        assert ast is not None

    def test_single_note(self):
        """Single note is converted correctly."""
        seq = MidiSequence(
            notes=[
                MidiNote(
                    pitch=60, velocity=100, start_time=0.0, duration=0.5, channel=0
                )
            ]
        )
        ast = midi_to_ast(seq)
        assert ast is not None
        # Should have a part declaration and note

    def test_with_tempo(self):
        """Tempo is included in AST."""
        seq = MidiSequence(
            notes=[
                MidiNote(
                    pitch=60, velocity=100, start_time=0.0, duration=0.5, channel=0
                )
            ],
            tempo_changes=[MidiTempoChange(bpm=140.0, time=0.0)],
        )
        ast = midi_to_ast(seq)
        assert ast is not None

    def test_tempo_changes_inserted_in_parts(self):
        """Subsequent tempo changes are emitted as part events."""
        seq = MidiSequence(
            notes=[
                MidiNote(
                    pitch=60,
                    velocity=100,
                    start_time=0.0,
                    duration=0.5,
                    channel=0,
                ),
                MidiNote(
                    pitch=62,
                    velocity=100,
                    start_time=1.0,
                    duration=0.5,
                    channel=0,
                ),
            ],
            tempo_changes=[
                MidiTempoChange(bpm=110.0, time=0.0),
                MidiTempoChange(bpm=90.0, time=0.8),
            ],
        )
        ast = midi_to_ast(seq)
        part = next(child for child in ast.children if isinstance(child, PartNode))
        tempo_nodes = [
            node for node in part.events.events if isinstance(node, LispListNode)
        ]
        assert any(
            node.elements and getattr(node.elements[0], "name", "") == "tempo"
            for node in tempo_nodes
        )

    def test_multiple_channels(self):
        """Multiple channels become separate parts."""
        seq = MidiSequence(
            notes=[
                MidiNote(
                    pitch=60, velocity=100, start_time=0.0, duration=0.5, channel=0
                ),
                MidiNote(
                    pitch=64, velocity=100, start_time=0.0, duration=0.5, channel=1
                ),
            ]
        )
        ast = midi_to_ast(seq)
        assert ast is not None
        # Should have two part declarations


# =============================================================================
# MIDI File Reader Tests
# =============================================================================


class TestMidiFileReader:
    """Tests for reading MIDI files."""

    def test_read_nonexistent_file(self):
        """Reading nonexistent file raises error."""
        with pytest.raises(FileNotFoundError):
            read_midi_file("/nonexistent/file.mid")

    def test_read_invalid_file(self):
        """Reading invalid file raises MidiParseError."""
        with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as f:
            f.write(b"not a midi file")
            f.flush()
            with pytest.raises(MidiParseError):
                read_midi_file(f.name)

    def test_read_too_small_file(self):
        """Reading file too small raises MidiParseError."""
        with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as f:
            f.write(b"MThd")  # Just header magic, too short
            f.flush()
            with pytest.raises(MidiParseError):
                read_midi_file(f.name)


# =============================================================================
# Score MIDI Import Integration Tests
# =============================================================================


class TestScoreMidiImport:
    """Integration tests for Score.from_midi_file."""

    def _create_test_midi(self, path: Path) -> None:
        """Create a simple test MIDI file using our writer."""
        from aldakit.midi.smf import write_midi_file

        seq = MidiSequence(
            notes=[
                MidiNote(
                    pitch=60, velocity=100, start_time=0.0, duration=0.5, channel=0
                ),
                MidiNote(
                    pitch=62, velocity=100, start_time=0.5, duration=0.5, channel=0
                ),
                MidiNote(
                    pitch=64, velocity=100, start_time=1.0, duration=0.5, channel=0
                ),
            ],
            tempo_changes=[MidiTempoChange(bpm=120.0, time=0.0)],
        )
        write_midi_file(seq, path)

    def test_import_midi_file(self, tmp_path):
        """Import a MIDI file and verify basic properties."""
        midi_path = tmp_path / "test.mid"
        self._create_test_midi(midi_path)

        score = Score.from_midi_file(midi_path)
        assert score is not None
        assert score.ast is not None
        assert score.duration > 0

    def test_import_via_from_file(self, tmp_path):
        """Import via Score.from_file with .mid extension."""
        midi_path = tmp_path / "test.mid"
        self._create_test_midi(midi_path)

        score = Score.from_file(midi_path)
        assert score is not None

    def test_to_alda_after_import(self, tmp_path):
        """Convert imported MIDI to Alda source."""
        midi_path = tmp_path / "test.mid"
        self._create_test_midi(midi_path)

        score = Score.from_midi_file(midi_path)
        alda_source = score.to_alda()

        # Should contain some notes
        assert len(alda_source) > 0
        # Should have piano or instrument name
        assert ":" in alda_source

    def test_repr_for_midi_import(self, tmp_path):
        """Repr shows from_midi_file for imported scores."""
        midi_path = tmp_path / "test.mid"
        self._create_test_midi(midi_path)

        score = Score.from_midi_file(midi_path)
        repr_str = repr(score)

        assert "from_midi_file" in repr_str
        assert "test.mid" in repr_str

    def test_play_imported_midi(self, tmp_path):
        """Imported MIDI can be played."""
        midi_path = tmp_path / "test.mid"
        self._create_test_midi(midi_path)

        # Mock the backend to avoid actual MIDI playback
        with patch("aldakit.score.LibremidiBackend") as mock_backend:
            mock_instance = MagicMock()
            mock_backend.return_value.__enter__.return_value = mock_instance
            mock_instance.is_playing.return_value = False

            score = Score.from_midi_file(midi_path)
            score.play()

            assert mock_instance.play.call_count == 1

    def test_save_imported_as_alda(self, tmp_path):
        """Save imported MIDI as Alda file."""
        midi_path = tmp_path / "test.mid"
        self._create_test_midi(midi_path)

        score = Score.from_midi_file(midi_path)
        alda_path = tmp_path / "output.alda"
        score.save(alda_path)

        assert alda_path.exists()
        content = alda_path.read_text(encoding="utf-8")
        assert len(content) > 0

    def test_save_imported_as_midi(self, tmp_path):
        """Re-save imported MIDI as MIDI file."""
        midi_path = tmp_path / "test.mid"
        self._create_test_midi(midi_path)

        score = Score.from_midi_file(midi_path)
        output_path = tmp_path / "output.mid"
        score.save(output_path)

        assert output_path.exists()
        # Verify it's a valid MIDI file
        content = output_path.read_bytes()
        assert content[:4] == b"MThd"


class TestRoundTrip:
    """Test round-trip conversion: compose -> MIDI -> import -> Alda."""

    def test_simple_melody_roundtrip(self, tmp_path):
        """Simple melody survives round-trip."""
        from aldakit.compose import part, note, tempo

        # Create a simple score
        original = Score.from_elements(
            part("piano"),
            tempo(120),
            note("c", duration=4),
            note("d", duration=4),
            note("e", duration=4),
        )

        # Save to MIDI
        midi_path = tmp_path / "roundtrip.mid"
        original.save(midi_path)

        # Import back
        imported = Score.from_midi_file(midi_path)

        # Should have notes
        assert imported.duration > 0

        # Should produce Alda output
        alda = imported.to_alda()
        assert "c" in alda.lower() or "d" in alda.lower() or "e" in alda.lower()


# =============================================================================
# Hostile and unusual SMF input
# =============================================================================


def _smf(track: bytes, tpb: int = 480) -> bytes:
    import struct

    header = b"MThd" + struct.pack(">IHHH", 6, 1, 1, tpb)
    return header + b"MTrk" + struct.pack(">I", len(track)) + track


_NOTE = b"\x00\x90\x3c\x40\x83\x60\x80\x3c\x00"
_EOT = b"\x00\xff\x2f\x00"


class TestHostileSmf:
    def _read(self, tmp_path, data: bytes):
        path = tmp_path / "in.mid"
        path.write_bytes(data)
        return read_midi_file(path)

    def test_meta_event_longer_than_255_bytes(self, tmp_path):
        meta = b"\x00\xff\x01\x82\x2c" + b"a" * 300
        assert len(self._read(tmp_path, _smf(meta + _NOTE + _EOT)).notes) == 1

    def test_sysex_longer_than_255_bytes(self, tmp_path):
        sysex = b"\x00\xf0\x82\x2c" + b"a" * 300
        assert len(self._read(tmp_path, _smf(sysex + _NOTE + _EOT)).notes) == 1

    def test_restruck_pitch_keeps_both_notes(self, tmp_path):
        # on 0, on 240, off 480, off 720 at 480 tpb and 120 bpm.
        track = (
            b"\x00\x90\x3c\x40"
            b"\x81\x70\x90\x3c\x41"
            b"\x81\x70\x80\x3c\x00"
            b"\x81\x70\x80\x3c\x00"
        )
        notes = self._read(tmp_path, _smf(track + _EOT)).notes
        assert [(n.velocity, n.start_time, n.duration) for n in notes] == [
            (64, 0.0, 0.5),
            (65, 0.25, 0.5),
        ]

    def test_aldas_overlapping_notes_round_trip(self, tmp_path):
        from aldakit import generate_midi, parse
        from aldakit.midi.smf import write_midi_file

        path = tmp_path / "overlap.mid"
        sequence = generate_midi(parse("piano: (quant 200) c c"))
        write_midi_file(sequence, path)
        read = read_midi_file(path).notes
        assert [(n.start_time, n.duration) for n in read] == pytest.approx(
            [(n.start_time, n.duration) for n in sequence.notes], abs=0.002
        )

    def test_data_byte_over_127_raises_parse_error(self, tmp_path):
        with pytest.raises(MidiParseError, match="over 127"):
            self._read(tmp_path, _smf(b"\x00\x90\xc8\x40" + _EOT))

    def test_format_2_raises_parse_error(self, tmp_path):
        data = bytearray(_smf(_NOTE + _EOT))
        data[9] = 2
        with pytest.raises(MidiParseError, match="format 2"):
            self._read(tmp_path, bytes(data))

    def test_zero_tempo_raises_parse_error(self, tmp_path):
        tempo0 = b"\x00\xff\x51\x03\x00\x00\x00"
        with pytest.raises(MidiParseError):
            self._read(tmp_path, _smf(tempo0 + _NOTE + _EOT))

    def test_zero_time_division_raises_parse_error(self, tmp_path):
        with pytest.raises(MidiParseError):
            self._read(tmp_path, _smf(_NOTE + _EOT, tpb=0))

    def test_many_tempo_changes_read_in_linear_time(self, tmp_path):
        # The tempo lookup walked every earlier change: this took 71.6 s.
        import time

        step = b"\x00\xff\x51\x03\x07\xa1\x20\x01\x90\x3c\x40\x01\x80\x3c\x00"
        data = _smf(step * 20000 + _EOT)
        start = time.perf_counter()
        sequence = self._read(tmp_path, data)
        assert len(sequence.notes) == 20000
        assert time.perf_counter() - start < 10

    def test_tempo_map_places_notes_after_a_change(self, tmp_path):
        # 120 bpm, then 60 bpm from beat 1: a note at beat 2 is at 1.5 s.
        track = (
            b"\x00\x90\x3c\x40\x83\x60\x80\x3c\x00"  # beat 0-1
            b"\x00\xff\x51\x03\x0f\x42\x40"  # 60 bpm at beat 1
            b"\x83\x60\x90\x3e\x40\x83\x60\x80\x3e\x00"  # beat 2-3
        )
        notes = self._read(tmp_path, _smf(track + _EOT)).notes
        assert [round(n.start_time, 3) for n in notes] == [0.0, 1.5]
        assert round(notes[1].duration, 3) == 1.0


# =============================================================================
# midi_to_ast fidelity
# =============================================================================


def _round_trip(notes, tempos=()):
    from aldakit import generate_midi

    sequence = MidiSequence(
        notes=[
            MidiNote(pitch=p, velocity=100, start_time=s, duration=d, channel=0)
            for p, s, d in notes
        ],
        tempo_changes=[MidiTempoChange(bpm=b, time=t) for t, b in tempos],
    )
    out = generate_midi(midi_to_ast(sequence))
    return sorted((n.pitch, round(n.start_time, 3)) for n in out.notes), out


class TestMidiToAstFidelity:
    def test_chord_members_keep_their_octaves(self):
        notes, _ = _round_trip([(60, 0, 0.5), (72, 0, 0.5)])
        assert notes == [(60, 0.0), (72, 0.0)]

    def test_mid_file_tempo_change(self):
        notes, _ = _round_trip(
            [(60, 0, 0.5), (64, 1.0, 1.0), (65, 2.0, 0.5)], tempos=[(0, 120), (1.0, 60)]
        )
        assert notes == [(60, 0.0), (64, 1.0), (65, 2.0)]

    def test_long_notes_are_tied_not_clamped(self):
        notes, out = _round_trip([(60, 0, 4.0), (62, 5.0, 0.5)])
        assert notes == [(60, 0.0), (62, 5.0)]
        # 8 beats at 120 bpm, at the default 90% quantization.
        assert round(out.notes[0].duration, 3) == 3.6

    def test_overlapping_notes_keep_their_starts(self):
        notes, _ = _round_trip([(48, 0, 2.0), (60, 0.5, 0.5), (62, 1.0, 0.5)])
        assert notes == [(48, 0.0), (60, 0.5), (62, 1.0)]

    def test_lowest_octave(self):
        notes, _ = _round_trip([(5, 0, 0.5)])
        assert notes == [(5, 0.0)]
