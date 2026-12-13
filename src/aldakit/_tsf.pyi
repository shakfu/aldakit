

class TsfPlayer:
    """SoundFont synthesizer with scheduled MIDI playback."""

    def __init__(self) -> None: ...

    def load_soundfont(self, path: str) -> bool:
        """Load a SoundFont file (.sf2). Returns True on success."""

    def is_loaded(self) -> bool:
        """Check if a SoundFont is loaded."""

    def preset_count(self) -> int:
        """Get the number of presets in the loaded SoundFont."""

    def preset_name(self, index: int) -> str:
        """Get the name of a preset by index."""

    def set_gain(self, gain: float) -> None:
        """Set global gain (0.0 - 2.0, default 1.0)."""

    def schedule_program(self, channel: int, program: int, time: float) -> None:
        """Schedule a program change."""

    def schedule_control(self, channel: int, control: int, value: int, time: float) -> None:
        """Schedule a MIDI control change (e.g. control 10 for pan)"""

    def schedule_note(self, channel: int, key: int, velocity: float, start_time: float, duration: float) -> None:
        """Schedule a note (velocity 0.0-1.0, times in seconds)."""

    def clear_schedule(self) -> None:
        """Clear all scheduled events."""

    def duration(self) -> float:
        """Get total duration of scheduled notes in seconds."""

    def play(self) -> bool:
        """Start playback. Returns True on success."""

    def stop(self) -> None:
        """Stop playback."""

    def is_playing(self) -> bool:
        """Check if currently playing."""

    def sample_rate(self) -> int:
        """Samples per second the synthesizer renders at"""

    def render_pcm16(self, tail_seconds: float = 0.5) -> bytes:
        """Render the schedule offline to interleaved stereo 16-bit PCM"""

    def last_render_peak(self) -> float:
        """Loudest sample of the last render before clamping; >1.0 clipped"""

    def current_time(self) -> float:
        """Get current playback position in seconds."""
