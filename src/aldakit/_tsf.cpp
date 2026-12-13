/**
 * TinySoundFont + miniaudio nanobind wrapper for aldakit.
 *
 * Provides direct audio synthesis from MIDI events using SoundFont files.
 */

// Prevent Windows headers from defining min/max macros
#ifdef _WIN32
#define NOMINMAX
#endif

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

// TinySoundFont implementation
#define TSF_IMPLEMENTATION
#include "tsf.h"

// miniaudio implementation
#define MINIAUDIO_IMPLEMENTATION
#define MA_NO_ENCODING   // We don't need encoding
#define MA_NO_GENERATION // We don't need generation
#include "miniaudio.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals; // For _a suffix

/**
 * A scheduled MIDI note event.
 */
struct ScheduledNote {
    int channel;
    int key;
    float velocity;    // 0.0 - 1.0
    double start_time; // seconds
    double end_time;   // seconds
};

/**
 * A scheduled program change event.
 */
struct ScheduledProgram {
    int channel;
    int program;
    double time;
};

/**
 * A scheduled MIDI control change event.
 */
struct ScheduledControl {
    int channel;
    int control;
    int value;
    double time;
};

/**
 * One note's start or end, in the order the synthesis loop applies them.
 */
struct NoteEvent {
    double time;
    size_t note; // index into scheduled_notes_
    bool on;
};

/**
 * TinySoundFont player with miniaudio backend.
 *
 * Provides scheduled MIDI playback with direct audio output.
 */
class TsfPlayer {
public:
    static constexpr int SAMPLE_RATE = 44100;
    static constexpr float TAIL_SECONDS = 0.5f; // Release tail after last note
    static constexpr int DRUM_CHANNEL = 9; // General MIDI percussion channel
    static constexpr int RENDER_BLOCK_FRAMES = 1024; // Offline render block
    static constexpr float MUTE_DB = -100.0f;        // Effectively silent

    TsfPlayer()
        : tsf_(nullptr)
        , device_initialized_(false)
        , playing_(false)
        , current_time_(0.0)
        , max_end_time_(0.0)
        , global_gain_(1.0f)
        , last_peak_(0.0f)
    {
        std::memset(&device_, 0, sizeof(device_));
    }

    ~TsfPlayer()
    {
        stop();
        if (device_initialized_) {
            ma_device_uninit(&device_);
        }
        if (tsf_) {
            tsf_close(tsf_);
        }
    }

    // Non-copyable
    TsfPlayer(const TsfPlayer&) = delete;
    TsfPlayer& operator=(const TsfPlayer&) = delete;

    /**
     * Load a SoundFont file.
     */
    bool load_soundfont(const std::string& path)
    {
        std::lock_guard<std::mutex> lock(mutex_);

        if (tsf_) {
            tsf_close(tsf_);
            tsf_ = nullptr;
        }

        tsf_ = tsf_load_filename(path.c_str());
        if (!tsf_) {
            return false;
        }

        // Configure output: stereo interleaved, 44.1kHz
        apply_gain();

        return true;
    }

    /**
     * Check if a SoundFont is loaded.
     */
    bool is_loaded() const { return tsf_ != nullptr; }

    /**
     * Get the number of presets in the loaded SoundFont.
     */
    int preset_count() const
    {
        if (!tsf_)
            return 0;
        return tsf_get_presetcount(tsf_);
    }

    /**
     * Get preset name by index.
     */
    std::string preset_name(int index) const
    {
        if (!tsf_ || index < 0 || index >= preset_count()) {
            return "";
        }
        const char* name = tsf_get_presetname(tsf_, index);
        return name ? name : "";
    }

    /**
     * Set the global gain (volume).
     */
    void set_gain(float gain)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        global_gain_ = std::max(0.0f, std::min(2.0f, gain));
        apply_gain();
    }

    /**
     * Schedule a program change.
     */
    void schedule_program(int channel, int program, double time)
    {
        check_channel(channel);
        check_data("program", program);
        check_time("time", time);
        std::lock_guard<std::mutex> lock(mutex_);
        ScheduledProgram pc;
        pc.channel = channel;
        pc.program = program;
        pc.time = time;
        scheduled_programs_.push_back(pc);
    }

    /**
     * Schedule a MIDI control change (pan, volume, expression, ...).
     */
    void schedule_control(int channel, int control, int value, double time)
    {
        check_channel(channel);
        check_data("control", control);
        check_data("value", value);
        check_time("time", time);
        std::lock_guard<std::mutex> lock(mutex_);
        ScheduledControl cc;
        cc.channel = channel;
        cc.control = control;
        cc.value = value;
        cc.time = time;
        scheduled_controls_.push_back(cc);
    }

    /**
     * Schedule a note. Scheduled events take effect at the next play() or
     * render_pcm16(), which sort them.
     */
    void schedule_note(int channel, int key, float velocity, double start_time,
                       double duration)
    {
        check_channel(channel);
        check_data("key", key);
        check_time("start_time", start_time);
        check_time("duration", duration);
        std::lock_guard<std::mutex> lock(mutex_);
        ScheduledNote note;
        note.channel = channel;
        note.key = key;
        note.velocity = std::max(0.0f, std::min(1.0f, velocity));
        note.start_time = start_time;
        note.end_time = start_time + duration;
        scheduled_notes_.push_back(note);
        max_end_time_ = std::max(max_end_time_, note.end_time);
    }

    /**
     * Clear all scheduled events.
     */
    void clear_schedule()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        scheduled_notes_.clear();
        scheduled_programs_.clear();
        scheduled_controls_.clear();
        note_events_.clear();
        current_time_ = 0.0;
        max_end_time_ = 0.0;
    }

    /**
     * Get the total duration of scheduled notes.
     */
    double duration() const { return max_end_time_; }

    /**
     * Start playback.
     */
    bool play()
    {
        if (!tsf_)
            return false;
        if (playing_)
            return true;

        // Initialize audio device if needed
        if (!device_initialized_) {
            ma_device_config config = ma_device_config_init(
                ma_device_type_playback);
            config.playback.format = ma_format_f32;
            config.playback.channels = 2;
            config.sampleRate = SAMPLE_RATE;
            config.dataCallback = audio_callback;
            config.pUserData = this;
            config.periodSizeInFrames = 512; // Low latency

            if (ma_device_init(nullptr, &config, &device_) != MA_SUCCESS) {
                return false;
            }
            device_initialized_ = true;
        }

        // Reset playback state
        {
            std::lock_guard<std::mutex> lock(mutex_);
            rewind();
        }

        playing_ = true;

        if (ma_device_start(&device_) != MA_SUCCESS) {
            playing_ = false;
            return false;
        }

        return true;
    }

    /**
     * Stop playback.
     */
    void stop()
    {
        // Also after playback ended by itself: the device is still started.
        if (device_initialized_ && ma_device_is_started(&device_)) {
            ma_device_stop(&device_);
        }
        playing_ = false;

        std::lock_guard<std::mutex> lock(mutex_);
        if (tsf_) {
            tsf_note_off_all(tsf_);
        }
    }

    /**
     * Check if currently playing.
     */
    bool is_playing()
    {
        // Playback ends inside the audio callback, which cannot stop its own
        // device. Stop it here, so a finished player does not keep the
        // output stream open rendering silence.
        if (!playing_ && device_initialized_ && ma_device_is_started(&device_)) {
            ma_device_stop(&device_);
        }
        return playing_;
    }

    /**
     * Get current playback time.
     */
    double current_time() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return current_time_;
    }

    /**
     * The rate the synthesizer renders at, in samples per second.
     */
    int sample_rate() const { return SAMPLE_RATE; }

    /**
     * Loudest sample of the last render, before clamping.
     *
     * Above 1.0 means the render clipped and wants a lower gain.
     */
    float last_render_peak() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return last_peak_;
    }

    /**
     * Render the schedule to audio without an output device.
     *
     * Runs the same event and synthesis loop the device callback uses, but
     * as fast as the CPU allows rather than in real time, and returns the
     * result as interleaved stereo 16-bit PCM ready for a WAV data chunk.
     * The schedule is left rewound, so the player can render or play again.
     *
     * @param tail_seconds Extra time rendered after the last note ends, for
     *                     release tails and reverb. Negative values are
     *                     treated as zero.
     */
    nb::bytes render_pcm16(double tail_seconds)
    {
        std::vector<int16_t> pcm;
        {
            // Release the GIL before taking the mutex: a Python thread that
            // holds the GIL may be waiting on the mutex.
            nb::gil_scoped_release release;
            std::lock_guard<std::mutex> lock(mutex_);
            render_pcm16_locked(tail_seconds, pcm);
        }
        return nb::bytes(reinterpret_cast<const char*>(pcm.data()),
                         pcm.size() * sizeof(int16_t));
    }

private:
    void render_pcm16_locked(double tail_seconds, std::vector<int16_t>& pcm)
    {
        if (!tsf_) {
            throw std::runtime_error("No SoundFont loaded");
        }
        if (playing_) {
            throw std::runtime_error("Cannot render while playing");
        }

        check_time("tail_seconds", std::max(0.0, tail_seconds));
        rewind();
        last_peak_ = 0.0f;

        const double total = duration() + std::max(0.0, tail_seconds);
        const size_t total_frames = static_cast<size_t>(
            total * static_cast<double>(SAMPLE_RATE) + 0.5);

        std::vector<float> block(static_cast<size_t>(RENDER_BLOCK_FRAMES) * 2);
        pcm.reserve(total_frames * 2);

        for (size_t done = 0; done < total_frames;) {
            const size_t frames = std::min(
                static_cast<size_t>(RENDER_BLOCK_FRAMES), total_frames - done);
            render_frames(block.data(), static_cast<ma_uint32>(frames));
            for (size_t i = 0; i < frames * 2; ++i) {
                // Clamp before scaling: a loud SoundFont can drive the mix
                // past full scale, and wrapping it would be heard as a click.
                // The unclamped peak is kept so the caller can report that
                // the render clipped and suggest a lower gain.
                last_peak_ = std::max(last_peak_, std::abs(block[i]));
                const float sample = std::max(-1.0f, std::min(1.0f, block[i]));
                pcm.push_back(static_cast<int16_t>(sample * 32767.0f));
            }
            done += frames;
        }

        rewind();
    }

    // Out-of-range values reach TinySoundFont unchecked: a negative channel
    // indexes before its channel array. invalid_argument becomes ValueError.
    static void check_channel(int channel)
    {
        if (channel < 0 || channel > 15) {
            throw std::invalid_argument(
                "channel must be 0-15, not " + std::to_string(channel));
        }
    }

    static void check_data(const char* name, int value)
    {
        if (value < 0 || value > 127) {
            throw std::invalid_argument(std::string(name)
                                        + " must be 0-127, not "
                                        + std::to_string(value));
        }
    }

    // Times are seconds and become frame counts, so they must be finite.
    // A day bounds the size of a render.
    static void check_time(const char* name, double seconds)
    {
        if (!std::isfinite(seconds) || seconds < 0.0 || seconds > 86400.0) {
            throw std::invalid_argument(std::string(name)
                                        + " must be between 0 and 86400 seconds");
        }
    }

    static void audio_callback(ma_device* device, void* output,
                               const void* /* input */, ma_uint32 frame_count)
    {
        auto* player = static_cast<TsfPlayer*>(device->pUserData);
        player->render_audio(static_cast<float*>(output), frame_count);
    }

    /**
     * Apply the global gain as a volume factor. Caller holds the mutex.
     *
     * tsf_set_output takes decibels, where 0 is unity and a factor of 1.0
     * would mean a 12% boost; tsf_set_volume takes the factor this class
     * documents, where 1.0 is unity. It divides by the factor, so zero is
     * handled as an explicit mute rather than passed on.
     */
    void apply_gain()
    {
        if (!tsf_)
            return;
        if (global_gain_ <= 0.0f) {
            tsf_set_output(tsf_, TSF_STEREO_INTERLEAVED, SAMPLE_RATE, MUTE_DB);
            return;
        }
        tsf_set_output(tsf_, TSF_STEREO_INTERLEAVED, SAMPLE_RATE, 0.0f);
        tsf_set_volume(tsf_, global_gain_);
    }

    /**
     * Return the schedule to the start. Caller holds the mutex.
     */
    void rewind()
    {
        current_time_ = 0.0;
        next_program_ = next_control_ = next_note_event_ = 0;

        // Sorted once here so each sample looks only at the next due event.
        // Scanning every event per sample made synthesis O(events) per
        // sample, and real-time playback failed past about 5,000 notes.
        auto by_time = [](const auto& a, const auto& b) {
            return a.time < b.time;
        };
        std::stable_sort(scheduled_programs_.begin(),
                         scheduled_programs_.end(), by_time);
        std::stable_sort(scheduled_controls_.begin(),
                         scheduled_controls_.end(), by_time);
        note_events_.clear();
        note_events_.reserve(scheduled_notes_.size() * 2);
        for (size_t i = 0; i < scheduled_notes_.size(); ++i) {
            note_events_.push_back({scheduled_notes_[i].start_time, i, true});
            note_events_.push_back({scheduled_notes_[i].end_time, i, false});
        }
        // At one time, schedule order, and a note's start before its end.
        std::stable_sort(note_events_.begin(), note_events_.end(),
                         [](const NoteEvent& a, const NoteEvent& b) {
                             if (a.time != b.time)
                                 return a.time < b.time;
                             if (a.note != b.note)
                                 return a.note < b.note;
                             return a.on && !b.on;
                         });

        if (!tsf_)
            return;
        tsf_reset(tsf_);
        // General MIDI reserves channel 10 (9 zero-indexed) for percussion,
        // where note numbers select drums from bank 128.
        tsf_channel_set_bank_preset(tsf_, DRUM_CHANNEL, 128, 0);
    }

    void render_audio(float* output, ma_uint32 frame_count)
    {
        std::lock_guard<std::mutex> lock(mutex_);

        if (!tsf_ || !playing_) {
            std::memset(output, 0, frame_count * 2 * sizeof(float));
            return;
        }

        render_frames(output, frame_count);

        // Complete once every note has ended and the tail has elapsed.
        if (scheduled_notes_.empty()
            || (next_note_event_ == note_events_.size()
                && current_time_ > duration() + TAIL_SECONDS)) {
            playing_ = false;
        }
    }

    /**
     * Apply every event that has come due and synthesize frame_count frames.
     *
     * This is the whole of the synthesis loop, shared by real-time playback
     * and offline rendering so that a rendered file and the sound coming out
     * of the speakers cannot drift apart. Caller holds the mutex.
     */
    void render_frames(float* output, ma_uint32 frame_count)
    {
        const double time_per_sample = 1.0 / static_cast<double>(SAMPLE_RATE);

        for (ma_uint32 i = 0; i < frame_count; ++i) {
            // Program changes, then control changes, then notes, as each
            // comes due.
            for (; next_program_ < scheduled_programs_.size()
                   && current_time_ >= scheduled_programs_[next_program_].time;
                 ++next_program_) {
                const auto& pc = scheduled_programs_[next_program_];
                if (pc.channel != DRUM_CHANNEL) {
                    tsf_channel_set_presetindex(tsf_, pc.channel, pc.program);
                }
            }
            for (; next_control_ < scheduled_controls_.size()
                   && current_time_ >= scheduled_controls_[next_control_].time;
                 ++next_control_) {
                const auto& cc = scheduled_controls_[next_control_];
                tsf_channel_midi_control(tsf_, cc.channel, cc.control,
                                         cc.value);
            }
            for (; next_note_event_ < note_events_.size()
                   && current_time_ >= note_events_[next_note_event_].time;
                 ++next_note_event_) {
                const auto& event = note_events_[next_note_event_];
                const auto& note = scheduled_notes_[event.note];
                if (event.on) {
                    tsf_channel_note_on(tsf_, note.channel, note.key,
                                        note.velocity);
                } else {
                    tsf_channel_note_off(tsf_, note.channel, note.key);
                }
            }

            // Render one stereo sample
            tsf_render_float(tsf_, output + (i * 2), 1, 0);
            current_time_ += time_per_sample;
        }
    }

    tsf* tsf_;
    ma_device device_;
    bool device_initialized_;
    std::atomic<bool> playing_;
    double current_time_;
    double max_end_time_;
    float global_gain_;
    float last_peak_;

    std::vector<ScheduledNote> scheduled_notes_;
    std::vector<ScheduledProgram> scheduled_programs_;
    std::vector<ScheduledControl> scheduled_controls_;
    std::vector<NoteEvent> note_events_; // built by rewind()
    size_t next_program_ = 0;
    size_t next_control_ = 0;
    size_t next_note_event_ = 0;
    mutable std::mutex mutex_;
};


NB_MODULE(_tsf, m)
{
    m.doc() = "TinySoundFont audio synthesis backend for aldakit";

    nb::class_<TsfPlayer>(
        m, "TsfPlayer", "SoundFont synthesizer with scheduled MIDI playback.")
        .def(nb::init<>())
        .def("load_soundfont", &TsfPlayer::load_soundfont, "path"_a,
             "Load a SoundFont file (.sf2). Returns True on success.")
        .def("is_loaded", &TsfPlayer::is_loaded,
             "Check if a SoundFont is loaded.")
        .def("preset_count", &TsfPlayer::preset_count,
             "Get the number of presets in the loaded SoundFont.")
        .def("preset_name", &TsfPlayer::preset_name, "index"_a,
             "Get the name of a preset by index.")
        .def("set_gain", &TsfPlayer::set_gain, "gain"_a,
             "Set global gain (0.0 - 2.0, default 1.0).")
        .def("schedule_program", &TsfPlayer::schedule_program, "channel"_a,
             "program"_a, "time"_a, "Schedule a program change.")
        .def("schedule_control", &TsfPlayer::schedule_control, "channel"_a,
             "control"_a, "value"_a, "time"_a,
             "Schedule a MIDI control change (e.g. control 10 for pan)")
        .def("schedule_note", &TsfPlayer::schedule_note, "channel"_a, "key"_a,
             "velocity"_a, "start_time"_a, "duration"_a,
             "Schedule a note (velocity 0.0-1.0, times in seconds).")
        .def("clear_schedule", &TsfPlayer::clear_schedule,
             "Clear all scheduled events.")
        .def("duration", &TsfPlayer::duration,
             "Get total duration of scheduled notes in seconds.")
        .def("play", &TsfPlayer::play,
             "Start playback. Returns True on success.")
        .def("stop", &TsfPlayer::stop, "Stop playback.")
        .def("is_playing", &TsfPlayer::is_playing,
             "Check if currently playing.")
        .def("sample_rate", &TsfPlayer::sample_rate,
             "Samples per second the synthesizer renders at")
        .def("render_pcm16", &TsfPlayer::render_pcm16, "tail_seconds"_a = 0.5,
             "Render the schedule offline to interleaved stereo 16-bit PCM")
        .def("last_render_peak", &TsfPlayer::last_render_peak,
             "Loudest sample of the last render before clamping; >1.0 clipped")
        .def("current_time", &TsfPlayer::current_time,
             "Get current playback position in seconds.");
}
