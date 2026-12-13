# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.6.0]

### Changed

- **Only `cp312-abi3` wheels are released, and Python 3.12 is the minimum.** One wheel per platform replaces five per-version wheels and covers every later CPython. nanobind's stable ABI requires 3.12. Dropping 3.10 and 3.11 was chosen over shipping non-abi3 wheels for them. The CI test matrix runs 3.12 and 3.15 on every platform, and 3.13 on Linux.

- **An abi3 build fails if CMake cannot find the limited API.** It was optional. When it was missing, nanobind fell back to a per-version extension, and scikit-build-core still tagged the wheel abi3. CI also fails on any wheel not tagged `cp312-abi3`. cibuildwheel runs `abi3audit --strict` and tests the cp312 wheel on 3.13, 3.14 and 3.15.

- **`make typecheck` also runs the latest ty via `uvx`.** The locked ty is kept for the three-platform checks. ty 1.x reports errors 0.0.8 misses, and ignores mypy-style `# type: ignore[code]`. A new ty release can fail the target with no code change.

- **`LispListNode` subclasses `LispNode`.** A nested Lisp list is a Lisp element, so `isinstance(node, LispNode)` now matches it.

### Added

- **Python 3.15 support.** The cp312 abi3 wheel is tested on 3.15 by cibuildwheel, `make wheel-test` and the CI test matrix. The full test suite passes on 3.15.3 against the wheel. Free-threaded builds (`cp315t`) cannot load abi3 wheels, so they are not supported.

- **`make abi3audit` and `make wheel-test`** check the current version's abi3 wheel in `dist/`. The first audits it for non-stable-ABI symbols. The second imports it on 3.12 through 3.15. `make release` runs both.

- **Type stubs for the `_libremidi` and `_tsf` extensions.** ty saw them as untyped and the imports needed `# type: ignore`. `make stubs` regenerates them with nanobind's `stubgen`; `tests/test_stubs.py` fails if they drift from the built extensions.

- **Wheels carry the licences of bundled code.** The compiled libremidi, TinySoundFont, miniaudio and nanobind, and the vendored prompt_toolkit and wcwidth, were shipped without their notices, which their BSD and MIT licences require. `license` is now an SPDX expression covering them.

### Fixed

- **Alternate endings after a nested repeat.** An inner repeat reset the repetition number to 1 instead of restoring the outer one. In `[[c d]*2 e'1 f'2]*2`, the second pass played `e` instead of `f`.

- **Variables resolve their references when defined, as Alda does** ([`variable.go`](https://github.com/alda-lang/alda/blob/release-2.4.7/client/model/variable.go)). References used to resolve at use. `x = x x` recursed until `RecursionError`; it now doubles the earlier `x`. A reference to an undefined variable inside a definition is reported at the definition and dropped.

- **Malformed input raises `AldaParseError` with a position, not a Python exception.** The cases were:
  - a zero note length such as `c0` (`ZeroDivisionError`, and `--parse-only` accepted it)
  - a string or alias ending in a backslash (`IndexError`)
  - a malformed `'` range such as `'1-` or `'1,` (`ValueError`)
  - `(key-sig 'c)` (`AttributeError`), which is now ignored like other unreadable key signatures

  The REPL also reports any error from one line and keeps the session.

- **Scores that expand past 3,000,000 nodes raise `AldaGenerationError`, even when not strict.** `[c]*100000000`, or 25 variables each doubling the last, ran without end. The CLI and REPL report it as an error.

- **Generation was quadratic in note count.** Channel conflict detection copied the rest of the list for every run. 200,000 notes took 112 s and now take under 1 s.

- **Zero-length notes are not written to MIDI files.** Note-offs sort before note-ons at the same tick, so a `(quant 0)` or `0ms` note sounded to the end of the track.

- **Negative octaves are written as `(octave -1)`.** `o-1` scans as a variable name, so the serializer and compose `to_alda()` output played octave -1 notes as octave 4.

- **`read_midi_file` handles more valid and hostile files.**
  - A meta or SysEx event over 255 bytes no longer fails with `ValueError`.
  - A tempo of 0 or a time division of 0 raises `MidiParseError`, not `ZeroDivisionError`.
  - Converting a tick to seconds walked every earlier tempo change. A 420 KB file with 20,000 tempo changes took 72 s and now takes 0.3 s.

- **MIDI import keeps pitches and timing.** `midi_to_ast` had four defects:
  - Chord members took the first member's octave.
  - Every note was placed using the first tempo, while later tempo changes were still emitted.
  - Lengths over 6 beats were clamped to a dotted whole note, shifting all later notes.
  - An overlapping note was delayed until the previous one ended.

  Lengths are now tied, and overlapping notes go into separate voices. A tempo change inside a note still takes effect when the note ends.

- **The audio player's cost no longer grows with score length.** It checked every scheduled event on every sample, so real-time playback broke up past about 5,000 notes; 10,000 notes took 2.1 s per second of audio. Events are now sorted when playback starts, and the same render takes 0.01 s per second of audio. `render_pcm16` releases the GIL while rendering. `TsfBackend.play()` stops the current sequence first. Its docstring promised this, but notes from the previous sequence kept sounding.

- **The vendored prompt_toolkit no longer changes `sys.path`.** Importing `aldakit.repl` put `aldakit/ext` first on `sys.path`, so a later `import prompt_toolkit` anywhere in the process, IPython's included, got aldakit's copy. The copy's imports now name `aldakit.ext.prompt_toolkit`, as pip vendors its dependencies.

- **A Linux build without ALSA fails.** libremidi treats ALSA as optional, and the cibuildwheel install step ended in `|| true`. A failed header install would have built a Linux wheel with no MIDI output.

- **Failures to open a MIDI port are raised.** libremidi's error was discarded, so playback reported success and sent nothing. `aldakit repl --port NoSuch` now prints an error instead of a traceback. Opening a port's error text also no longer reads freed memory.

- **`aldakit.midi.backends.HAS_TSF` is `False` when the audio extension is missing.** It was always `True`. `tsf_backend` catches the failed `_tsf` import itself, so the fallback in `backends/__init__.py` never ran.

- **The audio player validates input and stops its device.**
  - Out-of-range channels, keys, programs and controllers, and non-finite times, raise `ValueError`. A negative channel indexed before TinySoundFont's channel array.
  - The output device stopped only on an explicit `stop()`. After playback ended by itself it kept rendering silence.
  - `TsfBackend.play()` raises if no output device starts. It used to return as if playing.

- **Stopping one of several concurrent playbacks ends its notes.** It sent no note-offs, and all-notes-off would cut the other slots. Two simultaneous `play()` calls could also claim the same slot.

- **Ctrl+C during playback stops it and keeps the REPL.** The stdlib frontend ran entries in raw mode, where Ctrl+C is a byte read only after playback. The prompt_toolkit frontend exited the session.

- **MIDI file tempos under 3.58 BPM and tick rounding.** The 3-byte tempo field overflowed, so `(tempo 1)` played at 6.2 BPM. Such tempos are clamped, and ticks are computed from the clamped value, so timing in seconds is kept. Times are rounded to ticks, not truncated, which removes a one-tick jitter.

- **Compose transforms follow what plays.**
  - `transpose` and `invert` read a note without an octave as octave 4 instead of the octave the notes before it set.
  - They and `augment`/`diminish` skipped repeats, crams, voices and variables, dropped chord dots and `Seq.metadata`, and ignored dotted notes without a length.
  - `augment` floored: a whole note doubled stayed a whole note. Lengths now scale exactly, using dots where needed, or raise `ValueError`.

- **Compose `to_alda()` matches the compose objects.** It truncated `500.7ms` to `500ms`, wrote `1e-05s` (read as three tokens), dropped the dots of later chord members, and ran a variable definition into the events after it.

- **`midi.transform.shift` and `trim` keep instrument, controllers and tempo.** Changes before the cut were dropped, so a trimmed violin at 60 BPM played as piano at 120. The last change of each kind is now kept at time 0.

- **REPL history survives concurrent sessions and unwritable files.** Saving rewrote the file from memory, dropping other sessions' entries, and replaced a symlinked file with a regular one. A failed save raised from a `finally` block and could hide the original error.

- **Malformed config files are reported with their path.** A file without `[aldakit]` raised `MissingSectionHeaderError`, which every command let through as a traceback. A tempo of 0 or less is refused.

- **Malformed attribute arguments are reported.** They were dropped or misread with no diagnostic, against the policy in `docs/dev/alda-deviations.md` (D2). Each now gives `invalid-attribute-value` and is skipped:
  - a missing or non-numeric argument: `(tempo "x")`, `(vol)`;
  - extra arguments: `(tempo 60 90)`, and `(vol 1e3)`, which scans as `1` and `e3`;
  - a non-integer octave, transposition or MIDI channel: `(octave 1.5)` acted as 1;
  - an unreadable key signature. `"z major"` was ignored, `"f+ minor"` read as a lone F sharp, and `'(e flat b)` dropped the `b`.

- **Key signature strings take key names and double accidentals.** `(key-sig "f+ minor")` gives F sharp minor. `"f++"` and `'(f (sharp sharp))` are double sharps; they gave one sharp.

- **Invalid repetition ranges are syntax errors.** `c'0` and the reversed `c'3-1` were accepted and never played.

- **Parts with different instruments sounding at once on one `(midi-channel N)` are reported** as `shared-midi-channel`. Each note's program change cut off the other part's instrument. Parts that take turns on a channel are not reported, because the program is re-sent at each change of hands.

- **CLI file errors print a message, not a traceback.** This covers a directory or non-UTF-8 file as input, and `-o` into a missing directory. "Saved to" now goes to stderr with the other status lines.

- **The REPL's `:tempo` applies to an entry that declares a part.** The prefix `(tempo N)` created an implicit part, so `piano: c` played at 120 BPM whatever the setting. The prefix is now `(tempo! N)`. `:save` records a `(tempo! N)` line where the tempo changed, so the saved score plays as heard.

- **`drunk_walk` no longer drifts down, and `bias` works.** Steps were floored, a mean of -0.22 semitones per step, and `bias` below `1/max_step` truncated to 0. `bias` now moves the most likely step. `min_pitch == max_pitch` raised `ZeroDivisionError`. `rest_probability` kept a note's length but dropped its dots.

- **SoundFont downloads are atomic.** The partial file is written beside the target and renamed into place. A Ctrl+C left up to 148 MB in the system temp directory, and an interrupted move could leave a truncated file that later runs trusted.

- **Exiting during playback ends sounding notes.** Slot threads are daemons, so exit killed them before their note-offs.

- **MIDI file reading:**
  - A re-struck pitch lost its first note. Note-offs now close notes first in, first out, so the on-on-off-off overlaps aldakit and Alda write read back exactly.
  - Data bytes over 127 raise `MidiParseError`; they gave pitches such as 200.
  - Format 2 files raise `MidiParseError`. Their independent sequences were merged as if simultaneous.

- **On macOS, MIDI ports share one CoreMIDI client per process.** Each port created and disposed its own. CoreMIDI can refuse new clients, and libremidi reports this as "Transport endpoint is not connected". One client per process is Apple's guidance. The refusal could not be reproduced on demand, so this reduces client churn rather than proving a fix.

- **The terminal REPL measures display columns.** CJK and emoji take two columns, so wrapping and the cursor were misplaced.

- **`midi.transform.swing` docs.** The docstring swapped 0.33 and 0.5, and called a quarter-note grid a half note.

- **The prerelease CI job fails if the version's tag exists.** It force-moved the tag, which could silently retarget a published release.

- **`make clean` removes per-version extension builds from `src/aldakit`.** They sort before `.abi3.so`, so under `PYTHONPATH=src` a stale build loaded.

- **Windows builds with MSVC 19.52.** It reports `T` undeclared in libremidi's `system_error2.hpp`, so the Windows CI jobs failed to compile. The vendored header carries upstream's fix, [celtera/libremidi@1f62921](https://github.com/celtera/libremidi/commit/1f62921); a full libremidi upgrade was left for a later release.

- **`make release` builds macOS wheels for macOS 11.** It did not set `MACOSX_DEPLOYMENT_TARGET`, so a local wheel took the build host's version. Built on macOS 26, it was tagged `macosx_26_0` and refused by pip on any earlier macOS. CI already set the variable.

## [0.5.0]

aldakit's output is now checked against Alda 2.4.7 itself, and all 60 example and shared-suite scores match it. The first comparison found the defects fixed below. **16 examples play different notes or timings**, every part's level changes with the new CC 11 default, and the golden MIDI and audio fixtures are regenerated.

### Added

- **Conformance with Alda is tested.** `tests/alda_reference/2.4.7/` holds `alda export` output for every example and shared-suite score. `tests/test_alda_reference.py` fails on any difference not listed in `docs/dev/alda-deviations.md`, without needing Alda installed. `scripts/alda_diff.py` (`make alda-diff`) reports differences and creates missing exports when Alda is installed.

- **The shared suite records Alda's output.** `tests/shared_suite/*.expected` were snapshots of aldakit, which other implementations copy. `scripts/gen_shared_suite.py` (`make shared-suite`) now writes them from Alda's exports; `--examples DIR` writes the same for `examples/`. Values carry tick rounding, so compare with a tolerance (10 ms covers every file). Channels follow Alda's numbering, and a note at volume 0 is absent, because MIDI cannot carry it; `tests/shared_suite/README.md` gives the rules.

- **Strict generation.** `MidiGenerator(strict=True)`, `generate_midi(..., strict=True)`, `Score(..., strict=True)` and `--strict` on `play`, `eval` and `render` raise `AldaGenerationError` on the first diagnostic, as Alda stops on these errors. By default aldakit still reports and continues.

- **Input Alda refuses is reported.** An attribute value outside Alda's range reports `invalid-attribute-value` and is ignored rather than clamped: volume, pan or track volume outside 0-100, negative `quant`, and a non-positive tempo or duration. A score using named and unnamed instances of one instrument reports `ambiguous-instance`. Both are lint errors. `tests/shared_suite/09_volume.alda` and `11_parts.alda` used both and are now valid Alda.

### Changed

- **`track-volume` is sent as CC 11, and every channel starts at Alda's pan and track volume.** aldakit sent CC 7, and sent no pan or level until a score set one, so a channel kept the previous user's values on a live synth. Each channel now gets pan 64 and CC 11 = 100 with its first note, as in Alda. Parts that never set `track-volume` are quieter than before.

- **Program and controller changes are sent with the note that needs them**, when the channel's value differs, as Alda sends them. aldakit sent them at the part's declaration or at the attribute. Two parts pinned to one channel with `(midi-channel N)` overrode each other's instrument: `examples/midi-channel-management-2.alda` played its piano as a guitar. Voices with different pans on one channel overrode each other the same way.

- **Unknown backend names are rejected.** `Score.play(backend=...)` and the config file's `backend` key accepted any string and treated everything but `"audio"` as MIDI, so `backend = Audio` or a typo silently played through MIDI. Both now raise `ValueError`. The CLI reports an invalid config file as an error instead of a traceback; this also covers a non-integer `tempo`.

- **Plain `ruff check` and `ty check` now match CI.** Ruff excludes `thirdparty/`, and ty checks only `src/aldakit`. CMake's minimum Python is raised from 3.8 to 3.10 to match `requires-python`.

### Fixed

- **The Windows build failed to configure.** libremidi's Windows MIDI Services back-end downloads a MIDI 2 preview NuGet package from Microsoft's GitHub releases at configure time, and Microsoft removed it (404), so the build stopped at a missing `.winmd`. aldakit uses only libremidi's MIDI 1.0 default, WinMM, so the Windows MIDI Services and UWP back-ends are now disabled, and the Windows build downloads nothing.

- **A chord advanced by its longest note.** `docs/alda-language/chords.md` says the next event follows the shortest. A rest in a chord also counts, and no longer moves the chord's later notes.

- **Cram expressions ignored the lengths inside them.** `{d+16 e4}4` gave the sixteenth a fixed share and left the quarter unscaled. Inner lengths are now scaled by the cram's duration over their sum, so they keep their proportions; nested crams multiply. A cram's own duration becomes the default for the next note.

- **Voices shared one part state.** A tempo, octave, key signature or volume set in one voice leaked into the next, and a repeated voice number restarted at the start of the group. Each voice now starts from a copy of the part, a repeated number continues, and the voice that finishes last carries its state past `V0:`.

- **`midi-bass+lead:` did not parse.** Alda allows `+` in names, and its instrument list uses it for program 87; the scanner stopped at the `+`. A test now declares every documented instrument name in a score.

- **A note still sounding after a voice group could be cut off.** With `quant` above 100 a note from inside a voice group can outlast the group; when the part then played the same pitch, the new note-on on the same channel ended it. Alda sounds both, because it moves the part to a new channel after every voice group. aldakit now moves the part only when such an overlap occurs.

- **`quant` was capped at 100.** Alda accepts any non-negative value; `examples/key_signature.alda` uses 200.

- **Volume, pan and track volume were truncated.** Alda rounds: pan 50 is 64, not 63. The dynamics table now holds Alda's velocities rather than conversions of the rounded volumes in the docs, which changes `ppppp`, `pp`, `p` and `mp` by one.

- **The tempo map had duplicate and wrong entries.** A tempo at time 0 added a second event beside the default, and every part's local tempo was written. The map is now Alda's: the first declared part's changes, overridden by `tempo!`. Note timing is unchanged.

- **`Score.save()` matched suffixes case-sensitively.** `save("SONG.ALDA")` wrote MIDI bytes to a file named as Alda source. Suffixes are now compared case-insensitively, as `Score.from_file` already did.

- **On Windows the terminal frontend could not be driven by the stream it was given.** `TerminalMode` and the key source both worked on the process's own console handles regardless of the `input_stream` argument, where the POSIX path treats a stream owning no descriptor as a test double and leaves it alone. With no console attached -- which is every CI run, and any session started from a service or a redirected shell -- entering raw mode failed and the session dropped to line mode. Both now apply the same rule as POSIX: no descriptor, no console, read the stream's own bytes. A real console session is unchanged, and the editor loop's whole test suite now covers the Windows branches rather than silently testing the line-mode fallback.

- **History records were written with CRLF on Windows.** `append` and `save` opened the file in text mode, so every record separator was translated, and `load` -- which strips only a bare newline -- read each entry back with a carriage return on the end, multiline entries with one inside. The file is the format prompt_toolkit's `FileHistory` uses, and prompt_toolkit writes it in binary, so the two frontends disagreed about the same file on Windows. Both writers now pin `newline="\n"`, and `load` normalizes CRLF so a file left by an earlier session, or moved through a tool that rewrote its line endings, reads back clean.

- **Ctrl+Z and `~` in tests.** The suspend test asserted POSIX job control on a platform that has no `SIGTSTP`; it is now skipped there, with a new test covering what Windows actually does (the key is dropped, the session continues). A path-completion test moved `~` by setting `HOME` alone, which `expanduser` ignores on Windows, so it completed against the wrong directory.

- **The Windows test jobs hung for the full 25-minute job timeout.** `ConsoleModes` and `ConsoleKeySource` took `None` as "not injected" and loaded the real `kernel32` and `msvcrt` in its place, so `ConsoleKeySource(msvcrt_module=None)` -- a test asserting that a source with no `msvcrt` reports end of input rather than polling forever -- got the real `msvcrt` on Windows and blocked in `kbhit()` on a console that never delivers a key. It passed everywhere else only because `msvcrt` does not import there. The two dependencies now default to a private sentinel, so an explicit `None` means absent on every platform. No caller outside the tests passed either argument, so nothing else changes.

- **A blocked test no longer costs a job.** The workflow's test step has its own ten-minute cap, so a hang fails the step and leaves a downloadable log instead of cancelling the job and discarding it, and `faulthandler_timeout` dumps the tracebacks of a test that runs past two minutes, which is where the hang shows up.

## [0.4.0]

The REPL can run without prompt_toolkit. `ALDAKIT_STDLIB_REPL=1` selects an editor built only from the standard library, with history, a completion menu, syntax colour, multiline entry, reverse search, and the emacs editing keys. It is opt-in: `aldakit repl` still uses the vendored prompt_toolkit copy in `src/aldakit/ext/`, which is unchanged. The reason to have it is that the vendored copy is 153 files and roughly half the wheel, and a frontend that carries none of it can eventually make that an optional install rather than a permanent cost. Nothing about the two is duplicated: `aldakit.repl_core` now holds the session state, command handlers, and playback that both frontends drive, so command behaviour cannot differ between them. **The REPL history file moves to `~/.aldakit_history`** and is not migrated automatically, though the record format is unchanged so moving it by hand works. The Windows console adapter has been written but not run against a real console; POSIX has been driven end to end against a pty. Separately, and unrelated to any of that, two parser-side defects are fixed: a newline inside an S-expression used to hang outright, and a key signature named with a spelled-out accidental was misread, which had `examples/panning.alda` sounding a scale that is not in any key.

### Fixed

- **A key signature named with a spelled-out accidental was read as a bare accidental.** `docs/alda-language/attributes.md` gives `'(e flat minor)` as an accepted value, but `key_signature_from_symbols` tested for a `flat` or `sharp` word before trying the key tables, so `'(a flat major)` set a single A flat rather than A flat major's four, and `'(f sharp major)` set one sharp rather than six. A root, an accidental word, and a scale name are now resolved as a key; the spelled-out accidental list `'(e flat b flat)` still works, and a nested `(flat)` marks the association-list form outright, since flattening it would otherwise let it read as a key name. **`examples/panning.alda` changes.** It writes `(key-signature '(a flat major))` and then the scale, which had been sounding Ab B C D E F G Ab instead of Ab Bb C Db Eb F G Ab -- nine of its twenty-six notes were wrong. Its golden MIDI and audio fixtures are regenerated; no other example is affected, and no note is gained or lost.

- **`ReplBackend` did not declare `play`.** Every backend implements it and the REPL's playback callback calls it, but the Protocol omitted it, so a custom backend could satisfy the declared interface and still fail at runtime. Anything already usable as a backend is unaffected.

- **A newline inside an S-expression hung the parser.** `_parse_lisp_element` returned nothing for a newline without consuming it, while the loop in `_parse_sexp` exited only on `)` or end of input, so `piano: (tempo\n120) c` span forever rather than parsing, and an unclosed `(` followed by any further line span rather than reporting the missing `)`. Newlines inside an S-expression are now whitespace, so an attribute may be written across several lines, and a token that cannot be consumed is reported instead of retried. This affected everything that parses, the REPL included, where submitting such input hung the session.

### Added

- **A standard-library REPL frontend, behind `ALDAKIT_STDLIB_REPL=1`.** Set the variable and `aldakit repl` runs an editor built only from the standard library -- history, completion, syntax colour, multiline entry, and the full command set -- with prompt_toolkit never imported. Ctrl+C cancels the line or stops playback, Ctrl+D exits, Ctrl+Z suspends and restores the terminal on resume, long lines wrap, and a resize is picked up by the next redraw. The default remains the prompt_toolkit REPL, and non-TTY input falls back to a plain line-oriented mode.

- **Reverse history search and the rest of the emacs editing keys in the standard-library REPL.** Ctrl+R searches history incrementally, showing the match in the buffer under a `(reverse-i-search)` prompt; repeating it walks back through older matches, a query that matches nothing says so rather than wrapping, and Escape restores the line. Alt+B and Alt+F move by word, Alt+D cuts the word ahead, Ctrl+Y puts back whatever Ctrl+W, Ctrl+K, Ctrl+U or Alt+D last cut, Ctrl+T transposes, and Ctrl+_ undoes -- stepping back over a run of typing rather than a single letter. These were the bindings prompt_toolkit supplied by default and the standard-library editor did not.

- **Windows console support in the standard-library REPL.** Console modes are set through `SetConsoleMode`: line input, echo, and processed input are cleared so Ctrl+C arrives as a keystroke rather than a signal, and escape-sequence output is enabled for the renderer. Virtual-terminal input is requested so keys arrive as the same escape sequences a terminal sends; a console that refuses it still gets raw mode, with cursor and editing keys translated from Windows extended-key pairs into those sequences at the adapter boundary. Everything above that boundary -- decoder, editor, completion, renderer -- is the same code on every platform. The original console modes are restored on exit. **This is exercised only through injected stand-ins for kernel32 and msvcrt; it has not been run against a real Windows console.**

- **A drop-down completion menu in the standard-library REPL.** Tab opens a vertical list aligned under the token being completed, and the buffer shows the highlighted candidate so the effect of a choice is visible before it is accepted. Tab and Down move forward, Up moves back, both wrapping; Escape restores what was typed; Enter takes the highlighted candidate rather than submitting. Lists longer than ten entries scroll around the selection, and the menu shifts left rather than overflowing a narrow terminal. Every preview is applied to the buffer as it stood when the menu opened, so candidates that replace different ranges -- an instrument name and an attribute, say -- cannot compound.

- **`tests/conftest.py`, isolating the suite from the real home directory.** Config discovery reads `~/.aldakit/config.ini` and the REPL writes `~/.aldakit_history`, so the suite's result depended on the developer's own settings, and a test that saved history overwrote their file. An autouse fixture now points `HOME`, `USERPROFILE`, and `Path.home()` at a throwaway directory -- all three, because `Path.home()` and `os.path.expanduser` resolve `~` by different mechanisms and patching one leaves the other reading the real home. `tests/test_config.py` already isolated itself; nothing else did.

### Changed

- **`repl.py` split into a frontend and a shared core.** Session state, command handlers, backend setup, and playback now live in `aldakit.repl_core`, which imports no terminal library. Both REPL frontends build on it, so command behaviour cannot drift between them. The command tables moved to `constants.py` for the same reason.

- **Tab completion in the standard-library REPL selects from a menu rather than inserting a common prefix.** Readline-style longest-common-prefix insertion fought with the menu's live preview and is gone. A sole candidate is still applied outright, with no menu.

- **The standard-library REPL appends each history entry as it is made**, rather than writing the file once at exit, so an interrupted session keeps what it accumulated. The file is created with owner-only permissions.

- **The REPL history file is now `~/.aldakit_history`.** It was `~/.alda_history`. An existing file is not migrated automatically: the old path is left untouched and the REPL starts empty. The record format is unchanged, so `mv ~/.alda_history ~/.aldakit_history` restores it.

## [0.3.1]

A tie held across a barline lost the duration on the far side of the bar. `a-8~|2.` sounded as a bare eighth note, a sixth of its written length, and four of the 40 examples were quietly wrong wherever they hold a note across a bar. The parser was discarding any token it could not place, without an error, so nothing reported it; `aldakit lint` called the affected scores clean. **The golden MIDI and audio fixtures for those four examples change.** They had been regenerated from the parser that had the bug and so had pinned the wrong sound as correct since v0.2.0, which is the one failure mode a golden fixture has: it can only ever agree with the implementation that produced it. `tests/test_invariants.py` is the answer to that -- properties taken from the language reference, true independently of any implementation. No example gains or loses a note. The diff is in `tests/golden/examples.json` and `tests/golden/audio.json`.

### Added

- **`tests/test_invariants.py`, properties rather than fixtures.** A fixture records what the implementation currently does; a property records what `docs/reference.md` promises. Strip every barline and the MIDI must be identical, because barlines are documented as purely visual -- likewise comments, likewise runs of whitespace. The barline property is that sentence of the reference made executable, and it fails on three corpus examples against the old parser with no fixture involved. Grow this file whenever the reference claims that something has no musical effect, or that two spellings mean the same thing.

- **The language reference documents ties across barlines.** `docs/reference.md` now shows the three spellings -- `c4~|2`, `c4 | ~2`, `c4~|~2` -- and states that all of them mean what `c4~2` means.

- **`make fix`**, the mutating half of what `make lint` used to do.

### Changed

- **`repl.py` and `libremidi_backend.py` are typechecked.** Both were excluded from `ty` outright -- 583 statements, including the REPL, the largest module after `cli.py`, so "typecheck is clean" covered less than it appeared to. Three things were in the way, and each wanted a different answer. The eight unresolved `prompt_toolkit` imports are a consequence of the vendoring: the copy reaches the module path at runtime through `ext/__init__.py`, which a type checker has no way to know, so `[tool.ty.environment] extra-paths` now points at it. The seven unresolved attributes were real: `ReplContext.backend` was typed `object`, so nothing about it could be checked at all. It is now a `ReplBackend` protocol, with the members only the MIDI backend has -- `close`, `list_output_ports`, `active_slots`, `concurrent_mode` -- split into a `ConcurrentBackend` protocol that the guarded commands read through a single `_concurrent` helper. Protocols rather than a base class because command handling is exercised with a structural stand-in. The last one, the compiled `_libremidi` module, has no stubs to check against and takes the `# type: ignore[attr-defined]` the other native import already used.

- **`make qa` runs the tests and no longer rewrites source.** It was `lint typecheck format`, where `lint` was `ruff check --fix` and `format` rewrote files: a quality-assurance target that edited the working tree and never ran the suite. It is now `lint typecheck test`, and `make lint` is read-only and identical to what CI runs. `make fix` and `make format` are the ones that edit.

- **Publishing waits for the golden audio comparison.** The `audio` job had no dependents, so a red audio comparison blocked neither the wheel build nor the upload to PyPI: the fixture discipline this project relies on was not wired into its release path. `publish` and `prerelease` now require it. `build_wheels` still depends only on `test`, so pull request feedback is unchanged and wheels remain available as artifacts when audio is red.

### Removed

- **`pytest-review` and the `make test-review` target.** It scored the suite 0/100 (F) on every run, and was wired into neither CI nor `make qa`. Reading the findings rather than the score settles what it was worth: all 8 errors are false positives on deliberate smoke tests -- `score.stop()  # must not raise` has no assertion because not raising *is* the assertion, and `test_equivalent_to_source` delegates its assertion to a helper -- and the 689 warnings are almost entirely "assertion without a message". Adding those messages would have bought a number and no correctness, and a gate reporting F on every run trains people to ignore gates. Removed rather than left unenforced.

### Fixed

- **A tie no longer loses its duration at a barline.** `docs/reference.md` says barlines are purely visual and have no effect on timing; the parser ended a tie chain at one and silently discarded the duration that followed. Affected were `debussy_quartet`, `gau`, `jimenez-divertimento` and `rachmaninoff_piano_concerto_2_mvmt_2`, in every case a note held across a bar coming out clipped and everything after it starting early. A tie now steps over barlines and line breaks and may be written on either side of the bar or on both, which is how all three forms occur in those scores: `a-8~|2.`, `g+2 | ~2`, and `d4.~4~|` continued by `|~4.~8` on the next line. The barline is recorded on the duration node so `AldaWriter` writes it back.

- **The parser reports a token it cannot place instead of dropping it.** Anything `_parse_primary_event` could not consume was skipped without an error, so `piano: c d ]` parsed clean and `aldakit lint` reported no problems. That silence is how the tie bug stayed invisible: the token being discarded *was* the music. An unconsumable token is now a syntax error carrying a hint that names what it should have attached to -- an unbalanced `]`, a duration with no note in front of it, a repeat with nothing to repeat. **This can reject a score that was previously accepted.** It was never accepted in the sense of being understood: the tokens now being named are exactly the ones that used to be thrown away, so a score that newly fails is one that was already not producing the music it described.

- **The native extensions no longer build into the source tree.** `src/CMakeLists.txt` set `RUNTIME_OUTPUT_DIRECTORY_RELEASE` and its siblings to `src/aldakit`, so building for one Python version left that version's `.so` sitting in the source directory while another was being built -- untracked, ignored by git, and a familiar way to get "works locally, fails in CI". The `install(TARGETS ...)` directives are what put the extensions in the wheel and are unaffected; a clean rebuild now leaves `src/aldakit` empty of artifacts, and the wheel still carries both.

- **Removed a dead Homebrew probe from `CMakeLists.txt`.** It ran `brew --prefix` on macOS hosts to set `local_prefix`, which was then read by nothing but a `message(STATUS)`. Its guard was broken too -- `execute_process` always defines the output variable, so `if(DEFINED homebrew_prefix AND ...)` turned entirely on the other operand.

## [0.3.0]

Scores can now be rendered to audio files, and a part no longer holds a MIDI channel for the length of a score: it gives the channel up once it has stopped sounding, so a score can have more parts than MIDI has channels. That is what `examples/all-instruments.alda` (128 instruments) and `examples/midi-channel-management.alda` (31 parts) were written to demonstrate, and both were reported as broken by `aldakit lint` until now. Underneath it, a timing bug that desynchronised parts in a group. **Three of the 40 examples generate different MIDI**: two only in which channel each part lands on, and `multi-poly.alda` in how it sounds. No score lost a note. The diff is in `tests/golden/examples.json`.

### Added

- **MIDI channels are handed on as parts stop sounding.** A part occupies a channel only while it is sounding, so a channel a part has finished with goes to the next part that needs one. The part taking it over selects its own instrument and restates its pan and volume, and any controller it does not set itself is returned to the General MIDI default rather than inherited from the part before it -- without which an organ borrowing a piano's channel would also borrow its panning. Reuse is a fallback rather than the default: a score with 15 or fewer melodic parts still gets one channel per part in declaration order, and its MIDI is unchanged. Within reuse a part prefers the channel it last used, so a part with rests in it keeps one channel instead of moving between whichever are free.

- **`aldakit/midi/channels.py`** decides this, after the AST has been walked and the shape of the score is known. `MidiGenerator.channel_assignment` exposes what it decided: which real channels each part used, which parts overlap on a channel, and how many parts sound at once.

- **`aldakit info` reports every channel a part uses** (`0,1` for a part that moved), or `-` for a part that never sounds and so needs none.

- **`aldakit render FILE` writes a score to a WAV file**, synthesized with a SoundFont, with no audio device involved and without waiting for the score to play: `all-instruments.alda` is two and a half minutes long and renders in twelve seconds. `-o` names the output (the input file with a `.wav` suffix by default), `-sf` the SoundFont, `-g` the gain and `--tail` how much is rendered after the last note so that release tails are not cut off. A mix loud enough to clip is reported along with a gain that will not clip. `aldakit.render()`, `aldakit.render_file()` and `Score.render()` are the same thing from Python.

- **Golden audio fixtures.** `tests/golden/audio.json` pins what every example *sounds* like -- loudness per channel over quarter-second windows, the peak, and the length -- next to the golden MIDI fixtures that pin what the generator decided. It closes the gap most defects in this project's history have fallen through: MIDI that is perfectly well formed and sounds wrong. What it cannot catch is a fixture regenerated from a faulty implementation, since a fixture can only ever agree with the code that produced it. Deleting the control changes on the way to the synthesizer, for instance, leaves all 203 golden MIDI assertions passing and fails four audio fixtures. Regenerate with `make golden-audio`; CI runs the comparison on Linux and macOS.

- **`aldakit/midi/render.py`** holds it, on top of a new `render_pcm16()` in the TinySoundFont binding. Offline rendering and real-time playback now run the same synthesis loop -- the audio callback is a caller of it rather than the owner of it -- so a rendered file and the sound coming out of the speakers cannot disagree.

- **`make golden-audio`, `make soundfont` and `make test-audio`.** `make generated` is unchanged and still needs no download.

### Changed

- **The generator hands out placeholder channels** (`VIRTUAL_CHANNEL_BASE` and up, allocated without limit) while it walks the AST, because whether reuse is needed cannot be known until the last part has been declared. `PartState.channel` holds a real channel again once `generate()` returns, or -1 for a part that never sounds; `PartState.allocated_channel` keeps the placeholder so the linter can attribute a shared channel back to the parts sharing it.

- **Finding severities are an enum**, `aldakit.Severity`, rather than three module-level strings. The comment above those strings said they were "ordered by how much they should worry the reader", but the order was not in them: it was repeated in a dict inside `lint_score`, and again in the test that checked the ordering. `Severity.rank` reads it back from the order the members are declared in, so it is stated once. The members subclass `str` and keep the old names as aliases, so `finding.severity == "error"` and `from aldakit.analysis import ERROR` both still work. `Severity.__str__` is defined explicitly because `Enum.__format__` changed in 3.11, and without it `aldakit lint` would print "error" on 3.10 and "Severity.ERROR" from 3.11 on.

- **`MELODIC_CHANNELS` moved to `aldakit/midi/channels.py`** and is re-exported from `midi/generator.py`, so existing imports are unaffected.

- **A `Golden audio` job** renders every example against the pinned fixtures on Linux and macOS. It caches the SoundFont, keyed on the download catalog, so a run does not depend on a third-party site being up, retries the download if the cache misses and the site is unreachable, and sets `ALDAKIT_REQUIRE_AUDIO_FIXTURES`, which turns "no SoundFont, nothing to compare" from a skip into a failure -- a green tick for a comparison that never ran is worse than no comparison.

- **The test matrix now covers the ends of the supported range on every platform.** It pinned 3.10 and 3.13 across the three operating systems and filled in 3.11, 3.12 and 3.14 on Linux, which left 3.14 -- the newest version, and one the wheels are built for -- untested on macOS and Windows. The base matrix is now 3.10 and 3.14 everywhere, with 3.11 to 3.13 filled in on Linux: the same nine jobs, covering the two versions most likely to break on a platform-specific problem. Verified locally on macOS: the extensions build against 3.14.7 and the suite passes.

- The README's channel section described the 15-channel limit as a hard one; it now describes what reuse does and when a diagnostic is still reported.

- `docs/reference.md` drops "channel reuse" from its known limitations and lists it as supported, with the remaining limitation stated precisely: reuse is decided per part rather than per note. Offline rendering joins the supported list.

- The README documents the `render` subcommand and its options, `aldakit.render()` / `Score.render()` in the quick start, and gains an "Audio Export" line in the feature list and a `render` row in the subcommand table.

- The README's Development section gains a "Golden Fixtures" section: what each of the two fixture sets pins, how to regenerate them, and how to get the SoundFont the audio ones need.

- The module map in `docs/api-design.md` covers `midi/channels.py` and `midi/render.py`.

### Fixed

- **A chord desynchronised parts that were at different tempi.** In a multi-instrument part (`violin/viola:`) a chord advanced every active part by the duration of whichever part happened to be processed last. Two parts at 60 and 240 BPM came out of a shared quarter-note chord with the slower one three quarters of a second early, and everything after it stayed that far out. Each part now advances by its own longest note in the chord.

- **A cram took its length from the first part in the group.** `{c d e}` fills the part's current default duration, which parts in a group need not agree on. `multi-poly.alda` is the case this was hiding: the piano crams three notes into a whole note and the harp three into a half note, a 2:1 polyrhythm, but the harp was given the piano's whole note and played on for two seconds after the piano had finished, half as long again as the score. Both parts now end together, twelve harp notes against six.

- **`all-instruments.alda` and `midi-channel-management.alda` play as written.** All 128 General MIDI programs are heard in the first, where previously the parts past the fifteenth overwrote each other's instrument on a shared channel. Both lint clean.

- **`aldakit lint` no longer reports a score as broken for declaring more parts than there are channels.** `too-many-parts` is reported when more melodic parts sound at the same moment than there are channels to put them on, which is the number that has to fit, and `shared-channel` when two parts actually overlap in time on one channel rather than merely being assigned to it.

- **The audio backend's gain was in the wrong unit.** `gain` is documented as a volume factor from 0.0 to 2.0 where 1.0 is unity, but it was passed to TinySoundFont's `tsf_set_output`, whose argument is decibels. Every gain in the documented range was therefore a small boost: the default of 1.0 was +1 dB rather than unity, 0.5 was +0.5 dB rather than half, and 0.0 was 0 dB -- full volume, not silence. It now goes through `tsf_set_volume`, so halving the gain halves the level and zero is silent. Audio playback at the default is about 12% quieter than it was, which is what unity means.

- **`aldakit soundfont install` works again.** The site all three SoundFonts were downloaded from has put itself behind a bot challenge that answers every automated request with 403, which broke installation completely -- for every SoundFont, for every user, no matter how often it retried. The catalog now points at byte-identical copies attached to this repository's own `soundfonts-v1` release, verified against the same checksums as before, so nothing that depends on the exact bytes had to change. `SOUNDFONT-LICENSES.txt` on that release records each licence in full: FluidR3_GM is MIT, TimGM6mb is GPL-2, and GeneralUser GS carries its author's own permissive licence. They remain third-party works, not part of aldakit.

- **A refused download explains itself.** A host behind a bot challenge answers every retry with 403, so reporting the status code alone leaves the reader with nothing to do. The error now says that retrying will not help, and names both the URL a browser can still fetch and the path to save it to. An ordinary failure such as a 404 is still reported plainly.

### Tests

- 2115 tests, 92% coverage (from 1989 tests). `aldakit/midi/channels.py` and `aldakit/midi/render.py` are both at 100%.

- `tests/test_channel_reuse.py` (42 tests) covers reuse as a fallback, a part keeping its channel across a rest, a part continuing on another channel when its own is gone, instrument and controller state following the part across a handover, percussion and `(midi-channel)` pins being left alone, overflow when more than 15 parts sound at once, and both examples. Removing the controller reset, the channel stickiness, the pinned-channel reservation or the handover program change each fails the test written for it.

- `tests/test_multipart_timing.py` (9 tests) covers chords and crams across parts that differ in tempo and in default note length, including that a cram restores the default duration it borrowed. Six of the nine fail against the previous implementation.

- `tests/test_analysis.py::TestExamples` asserted that two examples were expected to have errors; it now asserts that none does.

- `tests/test_golden_audio.py` (48 tests) compares rendered audio against the fixtures. A failure reports where the audio diverged, by how much, and how many windows are out, because one window out is a note that changed while nearly all of them out by the same factor is a change in level or a tolerance too tight for the platform. It also asserts invariants on the fixtures themselves: that none is silent, that none clips at the fixture gain (a clamped mix hides a change in level -- one example did clip, which is why the fixtures render at 0.15 rather than 0.4), that both fixture sets cover the same examples, and that the panned example really does differ between channels, without which a pan regression could not fail.

- `tests/test_render.py` (25 tests) renders audio and asserts on it: length against `MidiSequence.duration()` plus the tail, silence where the score rests, sound where it does not, gain as a linear factor, determinism between two renders of one score, and the `render` subcommand's arguments and clipping warning. It also renders `all-instruments.alda` and fails if the audio falls silent anywhere, which is the only test in the suite that hears whether a channel handover actually worked. All of it skips when no SoundFont is installed.

## [0.2.1]

Three new subcommands -- `soundfont`, `info` and `lint` -- and a structural cleanup underneath them. The cleanup made several silent bugs visible, so **22 of the 40 examples now generate different MIDI**: 14 only in which channel each part lands on, and eight in how they sound. No score lost a note. The diff is in `tests/golden/examples.json`.

### Added

- **`aldakit soundfont`** reaches the SoundFont manager that has been in the package all along but had no CLI. `list` shows what is installed and what can be fetched, `install [NAME]` downloads from a catalog of three (SHA256 verified, `--all` and `--force` supported), `verify` re-checks the downloads, and `path` prints the file playback would use. When audio playback is asked for and no SoundFont can be found, aldakit now offers to download one instead of only reporting the error; non-interactive runs still get the error.

- **`aldakit info FILE`** summarises a score without playing it: parts with their instruments, MIDI programs, channels and note counts, plus tempo, duration, key signatures, transpositions, variables and markers.

- **`aldakit lint FILE`** reports what will make a score sound wrong: unknown instruments and attributes, undefined variables and markers, notes clamped into the MIDI range, unused or redefined variables, scores with no notes, and parts that collide on a MIDI channel. Exit status is 0 clean, 1 on an error (or any finding under `--strict`), 2 when the score does not parse, so it works as a build step. `--quiet` reports through the status alone.

- **`aldakit.analysis`** is the module behind both: `inspect_score()` and `lint_score()` return values, not printed text, so an editor plugin or a CI check can use them directly.

- **Four Alda attributes that parsed but did nothing** are implemented: `set-duration` (beats), `set-note-length` (a note value), `set-duration-ms` (converted at the part's tempo), `track-volume` / `track-vol` (MIDI channel volume, as opposed to note velocity), and `midi-channel` (pinning a part to a channel, refused for channel 9 in a melodic part). This is what `poly.alda`, `multi-poly.alda`, `track-volume.alda` and `midi-channel-management-2.alda` were waiting on; all four now play as written, and no bundled example produces an unknown-attribute warning.

- **Notes pushed outside MIDI's 0-127 by an octave or a transposition** are reported rather than silently clamped.

- **Diagnostics carry a code** (`unknown-instrument`, `undefined-variable`, `note-out-of-range`, ...) so tools can group and filter them without matching on prose. An S-expression the generator does not recognise now records one instead of being ignored in silence.

- **`Score.elements`**, the public form of the compose elements a score was built from. Returns a copy; use `add()` to extend a score.

### Fixed

- **A global attribute above the first part declaration is no longer dropped.** Only `(tempo! N)` was inherited by parts declared later; `(quant! N)`, `(vol! N)`, `(key-sig! ...)` and `(transpose! N)` applied to nothing at all when written at the top of a score, which is where scores put them. `across_the_sea.alda` and `bach_cello_suite_no_1.alda` ignored their `(quant! ...)`, and `debussy_quartet.alda` and `rachmaninoff_piano_concerto_2_mvmt_2.alda` played in C major instead of the key they declare.

- **A leading global attribute no longer consumes a MIDI channel.** Writing one above the first part declaration created an implicit part that took channel 0, so the score's first instrument started on channel 1 and one of the 15 melodic channels was lost.

- **`(pan N)` and `(quant! N)` now work.** `pan` is Alda's documented abbreviation for `panning` and `quant!` its global form, but neither was in the generator's dispatch chain, so both were silently ignored. `(transposition N)` -- the canonical spelling of `transpose` -- was missing for the same reason. `tests/shared_suite/20_panning.expected` changed accordingly: the three `(pan N)` calls in that score now emit pan control changes.

- **A dotted note or rest built through the compose API no longer loses the dot in one of its two output paths.** `note("c", dots=1).to_ast()` produced a dotted quarter while `to_alda()` produced a bare `c`, and `rest(dots=1)` dropped the dot in both. Both now produce `c4.` / `r4.`.

### Changed - internal

- **`aldakit/theory.py`** holds the pitch names, scale and mode intervals, and key signatures that the MIDI generator and the compose module previously encoded separately. `compose.scales` re-exports its tables under their old names, and the key-signature parsing that lived on `MidiGenerator` is now pure functions there.

- **`constants.py` is now wired in.** Eighteen constants were defined and never imported while the values they named sat hardcoded elsewhere -- including a dynamics table where eleven of the fourteen velocities disagreed with the generator's live copy. The generator's values (derived from Alda's volume scale, `velocity = volume * 127 / 100`) won; `constants.py` now holds them and the generator reads them, and `PartState`'s defaults, the SMF writer's status bytes, the tempo arithmetic and the SoundFont environment variable all read from the module too. `SOUNDFONT_NAMES`, `MODE_INTERVALS`, the accidental characters and `MIDI_MAX_PROGRAM` are gone from it, having moved to the code that owns them or nowhere. `tests/test_constants.py` fails if a constant goes unused again.

- **Attribute handling is a registry.** Each Alda attribute is a `@handles` decorated method on `MidiGenerator` rather than a branch in a 120-line if/elif chain, so adding one is a method plus a decorator line.

- **`Score` no longer carries a mode tag.** The three ways a score can be built are three small classes in `aldakit/score_content.py`, each answering how to build an AST, how to export Alda source, and how to print. This removes the three `cls.__new__(cls)` constructors that set five attributes by hand.

- **`ASTNode.accept()` is defined once** on the base class instead of thirty identical copies on the node types.

- **Duration handling shared by `Note` and `Rest`** moved to `compose/duration.py`; it was two copies of the same method.

- `tests/demo.py`, which pytest never collected, moved to `scripts/demo_parser.py`, and the unused `Parser._peek_next` is gone.

### Changed - documentation

- The README's `play` option table was missing `-e, --eval`, and its `eval` table gave the port flag as `--port` where the parser accepts `-p, --port`.

- "Zero-dependency" now reads "no install-time dependencies", with the three bundled projects named in the same breath, in both the README and the docs home page.

- The module map in `docs/api-design.md` covers `theory.py`, `constants.py`, `score_content.py` and `compose/duration.py`, and says what belongs in the two shared-fact modules.

- The README documents the `soundfont`, `info` and `lint` subcommands and the `inspect_score()` / `lint_score()` functions behind them, and its feature list and quick start cover both. `docs/index.md` matches.

- `docs/reference.md` documents the attributes implemented in this release along with `pan`, `transposition` and the global `!` form, and gains a "Known Limitations" section recording that a part holds its MIDI channel for the whole score where Alda frees it once the part stops sounding.

- The `Score` listing in `docs/api-design.md` described pre-refactor internals (`cls.__new__`, `_elements`, `hasattr(self, "_source")`) and claimed MIDI import was unimplemented. It is now an interface-level listing, which is what a design document should carry, plus a pointer to `score_content.py`.

### Tests

- 1989 tests, 92% coverage (from 1835 and 89%).

- `tests/test_constants.py` checks that every constant has a caller, that the pitch and scale tables are the same objects everywhere, that mode intervals and scale intervals agree, and covers the key-signature calculations moved to `theory.py`.

- `tests/test_midi.py` gains `TestGlobalAttributes`, `TestAttributeRegistry`, `TestDurationAttributes`, `TestTrackVolume` and `TestMidiChannel`; `tests/test_compose.py` gains `TestDurationSpelling`, which asserts that every way of writing a duration survives both `to_ast()` and `to_alda()` identically.

- `tests/test_analysis.py`, `tests/test_cli_info_lint.py` and `tests/test_cli_soundfont.py` cover the new commands. The SoundFont tests never touch the network: the catalog is replaced with an entry whose checksum matches what the stubbed downloader writes, so verification still runs for real.

## [0.2.0]

This release fixes fourteen defects that made scores sound wrong rather than fail. **Existing scores may sound different** -- see "Changed" for what moved.

It also includes everything listed under 0.1.11 below, which was developed in parallel and merged in: visitor-based AST dispatch, error-message hints, the MkDocs site, and the opt-in publish/prerelease workflow.

### Fixed - correctness

These all produced well-formed output that simply sounded wrong, which is why they survived a passing test suite.

- **All 128 General MIDI programs are now reachable under their Alda names.** The instrument table omitted Alda's canonical `midi-` prefixed names and 47 GM programs had no name at all, so `examples/all-instruments.alda` resolved 128 of its 129 instruments to acoustic grand piano. The table is now generated from `docs/alda-language/list-of-instruments.md` by `scripts/gen_instruments.py` (`make instruments`) and covers 318 names across all 128 programs. Names that earlier releases accepted but that are not Alda-canonical are retained in `LEGACY_INSTRUMENT_ALIASES`.

- **`midi-percussion` is routed to MIDI channel 10, and melodic parts are kept off it.** Percussion previously became program 0 on whatever channel it was handed, so `percussion.alda` played as piano; conversely the tenth declared part landed on the drum channel, so `all-instruments.alda`, `midi-channel-management.alda`, `nicechord-alda-demo.alda` and `rachmaninoff_piano_concerto_2_mvmt_2.alda` played melodic lines as drum hits. Percussion parts emit no program change, and key signatures and transposition no longer shift their note numbers.

- **The compose API preserves the octave a note declares.** `Note.octave` was stored and used by `Note.midi_pitch` but discarded by both `to_ast()` and `to_alda()`, so `note("c", octave=5)` generated middle C. This silently broke `voicing()`, `build_chord(octave=...)`, `arpeggiate()`, `Note.transpose()` across octave boundaries, and the register of every `transcribe()` result. Compose elements now thread an `OctaveContext` through conversion, emitting an octave change only where the octave actually changes.

- **Imported MIDI files play back the way they were imported.** `midi_to_ast` emitted a `PartDeclarationNode` and an `EventSequenceNode` as siblings, but the generator had no branch for a bare declaration, so declarations were ignored: every track collapsed onto channel 0 with program 0 and the parts played one after another instead of together. Imports now emit `PartNode`, channel 10 is imported as a `midi-percussion` part, and the generator also handles a bare declaration defensively.

- **`Score.play(wait=False)` no longer stops playback immediately.** The backend was created inside a `with` block, so the block exited right after `play()` and closed it, shutting down the playback threads and broadcasting all-notes-off. Non-blocking playback now returns a `PlaybackHandle` that owns the backend; see Added below.

- **The AST-to-Alda exporter is complete.** The previous helper raised `TypeError` on cram expressions and variable definitions, and silently dropped repeats, voices, markers, barlines, ties and millisecond/second durations. It is replaced by `aldakit.serialize.AldaWriter`, a visitor covering every AST node, verified by round-trip tests over every example and shared-suite file.

- **The group-member dot accessor works.** `strings.cello:` created a new cello instance on its own channel starting at time zero instead of addressing the cello of the aliased group, so `examples/dot_accessor.alda` produced the wrong music. The scanner now treats a dot between identifier characters as part of a name, and the generator resolves `alias.instrument` against recorded group membership.

- **`aldakit eval` accepts `--parse-only` and `--no-wait`.** Both were documented in the README; neither was registered on the subparser, so the documented invocation exited with a usage error. `play` and `eval` now share one argument definition.

- **`Note` validates accidentals.** `note("c", accidental="sharp")` produced the literal string `csharp`; anything other than `+`, `-`, `_` and repetitions now raises `ValueError`.

- **The audio backend applies control changes.** `TsfBackend` scheduled programs and notes but ignored `sequence.control_changes`, so `(panning ...)` was a silent no-op in audio mode. The `_tsf` extension gained `schedule_control()`, and it now also selects the General MIDI drum bank for channel 10 so percussion parts sound as drums rather than as a melodic instrument.

- **`SoundFontManager.list()` renamed to `list_installed()`.** Binding the name `list` inside the class body shadowed the builtin and invalidated the `list[Path]` annotations on three methods. `list()` remains as a deprecated alias.

- **Removed a production workaround for a test double.** `beats_to_duration()` unwrapped a `.expected` attribute so that two tests could pass `pytest.approx(...)` as an *input*. The tests now pass plain floats.

- **Playback no longer falls silent when no MIDI ports exist.** On a machine with no MIDI output ports and no `ALDAKIT_SOUNDFONT` or config entry, `aldakit play file.alda` opened a virtual MIDI port and played into it; with nothing connected, that is silence, reported as success. The CLI decided whether a SoundFont was available by consulting only explicit configuration, never `find_soundfont()`. Consequently `-a` also failed with "No soundfont configured" while SoundFonts sat in `~/.aldakit/soundfonts/`. Backend selection is now one function, `cli.resolve_backend()`, shared by `play`, `eval` and `repl` (it previously existed as three near-copies that disagreed), and it uses SoundFont discovery. When audio genuinely is not possible, the virtual-port fallback now warns that nothing will be heard.

- **Alda files with non-ASCII characters no longer fail on Windows.** `cli.read_source()` called `read_text()` with no encoding, so Python used the locale codepage (cp1252 on Windows) and any non-ASCII character in a score raised `UnicodeDecodeError`. Every other read in the codebase already said UTF-8. Found by the first Windows CI run; `tests/test_docs.py` now fails if any text IO in `src/` omits its encoding.

- **`TsfBackend` expands `~` and `$VARS` in SoundFont paths.** The config file expanded them but the backend did not, so the documented `TsfBackend(soundfont="~/Music/sf2/FluidR3_GM.sf2")` raised `FileNotFoundError`.

### Documentation

A pre-release audit executed every code block in `README.md` and `docs/`, which found claims no test covered:

- `README.md` showed `aldakit FILE` and `aldakit --port X FILE` without the `play` subcommand, a form removed when subcommands were introduced.

- `README.md` documented `crescendo(start_vel=, end_vel=)`; the parameters are `start_velocity` / `end_velocity`.

- `docs/extending-aldakit.md` imported eight MIDI-level transformers from `aldakit.compose.transform` instead of `aldakit.midi.transform`, imported `Score` from `aldakit.compose`, called `seq.from_alda()` on the factory function rather than the `Seq` class, and used wrong keywords for `euclidean()`, `cellular_automaton()`, `rest()` and `note()`. It also described MIDI import as future work and mutation methods that do not exist. It is now accurate and framed as a description of the shipped design rather than a proposal.

- `docs/architecture.d2` labelled edges `export()` and `import()`; the functions are `write_alda()` and `Score.from_midi_file()`. Assets regenerated.

`tests/test_docs.py` now guards against recurrence: every documented `aldakit` import must resolve, every ```alda block must parse and generate, every documented `aldakit ...` command line must be accepted by the real parser, and the concrete expectations in `docs/test_specification.md` must match generated output. Prose still needs a human; these cover what a machine can check.

### Added

- **The REPL can reach the filesystem.** It previously had no way to open the files `aldakit play` exists to read, nor to save an improvisation; the only input was typing or pasting.

  - `:load FILE` reads a file into the session without playing it, reporting its parts, note count and duration. A missing `.alda` suffix is tried, so `:load twinkle` finds `twinkle.alda`. Loading a long score therefore does not tie up the prompt, and the file can be saved or inspected first.

  - `:play` plays the loaded score; `:play FILE` loads and plays in one step. Loaded scores keep their own tempo: the REPL's default is only prepended to typed input that sets none.

  - `:save FILE` writes the session as one score, or exports MIDI for `.mid` and `.midi`.

  - `:ls [DIR]`, `:cd [DIR]`, `:pwd` for navigation, and `:clear` to discard the session.

  - Tab completion now covers command names and, for `:load`, `:save` and `:cd`, filesystem paths.

  - `aldakit repl FILE` loads a file on startup, ready for `:play`.

  Command handling moved out of the prompt loop into `handle_command()`. `PromptSession` requires a TTY, so anything inside the loop cannot be tested; the commands now have direct test coverage.

- **`aldakit.serialize`** - `AldaWriter` and `write_alda()` render any AST back to Alda source. Round-tripping preserves musical meaning: `parse(write(parse(src)))` generates identical MIDI.

- **`PlaybackHandle`** - returned by `Score.play(wait=False)` and by `aldakit.play(..., wait=False)`. Exposes `is_playing()`, `wait()`, `stop()` and `close()`, and works as a context manager. `Score.stop()` stops background playback started from that score.

- **Generation diagnostics** - `MidiGenerator.diagnostics` and `Score.diagnostics` report problems that change what is heard without stopping generation: unknown instrument names, undefined variable and marker references, unresolved group members, and MIDI channel exhaustion. The CLI prints them as warnings.

- **Instrument lookup helpers** - `lookup_instrument()`, `is_percussion()`, `normalize_instrument_name()`, `canonical_name()` and `PROGRAM_NAMES` in `aldakit.midi.types`.

- **`_tsf.TsfPlayer.schedule_control(channel, control, value, time)`** for scheduled MIDI control changes in the audio backend.

### Changed

- `organ` now resolves to church organ (program 19), matching Alda, rather than drawbar organ (program 16). Use `midi-drawbar-organ` or the retained legacy alias `drawbar-organ` for the previous behaviour.

- `MidiGenerator` skips MIDI channel 9 when allocating channels for pitched instruments, leaving 15 melodic channels.

### Testing and CI

- **CI now runs the test suite.** The workflow previously only triggered on `workflow_dispatch` and had no test job at all. It now runs on push and pull request across Linux, macOS and Windows on Python 3.10-3.14, running ruff, ty and pytest, and gates wheel building and publishing on the result.

- **Golden MIDI fixtures** (`tests/golden/examples.json`, regenerate with `make golden`) pin the exact notes, channels, programs, timings and velocities of all 40 examples, so a change to how a score sounds shows up as a reviewable diff instead of passing silently.

- **New test modules**: `test_instruments.py`, `test_channel_allocation.py`, `test_serialize.py`, `test_compose_octave.py`, `test_golden_midi.py`, `test_midi_import_playback.py`, `test_playback_handle.py`, `test_cli_arguments.py`, `test_tsf_control_changes.py`, `test_dot_accessor.py`. The suite grew from 1032 to 1678 tests; each fix was verified to fail when reverted.

- `ruff` and `ty` are clean across `src/`, `tests/` and `scripts/`.

## [0.1.11]

### Changed

- **Visitor-based AST dispatch** - Replaced `isinstance()`-based dispatch in `score.py` (`node_to_str()`) and `midi/generator.py` (`_process_node()`) with proper visitor pattern using `ASTVisitor` from `ast_nodes.py`

  - `score.py`: New `_AldaStringVisitor` class handles AST-to-Alda string conversion via `visit_*` methods, replacing nested closures with `isinstance` chains and `hasattr` fallbacks

  - `midi/generator.py`: `MidiGenerator` now extends `ASTVisitor`; the monolithic 20-branch `_process_node()` dispatch is replaced by individual `visit_*Node` methods with dynamic dispatch via `ASTVisitor.visit()`

- **Error messages with fix suggestions** - Added a `hint` field to `AldaParseError` and contextual hints across all scanner, parser, and CLI error paths

  - Scanner: hints for unexpected characters, unmatched parens, unterminated strings, empty markers/repeats

  - Parser: hints for missing colons, unclosed brackets/braces/parens, quoted expressions, variable syntax, durations

  - CLI: actionable suggestions for missing input, missing files, no notes generated, unavailable backends

### Added

- **MkDocs documentation site** - Added `mkdocs.yml` with Material theme, `docs/index.md` landing page, and organized navigation covering home, quick reference, Alda language guide (15 pages), and API design

  - New Makefile targets: `docs` (build), `docs-serve` (local preview), `docs-deploy` (GitHub Pages)

  - Added `mkdocs` and `mkdocs-material` as dev dependencies

- **GitHub Actions prerelease workflow** - Added opt-in `prerelease` checkbox to the `Build and Publish` workflow dispatch. When enabled, reads version from `pyproject.toml`, creates a git tag, and uploads all wheels and sdist to a GitHub prerelease titled `aldakit v{version}`. PyPI publishing is also now opt-in via a separate `publish` checkbox (both default to off).

### Removed

- **Unused C parser** (`thirdparty/alda-parser`) - Removed incomplete, unbundled C parser. The Python recursive descent parser is the sole parser and has full Alda language coverage.

- **Stale internal docs** - Removed `test_specification.md`, `example_compatibility.md`, `offset.md` (garbled), `implementing-an-alda-library.md`, `writing-music-programmatically.md`, `instance-and-group-assignment.md` (all original Alda project docs not relevant to aldakit users)

### Fixed

- **Path expansion tests now work cross-platform** - Fixed brittle `test_expands_tilde` test that failed on Windows due to path separator differences (`/` vs `\`). Tests now use `Path` objects for comparison instead of string matching.

- **Added platform-specific path tests** - Unix-style path tests skip on Windows; new Windows-specific tests added for full coverage.

- **Path expansion tests now skippable** - Set `SKIP_PATH_EXPANSION_TESTS=1` environment variable to skip all path expansion tests if needed.

## [0.1.10]

### Added

- **`SoundFontManager` class** (`aldakit.midi.soundfont`) - Centralized SoundFont management

  - `find()` - Search common locations for a General MIDI SoundFont

  - `list()` - List all SoundFont files found in common locations

  - `download(name)` - Download a SoundFont from the catalog with SHA256 verification

  - `ensure(name)` - Find existing or download if not found

  - `setup(name)` - Interactive setup with progress display

  - `setup_all(force)` - Download all SoundFonts from the catalog

  - `verify_checksums()` - Verify SHA256 checksums for all downloaded SoundFonts

  - `get_search_paths()` - Get the list of paths searched for SoundFont files

  - `list_available_downloads()` - List SoundFonts available for download

  - Configurable `soundfont_dir` and `catalog` via constructor

  - All module-level functions preserved for backwards compatibility

- **New module-level functions** (`aldakit.midi.soundfont`)

  - `setup_all_soundfonts(force=False)` - Download all (3) SoundFonts from the catalog

  - `verify_soundfont_checksums()` - Verify SHA256 checksums for all downloaded SoundFonts

### Changed

- **SoundFont management refactored** - All SoundFont discovery, downloading, and verification logic now consolidated in `soundfont.py` module (previously split between `soundfont.py` and `tsf_backend.py`)

- **SoundFont search order updated** - `~/.aldakit/soundfonts/` is now searched first (after `ALDAKIT_SOUNDFONT` env var), before user music folders and system locations

## [0.1.9]

### Added

- **`--audio` / `-a` flag** for `play`, `eval`, and `repl` subcommands

  - Explicitly selects the built-in TinySoundFont audio backend

  - Uses pre-configured soundfont from config file (`~/.aldakit/config.ini`) or `ALDAKIT_SOUNDFONT` environment variable

  - Avoids need to specify `-sf /path/to/soundfont.sf2` each time

  - Example: `aldakit play -a examples/twinkle.alda`

- **`--virtual-port` / `-vp` flag** for `play`, `eval`, and `repl` subcommands

  - Allows customizing the virtual MIDI port name (default: "AldakitMIDI")

  - Example: `aldakit repl -vp MyMIDI`

- **Centralized constants** (`src/aldakit/constants.py`)

  - All default values, magic numbers, and configuration constants now in one place

  - Includes: `DEFAULT_VIRTUAL_PORT_NAME`, `DEFAULT_TEMPO`, `DEFAULT_BACKEND`, `MAX_PLAYBACK_SLOTS`, MIDI protocol constants, timing intervals

### Fixed

- **Virtual MIDI port creation** now works when no physical MIDI ports are available

  - Previously, the CLI would error with "No MIDI output ports available" instead of creating a virtual port

  - Now correctly falls through to let the libremidi backend create the virtual port

## [0.1.8]

### Added

- **Key signature support** (`key-sig`, `key-signature`) - Full implementation in MIDI generator

  - String format: `(key-sig "f+ c+ g+")` for explicit accidentals

  - Quoted list format: `(key-sig '(g major))`, `(key-sig '(d minor))`

  - Modal key signatures: `(key-sig '(d dorian))`, `(key-sig '(e phrygian))`

  - Explicit accidentals: `(key-sig '(b (flat) e (flat)))`

  - Natural sign (`_`) overrides key signature on individual notes

  - Per-part and global (`key-sig!`) variants

- **Transposition support** (`transpose`) - Full implementation in MIDI generator

  - Semitone-based transposition: `(transpose 5)` for up a fourth, `(transpose -7)` for down a fifth

  - Useful for transposing instruments: `clarinet: (transpose -2)` for Bb clarinet

  - Resets with `(transpose 0)`

  - Per-part and global (`transpose!`) variants

  - Correctly clamps to valid MIDI range (0-127)

- **Quoted list syntax** in S-expressions (`'(...)`) - Lisp-style quoted lists now fully parsed

- **Concurrent playback mode** for LibremidiBackend

  - Up to 8 simultaneous playback slots

  - `concurrent_mode` property (default True) to enable/disable layered playback

  - `active_slots` property to check number of active playbacks

  - `wait()` method to block until all playback completes

  - `stop()` stops all slots, `stop_slot(id)` stops a specific one

  - Thread-safe MIDI message sending

  - Inspired by alda-midi's libuv-based async system

- **REPL concurrent playback integration**

  - Concurrent mode enabled by default - inputs layer on each other

  - `:concurrent` command to enable concurrent mode

  - `:sequential` command to enable sequential mode (wait for each input)

  - `:status` command to show playback mode and active slots

  - `--sequential` CLI flag to start REPL in sequential mode

- **CLI audio backend option**

  - `-sf` / `--soundfont FILE` to use TinySoundFont audio backend

  - Available for both REPL (`aldakit repl -sf ...`) and play (`aldakit play -sf ... file.alda`)

  - Clear error message when no MIDI ports available, directing user to use `-sf`

- **CLI reorganization**

  - New `eval` subcommand: `aldakit eval "piano: c d e"`

  - Top-level now only has `--version` and `--help`

  - All options moved to their respective subcommands

  - `aldakit` with no args opens the REPL

- **Configuration file support** (`~/.aldakit/config.ini`)

  - INI-format config files using Python's built-in `configparser` (zero dependencies)

  - User config: `~/.aldakit/config.ini`

  - Project-local config: `./aldakit.ini` (overrides user config)

  - Supported options: `soundfont`, `backend`, `port`, `tempo`, `verbose`

  - Environment variable `ALDAKIT_SOUNDFONT` overrides config files

  - CLI arguments always take highest priority

  - Smart fallback: MIDI is preferred by default; audio is used only if explicitly requested (`-sf` or `backend=audio`) or as fallback when no MIDI ports are available

### Fixed

- **Windows build failure in `_tsf.cpp`** - Added `#define NOMINMAX` to prevent Windows SDK `min`/`max` macro conflicts with `std::min`/`std::max`

- **Type checking errors in `tsf_backend.py` and `soundfont.py`**

  - Fixed `callable` type hints to use `Callable[[int, int], None]` from `collections.abc`

  - Added type ignore comments for native module imports

  - Fixed dictionary value type inference with explicit `str()` casts

- **Flaky `test_current_time_advances` test** - Replaced fixed sleep with polling loop to handle audio thread startup latency

## [0.1.7]

### Added

#### Direct Audio Playback via TinySoundFont

Self-contained audio synthesis without requiring an external MIDI synthesizer:

- **New `_tsf` native module** - TinySoundFont + miniaudio integration via nanobind

  - Header-only libraries for minimal binary size (~50KB)

  - Cross-platform audio output (CoreAudio, ALSA, WASAPI)

  - Real-time SoundFont synthesis at 44.1kHz stereo

- **New `TsfBackend` class** (`aldakit.midi.backends.TsfBackend`)

  - Drop-in replacement for `LibremidiBackend` when no external synth is available

  - Automatic SoundFont discovery in common locations

  - Environment variable support (`ALDAKIT_SOUNDFONT`)

  - `play()`, `stop()`, `wait()`, `is_playing()`, `current_time()` methods

  - Preset inspection: `preset_count`, `preset_name(index)`

  - Adjustable gain via `set_gain()`

- **`Score.play()` backend parameter**

  - `score.play(backend="audio")` - direct audio output via TinySoundFont

  - `score.play(backend="midi")` - MIDI output via libremidi (default, unchanged)

  - `score.play(backend="audio", soundfont="/path/to/sf2")` - explicit SoundFont

- **SoundFont utilities** (`aldakit.midi.soundfont`)

  - `find_soundfont()` - search common locations for GM SoundFont

  - `list_soundfonts()` - list all discovered SoundFont files

  - `download_soundfont(name)` - download from public archives

  - `setup_soundfont()` - interactive setup with progress display

  - Catalog includes TimGM6mb (5.8MB), FluidR3_GM (141MB), GeneralUser_GS (31MB)

- **29 new tests** for TsfBackend (`tests/test_tsf_backend.py`)

### Changed

- Development status changed from Beta to Alpha in `pyproject.toml`

- **CLI now opens REPL by default** when run without arguments (`aldakit` is now equivalent to `aldakit repl`)

## [0.1.6]

### Fixed

- **Vendored prompt_toolkit imports in REPL now use sys.path approach correctly**

  - `repl.py` now imports `ext` first to initialize sys.path, then uses absolute imports for prompt_toolkit.

  - Previously, relative imports (`.ext.prompt_toolkit`) bypassed the sys.path setup needed for vendored packages.

- **Test assertions now use explicit `assert` statements**

  - Converted mock assertion methods (e.g., `mock.assert_called_once()`) to explicit `assert` statements in test_api.py and test_midi_import.py.

  - Fixes pytest-review warnings about tests with no assertions.

- **Compose API part declarations now generate correct AST structure**

  - `Score.from_elements(part("violin"), note("c"))` now wraps declarations and events in `PartNode`, so instruments are properly honored during MIDI generation.

  - Previously, bare `PartDeclarationNode` objects were ignored by the MIDI generator, causing all parts to play as piano (program 0).

- **`to_alda()` now handles `PartNode` and `ChordNode` correctly**

  - `PartNode` is now explicitly rendered with its declaration and events, preserving part structure in round-trips.

  - `ChordNode` no longer crashes with `AttributeError` (it has no `duration` attribute; individual notes carry their durations).

- **Variable definitions no longer emit sound immediately**

  - `theme = c d e` now only stores the events; sound is emitted only when the variable is referenced (`theme`).

  - Previously, definitions would double-play content (once at definition, once at each reference).

- **MIDI file writer now handles tempo changes correctly**

  - Introduced `TempoMap` class that properly integrates tick positions across tempo segments.

  - Channel tracks now use the same tempo map as the tempo track, ensuring notes align with tempo changes.

  - Previously, tempo changes mid-score caused timing drift because timestamps were converted using a single constant tempo.

## [0.1.5]

### Added

- **Transcription expressiveness**

  - Real-time transcribe now supports swing, triplet, and quintuplet feels with true ties and dotted durations.

  - Tuplet groups (including block chords) collapse into `{ ... }` cram expressions instead of long tie chains.

  - Chord transcription preserves ties/tuplets so block chords inherit the same rhythmic structure as monophonic lines.

  - Per-recording metadata (feel, swing ratio, tuplet division) is surfaced via `Seq.metadata` for downstream tweaking.

  - CLI `transcribe` command exposes `--feel` and `--swing-ratio` flags; transcription tuples populate the metadata.

  - MIDI import emits in-part tempo changes whenever `MidiTempoChange` events appear after the initial tempo.

- **CLI improvements**

  - `aldakit ports` now lists both output and input ports by default, with `-o/--outputs` or `-i/--inputs` filtering as needed.

  - `--port` accepts both port names and numeric indices (e.g., `--port 0` uses the first port from `aldakit ports`).

  - Single-port auto-selection: when only one MIDI port is available, it is automatically selected without requiring `--port`.

### Changed

- `Score.save()` writes `.mid` files directly via the SMF writer, dropping the libremidi dependency for exports.

- `Seq` now carries an optional metadata dictionary that concatenation preserves; `seq(..., metadata=...)` helper added.

- `Chord` objects support dotted durations so tuplets and other rhythmic transforms can express chords without losing dots.

- CLI stdin mode and version flag use `aldakit.__version__` and context-managed backends to avoid leaked ports.

- Transcription timing constants extracted as named module-level constants for clarity and tuning.

### Fixed

- `beat_to_duration` now handles pytest `approx` inputs and the expanded duration catalog adds triplet/quintuplet denominators.

- Libremidi-dependent tests are skipped automatically when the native extension is unavailable.

- CLI validates `--swing-ratio` is in range (0, 1) before transcription.

## [0.1.4]

### Added

#### High-Level Python API

- New `Score` class for working with Alda music (`from aldakit import Score`)

  - `Score(source)` and `Score.from_file(path)` constructors

  - `Score.from_elements(*elements)` for programmatic composition

  - `Score.from_parts(*parts)` convenience constructor

  - `play(port=None, wait=True)` method for MIDI playback

  - `save(path)` method for MIDI/Alda file export

  - `to_alda()` method for Alda source code export

  - Lazy `ast` and `midi` properties (computed and cached on first access)

  - `duration` property for total score length in seconds

  - Builder methods: `add()`, `with_part()`, `with_tempo()`, `with_volume()`

- Module-level convenience functions for one-liner usage:

  - `aldakit.play(source)` - parse and play Alda code

  - `aldakit.play_file(path)` - parse and play an Alda file

  - `aldakit.save(source, path)` - parse and save as MIDI

  - `aldakit.save_file(source_path, output_path)` - convert Alda file to MIDI

  - `aldakit.list_ports()` - list available MIDI output ports

#### Compose Module (`aldakit.compose`)

Programmatic music composition with domain objects that generate AST directly (no text parsing):

- **Core elements:**

  - `note(pitch, *, duration, octave, accidental, dots, ms, seconds, slurred)` - create notes

  - `rest(*, duration, dots, ms, seconds)` - create rests

  - `chord(*notes_or_pitches, duration)` - create chords

  - `seq(*elements)` - create sequences

  - `Seq.from_alda(source)` - parse Alda into a sequence

- **Part declarations:**

  - `part(*instruments, alias)` - instrument declarations

- **Attributes:**

  - `tempo(bpm, global_)` - tempo setting

  - `volume(level)` / `vol(level)` - volume control

  - `octave(n)` - set octave

  - `octave_up()` / `octave_down()` - relative octave changes

  - `quant(level)` - quantization/legato

  - `panning(level)` - stereo panning

  - Dynamic markings: `pp()`, `p()`, `mp()`, `mf()`, `f()`, `ff()`

- **Transformations:**

  - `Note.sharpen()` / `Note.flatten()` - accidental changes

  - `Note.transpose(semitones)` - pitch transposition

  - `Note.with_duration(n)` / `Note.with_octave(n)` - property changes

  - `note * n` / `seq * n` - repeat syntax

- **Advanced elements:**

  - `cram(*elements, duration)` - tuplet/cram expressions

  - `voice(number, *elements)` - voice for polyphonic writing

  - `voice_group(*voices)` - group of parallel voices

  - `var(name, *elements)` - variable definition

  - `var_ref(name)` - variable reference

  - `marker(name)` - marker (synchronization point)

  - `at_marker(name)` - jump to marker

- **Output methods:**

  - `to_ast()` - generate AST node directly

  - `to_alda()` - generate Alda source code

#### Scales Module (`aldakit.compose.scales`)

Music theory utilities for scales and modes:

- **Scale generation:**

  - `scale(root, scale_type)` - get pitch names for a scale

  - `scale_notes(root, scale_type, octave, duration, ascending)` - generate Seq of notes

  - `scale_degree(root, scale_type, degree, octave)` - get specific scale degree

  - `mode(root, mode_name)` - alias for scale (ionian, dorian, etc.)

- **Key relationships:**

  - `relative_minor(major_root)` - get relative minor (C -> A)

  - `relative_major(minor_root)` - get relative major (A -> C)

  - `parallel_minor(major_root)` - same root, minor mode

  - `parallel_major(minor_root)` - same root, major mode

- **Utilities:**

  - `transpose_scale(pitches, semitones)` - transpose pitch list

  - `interval_name(semitones)` - get interval name (0 -> "unison", 7 -> "perfect fifth")

  - `list_scales()` - list available scale types

  - `SCALE_INTERVALS` - dictionary of scale interval patterns

- **Scale types:** major, minor, harmonic-minor, melodic-minor, pentatonic, blues, chromatic, whole-tone, diminished, dorian, phrygian, lydian, mixolydian, locrian, japanese, arabic, hungarian-minor, spanish, bebop-dominant, bebop-major

#### Chords Module (`aldakit.compose.chords`)

Chord voicing utilities for building common chord types:

- **Core builder:**

  - `build_chord(root, chord_type, octave, duration, inversion)` - build any chord type

- **Triad constructors:**

  - `major(root)`, `minor(root)`, `dim(root)`, `aug(root)`, `sus2(root)`, `sus4(root)`

- **Seventh chord constructors:**

  - `maj7(root)`, `min7(root)`, `dom7(root)`, `dim7(root)`, `half_dim7(root)`, `min_maj7(root)`, `aug7(root)`

- **Extended chord constructors:**

  - `maj6(root)`, `min6(root)`, `dom9(root)`, `maj9(root)`, `min9(root)`, `add9(root)`, `power(root)`

- **Chord utilities:**

  - `arpeggiate(chord, pattern, duration)` - convert chord to arpeggio note sequence

  - `invert_chord(chord, inversion)` - apply inversion to existing chord

  - `voicing(chord, octaves)` - apply custom octave voicing (spread, close, etc.)

  - `list_chord_types()` - list available chord types

  - `CHORD_INTERVALS` - dictionary of chord interval patterns

#### Transform Module (`aldakit.compose.transform`)

AST-level transformers for musical sequences (can be exported back to Alda):

- **Pitch transformers:**

  - `transpose(seq, semitones)` - transpose all notes by semitones

  - `invert(seq, axis)` - invert intervals around an axis pitch

  - `reverse(seq)` - retrograde (reverse order)

  - `shuffle(seq, seed)` - random permutation

  - `retrograde_inversion(seq)` - combined reverse + invert

- **Structural transformers:**

  - `augment(seq, factor)` - lengthen durations (e.g., 8th -> quarter)

  - `diminish(seq, factor)` - shorten durations (e.g., quarter -> 8th)

  - `fragment(seq, length)` - take first N elements

  - `loop(seq, times)` - repeat sequence (explicit duplication)

  - `interleave(*seqs)` - alternate elements from multiple sequences

  - `rotate(seq, positions)` - rotate elements left/right

  - `take_every(seq, n, offset)` - sample every Nth element

  - `split(seq, size)` - split into chunks

  - `concat(*seqs)` - concatenate sequences

- **Helpers:**

  - `pipe(seq, *transforms)` - chain multiple transformations

  - `identity(seq)` - return sequence unchanged (placeholder)

#### MIDI Transform Module (`aldakit.midi.transform`)

MIDI-level transformers for post-MIDI-generation processing (operates on absolute timing, cannot be reversed to Alda):

- **Timing transformers:**

  - `quantize(seq, grid, strength)` - snap note start times to a grid

  - `humanize(seq, timing, velocity, duration, seed)` - add random variations

  - `swing(seq, grid, amount)` - apply swing feel to offbeat notes

  - `stretch(seq, factor)` - scale all timings by a factor

  - `shift(seq, seconds)` - shift all notes forward/backward in time

- **Velocity transformers:**

  - `accent(seq, pattern, amount, base_velocity)` - apply accent pattern

  - `crescendo(seq, start_vel, end_vel, start_time, end_time)` - gradual velocity increase

  - `diminuendo(seq, start_vel, end_vel, start_time, end_time)` - gradual velocity decrease

  - `normalize(seq, target)` - scale velocities to target maximum

  - `velocity_curve(seq, func)` - apply custom velocity transformation

  - `compress(seq, threshold, ratio)` - compress dynamic range

- **Filtering:**

  - `filter_notes(seq, predicate)` - keep notes matching a condition

  - `trim(seq, start, end)` - extract a time range

- **Combining:**

  - `merge(*seqs)` - combine multiple sequences into one

  - `concatenate(*seqs, gap)` - append sequences end-to-end

#### Generate Module (`aldakit.compose.generate`)

Generative functions for algorithmic music composition:

- **Random selection:**

  - `random_note(scale, duration, octave, seed)` - random note from a scale

  - `random_choice(options, seed)` - random selection from options

  - `weighted_choice(weighted_options, seed)` - probability-weighted selection

- **Random walks:**

  - `random_walk(start, steps, intervals, duration, ...)` - pitch random walk

  - `drunk_walk(start, steps, max_step, bias, ...)` - biased toward smaller intervals

- **Rhythmic generators:**

  - `euclidean(hits, steps, pitch, rotate)` - Euclidean rhythm patterns (tresillo, cinquillo, etc.)

  - `probability_seq(notes, length, probability)` - probabilistic note/rest sequence

  - `rest_probability(seq, probability)` - add random rests to existing sequence

- **Markov chains:**

  - `markov_chain(transitions)` - create chain from transition probabilities

  - `learn_markov(sequence, order)` - learn transitions from existing melody

  - `MarkovChain.generate(start, length)` - generate new melodies

- **L-Systems:**

  - `lsystem(axiom, rules, iterations, note_map)` - Lindenmayer system patterns

- **Cellular automata:**

  - `cellular_automaton(rule, width, steps, pitch_on)` - Wolfram elementary automata (rules 0-255)

- **Shift registers:**

  - `shift_register(length, taps, bits, scale, mode)` - Linear Feedback Shift Register patterns

  - `turing_machine(length, bits, scale, probability)` - Music Thing Modular-style evolving loops

#### MIDI Import (`aldakit.midi.smf_reader`, `aldakit.midi.midi_to_ast`)

Import MIDI files and convert them to Alda for editing, manipulation, and playback:

- **Score methods:**

  - `Score.from_midi_file(path, quantize_grid)` - import a MIDI file as a Score

  - `Score.from_file(path)` - now auto-detects .mid/.midi files and imports them

  - `score.to_alda()` - export imported MIDI as Alda source code

  - `score.save(path)` - re-save imported MIDI or convert to Alda

- **MIDI file reader:**

  - Full Standard MIDI File (SMF) format 0 and 1 support

  - Tempo map parsing with proper timing conversion

  - Note on/off pairing with duration calculation

  - Program change detection for instrument assignment

  - Variable-length quantity parsing

- **MIDI to AST conversion:**

  - MIDI pitch to note name mapping (with sharps for black keys)

  - Timing quantization to standard note values (whole, half, quarter, etc.)

  - Configurable quantization grid (default: 16th notes)

  - Chord detection for simultaneous notes

  - Rest insertion for gaps between notes

  - Multi-channel support (each channel becomes a separate part)

  - General MIDI program to instrument name mapping

- **Round-trip workflow:**

  - Import MIDI -> Edit as Alda -> Export back to MIDI

  - Import MIDI -> Apply transformations -> Play or save

#### Real-Time MIDI Transcription (`aldakit.midi.transcriber`)

Record MIDI input from a keyboard or controller and convert to Alda:

- **Module-level functions:**

  - `transcribe(duration, port_name, instrument, ...)` - record MIDI for a duration and return a Score

  - `list_input_ports()` - list available MIDI input ports

- **TranscribeSession class:**

  - `start(port_name)` - start recording from a MIDI port

  - `stop()` - stop recording and return a Seq

  - `poll()` - poll for incoming messages (call periodically)

  - `on_note(callback)` - set callback for note events (pitch, velocity, is_on)

- **Features:**

  - Thread-safe message queue (callbacks from C++ thread)

  - Automatic note duration detection

  - Configurable quantization grid

  - Gap detection and rest insertion

  - Pending note handling (notes still held when recording stops)

#### CLI Transcription Commands

- **New subcommands:**

  - `aldakit input-ports` - list available MIDI input ports

  - `aldakit transcribe` - record MIDI input and output Alda code

- **Transcribe options:**

  - `-d, --duration SECONDS` - recording duration (default: 10)

  - `-i, --instrument NAME` - instrument name (default: piano)

  - `-t, --tempo BPM` - tempo for quantization (default: 120)

  - `-q, --quantize GRID` - quantize grid in beats (default: 0.25 = 16th notes)

  - `-o, --output FILE` - save to file (.alda or .mid)

  - `--port NAME` - MIDI input port name

  - `--play` - play back the recording after transcription

  - `-v, --verbose` - show notes as they are played

  - `--alda-notes` - show notes in Alda notation (with -v)

## [0.1.3]

### Changed

- **Project renamed from `pyalda` to `aldakit`** for PyPI availability

- Package import changed from `from pyalda import ...` to `from aldakit import ...`

- Virtual MIDI port renamed from "PyAldaMIDI" to "AldaKitMIDI"

- Environment variables renamed from `PYALDA_SF2_DIR`/`PYALDA_SF2_DEFAULT` to `ALDAKIT_SF2_DIR`/`ALDAKIT_SF2_DEFAULT`

- FluidSynth helper script converted from shell to Python (`scripts/fluidsynth-gm.py`)

  - Cross-platform support (macOS, Linux, Windows)

  - Added `--list`, `--gain`, `--audio-driver`, `--midi-driver` options

  - Configuration via environment variables instead of hardcoded paths

- README improvements for PyPI presentation

  - Added platform badges (PyPI, Python version, platforms, license)

  - Fixed relative URLs to use absolute GitHub URLs

  - Clarified zero-dependency claim

  - Added Python version requirement

## [0.1.1]

### Added

#### Interactive REPL

- New `aldakit repl` subcommand for interactive music composition

- Syntax highlighting with custom color scheme (notes, durations, instruments, attributes)

- Auto-completion for instrument names (triggers on 3+ characters)

- Persistent command history across sessions

- Multi-line input support (Alt+Enter)

- REPL commands: `:help`, `:quit`, `:ports`, `:instruments`, `:tempo`, `:stop`

- Ctrl+C to stop playback without exiting

#### CLI Subcommands

- `aldakit repl` - Interactive REPL with line editing and history

- `aldakit ports` - List available MIDI output ports

- `aldakit play` - Explicit play command (also default behavior)

#### libremidi Backend

- Replaced mido and python-rtmidi with libremidi via nanobind

- Low-latency realtime MIDI playback

- Virtual MIDI port support ("AldaKitMIDI") for DAW integration

- Cross-platform support (macOS CoreMIDI, Linux ALSA, Windows)

- Explicit platform API selection (CoreMIDI on macOS, ALSA on Linux, WinMM on Windows)

- Support for both hardware and virtual/software MIDI ports (FluidSynth, IAC Driver, etc.)

#### Pure Python MIDI File Writer

- New `smf.py` module for Standard MIDI File output

- No external dependencies for MIDI file generation

- Support for tempo changes, program changes, control changes

#### Scripts and Documentation

- `scripts/fluidsynth-gm.sh` helper script for FluidSynth General MIDI setup

- Architecture diagram (`docs/architecture.d2`)

- Design document for programmatic API extension (`docs/extending-aldakit.md`)

### Changed

- Project renamed from `alda` to `aldakit`

- CLI uses subcommands instead of flags for major modes

- Virtual port name changed to "AldaKitMIDI"

- REPL prompt changed to `aldakit>`

### Removed

- mido dependency

- python-rtmidi dependency

- MidoBackend and RtMidiBackend classes

## [0.1.0]

### Added

#### Parser

- Hand-written recursive descent parser for the Alda music language

- Scanner (lexer) with context-sensitive tokenization for S-expressions

- 32 token types supporting all core Alda syntax

- 25+ AST node types with visitor pattern for tree traversal

- Source position tracking for error reporting

#### Core Syntax Support

- Notes (a-g) with accidentals (sharp `+`, flat `-`, natural `_`)

- Rests (`r`)

- Durations: numeric (`4`, `8`, `16`), dotted (`4.`), milliseconds (`500ms`), seconds (`2s`)

- Ties (`c1~1`) and slurs (`c~d`)

- Chords (`c/e/g`)

- Octave controls: set (`o4`), up (`>`), down (`<`)

- Parts with instrument declarations (`piano:`, `violin "v1":`)

- Multi-instrument parts (`violin/viola/cello "strings":`)

- S-expressions for attributes: `(tempo 120)`, `(vol 80)`, `(quant 90)`

- Dynamic markings: `(pp)`, `(p)`, `(mp)`, `(mf)`, `(f)`, `(ff)`, etc.

- Barlines (`|`) and comments (`# comment`)

#### Extended Syntax Support

- Variables: definition (`riff = c d e`) and reference (`riff`)

- Markers (`%verse`) and jumps (`@verse`)

- Voice groups (`V1:`, `V2:`, `V0:`)

- Cram expressions (`{c d e}2` for triplets)

- Bracketed sequences with repeats (`[c d e]*4`)

- On-repetitions (`c'1-3,5`)

#### MIDI Generation

- AST to MIDI conversion with `generate_midi()` function

- Support for 128 General MIDI instruments

- Tempo, volume, panning, and quantization handling

- Proper timing calculations for all duration types

#### MIDI Backends

- `MidoBackend`: File output (.mid) and playback via mido library

- `RtMidiBackend`: Low-latency realtime playback via python-rtmidi

#### Command-Line Interface

- `aldakit` command (or `python -m aldakit`)

- Play Alda files: `aldakit song.alda`

- Inline evaluation: `aldakit -e "piano: c d e"`

- MIDI export: `aldakit song.alda -o output.mid`

- Parse-only mode: `aldakit song.alda --parse-only`

- Backend selection: `--backend mido` or `--backend rtmidi`

- Port listing: `--list-ports`

#### Examples

- 13 example files demonstrating various features

- Simple melodies, chord progressions, dynamics

- Multi-instrument arrangements (duet, orchestra, jazz)

- Bach Prelude in C Major (simplified)

#### Testing

- 142 tests covering scanner, parser, and MIDI generation

- pytest-based test suite with `make test`
