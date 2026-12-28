"""Parse Standard MIDI Files and render score summaries for read_file."""

from __future__ import annotations

import heapq
import re
import struct
from array import array
from bisect import bisect_right, insort_right
from collections import deque
from dataclasses import dataclass, field
from itertools import chain, groupby
from operator import itemgetter
from typing import Callable, Sequence

from tools.builtin.files.binary import MAX_MIDI_BYTES, MIDI_MAGIC

_MAX_TRACKS = 256
_MAX_NOTES_STORED = 100_000
_MAX_NOTES_RENDERED = 2_000
_MAX_TEXT_EVENTS = 64
_MAX_META_EVENTS = 4_096
_MAX_ACTIVE_PER_KEY = 128
_MAX_ACTIVE_TOTAL = 8_192
_MAX_TEXT_CHARS = 200

# Keep the full timing map compact even when the metadata preview is capped.
_TEMPO = struct.Struct(">QI")
_METER = struct.Struct(">QBBB")

_TEXT_WORD = re.compile(r"[^\s\x00-\x1f\x7f-\x9f]+")

_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")

_MAJOR_KEYS: dict[int, str] = {
    -7: "Cb major", -6: "Gb major", -5: "Db major", -4: "Ab major",
    -3: "Eb major", -2: "Bb major", -1: "F major", 0: "C major",
    1: "G major", 2: "D major", 3: "A major", 4: "E major",
    5: "B major", 6: "F# major", 7: "C# major",
}
_MINOR_KEYS: dict[int, str] = {
    -7: "Ab minor", -6: "Eb minor", -5: "Bb minor", -4: "F minor",
    -3: "C minor", -2: "G minor", -1: "D minor", 0: "A minor",
    1: "E minor", 2: "B minor", 3: "F# minor", 4: "C# minor",
    5: "G# minor", 6: "D# minor", 7: "A# minor",
}

# Standard General MIDI Level 1 patch names (programs 0..127).
_GM_INSTRUMENTS: tuple[str, ...] = (
    "Acoustic Grand Piano", "Bright Acoustic Piano", "Electric Grand Piano", "Honky-tonk Piano",
    "Electric Piano 1", "Electric Piano 2", "Harpsichord", "Clavinet",
    "Celesta", "Glockenspiel", "Music Box", "Vibraphone",
    "Marimba", "Xylophone", "Tubular Bells", "Dulcimer",
    "Drawbar Organ", "Percussive Organ", "Rock Organ", "Church Organ",
    "Reed Organ", "Accordion", "Harmonica", "Tango Accordion",
    "Acoustic Guitar (nylon)", "Acoustic Guitar (steel)", "Electric Guitar (jazz)", "Electric Guitar (clean)",
    "Electric Guitar (muted)", "Overdriven Guitar", "Distortion Guitar", "Guitar Harmonics",
    "Acoustic Bass", "Electric Bass (finger)", "Electric Bass (pick)", "Fretless Bass",
    "Slap Bass 1", "Slap Bass 2", "Synth Bass 1", "Synth Bass 2",
    "Violin", "Viola", "Cello", "Contrabass",
    "Tremolo Strings", "Pizzicato Strings", "Orchestral Harp", "Timpani",
    "String Ensemble 1", "String Ensemble 2", "Synth Strings 1", "Synth Strings 2",
    "Choir Aahs", "Voice Oohs", "Synth Choir", "Orchestra Hit",
    "Trumpet", "Trombone", "Tuba", "Muted Trumpet",
    "French Horn", "Brass Section", "Synth Brass 1", "Synth Brass 2",
    "Soprano Sax", "Alto Sax", "Tenor Sax", "Baritone Sax",
    "Oboe", "English Horn", "Bassoon", "Clarinet",
    "Piccolo", "Flute", "Recorder", "Pan Flute",
    "Blown Bottle", "Shakuhachi", "Whistle", "Ocarina",
    "Lead 1 (square)", "Lead 2 (sawtooth)", "Lead 3 (calliope)", "Lead 4 (chiff)",
    "Lead 5 (charang)", "Lead 6 (voice)", "Lead 7 (fifths)", "Lead 8 (bass + lead)",
    "Pad 1 (new age)", "Pad 2 (warm)", "Pad 3 (polysynth)", "Pad 4 (choir)",
    "Pad 5 (bowed)", "Pad 6 (metallic)", "Pad 7 (halo)", "Pad 8 (sweep)",
    "FX 1 (rain)", "FX 2 (soundtrack)", "FX 3 (crystal)", "FX 4 (atmosphere)",
    "FX 5 (brightness)", "FX 6 (goblins)", "FX 7 (echoes)", "FX 8 (sci-fi)",
    "Sitar", "Banjo", "Shamisen", "Koto",
    "Kalimba", "Bagpipe", "Fiddle", "Shanai",
    "Tinkle Bell", "Agogo", "Steel Drums", "Woodblock",
    "Taiko Drum", "Melodic Tom", "Synth Drum", "Reverse Cymbal",
    "Guitar Fret Noise", "Breath Noise", "Seashore", "Bird Tweet",
    "Telephone Ring", "Helicopter", "Applause", "Gunshot",
)

# Channel voice data byte counts (excluding status byte).
_CHANNEL_DATA_LEN: dict[int, int] = {
    0x80: 2,  # Note Off
    0x90: 2,  # Note On
    0xA0: 2,  # Polyphonic Key Pressure
    0xB0: 2,  # Control Change
    0xC0: 1,  # Program Change
    0xD0: 1,  # Channel Pressure
    0xE0: 2,  # Pitch Bend
}


class MidiParseError(ValueError):
    """Raised when a file is not a valid Standard MIDI File."""


@dataclass
class MidiNote:
    track: int
    channel: int  # 0-based (9 = GM percussion)
    pitch: int
    velocity: int
    start_tick: int
    end_tick: int
    start_sec: float = 0.0
    end_sec: float = 0.0
    channel_stop_sec: float | None = None
    bar_beat: str = ""
    port: int = 0
    unclosed: bool = False
    offset: int = 0
    off_offset: int = 0

    @property
    def destination(self) -> int:
        return self.port * 16 + self.channel


@dataclass
class TempoEvent:
    tick: int
    us_per_quarter: int  # microseconds per quarter note
    track: int
    bar_beat: str = ""
    default: bool = False

    @property
    def label(self) -> str:
        return f"{self.bpm:.1f} BPM" + (" (default)" if self.default else "")

    @property
    def bpm(self) -> float:
        return 60_000_000.0 / self.us_per_quarter


@dataclass
class TimeSigEvent:
    tick: int
    numerator: int
    denominator: int  # power of two (e.g. 4, 8)
    track: int
    bar_beat: str = ""

    @property
    def label(self) -> str:
        return f"{self.numerator}/{self.denominator}"


@dataclass
class KeySigEvent:
    tick: int
    sharps_flats: int
    is_minor: bool
    track: int
    bar_beat: str = ""

    @property
    def label(self) -> str:
        table = _MINOR_KEYS if self.is_minor else _MAJOR_KEYS
        return table.get(self.sharps_flats, f"{self.sharps_flats:+d} ({'minor' if self.is_minor else 'major'})")


@dataclass
class TextEvent:
    tick: int
    track: int
    kind: str  # lyric | marker | cue | text | copyright
    text: str
    bar_beat: str = ""


@dataclass
class MidiTrackSummary:
    index: int
    name: str = ""
    instrument_meta: str = ""
    channels: set[int] = field(default_factory=set)
    programs: dict[tuple[int, int], None] = field(default_factory=dict)
    note_count: int = 0
    min_pitch: int | None = None
    max_pitch: int | None = None
    cc_count: int = 0
    pitch_bend_count: int = 0
    end_tick: int = 0
    duration_seconds: float = 0.0


@dataclass
class ParsedMidi:
    fmt: int
    declared_tracks: int
    ppqn: int | None  # None when SMPTE division is used
    smpte_fps: float | None
    smpte_tpf: int | None
    tracks: list[MidiTrackSummary] = field(default_factory=list)
    notes: list[MidiNote] = field(default_factory=list)
    total_notes: int = 0
    total_text_events: int = 0
    tempos: list[TempoEvent] = field(default_factory=list)
    time_sigs: list[TimeSigEvent] = field(default_factory=list)
    key_sigs: list[KeySigEvent] = field(default_factory=list)
    text_events: list[TextEvent] = field(default_factory=list)
    max_tick: int = 0
    duration_seconds: float = 0.0
    warnings: list[str] = field(default_factory=list)
    _reported: set[str] = field(default_factory=set, repr=False)

    def pattern(self, track: int) -> int:
        """Only format 2 tracks have separate clocks and channel state."""
        return track if self.fmt == 2 else 0


def pitch_name(pitch: int) -> str:
    """MIDI note number (0..127) -> scientific pitch notation (60 -> C4)."""
    octave = (pitch // 12) - 1
    return f"{_NOTE_NAMES[pitch % 12]}{octave}"


def _decode_text(raw: bytes) -> str:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    # Avoid splitting a multi-megabyte lyric into a list just to display its prefix.
    out = ""
    for word in _TEXT_WORD.finditer(text):
        if out:
            out += " "
        if len(out) + word.end() - word.start() > _MAX_TEXT_CHARS:
            return (out + text[word.start():word.start() + _MAX_TEXT_CHARS])[:_MAX_TEXT_CHARS - 1].rstrip() + "…"
        out += word.group()
    return out


def _md_cell(value: str) -> str:
    """Escape backslashes first, then pipes, so untrusted names cannot split Markdown table cells."""
    return value.replace("\\", "\\\\").replace("|", "\\|")


def _md_inline_code(value: str) -> str:
    """Render untrusted text safely as inline code so Markdown links/images cannot be injected."""
    runs = re.findall(r"`+", value)
    fence = "`" * (max((len(r) for r in runs), default=0) + 1)
    pad = " " if value.startswith("`") or value.endswith("`") else ""
    return f"{fence}{pad}{value}{pad}{fence}"


def _read_vlq(data: bytes, pos: int, end: int) -> tuple[int, int]:
    """Read an SMF variable-length quantity (up to 4 bytes)."""
    value = 0
    for _ in range(4):
        if pos >= end:
            raise MidiParseError("truncated variable-length quantity in MIDI track")
        byte = data[pos]
        pos += 1
        value = (value << 7) | (byte & 0x7F)
        if not (byte & 0x80):
            return value, pos
    raise MidiParseError("variable-length quantity exceeds 4-byte SMF limit")


def _read_channel_data_bytes(data: bytes, pos: int, end: int, count: int) -> tuple[list[int] | None, int]:
    """Read ``count`` channel-voice data bytes, skipping interleaved System Real-Time (0xF8-0xFE)."""
    out: list[int] = []
    while len(out) < count:
        if pos >= end:
            return None, pos
        b = data[pos]
        pos += 1
        if 0xF8 <= b <= 0xFE:
            continue
        if b >= 0x80:
            return None, pos
        out.append(b)
    return out, pos


def _parse_division(raw_div: int) -> tuple[int | None, float | None, int | None]:
    if raw_div & 0x8000:
        # SMPTE timecode: upper signed byte is -fps (-24, -25, -29 -> 29.97, -30).
        raw_fps = struct.unpack("b", bytes([(raw_div >> 8) & 0xFF]))[0]
        fps_mag = -raw_fps
        if fps_mag not in (24, 25, 29, 30):
            raise MidiParseError(f"unsupported SMPTE frame rate: {fps_mag}")
        tpf = raw_div & 0xFF
        if tpf <= 0:
            raise MidiParseError("invalid SMPTE ticks-per-frame (0)")
        fps = 30000 / 1001 if fps_mag == 29 else float(fps_mag)
        return None, fps, tpf
    if raw_div <= 0:
        raise MidiParseError("invalid PPQN division (0)")
    return raw_div, None, None


@dataclass
class _TrackTiming:
    tempos: bytearray = field(default_factory=bytearray)
    meters: bytearray = field(default_factory=bytearray)


def _build_tick_to_seconds(midi: ParsedMidi, tracks: list[_TrackTiming]) -> Callable[[int], float]:
    """Integrate MIDI microseconds per quarter independently of the display budget."""
    if midi.ppqn is None:
        assert midi.smpte_fps is not None and midi.smpte_tpf is not None
        ticks_per_sec = midi.smpte_fps * midi.smpte_tpf
        return lambda tick: tick / ticks_per_sec

    units_per_second = midi.ppqn * 1_000_000
    starts = array("Q", [0])
    seconds = array("d", [0.0])
    rates = array("I", [500_000])
    elapsed = 0
    streams = (_TEMPO.iter_unpack(t.tempos) for t in tracks)
    for tick, rate in heapq.merge(*streams, key=itemgetter(0)):
        if tick == starts[-1]:
            rates[-1] = rate
        elif rate != rates[-1]:
            elapsed += (tick - starts[-1]) * rates[-1]
            starts.append(tick)
            seconds.append(elapsed / units_per_second)
            rates.append(rate)

    def to_seconds(tick: int) -> float:
        i = bisect_right(starts, tick) - 1
        return seconds[i] + (tick - starts[i]) * rates[i] / units_per_second

    return to_seconds


def _build_tick_to_bar_beat(ppqn: int | None, tracks: list[_TrackTiming]) -> Callable[[int], str]:
    """Compute notated beats using the FF 58 count of 32nd notes per MIDI quarter."""
    if ppqn is None:
        return lambda tick: f"t{tick}"

    unit = ppqn * 32
    starts = array("Q", [0])
    bars = array("Q", [1])
    numerators = array("B", [4])
    scales = array("H", [4 * 8])
    streams = (_METER.iter_unpack(t.meters) for t in tracks)
    current = (4, 2, 8)
    for tick, events in groupby(heapq.merge(*streams, key=itemgetter(0)), key=itemgetter(0)):
        # Only the final signature at a tick can begin a new bar.
        _, num, power, bb = deque(events, maxlen=1)[0]
        if (num, power, bb) == current:
            continue
        current = (num, power, bb)
        scale = (1 << power) * bb
        if tick == starts[-1]:
            numerators[-1], scales[-1] = num, scale
            continue
        # A change of meter closes any partial bar. Changing only the click does not.
        elapsed = (tick - starts[-1]) * scales[-1]
        bar_length = unit * numerators[-1]
        bars.append(bars[-1] + (elapsed + bar_length - 1) // bar_length)
        starts.append(tick)
        numerators.append(num)
        scales.append(scale)

    def to_bar_beat(tick: int) -> str:
        i = bisect_right(starts, tick) - 1
        beats, remainder = divmod((tick - starts[i]) * scales[i], unit)
        whole_bars, beat = divmod(beats, numerators[i])
        bar = bars[i] + whole_bars
        hundredths = round(100 * remainder / unit)
        if hundredths == 100:
            beat += 1
            if beat == numerators[i]:
                return f"{bar + 1}:1"
            hundredths = 0
        fraction = f".{hundredths:02d}" if hundredths else ""
        return f"{bar}:{beat + 1}{fraction}"

    return to_bar_beat


_NoteHeap = list[tuple[int, int, int, int, int, MidiNote]]
_TEXT_KINDS = {0x01: "text", 0x02: "copyright", 0x05: "lyric", 0x06: "marker", 0x07: "cue"}


def _pair_stopped_key(notes: list[MidiNote], stops: list[tuple[int, int]]) -> None:
    """Keep explicit key-ups unless a stop and another attack intervene."""
    ons = [(n.start_tick, n.offset) for n in notes]
    offs = deque((n.end_tick, n.off_offset) for n in notes if not n.unclosed)
    for note, onset in zip(notes, ons):
        while offs and offs[0] < onset:
            offs.popleft()
        index = bisect_right(stops, onset)
        if index < len(stops):
            stop = stops[index]
            following = bisect_right(ons, stop)
            if following < len(ons) and (not offs or ons[following] < offs[0]):
                note.end_tick, note.off_offset = stop
                note.unclosed = False
                continue
        if offs:
            note.end_tick, note.off_offset = offs.popleft()
            note.unclosed = False


@dataclass
class _ChannelReleases:
    """Match spare format 1 releases after giving same-track note pairs priority."""

    events: dict[tuple[int, int], list[tuple[int, int]]] = field(default_factory=dict)
    count: int = 0
    stops: dict[tuple[int, int], list[tuple[int, int]]] = field(default_factory=dict)
    stop_count: int = 0

    def match_retriggers(self, notes: list[MidiNote]) -> None:
        """A channel stop before a retrigger frees the next key-up for the new attack."""
        if not self.stops:
            return
        for stops in self.stops.values():
            stops.sort()
        keys: dict[tuple[int, int, int], list[MidiNote]] = {}
        for note in notes:
            dest = note.destination
            if (0, dest) in self.stops:
                keys.setdefault((note.track, dest, note.pitch), []).append(note)
        for (_, dest, _), group in keys.items():
            if len(group) > 1:
                _pair_stopped_key(group, self.stops[0, dest])

    def apply(self, notes: list[MidiNote], fmt: int) -> None:
        if fmt == 1:
            self.match_retriggers(notes)
        if not self.events:
            return
        for events in self.events.values():
            events.sort(reverse=True)
        for note in notes:
            if not note.unclosed:
                continue
            releases = self.events.get((note.destination, note.pitch))
            while releases and releases[-1] <= (note.start_tick, note.track):
                releases.pop()
            if releases:
                note.end_tick, _ = releases.pop()
                note.unclosed = False


@dataclass
class _TrackReader:
    midi: ParsedMidi
    summary: MidiTrackSummary
    earliest: _NoteHeap
    timing: _TrackTiming
    releases: _ChannelReleases
    tempo_preview: dict[tuple[int, int], TempoEvent]
    port: int = 0
    in_sysex: bool = False
    active: dict[tuple[int, int], deque[tuple[int, int, int]]] = field(default_factory=dict)
    last_stop: dict[int, tuple[int, int]] = field(default_factory=dict)
    active_total: int = 0
    ended: bool = False

    def warn_once(self, warning: str) -> None:
        if warning not in self.midi._reported:
            self.midi._reported.add(warning)
            self.midi.warnings.append(warning)

    def finish_note(self, key: tuple[int, int], release: tuple[int, int], *, unclosed: bool = False) -> None:
        """Close the oldest attack on a key, even when a cap or track end forces the release."""
        destination, pitch = key
        start, velocity, offset = self.active[key].popleft()
        end, off_offset = release
        self.active_total -= 1
        track = self.summary
        self.midi.total_notes += 1
        track.note_count += 1
        track.min_pitch = pitch if track.min_pitch is None else min(track.min_pitch, pitch)
        track.max_pitch = pitch if track.max_pitch is None else max(track.max_pitch, pitch)
        # Negative keys put the latest retained onset at the heap root across all tracks.
        pattern = self.midi.pattern(track.index)
        priority = (-pattern, -start, -track.index, -pitch, -self.midi.total_notes)
        if self.midi.total_notes == _MAX_NOTES_STORED + 1:
            self.midi.warnings.append(f"stored notes capped at {_MAX_NOTES_STORED:,} earliest notes")
            heapq.heapify(self.earliest)
        if len(self.earliest) == _MAX_NOTES_STORED and priority <= self.earliest[0][:5]:
            return
        port, channel = divmod(destination, 16)
        note = MidiNote(track.index, channel, pitch, velocity, start, end, port=port, unclosed=unclosed,
                        offset=offset, off_offset=off_offset)
        if len(self.earliest) < _MAX_NOTES_STORED:
            self.earliest.append((*priority, note))
        else:
            heapq.heapreplace(self.earliest, (*priority, note))

    def meta(self, tick: int, kind: int, payload: bytes) -> None:
        midi = self.midi
        if kind >= 128:
            self.warn_once(f"track {self.summary.index} invalid meta type")
        elif kind == 0x21 and payload and payload[0] < 128:
            self.port = payload[0]
        elif kind == 0x03 and not self.summary.name:
            self.summary.name = _decode_text(payload)
        elif kind == 0x04 and not self.summary.instrument_meta:
            self.summary.instrument_meta = _decode_text(payload)
        elif kind in (0x51, 0x58, 0x59):
            self.record_change(tick, kind, payload)
        elif kind in _TEXT_KINDS and payload:
            text = _decode_text(payload)
            if not text:
                return
            midi.total_text_events += 1
            events = midi.text_events
            if len(events) == _MAX_TEXT_EVENTS:
                if midi.fmt == 2 or tick >= events[-1].tick:
                    return
                events.pop()
            event = TextEvent(tick, self.summary.index, _TEXT_KINDS[kind], text)
            if midi.fmt == 2:
                events.append(event)
            else:
                # Insert after simultaneous events so track and source order break ties.
                insort_right(events, event, key=lambda ev: ev.tick)

    def record_change(self, tick: int, kind: int, payload: bytes) -> None:
        """Use the known prefix of extended SMF metadata and skip invalid values."""
        midi = self.midi
        track = self.summary.index
        if kind == 0x51:
            us = int.from_bytes(payload[:3], "big")
            if len(payload) < 3 or not us:
                self.warn_once(f"track {track} invalid tempo")
                return
            self.timing.tempos.extend(_TEMPO.pack(tick, us))
            # A superseded tempo never consumes a display slot, even across simultaneous tracks.
            position = (midi.pattern(track), tick)
            if position in self.tempo_preview or len(self.tempo_preview) < _MAX_META_EVENTS:
                self.tempo_preview[position] = TempoEvent(tick, us, track)
            else:
                self.warn_once("tempo display limit reached; all changes used for timing")
        elif kind == 0x58:
            if len(payload) < 4 or not payload[0] or payload[1] > 8 or not payload[3]:
                self.warn_once(f"track {track} invalid time signature")
                return
            num, power, _, bb = payload[:4]
            self.timing.meters.extend(_METER.pack(tick, num, power, bb))
            if len(midi.time_sigs) < _MAX_META_EVENTS:
                midi.time_sigs.append(TimeSigEvent(tick, num, 1 << power, track))
            else:
                self.warn_once("meter display limit reached; all changes used for bar positions")
        else:
            if len(payload) < 2:
                self.warn_once(f"track {track} short key signature")
                return
            sf, mode = struct.unpack_from("bB", payload)
            if not -7 <= sf <= 7 or mode > 1:
                self.warn_once(f"track {track} invalid key signature")
                return
            if len(midi.key_sigs) < _MAX_META_EVENTS:
                midi.key_sigs.append(KeySigEvent(tick, sf, bool(mode), track))
            else:
                self.warn_once("key signature display limit reached")

    def note_on(self, tick: int, destination: int, pitch: int, velocity: int, offset: int) -> None:
        key = (destination, pitch)
        stack = self.active.get(key)
        stop = self.last_stop.get(destination)
        # After a channel stop, the next key-up belongs to the retriggered note.
        if stack and stop:
            while stack and stack[0][2] < stop[1]:
                self.finish_note(key, stop, unclosed=self.midi.fmt == 1)
        if stack and len(stack) >= _MAX_ACTIVE_PER_KEY:
            self.finish_note(key, (tick, offset))
            self.warn_once(f"overlapping active notes capped at {_MAX_ACTIVE_PER_KEY} per pitch; older notes shortened")
        if self.active_total >= _MAX_ACTIVE_TOTAL:
            self.warn_once(f"total simultaneous active notes capped at {_MAX_ACTIVE_TOTAL}")
            return
        if stack is None:
            stack = deque()
            self.active[key] = stack
        stack.append((tick, velocity, offset))
        self.active_total += 1

    def channel_event(self, tick: int, msg_type: int, channel: int, d1: int, d2: int, offset: int) -> None:
        self.summary.channels.add(channel)
        destination = self.port * 16 + channel
        if msg_type == 0x90 and d2 > 0:
            self.note_on(tick, destination, d1, d2, offset)
        elif msg_type in (0x80, 0x90):
            key = (destination, d1)
            stack = self.active.get(key)
            if stack:
                self.finish_note(key, (tick, offset))
                if not stack:
                    del self.active[key]
            elif self.midi.fmt == 1:
                if self.releases.count < _MAX_NOTES_STORED:
                    self.releases.events.setdefault(key, []).append((tick, self.summary.index))
                    self.releases.count += 1
                else:
                    self.warn_once("cross-track note release limit reached")
        elif msg_type == 0xC0 and channel != 9:
            self.summary.programs[channel, d1] = None
        elif msg_type == 0xB0:
            self.summary.cc_count += 1
            if d1 == 120 or d1 >= 123:
                self.last_stop[destination] = (tick, offset)
                if self.releases.stop_count < _MAX_META_EVENTS:
                    pattern = self.midi.pattern(self.summary.index)
                    self.releases.stops.setdefault((pattern, destination), []).append((tick, offset))
                    self.releases.stop_count += 1
                else:
                    self.warn_once("channel stop limit reached")
        elif msg_type == 0xE0:
            self.summary.pitch_bend_count += 1

    def read_system_event(self, data: bytes, pos: int, end: int, status: int, tick: int) -> int:
        """Return the next event offset after a complete system or meta event."""
        if status == 0xFF:
            if pos >= end:
                raise MidiParseError("missing meta event type")
            kind = data[pos]
            size, pos = _read_vlq(data, pos + 1, end)
            if pos + size > end:
                raise MidiParseError("truncated meta event")
            if kind == 0x2F:
                self.ended = True
                if pos + size != end:
                    self.warn_once(f"track {self.summary.index} data after End of Track ignored")
                return end
            self.meta(tick, kind, data[pos:pos + size])
        elif status in (0xF0, 0xF7):
            size, pos = _read_vlq(data, pos, end)
            if pos + size > end:
                raise MidiParseError("truncated SysEx event")
            if status == 0xF0 or self.in_sysex:
                self.in_sysex = not size or data[pos + size - 1] != 0xF7
        else:
            size = {0xF1: 1, 0xF2: 2, 0xF3: 1}.get(status, 0)
            if pos + size > end:
                raise MidiParseError("truncated system event")
        return pos + size

    def check_sysex(self, status: int) -> None:
        if self.in_sysex and status not in (0xF7, 0xFF):
            self.warn_once(f"track {self.summary.index} unterminated SysEx")
            self.in_sysex = False

    def read(self, data: bytes, chunk_start: int, chunk_end: int) -> None:
        track_idx = self.summary.index
        warnings = self.midi.warnings
        tick = 0
        running_status = 0
        before_meta = 0
        tpos = chunk_start

        while tpos < chunk_end:
            try:
                delta, tpos = _read_vlq(data, tpos, chunk_end)
            except MidiParseError:
                warnings.append(f"track {track_idx} ended mid-VLQ; partial track kept")
                break
            if tpos >= chunk_end:
                warnings.append(f"track {track_idx} missing event after delta")
                break

            byte = data[tpos]
            if byte >= 0x80:
                status = byte
                tpos += 1
                if status == 0xFF:
                    before_meta = running_status or before_meta
                    running_status = 0
                elif status < 0xF8:
                    running_status = status if status < 0xF0 else 0
                    before_meta = 0
            else:
                if before_meta:
                    # Some DAWs omit the required new status after metadata.
                    self.warn_once(f"track {track_idx} recovered invalid running status after meta event")
                    running_status, before_meta = before_meta, 0
                if running_status == 0:
                    warnings.append(f"track {track_idx} data byte without running status; track stopped")
                    break
                status = running_status

            self.check_sysex(status)
            if status >= 0xF0:
                try:
                    tpos = self.read_system_event(data, tpos, chunk_end, status, tick + delta)
                    tick += delta
                except MidiParseError as exc:
                    warnings.append(f"track {track_idx} {exc}")
                    break
                continue

            msg_type = status & 0xF0
            channel = status & 0x0F
            nbytes = _CHANNEL_DATA_LEN[msg_type]
            cbytes, tpos = _read_channel_data_bytes(data, tpos, chunk_end, nbytes)
            if cbytes is None:
                warnings.append(f"track {track_idx} invalid or truncated channel event")
                break
            d1 = cbytes[0]
            d2 = cbytes[1] if nbytes >= 2 else 0

            tick += delta
            self.channel_event(tick, msg_type, channel, d1, d2, tpos)

        self.check_sysex(0)
        if not self.ended:
            warnings.append(f"track {track_idx} missing End of Track")
        for key, stack in self.active.items():
            while stack:
                self.finish_note(key, (tick, tpos), unclosed=True)
        self.summary.end_tick = tick
        self.midi.max_tick = max(self.midi.max_tick, tick)


def _apply_timing(midi: ParsedMidi, timing: list[_TrackTiming], releases: _ChannelReleases) -> None:
    """Share one timeline across simultaneous tracks and start a fresh one per pattern."""
    sequential = midi.fmt == 2
    groups = [[track] for track in timing] if sequential else [timing]
    clocks = []
    for i, group in enumerate(groups):
        to_seconds = _build_tick_to_seconds(midi, group)
        to_bar = _build_tick_to_bar_beat(midi.ppqn, group)
        clocks.append((midi.duration_seconds, to_seconds, to_bar))
        if sequential:
            midi.duration_seconds += to_seconds(midi.tracks[i].end_tick)
        else:
            midi.duration_seconds = to_seconds(midi.max_tick)

    for track in midi.tracks:
        _, to_seconds, _ = clocks[midi.pattern(track.index)]
        track.duration_seconds = to_seconds(track.end_tick)
    for note in midi.notes:
        pattern = midi.pattern(note.track)
        offset, to_seconds, to_bar = clocks[pattern]
        note.start_sec = offset + to_seconds(note.start_tick)
        note.end_sec = offset + to_seconds(note.end_tick)
        # Keep raw key timing comparable to Desktop, but exclude rests after a channel stop.
        if note.unclosed:
            stops = releases.stops.get((pattern, note.destination), [])
            index = bisect_right(stops, (note.start_tick, note.offset))
            if index < len(stops) and stops[index][0] < note.end_tick:
                note.channel_stop_sec = offset + to_seconds(stops[index][0])
        prefix = f"P{note.track} " if sequential else ""
        note.bar_beat = prefix + to_bar(note.start_tick)
    for event in chain(midi.tempos, midi.time_sigs, midi.key_sigs, midi.text_events):
        _, _, to_bar = clocks[midi.pattern(event.track)]
        prefix = f"P{event.track} " if sequential else ""
        event.bar_beat = prefix + to_bar(event.tick)


def parse_midi_bytes(data: bytes) -> ParsedMidi:
    """Parse raw Standard MIDI File bytes into a structured :class:`ParsedMidi`."""
    if len(data) > MAX_MIDI_BYTES:
        raise MidiParseError(f"MIDI file too large ({len(data):,} bytes, limit is {MAX_MIDI_BYTES:,})")
    if data[:4] != MIDI_MAGIC:
        raise MidiParseError("not a Standard MIDI File (missing MThd header)")
    if len(data) < 14:
        raise MidiParseError("truncated MThd header")

    hdr_len = struct.unpack_from(">I", data, 4)[0]
    if hdr_len < 6 or 8 + hdr_len > len(data):
        raise MidiParseError(f"invalid MThd header length ({hdr_len})")

    fmt, declared_tracks, raw_div = struct.unpack_from(">HHH", data, 8)
    if fmt not in (0, 1, 2):
        raise MidiParseError(f"unsupported SMF format ({fmt})")
    ppqn, smpte_fps, smpte_tpf = _parse_division(raw_div)

    midi = ParsedMidi(fmt, declared_tracks, ppqn, smpte_fps, smpte_tpf)
    earliest: _NoteHeap = []
    releases = _ChannelReleases()
    tempo_preview: dict[tuple[int, int], TempoEvent] = {}
    timing: list[_TrackTiming] = []
    pos = 8 + hdr_len
    while pos + 8 <= len(data):
        chunk_id = data[pos : pos + 4]
        chunk_len = struct.unpack_from(">I", data, pos + 4)[0]
        chunk_start = pos + 8
        chunk_end = chunk_start + chunk_len
        if chunk_end > len(data):
            midi.warnings.append(f"truncated chunk {chunk_id!r} clamped to EOF")
            chunk_end = len(data)
        pos = chunk_end

        if chunk_id != b"MTrk":
            continue
        if len(midi.tracks) >= _MAX_TRACKS:
            midi.warnings.append(f"track limit ({_MAX_TRACKS}) reached; remaining tracks skipped")
            break

        summary = MidiTrackSummary(index=len(midi.tracks))
        midi.tracks.append(summary)
        timing.append(_TrackTiming())
        reader = _TrackReader(midi, summary, earliest, timing[-1], releases, tempo_preview)
        reader.read(data, chunk_start, chunk_end)
    else:
        if pos < len(data):
            midi.warnings.append("truncated chunk header at EOF")

    count = len(midi.tracks)
    if not count:
        raise MidiParseError("MIDI file contains no MTrk track chunks")
    if fmt == 0 and count > 1:
        midi.warnings.append(f"SMF format 0 file contains {count} MTrk chunks (spec specifies 1)")
    elif declared_tracks != count and count < _MAX_TRACKS:
        midi.warnings.append(f"header declared {declared_tracks} track(s) but found {count}")

    earliest.sort(reverse=True)
    midi.notes = [item[-1] for item in earliest]
    earliest.clear()
    midi.tempos = list(tempo_preview.values())
    releases.apply(midi.notes, fmt)
    _apply_timing(midi, timing, releases)
    return midi


def _format_duration(seconds: float) -> str:
    mins, hundredths = divmod(round(seconds * 100), 6000)
    secs = hundredths / 100
    return f"{mins}:{secs:05.2f}" if mins > 0 else f"{secs:.2f}s"


def _track_instrument_label(track: MidiTrackSummary) -> str:
    parts: list[str] = []
    if track.instrument_meta:
        parts.append(track.instrument_meta)
    if 9 in track.channels:
        parts.append("Drums (Ch 10)")
    per_channel: dict[int, int] = {}
    omitted = 0
    for channel, prog in track.programs:
        if per_channel.get(channel, 0) == 3:
            omitted += 1
            continue
        per_channel[channel] = per_channel.get(channel, 0) + 1
        name = _GM_INSTRUMENTS[prog]
        if len(track.channels) > 1:
            name += f" (Ch {channel + 1})"
        if name not in parts:
            parts.append(name)
    if omitted:
        parts.append(f"+{omitted} more")
    return ", ".join(parts) if parts else "—"


def _format_changes(events: Sequence[TempoEvent | TimeSigEvent | KeySigEvent], sequential: bool) -> str:
    """Collapse simultaneous duplicates before limiting the display to eight changes."""
    def position(event: TempoEvent | TimeSigEvent | KeySigEvent) -> tuple[int, int]:
        return (event.track if sequential else 0, event.tick)

    parts = []
    for _, group in groupby(sorted(events, key=position), key=position):
        tracks: dict[str, set[int]] = {}
        for event in group:
            location = f" @ {event.bar_beat}" if sequential or event.tick else ""
            tracks.setdefault(event.label + location, set()).add(event.track)
        for label, owners in tracks.items():
            detail = ""
            if len(tracks) > 1 and not sequential:
                detail = f" (tr {min(owners)})" if len(owners) == 1 else f" ({len(owners)} tracks)"
            parts.append(label + detail)
    suffix = f" (+{len(parts) - 8} more)" if len(parts) > 8 else ""
    return ", ".join(parts[:8]) + suffix


def format_midi_text(parsed: ParsedMidi) -> str:
    """Render a :class:`ParsedMidi` as compact, paginated Markdown for ``read_file``."""
    sequential = parsed.fmt == 2

    out: list[str] = ["# MIDI file", ""]

    timing = (
        f"{parsed.ppqn} PPQN"
        if parsed.ppqn is not None
        else f"SMPTE {parsed.smpte_fps:g} fps × {parsed.smpte_tpf} ticks/frame"
    )
    fmt_label = f"SMF {parsed.fmt} (sequential patterns)" if parsed.fmt == 2 else f"SMF {parsed.fmt}"
    out.append(
        f"Format: {fmt_label} | Tracks: {len(parsed.tracks)} | "
        f"Notes: {parsed.total_notes:,} | Duration: {_format_duration(parsed.duration_seconds)} | Timing: {timing}"
    )

    tempos = parsed.tempos
    if sequential and tempos and parsed.ppqn:
        initial = {event.track for event in tempos if not event.tick}
        tempos = tempos + [TempoEvent(0, 500_000, track.index, f"P{track.index} 1:1", default=True)
                           for track in parsed.tracks if track.index not in initial]

    for title, events, default in (
        ("Tempo", tempos, "120.0 BPM"),
        ("Time signature", parsed.time_sigs, "4/4"),
        ("Key signature", parsed.key_sigs, None),
    ):
        if events:
            changes = _format_changes(events, sequential)
            if default and parsed.ppqn and not sequential and all(event.tick for event in events):
                changes = f"{default} (default), {changes}"
            out.append(f"{title}: {changes}")
        elif default and parsed.ppqn is not None:
            out.append(f"{title}: {default} (default)")

    if parsed.warnings:
        suffix = f" (+{len(parsed.warnings) - 5} more)" if len(parsed.warnings) > 5 else ""
        out.append(f"Warnings: {'; '.join(parsed.warnings[:5])}{suffix}")

    out += [
        "",
        "## Tracks",
        "| # | Name | Channels | Instrument | Notes | Pitch range | CC / Bend |",
        "|---|---|---|---|---|---|---|",
    ]
    for tr in parsed.tracks:
        name = _md_cell(tr.name or "—")
        chs = ",".join(str(c + 1) for c in sorted(tr.channels)) if tr.channels else "—"
        inst = _md_cell(_track_instrument_label(tr))
        prange = (
            f"{pitch_name(tr.min_pitch)}–{pitch_name(tr.max_pitch)}"
            if tr.min_pitch is not None and tr.max_pitch is not None
            else "—"
        )
        cc_bend = f"{tr.cc_count} / {tr.pitch_bend_count}" if (tr.cc_count or tr.pitch_bend_count) else "—"
        out.append(f"| {tr.index} | {name} | {chs} | {inst} | {tr.note_count:,} | {prange} | {cc_bend} |")

    if parsed.text_events:
        out += ["", "## Markers & Text"]
        for ev in parsed.text_events:
            out.append(f"- [{ev.bar_beat} | {ev.kind} | tr {ev.track}] {_md_inline_code(ev.text)}")
        omitted = parsed.total_text_events - len(parsed.text_events)
        if omitted:
            out.append(f"... {omitted:,} more text/lyric events omitted")

    if parsed.notes:
        shown = parsed.notes[:_MAX_NOTES_RENDERED]
        out += [
            "",
            f"## Note Events (showing {len(shown):,} of {parsed.total_notes:,})",
            "| Bar:Beat | Time | Tr | Ch | Note | Vel | Dur |",
            "|---|---|---|---|---|---|---|",
        ]
        for n in shown:
            end = n.end_sec if n.channel_stop_sec is None else n.channel_stop_sec
            dur = max(0.0, end - n.start_sec)
            out.append(
                f"| {n.bar_beat} | {n.start_sec:.2f}s | {n.track} | {n.channel + 1} "
                f"| {pitch_name(n.pitch)} ({n.pitch}) | {n.velocity} | {dur:.2f}s |"
            )
        if parsed.total_notes > len(shown):
            out.append(
                f"\n... {parsed.total_notes - len(shown):,} more note(s) omitted; "
                "inspect the full file via Python/mido in terminal if you need every event."
            )

    return "\n".join(out)


def extract_midi_bytes(data: bytes) -> str:
    """Parse raw SMF bytes and return formatted Markdown (raises MidiParseError on invalid input)."""
    return format_midi_text(parse_midi_bytes(data))


def extract_midi_file(path: str) -> str:
    """Read and extract a local ``.mid`` / ``.midi`` file."""
    with open(path, "rb") as fh:
        data = fh.read(MAX_MIDI_BYTES + 1)
    return extract_midi_bytes(data)
