"""Tests for zero-dependency Standard MIDI File (.mid / .midi) extraction in read_file."""

from __future__ import annotations

import json
import struct
import tempfile
import time
import unittest
from pathlib import Path

import pytest

from tools.builtin.files.operations import Shell
from tools.builtin.files.tool import patch_tool, read_file_tool, write_file_tool
from tools.registry import registry
from tools.builtin.files.extract import (
    ExtractionError,
    extract_document_bytes,
    extract_document_text,
)
from tools.builtin.files.midi import MidiParseError, parse_midi_bytes, pitch_name


def _vlq(n: int) -> bytes:
    buf = [n & 0x7F]
    n >>= 7
    while n:
        buf.append((n & 0x7F) | 0x80)
        n >>= 7
    return bytes(reversed(buf))


def _meta(delta: int, meta_type: int, payload: bytes) -> bytes:
    return _vlq(delta) + bytes([0xFF, meta_type]) + _vlq(len(payload)) + payload


def _chunk(tag: bytes, payload: bytes) -> bytes:
    return tag + struct.pack(">I", len(payload)) + payload


def _build_smf(tracks: list[bytes], *, fmt: int = 1, division: int = 480) -> bytes:
    header = _chunk(b"MThd", struct.pack(">HHH", fmt, len(tracks), division))
    return header + b"".join(_chunk(b"MTrk", tr) for tr in tracks)


_SMF_CASES = Path(__file__).parents[3] / "fixtures" / "midi-smf.json"


@pytest.mark.parametrize("case", json.loads(_SMF_CASES.read_text(encoding="utf-8-sig")), ids=lambda case: case["name"])
def test_shared_smf_fixture(case):
    tracks = [b"".join(bytes.fromhex(part["hex"]) * part.get("repeat", 1) for part in parts)
              for parts in case["tracks"]]
    raw = _build_smf(tracks, fmt=case["format"], division=case["division"])
    midi = parse_midi_bytes(raw)
    if "duration" in case:
        assert midi.duration_seconds == pytest.approx(case["duration"], abs=1e-8)
    for note, expected in zip(midi.notes, case["notes"], strict=True):
        assert note.start_sec == pytest.approx(expected["start"], abs=1e-8)
        assert note.end_sec == pytest.approx(expected["end"], abs=1e-8)
        if "bar" in expected:
            assert note.bar_beat.split(":")[0] == str(expected["bar"])
    if "key" in case:
        assert midi.key_sigs[0].label == case["key"]
    if "instrument" in case:
        assert case["instrument"] in extract_document_bytes(raw, "fixture.mid")
    if "warning" in case:
        assert case["warning"] in " ".join(midi.warnings)


class TestMidiExtract(unittest.TestCase):
    def test_unmatched_releases_respect_ports_and_track_ownership(self):
        on = bytes.fromhex("00 90 3c 50")
        off = bytes.fromhex("78 80 3c 00")
        end = _meta(480, 47, b"")
        other_port = _meta(0, 33, b"\x01") + off + end
        local = on + off + end
        for tracks, fmt, ends in [
            ([on + end, other_port], 1, [480]),
            ([on + end, local], 1, [480, 120]),
            ([off + end, on + end], 1, [120]),
            ([on + end, off + end], 2, [480]),
        ]:
            parsed = parse_midi_bytes(_build_smf(tracks, fmt=fmt))
            self.assertEqual([n.end_tick for n in parsed.notes], ends)

    def test_channel_stop_ends_an_unreleased_note_before_a_rest(self):
        on = bytes.fromhex("00 90 3c 64")
        end = _meta(4800, 47, b"")
        for cc in (120, 123):
            stop = _vlq(240) + bytes([0xB0, cc, 0])
            for fmt, tracks in [(0, [on + stop + end]), (1, [on + end, stop + end]), (2, [on + stop + end])]:
                text = extract_document_bytes(_build_smf(tracks, fmt=fmt), "stop.mid")
                self.assertIn("| C4 (60) | 100 | 0.25s |", text)
            self.assertIn("| C4 (60) | 100 | 5.00s |", extract_document_bytes(
                _build_smf([on + end, stop + end], fmt=2), "independent.mid"))

    def test_partial_chunk_header_warns_without_losing_complete_tracks(self):
        score = _build_smf([_meta(480, 47, b"")], fmt=0)
        parsed = parse_midi_bytes(score + b"MTrk\0\0")
        self.assertEqual(parsed.duration_seconds, 0.5)
        self.assertIn("chunk header", parsed.warnings[0])

    def test_percussion_programs_are_not_melodic_patches(self):
        track = bytes.fromhex("00 c0 20 00 c9 00 00 90 3c 64 00 99 24 64 60 80 3c 00 00 89 24 00")
        text = extract_document_bytes(_build_smf([track + _meta(0, 47, b"")], fmt=0), "mix.mid")
        self.assertIn("Drums (Ch 10)", text)
        self.assertIn("Acoustic Bass (Ch 1)", text)
        self.assertNotIn("Piano", text)

        programs = b"".join(bytes([0, 0xC0 + channel, channel]) for channel in range(16))
        names = extract_document_bytes(_build_smf([programs + _meta(0, 47, b"")], fmt=0), "channels.mid")
        self.assertIn("Dulcimer (Ch 16)", names)
        self.assertNotIn("Glockenspiel (Ch 10)", names)

    def test_repeated_part_signatures_leave_room_for_later_changes(self):
        initial = _meta(0, 89, bytes([0, 0])) + _meta(0, 88, bytes([4, 2, 24, 8]))
        change = _meta(480, 89, bytes([1, 0])) + _meta(0, 88, bytes([3, 2, 24, 8]))
        end = _meta(0, 47, b"")
        data = _build_smf([initial + change + end] + [initial + end] * 9)
        text = extract_document_bytes(data, "parts.mid")
        self.assertIn("Key signature: C major, G major @ 2:1", text)
        self.assertIn("Time signature: 4/4, 3/4 @ 2:1", text)

    def test_simultaneous_keys_retain_track_ownership(self):
        parts = [_meta(0, 89, bytes([int(i == 3), 0])) + _meta(480, 47, b"") for i in range(10)]
        text = extract_document_bytes(_build_smf(parts), "transposed.mid")
        self.assertIn("Key signature: C major (9 tracks), G major (tr 3)", text)

    def test_pattern_metadata_uses_playback_order_and_local_positions(self):
        def pattern(delta, tempo, key, marker):
            return (_meta(delta, 81, tempo.to_bytes(3, "big")) + _meta(0, 89, bytes([key, 0]))
                    + _meta(0, 6, marker) + _meta(480, 47, b""))

        data = _build_smf([pattern(480, 600000, 1, b"first"), pattern(0, 400000, 2, b"second")], fmt=2)
        text = extract_document_bytes(data, "patterns.midi")
        self.assertIn("100.0 BPM @ P0 1:2, 150.0 BPM @ P1 1:1", text)
        self.assertIn("G major @ P0 1:2, D major @ P1 1:1", text)
        self.assertLess(text.index("`first`"), text.index("`second`"))

    def test_counts_lyrics_past_the_storage_limit(self):
        line = _meta(1, 5, b"la") * 5 + _meta(1, 5, b"\r")
        data = _build_smf([line * 100 + _meta(0, 47, b"")])
        text = extract_document_bytes(data, "karaoke.mid")
        self.assertEqual(text.count(" | lyric | "), 64)
        self.assertIn("436 more text/lyric events omitted", text)

    def test_text_budget_keeps_earliest_events_in_playback_order(self):
        end = _meta(0, 47, b"")
        vocals = _meta(480, 5, b"la") * 130 + end
        markers = _meta(0, 6, b"Intro") + _meta(1920, 6, b"Verse") + end
        text = extract_document_bytes(_build_smf([end, vocals, markers]), "vocals.mid")
        self.assertLess(text.index("`Intro`"), text.index("`la`"))
        self.assertIn("`Verse`", text)
        self.assertIn("68 more text/lyric events omitted", text)
        separate = extract_document_bytes(_build_smf([vocals, markers], fmt=2), "patterns.mid")
        self.assertNotIn("`Intro`", separate)

    def test_extended_metadata_keeps_the_known_prefix(self):
        track = (_meta(0, 81, bytes.fromhex("0f 42 40 00")) + _meta(0, 89, bytes([1, 0, 42]))
                 + bytes.fromhex("00 90 3c 60 83 60 80 3c 40") + _meta(0, 47, b""))
        data = _build_smf([track], fmt=0)
        parsed = parse_midi_bytes(data)
        self.assertEqual(parsed.notes[0].end_sec, 1.0)
        self.assertIn("G major", extract_document_bytes(data, "extended.mid"))
        self.assertFalse(parsed.warnings)

    def test_notated_beat_scale_and_click_changes(self):
        for scale, expected in ((4, "1:2"), (8, "1:3"), (16, "2:1")):
            track = (_meta(0, 88, bytes([4, 2, 24, scale])) + _meta(480, 88, bytes([4, 2, 48, scale]))
                     + _vlq(480) + bytes([0x90, 60, 100]) + _meta(480, 47, b""))
            for fmt in (0, 1, 2):
                parsed = parse_midi_bytes(_build_smf([track], fmt=fmt))
                self.assertEqual(parsed.notes[0].bar_beat, ("P0 " if fmt == 2 else "") + expected)
                self.assertEqual(parsed.notes[0].start_sec, 1.0)

    def test_dense_timing_maps_stay_accurate_past_the_display_budget(self):
        tempo = b"".join(_meta(120 if i else 0, 81, (500000 + i * 100).to_bytes(3, "big"))
                         for i in range(5000))
        end = _meta(0, 47, b"")
        notes = _vlq(600000) + bytes.fromhex("90 3c 40 83 60 80 3c 00") + end
        data = _build_smf([tempo + _meta(600, 47, b""), notes])
        note = parse_midi_bytes(data).notes[0]
        # The linear ramp averages 749950 microseconds over 1250 quarters.
        self.assertAlmostEqual(note.start_sec, 937.4375)
        self.assertAlmostEqual(note.end_sec - note.start_sec, 0.9999)
        meters = _meta(0, 88, bytes([4, 2, 24, 8])) * 4096 + _meta(0, 88, bytes([3, 2, 24, 8]))
        later = _vlq(1440) + bytes.fromhex("90 40 40 60 80 40 00") + end
        sequential = parse_midi_bytes(_build_smf([tempo + notes, meters + later], fmt=2))
        self.assertEqual(sequential.notes[1].bar_beat, "P1 2:1")
        self.assertAlmostEqual(sequential.notes[1].start_sec - sequential.tracks[0].duration_seconds, 1.5)

    def test_incomplete_events_warn_without_inventing_notes(self):
        for tail in ("01", "00 ff", "00 ff 51 03 07 a1", "00 f0 04 01", "00 90 3c 90", "00 f2 01", "",
                     "00 ff 2f 00 00 90 3c 40", "00 ff 58 02 03 02", "00 ff 58 04 04 02 18 00",
                     "00 ff 59 02 01 02", "00 ff 51 02 07 a1", "00 ff 51 03 00 00 00"):
            with self.subTest(tail=tail):
                data = _build_smf([bytes.fromhex("00 90 40 64 60 80 40 00 " + tail)])
                parsed = parse_midi_bytes(data)
                self.assertEqual([note.pitch for note in parsed.notes], [64])
                self.assertTrue(parsed.warnings)
                self.assertIn("Warnings:", extract_document_bytes(data, "partial.mid"))

    def test_format1_multitrack_tempo_timesig_keysig_lyrics_and_running_status(self):
        # Track 0: tempo 120 BPM (500000 us) at tick 0, 60 BPM (1000000 us) at tick 960 (beat 3),
        # time sig 4/4 at tick 0 -> 3/4 at tick 1920 (bar 2), key sig D minor (-1 flat, minor), marker.
        t0 = b"".join([
            _meta(0, 0x03, b"Conductor"),
            _meta(0, 0x51, struct.pack(">I", 500_000)[1:]),
            _meta(0, 0x58, bytes([4, 2, 24, 8])),  # 4/4
            _meta(0, 0x59, bytes([0xFF, 1])),  # -1 = D minor
            _meta(0, 0x06, b"Intro"),
            _meta(960, 0x51, struct.pack(">I", 1_000_000)[1:]),  # 60 BPM at tick 960
            _meta(960, 0x58, bytes([3, 2, 24, 8])),  # 3/4 at bar 2 (tick 1920)
            _meta(0, 0x2F, b""),
        ])

        # Track 1: Piano with running status + velocity-0 note-off + CC64 + lyric.
        t1 = b"".join([
            _meta(0, 0x03, b"Lead Piano"),
            _vlq(0) + bytes([0xC0, 0]),  # Acoustic Grand Piano on ch 0
            _vlq(0) + bytes([0xB0, 64, 127]),  # Sustain pedal on
            _meta(0, 0x05, b"la"),
            _vlq(0) + bytes([0x90, 60, 100]),
            _vlq(480) + bytes([60, 0]),  # running status velocity-0 note-off
            _vlq(480) + bytes([64, 90]),  # running status note-on at tick 960
            _vlq(480) + bytes([0x80, 64, 64]),  # explicit note-off at tick 1440
            _meta(0, 0x2F, b""),
        ])

        # Track 2: Drums on channel 10 (index 9) + overlapping same-pitch notes.
        t2 = b"".join([
            _meta(0, 0x03, b"Drums"),
            _vlq(0) + bytes([0x99, 36, 110]),
            _vlq(240) + bytes([0x99, 36, 80]),
            _vlq(240) + bytes([0x89, 36, 0]),
            _vlq(240) + bytes([0x89, 36, 0]),
            _meta(0, 0x2F, b""),
        ])

        raw = _build_smf([t0, t1, t2], fmt=1, division=480)
        parsed = parse_midi_bytes(raw)
        self.assertEqual(parsed.fmt, 1)
        self.assertEqual(parsed.ppqn, 480)
        self.assertEqual(parsed.total_notes, 4)
        # Duration: ticks 0..960 @ 120 BPM = 1.0s; ticks 960..1920 @ 60 BPM = 2.0s -> total 3.0s.
        self.assertAlmostEqual(parsed.duration_seconds, 3.0, places=3)

        text = extract_document_bytes(raw, "demo.mid")
        self.assertIn("# MIDI file", text)
        self.assertIn("Format: SMF 1 | Tracks: 3 | Notes: 4 | Duration: 3.00s | Timing: 480 PPQN", text)
        self.assertIn("120.0 BPM", text)
        self.assertIn("60.0 BPM @ 1:3", text)
        self.assertIn("4/4", text)
        self.assertIn("3/4 @ 2:1", text)
        self.assertIn("D minor", text)
        self.assertIn("Acoustic Grand Piano", text)
        self.assertIn("Drums (Ch 10)", text)
        self.assertIn("C4 (60)", text)
        self.assertIn("E4 (64)", text)
        self.assertIn("[1:1 | marker | tr 0] `Intro`", text)
        self.assertIn("[1:1 | lyric | tr 1] `la`", text)
        # E4 starts at tick 960 (1.00s) and runs 480 ticks at 60 BPM = 1.00s duration.
        self.assertIn("| 1:3 | 1.00s | 1 | 1 | E4 (64) | 90 | 1.00s |", text)

    def test_format2_independent_sequential_patterns(self):
        # Pattern 0: 120 BPM (0.5s per quarter) -> 480 ticks = 0.5s
        p0 = b"".join([
            _meta(0, 0x03, b"Pattern A"),
            _meta(0, 0x51, struct.pack(">I", 500_000)[1:]),
            _vlq(0) + bytes([0x90, 60, 100]),
            _vlq(480) + bytes([0x80, 60, 0]),
            _meta(0, 0x2F, b""),
        ])
        # Pattern 1: 60 BPM (1.0s per quarter) -> 480 ticks = 1.0s (total = 1.5s, NOT max = 1.0s)
        p1 = b"".join([
            _meta(0, 0x03, b"Pattern B"),
            _meta(0, 0x51, struct.pack(">I", 1_000_000)[1:]),
            _vlq(0) + bytes([0x90, 64, 90]),
            _vlq(480) + bytes([0x80, 64, 0]),
            _meta(0, 0x2F, b""),
        ])
        raw = _build_smf([p0, p1], fmt=2, division=480)
        parsed = parse_midi_bytes(raw)
        self.assertAlmostEqual(parsed.duration_seconds, 1.5, places=3)
        self.assertAlmostEqual(parsed.notes[0].start_sec, 0.0, places=3)
        self.assertAlmostEqual(parsed.notes[0].end_sec, 0.5, places=3)
        self.assertAlmostEqual(parsed.notes[1].start_sec, 0.5, places=3)
        self.assertAlmostEqual(parsed.notes[1].end_sec, 1.5, places=3)
        text = extract_document_bytes(raw, "patterns.mid")
        self.assertIn("SMF 2 (sequential patterns)", text)
        self.assertIn("P0 1:1", text)
        self.assertIn("P1 1:1", text)
        tempo = _meta(0, 81, (600_000).to_bytes(3, "big"))
        patterns = _build_smf([tempo * 4096 + p1, _meta(480, 47, b"")], fmt=2)
        summary = extract_document_bytes(patterns, "default.mid")
        self.assertIn("Tempo: 60.0 BPM @ P0 1:1, 120.0 BPM (default) @ P1 1:1", summary)
        self.assertNotIn("100.0 BPM", summary)

    def test_mid_bar_meter_change_and_near_downbeat_rollover(self):
        # 4/4 at tick 0 (1920 ticks/bar), humanized note at tick 1918 (beat 4.9958 -> rolls over to 2:1, NOT 1:5!)
        # then mid-bar change to 6/8 at tick 2880 (halfway through bar 2 -> starts bar 3 on beat 1).
        t0 = b"".join([
            _meta(0, 0x58, bytes([4, 2, 24, 8])),  # 4/4 @ tick 0
            _vlq(1918) + bytes([0x90, 60, 100]),  # 2 ticks before bar 2 downbeat
            _vlq(2) + bytes([0x80, 60, 0]),
            _meta(960, 0x58, bytes([6, 3, 24, 8])),  # 6/8 @ tick 2880 (mid-bar 2 -> bar 3:1)
            _vlq(0) + bytes([0x90, 62, 100]),  # D4 right on bar 3:1
            _vlq(240) + bytes([0x80, 62, 0]),
            _vlq(0) + bytes([0x90, 64, 100]),  # E4 on bar 3:2 (one eighth = 240 ticks in 6/8)
            _vlq(240) + bytes([0x80, 64, 0]),
            _meta(0, 0x2F, b""),
        ])
        raw = _build_smf([t0], fmt=0, division=480)
        parsed = parse_midi_bytes(raw)
        bars = [n.bar_beat for n in parsed.notes]
        self.assertEqual(bars, ["2:1", "3:1", "3:2"])
        text = extract_document_bytes(raw, "meter.mid")
        self.assertNotIn("1:5", text)

    def test_smpte_division_and_unknown_chunk_skipped(self):
        # SMPTE -25 fps (0xE7 = -25 signed) × 40 ticks/frame = 1000 ticks/sec.
        smpte_div = (0xE7 << 8) | 40
        track = b"".join([
            _vlq(0) + bytes([0x90, 69, 100]),
            _vlq(1000) + bytes([0x80, 69, 0]),
            _meta(0, 0x2F, b""),
        ])
        raw = (
            _chunk(b"MThd", struct.pack(">HHH", 0, 1, smpte_div))
            + _chunk(b"XTRA", b"ignored vendor chunk")
            + _chunk(b"MTrk", track)
        )
        parsed = parse_midi_bytes(raw)
        self.assertIsNone(parsed.ppqn)
        self.assertEqual(parsed.smpte_fps, 25.0)
        self.assertEqual(parsed.smpte_tpf, 40)
        self.assertAlmostEqual(parsed.duration_seconds, 1.0, places=3)
        text = extract_document_bytes(raw, "smpte.midi")
        self.assertIn("SMPTE 25 fps × 40 ticks/frame", text)
        self.assertNotIn("BPM (default)", text)
        self.assertIn("A4 (69)", text)

        drop_frame = _build_smf([_meta(30000 * 80, 47, b"")], fmt=0, division=0xE350)
        self.assertAlmostEqual(parse_midi_bytes(drop_frame).duration_seconds, 1001.0)
        rounded = _build_smf([_meta(119996, 47, b"")], fmt=0, division=0xE728)
        self.assertIn("Duration: 2:00.00", extract_document_bytes(rounded, "rounded.mid"))

    def test_unclosed_note_and_sysex_reset_running_status(self):
        track = b"".join([
            _vlq(0) + bytes([0x90, 72, 100]),
            _vlq(480) + bytes([0xF0, 3, 0x7E, 0x7F, 0xF7]),
            _vlq(0) + bytes([64, 100]),
            _meta(0, 0x2F, b""),
        ])
        raw = _build_smf([track], fmt=0, division=480)
        parsed = parse_midi_bytes(raw)
        self.assertEqual(parsed.total_notes, 1)
        self.assertEqual(parsed.notes[0].end_tick, 480)
        self.assertEqual(pitch_name(72), "C5")
        self.assertIn("without running status", parsed.warnings[0])

        marker = bytes.fromhex("00 90 3c 60") + _meta(0, 6, b"M")
        missing = marker + bytes.fromhex("00 40 60 60 3c 00 00 40 00") + _meta(0, 47, b"")
        recovered = parse_midi_bytes(_build_smf([missing], fmt=0))
        self.assertIn("running status", recovered.warnings[0])
        explicit = marker + bytes.fromhex("00 90 40 60 60 3c 00 00 40 00") + _meta(0, 47, b"")
        valid = parse_midi_bytes(_build_smf([explicit], fmt=0))
        self.assertEqual(valid.total_notes, 2)
        self.assertFalse(valid.warnings)

    def test_sanitizes_markdown_injection_and_control_chars(self):
        track = b"".join([
            _meta(0, 0x03, b"Evil\\|Col\x1b[31mName"),
            _meta(0, 0x05, b"[click](https://evil.test) `backtick`"),
            _vlq(0) + bytes([0x90, 60, 100]),
            _vlq(480) + bytes([0x80, 60, 0]),
            _meta(0, 0x2F, b""),
        ])
        raw = _build_smf([track], fmt=0, division=480)
        text = extract_document_bytes(raw, "sanitize.mid")
        self.assertNotIn("\x1b", text)
        # Backslash escaped BEFORE pipe so table cell count is preserved.
        self.assertIn("Evil\\\\\\|Col", text)
        # Lyric wrapped in double-backtick inline code (padded on both sides per CommonMark).
        self.assertIn("`` [click](https://evil.test) `backtick` ``", text)

    def test_dos_bounds_overlapping_same_pitch_and_excessive_tempos(self):
        # 20,000 overlapping Note-On followed by 20,000 Note-Off on the exact same pitch
        # plus 6,000 tempo meta events — must stay linear-time and bounded.
        parts = [_vlq(0) + bytes([0x90, 60, 100])]
        parts.extend(_vlq(1) + bytes([60, 100]) for _ in range(19_999))
        parts.extend(_vlq(1) + bytes([60, 0]) for _ in range(20_000))
        parts.extend(_meta(1, 0x51, struct.pack(">I", 500_000)[1:]) for _ in range(5_000))
        parts.append(_meta(0, 0x2F, b""))
        raw = _build_smf([b"".join(parts)], fmt=0, division=480)

        t0 = time.monotonic()
        parsed = parse_midi_bytes(raw)
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 2.0)
        self.assertEqual(parsed.total_notes, 20_000)
        self.assertEqual(parsed.notes[0].start_tick, 0)
        self.assertLessEqual(len(parsed.tempos), 4_096)
        self.assertTrue(any("capped" in w or "limit" in w for w in parsed.warnings))

    def test_global_note_limit_keeps_earliest_onsets_across_tracks(self):
        held = bytes([0, 0x90, 48, 100])
        short = bytes([1, 60, 100, 1, 60, 0])
        first = held + short * 100_000 + bytes([1, 48, 0]) + _meta(0, 0x2F, b"")
        second = bytes([0, 0x90, 52, 100]) + _meta(480, 0x2F, b"")

        parsed = parse_midi_bytes(_build_smf([first, second]))
        self.assertEqual(parsed.total_notes, 100_002)
        self.assertEqual([tr.note_count for tr in parsed.tracks], [100_001, 1])
        self.assertEqual(len(parsed.notes), 100_000)
        self.assertEqual([(n.track, n.pitch, n.end_tick) for n in parsed.notes[:2]],
                         [(0, 48, 200_001), (1, 52, 480)])
        self.assertEqual(parsed.notes[-1].start_tick, 199_995)

        sequential = parse_midi_bytes(_build_smf([first, second], fmt=2))
        self.assertEqual(sequential.notes[0].pitch, 48)
        self.assertEqual(sequential.notes[-1].start_tick, 199_997)
        self.assertTrue(all(n.track == 0 for n in sequential.notes))

    def test_invalid_or_corrupt_midi_raises_extraction_error(self):
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "fake.mid"
            bad.write_bytes(b"NOT A MIDI FILE AT ALL")
            with self.assertRaises(ExtractionError):
                extract_document_text(str(bad))

            no_tracks = Path(td) / "empty.mid"
            no_tracks.write_bytes(_chunk(b"MThd", struct.pack(">HHH", 0, 0, 480)))
            with self.assertRaises(ExtractionError):
                extract_document_text(str(no_tracks))

            missing = Path(td) / "does_not_exist.mid"
            with self.assertRaises(ExtractionError):
                extract_document_text(str(missing))

        with self.assertRaises(MidiParseError):
            parse_midi_bytes(_chunk(b"MThd", struct.pack(">HHH", 9, 1, 480)))



def test_mapinfo_mid_text_remains_readable_and_editable(tmp_path, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    path = tmp_path / "cities.MID"
    path.write_text('"Paris",1\n', encoding="utf-8")
    result = json.loads(read_file_tool(str(path), task_id="geo"))
    assert '"Paris",1' in result["content"]
    assert "error" not in json.loads(patch_tool(path=str(path), old_string="Paris", new_string="Lyon", task_id="geo"))
    assert path.read_text(encoding="utf-8-sig") == '"Lyon",1\n'
    assert "error" not in json.loads(write_file_tool(str(path), '"Nice",1\n', task_id="geo"))
    assert path.read_text(encoding="utf-8-sig") == '"Nice",1\n'


def test_default_score_page_is_compact_and_continues_into_the_same_note_table(tmp_path):
    path = tmp_path / "song.mid"
    notes = bytes.fromhex("00 90 3c 64 78 80 3c 00") * 210
    path.write_bytes(_build_smf([notes + _meta(0, 47, b"")], fmt=0))

    first = json.loads(registry.dispatch("read_file", {"path": str(path)}))
    assert "Notes: 210" in first["content"]
    assert len(first["content"].splitlines()) == 80
    assert first["truncated"] and "offset=81" in first["hint"]
    second = json.loads(read_file_tool(str(path), offset=81))
    assert len(second["content"].splitlines()) == 80
    full = json.loads(registry.dispatch("read_file", {"path": str(path), "limit": 2000}))
    assert not full["truncated"]
    assert first["content"].splitlines() + second["content"].splitlines() == full["content"].splitlines()[:160]
    tail = json.loads(read_file_tool(str(path), offset=-100))
    assert tail["content"].splitlines() == full["content"].splitlines()[-100:]


def test_default_table_page_keeps_the_standard_text_limit(tmp_path):
    path = tmp_path / "cities.mid"
    path.write_text("Paris,1\n" * 100)
    page = json.loads(read_file_tool(str(path)))
    assert not page["truncated"]
    assert len(page["content"].splitlines()) == 100


@pytest.mark.parametrize("name", ["melody.mid", "melody.MIDI"])
def test_read_file_and_protect_binary_score(name, tmp_path, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    track = _meta(0, 3, b"Melody") + bytes.fromhex("00 90 3c 64 83 60 80 3c 00") + _meta(0, 47, b"")
    raw = _build_smf([track], fmt=0)
    path = tmp_path / name
    path.write_bytes(raw)
    result = json.loads(read_file_tool(str(path), task_id="score"))
    assert result["extracted_document"]
    assert "C4 (60)" in result["content"]
    assert "MIDI editor" in json.loads(write_file_tool(str(path), "plain text", task_id="score"))["error"]
    assert "MIDI editor" in json.loads(patch_tool(path=str(path), old_string="Melody", new_string="Other", task_id="score"))["error"]
    assert path.read_bytes() == raw


@pytest.mark.platforms("posix")
def test_text_alias_cannot_overwrite_a_score(tmp_path, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    score = tmp_path / "song.mid"
    raw = _build_smf([_meta(0, 47, b"")], fmt=0)
    score.write_bytes(raw)
    alias = tmp_path / "current.txt"
    alias.symlink_to(score)
    assert json.loads(read_file_tool(str(alias), task_id="link"))["extracted_document"]
    assert "MIDI" in json.loads(write_file_tool(str(alias), "replacement", task_id="link"))["error"]
    assert score.read_bytes() == raw


@pytest.mark.parametrize("encoding", ["utf-16-le", "utf-16-be"])
def test_bomless_mid_table_is_described_as_read_only(tmp_path, encoding):
    table = tmp_path / "cities.mid"
    raw = '"Paris",1\n'.encode(encoding)
    table.write_bytes(raw)
    page = json.loads(read_file_tool(str(table)))
    assert "Paris" in page["content"]
    assert "read-only" in page["hint"]
    assert "error" in json.loads(write_file_tool(str(table), "replacement"))
    assert table.read_bytes() == raw


@pytest.mark.parametrize("encoding", ["utf-16", "cp1252"])
def test_attribute_table_preserves_encoding_on_patch(tmp_path, monkeypatch, encoding):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    table = tmp_path / "attributes.mid"
    table.write_bytes("Café,1\n".encode(encoding))
    if encoding == "utf-16":
        assert "Café,1" in json.loads(read_file_tool(str(table), task_id="wide"))["content"]
    result = patch_tool(path=str(table), old_string="1", new_string="2", task_id="wide")
    assert "error" not in json.loads(result)
    assert table.read_bytes() == "Café,2\n".encode(encoding)


@pytest.mark.platforms("posix")
def test_mid_without_base64_uses_byte_exact_shell_reads(tmp_path, monkeypatch):
    run = Shell.run

    def without_base64(self, command, **kwargs):
        return run(self, "base64() { return 127; }; " + command, **kwargs)

    monkeypatch.setattr(Shell, "run", without_base64)
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", "0")
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    path = tmp_path / "city.mid"
    path.write_text("Paris,1\n", encoding="utf-8")
    assert "Paris" in json.loads(read_file_tool(str(path), task_id="geo"))["content"]
    assert "error" not in json.loads(patch_tool(path=str(path), old_string="Paris", new_string="Lyon", task_id="geo"))
    assert path.read_text(encoding="utf-8-sig") == "Lyon,1\n"
    assert "error" not in json.loads(write_file_tool(str(path), "Nice,1\n", task_id="geo"))
    assert path.read_text(encoding="utf-8-sig") == "Nice,1\n"
    score = tmp_path / "song.mid"
    raw = _build_smf([_meta(0, 47, b"")], fmt=0)
    score.write_bytes(raw)
    assert "Format: SMF 0" in json.loads(read_file_tool(str(score), task_id="geo"))["content"]
    assert "MIDI editor" in json.loads(write_file_tool(str(score), "replacement", task_id="geo"))["error"]
    assert score.read_bytes() == raw


def test_mid_directory_is_reported_as_non_regular(tmp_path, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    directory = tmp_path / "data.mid"
    directory.mkdir()
    result = json.loads(write_file_tool(str(directory), "text", task_id="directory"))
    assert "not a regular file" in result["error"]
    assert directory.is_dir()
