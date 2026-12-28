import { describe, expect, it } from 'vitest'

import { bufferedClip, droppedMediaKind, mediaAttachmentKind } from './media-attachments'

function makeFile(name: string, type: string, size = 16): File {
  return new File([new Uint8Array(size)], name, { type })
}

describe('media-attachments', () => {
  it('routes MIDI and playlists to regular file attach instead of clip attach', () => {
    expect(droppedMediaKind(makeFile('song.mid', 'audio/midi'), '/work/song.mid')).toBeNull()
    expect(droppedMediaKind(makeFile('song.midi', 'audio/x-midi'), '/work/song.midi')).toBeNull()
    expect(droppedMediaKind(makeFile('song.mid', 'audio/sp-midi'), '')).toBeNull()
    expect(droppedMediaKind(makeFile('playlist.m3u', 'audio/x-mpegurl'), '/work/playlist.m3u')).toBeNull()
    expect(mediaAttachmentKind('/work/song.mid')).toBeNull()
    expect(mediaAttachmentKind('/work/song.midi')).toBeNull()
  })

  it('recognizes supported audio and video clips by extension or supported MIME with parameters', () => {
    expect(droppedMediaKind(makeFile('take.wav', 'audio/wav'), '/work/take.wav')).toBe('audio')
    expect(droppedMediaKind(makeFile('take.mp3', ''), '/work/take.mp3')).toBe('audio')
    expect(droppedMediaKind(makeFile('clip', 'audio/ogg; codecs=opus'), '')).toBe('audio')
    expect(droppedMediaKind(makeFile('clip', 'video/mp4; codecs="avc1.42E01E"'), '')).toBe('video')
    expect(droppedMediaKind(makeFile('movie.mov', ''), '/work/movie.mov')).toBe('video')
  })

  it('uses the native path for clips that cannot be renamed at upload', () => {
    const file = makeFile('take.mp2', 'audio/mpeg')
    expect(droppedMediaKind(file, '/work/take.mp2')).toBeNull()
    expect(droppedMediaKind(file, '')).toBe('audio')
    expect(bufferedClip(file).filename).toBe('take.mp2.mp3')
  })

  it('never classifies directories as media clips', () => {
    expect(droppedMediaKind(makeFile('audio.wav', 'audio/wav'), '/work/audio.wav', true)).toBeNull()
  })

  it('keeps droppedMediaKind consistent with bufferedClip for nameless MIME-only files and common aliases', () => {
    const ogg = makeFile('', 'audio/ogg; codecs=opus')
    expect(droppedMediaKind(ogg, '')).toBe('audio')
    expect(bufferedClip(ogg)).toEqual({ extension: '.ogg', filename: 'clip.ogg' })

    const aliases: Array<[string, 'audio' | 'video', string]> = [
      ['audio/mp3', 'audio', '.mp3'],
      ['audio/x-mpeg', 'audio', '.mp3'],
      ['audio/x-flac', 'audio', '.flac'],
      ['audio/x-aiff', 'audio', '.aiff'],
      ['audio/wave', 'audio', '.wav'],
      ['audio/vnd.wave', 'audio', '.wav'],
      ['audio/x-pn-wav', 'audio', '.wav'],
      ['audio/x-aac', 'audio', '.aac'],
      ['audio/m4a', 'audio', '.m4a'],
      ['video/avi', 'video', '.avi'],
      ['video/msvideo', 'video', '.avi'],
      ['video/x-matroska', 'video', '.mkv']
    ]

    for (const [mime, expectedKind, expectedExt] of aliases) {
      const f = makeFile('', mime)
      expect(droppedMediaKind(f, '')).toBe(expectedKind)
      expect(bufferedClip(f).extension).toBe(expectedExt)
    }

    const midi = makeFile('melody.mid', 'audio/midi')
    expect(droppedMediaKind(midi, '')).toBeNull()
    expect(() => bufferedClip(midi)).toThrow('Unsupported audio or video type')
  })
})
