import { describe, expect, it } from 'vitest'

import { bufferedClip, mediaAttachmentKind } from './media-attachments'

describe('media attachments', () => {
  it.each([
    ['song.mid', 'audio/midi'],
    ['song.midi', 'audio/x-midi'],
    ['song.mid', 'audio/sp-midi'],
    ['playlist.m3u', 'audio/x-mpegurl']
  ])('keeps %s with MIME %s on the regular file route', (name, type) => {
    expect(mediaAttachmentKind(name)).toBeNull()
    expect(bufferedClip(new File(['data'], name, { type }))).toBeNull()
  })

  it('preserves a supported filename even when the MIME type disagrees', () => {
    const file = new File(['audio'], 'TAKE.WAV', { type: 'video/mp4' })

    expect(bufferedClip(file)).toEqual({ kind: 'audio', extension: '.wav', filename: 'TAKE.WAV' })
  })

  it('can append an extension to buffered bytes but cannot rename a native file', () => {
    const file = new File(['audio'], 'take.mp2', { type: 'audio/mpeg' })

    expect(mediaAttachmentKind('/work/take.mp2')).toBeNull()
    expect(bufferedClip(file)).toEqual({ kind: 'audio', extension: '.mp3', filename: 'take.mp2.mp3' })
  })

  it.each([
    ['audio/ogg; codecs=opus', 'audio', '.ogg'],
    ['video/mp4; codecs="avc1.42E01E"', 'video', '.mp4'],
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
  ])('gives a nameless %s clip a supported filename', (type, kind, extension) => {
    const file = new File(['data'], '', { type })

    expect(bufferedClip(file)).toEqual({ kind, extension, filename: `clip${extension}` })
  })
})
