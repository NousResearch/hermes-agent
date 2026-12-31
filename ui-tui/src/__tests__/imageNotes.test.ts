import { describe, expect, it } from 'vitest'

import { labelMediaNotes, splitImageNotes } from '../lib/imageNotes.js'

describe('labelMediaNotes', () => {
  it('turns native audio/video hints into labels and drops the video frames label and default caption', () => {
    const stored = [
      "What's in this attachment?",
      '',
      '[Audio attached at: /home/u/beeps.wav | 0:03]',
      '[Video attached at: /home/u/clip.mp4 | 1:02]',
      '[Video frames from /home/u/clip.mp4 | 8 frames over 1:02; soundtrack attached]'
    ].join('\n')

    expect(labelMediaNotes(stored)).toBe('[audio: beeps.wav]\n[video: clip.mp4]')
    expect(labelMediaNotes('listen\n\n[The user attached an audio file at: C:\\a\\b.mp3]')).toBe('listen\n\n[audio: b.mp3]')
    expect(labelMediaNotes('plain [Audio attached at: x] text')).toBe('plain [Audio attached at: x] text')
  })
})

describe('splitImageNotes', () => {
  it('splits images and clips out of one trailing hint block, keeping the typed text', () => {
    const stored = 'compare these\n\n[Image attached at: /i/a.png]\n[Video attached at: /v/c.mov | 0:10]'

    expect(splitImageNotes(stored)).toEqual({
      images: ['/i/a.png'],
      media: [{ kind: 'video', path: '/v/c.mov' }],
      text: 'compare these'
    })
    expect(splitImageNotes('hello')).toEqual({ images: [], media: [], text: 'hello' })
    expect(splitImageNotes('[Image attached at: /i/a.png]')).toEqual({ images: ['/i/a.png'], media: [], text: '' })
    expect(splitImageNotes('What do you see in this image?\n\n[Image attached at: /i/a.png]').text).toBe('')
  })
})
