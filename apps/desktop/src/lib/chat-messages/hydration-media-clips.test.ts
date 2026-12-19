import { describe, expect, it } from 'vitest'

import { toChatMessages } from './hydration'

// A turn with an audio file and a video, as the durable row stores it
// (session_rules/turns.py::_durable_content over agent/media_input.py's parts):
// the first text part ends in one hint line per clip, the audio part becomes an
// omission marker, and the video is a labelled frame group (frames persist as
// `[screenshot]`) followed by its soundtrack's marker.
const AUDIO = '/home/me/clips/beeps.wav'
const VIDEO = '/home/me/clips/clip.mp4'

const STORED = [
  'What do you hear and see?',
  '',
  `[Audio attached at: ${AUDIO} | 0:03]`,
  `[Video attached at: ${VIDEO} | 0:04]`,
  '[audio omitted: not kept in saved history]',
  `[Video frames from ${VIDEO} | 4 frames in order, one every 1s from t=0s to t=3s; soundtrack attached as audio]`,
  '[screenshot]',
  '[screenshot]',
  '[screenshot]',
  '[screenshot]',
  '[audio omitted: not kept in saved history]'
].join('\n')

const bubbleText = (content: string) => {
  const [message] = toChatMessages([{ content, role: 'user', timestamp: 100 }] as never)

  return { message, text: message.parts.map(part => ('text' in part ? part.text : '')).join('') }
}

describe('toChatMessages with audio and video clips', () => {
  it('shows clips as playable attachment refs and never paints their hints or frame groups as prose', () => {
    const { message, text } = bubbleText(STORED)

    expect(text).toBe('What do you hear and see?')
    expect(message.attachmentRefs).toEqual([`@file:${AUDIO}`, `@file:${VIDEO}`])
  })

  it('keeps an image beside a clip on the image row', () => {
    const content = [
      'Compare these.',
      '',
      '[Image attached at: /home/me/shot.png]',
      `[Audio attached at: ${AUDIO} | 0:03]`,
      '[screenshot]',
      '[audio omitted: not kept in saved history]'
    ].join('\n')

    const { message, text } = bubbleText(content)

    expect(text).toBe('Compare these.')
    expect(message.attachmentRefs).toEqual(['@image:/home/me/shot.png', `@file:${AUDIO}`])
  })

  it('shows a text-mode turn as its clip, never the gateway path note prose', () => {
    const note =
      "[The user sent a video attachment: 'clip.mp4'. It is saved at: /h/native-inputs/ab/clip.mp4. Its content is not inlined here. " +
      "If the user's request involves what the video contains, inspect or process it yourself — for example by passing the path to a " +
      'video analysis or media tool — instead of asking the user to describe it. Only ask what to do with it if their intent is genuinely unclear.]'

    const { message, text } = bubbleText(`${note}\n\nWhich words appear?`)

    expect(text).toBe('Which words appear?')
    expect(message.attachmentRefs).toEqual(['@file:/h/native-inputs/ab/clip.mp4'])
  })

  it('plays the clips the history projection names after a reload', () => {
    const { message, text } = bubbleText(
      `Listen.\n\n[Audio attached at: ${AUDIO}]\n[Video attached at: ${VIDEO} | 4.0s]`
    )

    expect(text).toBe('Listen.')
    expect(message.attachmentRefs).toEqual([`@file:${AUDIO}`, `@file:${VIDEO}`])
  })
})
