import { expect, it } from 'vitest'

import { saysMoreThanWasHeard } from './voice-silent-take'

// Transcripts from #165406: what speech-to-text wrote for room noise.
it.each([
  'Subs by www.zeoranger.co.uk',
  'Go to Beadaholique.com for all of your beading supply needs!',
  'www.LRCgenerator.com',
  'Learn more at alaskagranny.com please subscribe AlaskaGranny Chart',
  'Copyright © 2020 Mooji Media Ltd. All Rights Reserved.',
  'Please Like, Comment & Subscribe',
  'This video contains sound effects.'
])('a short noise cannot have said "%s"', transcript => {
  expect(saysMoreThanWasHeard(transcript, 600)).toBe(true)
})

it.each([
  ['yes', 90],
  ['No.', 90],
  ['stop', 120],
  ["What's the weather today?", 1_000],
  ['Go to www.nytimes.com', 1_400],
  ['Please open the kitchen lights and turn the heating down', 2_300],
  ['東京の天気を教えてください', 1_300]
])('"%s" said in %i ms is a turn', (transcript, soundMs) => {
  expect(saysMoreThanWasHeard(transcript, soundMs)).toBe(false)
})

it('judges nothing when the meter could not tell', () => {
  expect(saysMoreThanWasHeard('Subs by www.zeoranger.co.uk', undefined)).toBe(false)
})
