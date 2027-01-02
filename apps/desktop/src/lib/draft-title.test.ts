import { expect, it } from 'vitest'

import { deriveDraftTitle } from './draft-title'

// The same cases as tests/agent/test_title_generator.py: the draft label is the title stored on send.
it.each([
  ['```json\n{"a": 1}\n```\nwhy?', '{"a": 1}'],
  ['~~~ c#\nvar x = 1;\n~~~', 'var x = 1;'],
  ['![](https://img.example/a_(1).png) ![b](b.png)\n\nwhy does this crash?', 'why does this crash?'],
  ['```notafence but prose', '```notafence but prose'],
  ['![chart](a.png) explain this', '![chart](a.png) explain this'],
  ['Fix `a**2` in [CI](https://ci.example)\n```js\ncode\n```', 'Fix `a**2` in [CI](https://ci.example)'],
  ['```\n```', '```']
])('names the draft %j past fence and image lines', (text, title) => {
  expect(deriveDraftTitle(text)).toBe(title)
})
