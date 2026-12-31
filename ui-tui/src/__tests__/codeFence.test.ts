import { describe, expect, it } from 'vitest'

import { parseCodeFences } from '../domain/codeFence.js'

describe('parseCodeFences', () => {
  it('does not treat an inline backtick span as an opener; a tilde info string may hold backticks', () => {
    const source =
      '```pip install x``` is a command.\n```python `weird`\nnot_a_block\n```bash\nmake\n```\n~~~lang`tag\nkept\n~~~'

    expect(parseCodeFences(source).map(f => [f.fenceChar, f.language, f.rawContent])).toEqual([
      ['`', 'bash', 'make'],
      ['~', 'lang`tag', 'kept']
    ])
  })

  it('parses a plain closed fence', () => {
    expect(parseCodeFences('before\n```js\nconst a = 1\n```\nafter').map(f => [f.language, f.rawContent])).toEqual([
      ['js', 'const a = 1']
    ])
  })
})
