import { cleanup, render } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

import { SearchMatchExcerpt } from './search-match-excerpt'

afterEach(cleanup)

it("shows a message hit's matched words as marks and keeps markup in the message as plain text", () => {
  const text = 'deploy <img src=x onerror=alert(1)> >>>staging<<< key'
  const at = text.indexOf('key')
  const { container } = render(
    <SearchMatchExcerpt
      id="x"
      match={{
        kind: 'message',
        spans: [
          [at, at + 3],
          [0, 6]
        ],
        text
      }}
    />
  )
  const excerpt = container.querySelector('[data-slot="session-search-excerpt"]')

  expect(excerpt?.textContent).toBe(text)
  expect([...container.querySelectorAll('mark')].map(mark => mark.textContent)).toEqual(['deploy', 'key'])
  expect(container.querySelector('img')).toBeNull()
})

it('draws no excerpt for a title or id hit, whose title already shows the match', () => {
  const { container } = render(<SearchMatchExcerpt id="x" match={{ kind: 'title' }} />)

  expect(container.firstChild).toBeNull()
})
