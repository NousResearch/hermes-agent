import { cleanup, render } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

import type { SessionInfo, SessionSearchMatch } from '@/hermes'

import { SearchMatchExcerpt, withSearchMatch } from './search-match-excerpt'
import { sessionOwnerKey } from './simplified-session-identity'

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

const row = (patch: Partial<SessionInfo>) => ({ id: 's1', profile: 'default', ...patch }) as SessionInfo
const hit = (text: string): SessionSearchMatch => ({ kind: 'message', spans: [[0, 4]], text })

it("keeps a hit's match on the loaded row that replaces it, keyed as the rows merge", () => {
  // The hit arrived untagged; the loaded row says `local`: one chat, so the excerpt survives.
  const matches = new Map([[sessionOwnerKey(row({}), 's1', 'local'), hit('zeta one')]])

  expect(withSearchMatch(row({ connection_id: 'local' }), matches, 'local').search_match?.text).toBe('zeta one')
})

it('drops a match an earlier query left on a cached row', () => {
  const cached = row({ search_match: hit('old words') })

  expect(withSearchMatch(cached, new Map(), 'local').search_match).toBeUndefined()

  const fresh = new Map([[sessionOwnerKey(cached, 's1', 'local'), hit('new words')]])

  expect(withSearchMatch(cached, fresh, 'local').search_match?.text).toBe('new words')
})
