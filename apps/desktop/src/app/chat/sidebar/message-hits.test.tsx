import { cleanup, render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import type { SessionSearchResult } from '@/hermes'
import { I18nProvider } from '@/i18n'

import { collectMessageHits, highlightTerms, SidebarMessageHits, snippetRuns } from './message-hits'

const result = (overrides: Partial<SessionSearchResult>): SessionSearchResult => ({
  model: null,
  role: null,
  session_id: 's1',
  session_started: 1,
  snippet: 'headline',
  source: null,
  ...overrides
})

describe('snippetRuns', () => {
  it('marks the delimited runs and leaves the rest plain', () => {
    expect(snippetRuns('a >>>TCCS<<< b')).toEqual([
      { marked: false, text: 'a ' },
      { marked: true, text: 'TCCS' },
      { marked: false, text: ' b' }
    ])
  })

  it('keeps a truncated trailing match marked', () => {
    expect(snippetRuns('x >>>TCC')).toEqual([
      { marked: false, text: 'x ' },
      { marked: true, text: 'TCC' }
    ])
  })

  it('returns one plain run when the snippet has no markers', () => {
    expect(snippetRuns('plain')).toEqual([{ marked: false, text: 'plain' }])
  })

  it('marks the query term in a marker-less snippet (CJK LIKE fallback)', () => {
    expect(snippetRuns('…之前命中消息面板没有高亮…', highlightTerms('命中消息'))).toEqual([
      { marked: false, text: '…之前' },
      { marked: true, text: '命中消息' },
      { marked: false, text: '面板没有高亮…' }
    ])
  })

  it('matches latin terms case-insensitively', () => {
    expect(snippetRuns('tccs TCCS done', ['tccs'])).toEqual([
      { marked: true, text: 'tccs' },
      { marked: false, text: ' ' },
      { marked: true, text: 'TCCS' },
      { marked: false, text: ' done' }
    ])
  })

  it('prefers the delimiter run and still marks later plain occurrences', () => {
    expect(snippetRuns('>>>TCCS<<< then TCCS', ['TCCS'])).toEqual([
      { marked: true, text: 'TCCS' },
      { marked: false, text: ' then ' },
      { marked: true, text: 'TCCS' }
    ])
  })
})

describe('highlightTerms', () => {
  it('drops quoting, wildcards and FTS operators', () => {
    expect(highlightTerms('AND "gateway restart" gateway*')).toEqual(['gateway restart', 'gateway'])
  })

  it('returns an empty list for a blank query', () => {
    expect(highlightTerms('   ')).toEqual([])
  })
})

describe('SidebarMessageHits', () => {
  it('renders the query term as a highlight even when the snippet has no markers', () => {
    render(
      <I18nProvider configClient={null} initialLocale="zh">
        <SidebarMessageHits
          onJump={() => {}}
          query="命中消息"
          results={[
            result({
              hits: [{ message_id: 1, role: 'user', snippet: '之前命中消息面板没有高亮', timestamp: 1 }],
              title: '高亮修复'
            })
          ]}
        />
      </I18nProvider>
    )

    expect(screen.getByText('命中消息').tagName).toBe('MARK')
    cleanup()
  })
})

describe('collectMessageHits', () => {
  it('flattens hits in session-rank order and skips sessions without them', () => {
    const rows = collectMessageHits([
      result({ hits: [{ message_id: 5, role: 'user', snippet: 'a', timestamp: 1 }], session_id: 's1', title: 'One' }),
      result({ hits: [], session_id: 's2', title: 'Two' }),
      result({ hits: [{ message_id: 9, role: 'assistant', snippet: 'b', timestamp: 2 }], session_id: 's3' })
    ])

    expect(rows.map(row => [row.sessionId, row.hit.message_id, row.sessionTitle])).toEqual([
      ['s1', 5, 'One'],
      ['s3', 9, '']
    ])
  })

  it('drops rows without a durable message id', () => {
    const rows = collectMessageHits([
      result({ hits: [{ message_id: 0, role: 'user', snippet: 'a', timestamp: 1 }] })
    ])

    expect(rows).toEqual([])
  })

  it('caps the list so a common word cannot flood the sidebar', () => {
    const hits = Array.from({ length: 30 }, (_, i) => ({
      message_id: i + 1,
      role: 'user',
      snippet: 'x',
      timestamp: i
    }))

    const rows = collectMessageHits([result({ hits }), result({ session_id: 's2', hits })])

    expect(rows).toHaveLength(40)
  })
})
