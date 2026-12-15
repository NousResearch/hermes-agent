import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { PRIMARY_SESSION_VIEW } from '@/app/chat/session-view'
import type { ChatMessage } from '@/lib/chat-messages/types'
import { $messages } from '@/store/session'
import { $sessionStates } from '@/store/session-states'

import { MarkdownPreview } from './preview-file'
import { ReportReader } from './report-reader'

const REPORT = [
  '# Ice report',
  '',
  '## Density',
  '',
  '### Findings',
  '',
  'Ice is less dense than liquid water.[1]',
  '',
  '## Temperature',
  '',
  '### Findings',
  '',
  'Opening paragraph without a citation.',
  '',
  'Liquid water is densest near four degrees.[2]',
  '',
  '## Sources',
  '',
  '[1] https://example.com/ice — Why ice floats',
  '[2] https://example.org/density — Water density tables',
  '    > "liquid water is densest near four degrees"'
].join('\n')

function renderReader(text: string, sessionId?: string) {
  return render(
    <ReportReader sessionId={sessionId} text={text}>
      <MarkdownPreview text={text} />
    </ReportReader>
  )
}

const scrolled: Element[] = []

beforeEach(() => {
  scrolled.length = 0
  Element.prototype.scrollIntoView = vi.fn(function (this: Element) {
    scrolled.push(this)
  })
})

afterEach(() => {
  cleanup()
  $messages.set([])
  $sessionStates.set({})
})

describe('ReportReader', () => {
  it('jumps to the exact duplicated heading, shows what that section cites and returns to its paragraph', async () => {
    const { container } = renderReader(REPORT)

    // jsdom lays out at width 0, so the outline starts folded the way a narrow pane shows it.
    const toggle = container.querySelector<HTMLElement>('[data-slot="report-outline-toggle"]')!

    expect(toggle.getAttribute('aria-expanded')).toBe('false')
    fireEvent.click(toggle)

    const outline = await waitFor(() => {
      const nav = container.querySelector<HTMLElement>('[data-slot="report-outline"]')
      expect(nav && within(nav).getAllByRole('button', { name: 'Findings' })).toHaveLength(2)

      return nav!
    })

    fireEvent.click(within(outline).getAllByRole('button', { name: 'Findings' })[1])

    const secondFindings = container.querySelector('#findings-1')!

    expect(scrolled.at(-1)).toBe(secondFindings)
    expect(secondFindings.ownerDocument.activeElement).toBe(secondFindings)

    const evidence = container.querySelector<HTMLElement>('[data-slot="report-evidence"]')!

    expect([...evidence.querySelectorAll('[data-citation-id]')].map(el => el.getAttribute('data-citation-id'))).toEqual(
      ['2']
    )
    expect(evidence.textContent).toContain('example.org')
    expect(evidence.textContent).toContain('liquid water is densest near four degrees')

    fireEvent.click(within(evidence).getByRole('button', { name: 'Go to paragraph 2' }))

    const paragraph = scrolled.at(-1) as HTMLElement

    expect(paragraph.tagName).toBe('P')
    expect(paragraph.textContent).toContain('densest near four degrees')
    expect(paragraph.ownerDocument.activeElement).toBe(paragraph)
  })

  it('leaves a plain note without a Sources list exactly as the preview renders it, reading no transcript', () => {
    const listeners = [$sessionStates.lc, PRIMARY_SESSION_VIEW.$messages.lc]
    const { container } = renderReader('# Notes\n\n## Findings\n\nNothing cited here [1].', 'owner-1')

    expect(container.querySelector('[data-slot="report-reader"]')).toBeNull()
    expect(screen.getByRole('heading', { name: 'Findings' })).toBeTruthy()
    // A plain note never subscribes to any chat, so streaming turns never re-scan it.
    expect([$sessionStates.lc, PRIMARY_SESSION_VIEW.$messages.lc]).toEqual(listeners)
  })

  it("reads the report's owning chat, not the primary one, and skips code samples", async () => {
    const read = (url: unknown, result: unknown) => ({
      args: { urls: [url] },
      result: JSON.stringify({ results: [result] }),
      timestamp: 1_700_000_000,
      toolCallId: 'x',
      toolName: 'web_extract',
      type: 'tool-call'
    })

    // The primary chat failed to read the page; the report's own chat read it
    // through a search-result object.
    $messages.set([
      {
        id: 'p',
        parts: [
          read('https://example.org/density', { content: '', error: 'HTTP 500', url: 'https://example.org/density' })
        ],
        role: 'assistant'
      } as unknown as ChatMessage
    ])
    $sessionStates.set({
      'runtime-2': {
        messages: [
          {
            id: 'o',
            parts: [
              read(
                { title: 'Density', url: 'https://example.org/density' },
                { content: 'tables', error: null, url: 'https://example.org/density' }
              )
            ],
            role: 'assistant'
          }
        ],
        storedSessionId: 'owner-2'
      }
    } as never)

    const text = REPORT.replace('Opening paragraph without a citation.', 'Use `items[1]` to read the second item.')
    const { container } = renderReader(text, 'owner-2')

    fireEvent.click(container.querySelector<HTMLElement>('[data-slot="report-outline-toggle"]')!)
    const nav = await waitFor(() => container.querySelector<HTMLElement>('[data-slot="report-outline"]')!)

    fireEvent.click(within(nav).getAllByRole('button', { name: 'Findings' })[1])

    const evidence = container.querySelector<HTMLElement>('[data-slot="report-evidence"]')!

    // The code sample cites nothing: only [2] and its paragraph, still ¶ 2 by position.
    expect([...evidence.querySelectorAll('[data-citation-id]')].map(el => el.getAttribute('data-citation-id'))).toEqual(
      ['2']
    )
    expect(within(evidence).queryByRole('button', { name: 'Go to paragraph 1' })).toBeNull()
    expect(
      [...evidence.querySelectorAll<HTMLElement>('[data-retrieval-status]')].map(chip => chip.dataset.retrievalStatus)
    ).toEqual(['ok'])
  })

  it('credits each cited source only with its own page entry in this chat, never the page text', async () => {
    const PRIVATE = 'PRIVATE-PAGE-BODY reasoning-secret'

    const read = (id: string, urls: string[], results: unknown[]) => ({
      args: { urls },
      result: JSON.stringify({ results }),
      timestamp: 1_700_000_000,
      toolCallId: id,
      toolName: 'web_extract',
      type: 'tool-call'
    })

    $messages.set([
      {
        id: 'a1',
        parts: [
          { type: 'reasoning', text: PRIVATE },
          // One call, two pages: the density page loaded, the ice page's own entry failed.
          read(
            't1',
            ['https://www.example.org/density/#table', 'https://example.com/ice'],
            [
              {
                content: `${PRIVATE} Liquid  water is densest\nnear four degrees.`,
                error: null,
                url: 'https://example.org/density'
              },
              { content: '', error: 'HTTP 404', url: 'https://example.com/ice' }
            ]
          ),
          // Another port is another page, even when its path matches.
          read(
            't2',
            ['https://example.org:8443/density'],
            [{ content: PRIVATE, error: null, url: 'https://example.org:8443/density' }]
          ),
          // A lone entry naming another page is not this read's outcome, even by position.
          read(
            't4',
            ['https://example.org/density'],
            [{ content: 'liquid water is densest near four degrees', error: null, url: 'https://example.com/other' }]
          ),
          {
            args: { command: 'curl https://example.com/ice' },
            result: PRIVATE,
            toolCallId: 't3',
            toolName: 'terminal',
            type: 'tool-call'
          }
        ],
        role: 'assistant'
      } as unknown as ChatMessage
    ])

    const { container } = renderReader(REPORT)

    fireEvent.click(container.querySelector<HTMLElement>('[data-slot="report-outline-toggle"]')!)

    const chips = async (index: number, id: string) => {
      const nav = await waitFor(() => container.querySelector<HTMLElement>('[data-slot="report-outline"]')!)

      fireEvent.click(within(nav).getAllByRole('button', { name: 'Findings' })[index])

      const entry = container.querySelector<HTMLElement>(`[data-slot="report-evidence"] [data-citation-id="${id}"]`)!

      return [...entry.querySelectorAll<HTMLElement>('[data-retrieval-status]')].map(chip => [
        chip.dataset.retrievalStatus,
        chip.dataset.quoteFound ?? null
      ])
    }

    expect(await chips(0, '1')).toEqual([['failed', null]])
    expect(await chips(1, '2')).toEqual([
      ['ok', 'true'],
      ['unknown', null]
    ])
    expect(container.textContent).not.toContain('PRIVATE-PAGE-BODY')
    expect(container.textContent).not.toContain('reasoning-secret')
  })
})
