import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { ChatMessage } from '@/lib/chat-messages/types'
import { performScopedFind, releaseFindScope, resolveCurrentFindScope } from '@/lib/find-in-page-scope'
import { $messages } from '@/store/session'

import { RenderedMarkdown } from './preview-file'
import { previewSelectAllText } from './preview-select-all'

// #170322 review: a cited report's outline and evidence sit beside the
// rendered document, so Select All, copy and ⌘F must cover the document only,
// as they did before the reader, while every jump still lands in it.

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
  'Liquid water is densest near four degrees.[2]',
  '',
  'See [the tables](#temperature).',
  '',
  '## Sources',
  '',
  '[1] https://example.com/ice — Why ice floats',
  '[2] https://example.org/density — Water density tables'
].join('\n')

const scrolled: Element[] = []

beforeEach(() => {
  scrolled.length = 0
  Element.prototype.scrollIntoView = vi.fn(function (this: Element) {
    scrolled.push(this)
  })
})

afterEach(() => {
  releaseFindScope()
  cleanup()
  window.getSelection()?.removeAllRanges()
  $messages.set([])
  delete (window as { hermesDesktop?: unknown }).hermesDesktop
})

function renderFile(text: string) {
  return render(
    <>
      <nav>Sidebar session list</nav>
      <section data-tree-group="zone-1">
        <RenderedMarkdown filePath="/notes/report.md" text={text} />
      </section>
    </>
  )
}

function pressSelectAll(target: Element) {
  // Returns false when the preview claimed it (the browser's select-all is cancelled).
  return fireEvent.keyDown(target, { code: 'KeyA', ctrlKey: true, key: 'a' })
}

async function openOutline(container: HTMLElement) {
  fireEvent.click(container.querySelector<HTMLElement>('[data-slot="report-outline-toggle"]')!)

  return waitFor(() => container.querySelector<HTMLElement>('[data-slot="report-outline"]')!)
}

function find(scope: HTMLElement, query: string) {
  let count = 0

  act(() => {
    count = performScopedFind(scope, query, { findNext: false, forward: true }).count
  })

  return count
}

function citedParagraphs(container: HTMLElement) {
  const evidence = container.querySelector<HTMLElement>('[data-slot="report-evidence"]')

  return evidence
    ? within(evidence)
        .queryAllByRole('button', { name: /^Go to paragraph/ })
        .map(button => button.getAttribute('aria-label'))
    : []
}

describe('cited report: Select All and Find cover the rendered document only', () => {
  it('selects and finds only the document, never the outline or the evidence beside it', async () => {
    const { container } = renderFile(REPORT)
    const outline = await openOutline(container)

    fireEvent.click(within(outline).getByRole('button', { name: 'Density' }))
    expect(container.querySelector('[data-slot="report-evidence"]')).not.toBeNull()

    const paragraph = screen.getByText(/less dense than liquid water/)
    const body = paragraph.closest<HTMLElement>('[data-preview-body]')!
    const aside = container.querySelector('aside')!

    expect(body.getAttribute('data-find-scope')).toBe('preview')
    expect(body.contains(aside)).toBe(false)

    act(() => body.focus())
    expect(pressSelectAll(body)).toBe(false)

    const selected = window.getSelection()!.toString()

    expect(selected).toContain('Ice report')
    expect(selected).toContain('Why ice floats')
    expect(selected).not.toContain('Outline')
    expect(selected).not.toContain('Sources cited here')
    expect(selected).not.toContain("Open this report's chat")
    expect(selected).not.toContain('Sidebar')
    // Not windowed: the copy stays native, and it holds only that selection.
    expect(previewSelectAllText()).toBeNull()

    // ⌘F from the document: each heading matches once.
    expect(resolveCurrentFindScope()).toBe(body)
    expect(find(body, 'Temperature')).toBe(1)
  })

  it('keeps ⌘F on the document when focus is on an outline button', async () => {
    const { container } = renderFile(REPORT)
    const outline = await openOutline(container)
    const button = within(outline).getByRole('button', { name: 'Temperature' })
    const body = container.querySelector<HTMLElement>('[data-preview-body]')!

    act(() => button.focus())

    // A control outside the content defers to the zone, whose preview root is the document.
    const scope = resolveCurrentFindScope({ activeGroupId: 'zone-1' })

    expect(scope).toBe(body)
    expect(find(scope!, 'Temperature')).toBe(1)
  })

  it('lands outline, paragraph and in-note jumps in the document, where Select All still scopes', async () => {
    const { container } = renderFile(REPORT)
    const outline = await openOutline(container)
    const body = container.querySelector<HTMLElement>('[data-preview-body]')!

    fireEvent.click(within(outline).getByRole('button', { name: 'Temperature' }))

    const heading = container.querySelector<HTMLElement>('#temperature')!

    expect(scrolled.at(-1)).toBe(heading)
    expect(window.document.activeElement).toBe(heading)
    expect(body.contains(heading)).toBe(true)
    expect(pressSelectAll(heading)).toBe(false)
    expect(window.getSelection()!.toString()).not.toContain('Outline')

    const evidence = container.querySelector<HTMLElement>('[data-slot="report-evidence"]')!

    fireEvent.click(within(evidence).getByRole('button', { name: 'Go to paragraph 1' }))

    const paragraph = window.document.activeElement as HTMLElement

    expect(paragraph.textContent).toContain('densest near four degrees')
    expect(body.contains(paragraph)).toBe(true)

    fireEvent.click(screen.getByRole('link', { name: 'the tables' }))
    expect(scrolled.at(-1)).toBe(heading)
  })

  it('claims the macOS menu Select All only from the document, and scopes it there', async () => {
    const setPreviewSelectAllActive = vi.fn()
    let command: (() => void) | undefined

    ;(window as { hermesDesktop?: unknown }).hermesDesktop = {
      onPreviewSelectAll: (callback: () => void) => {
        command = callback

        return () => (command = undefined)
      },
      setPreviewSelectAllActive
    }

    const { container } = renderFile(REPORT)
    const outline = await openOutline(container)
    const body = container.querySelector<HTMLElement>('[data-preview-body]')!

    // From the outline, the menu command selects the document, never the window.
    act(() => within(outline).getByRole('button', { name: 'Density' }).focus())
    expect(setPreviewSelectAllActive).toHaveBeenLastCalledWith(true)
    act(() => command?.())
    expect(window.getSelection()!.toString()).toContain('Ice report')
    expect(window.getSelection()!.toString()).not.toContain('Outline')
    expect(window.getSelection()!.toString()).not.toContain('Sidebar')

    window.getSelection()!.removeAllRanges()
    act(() => body.focus())
    expect(setPreviewSelectAllActive).toHaveBeenLastCalledWith(true)
    act(() => command?.())
    expect(window.getSelection()!.toString()).toContain('Ice report')
    expect(window.getSelection()!.toString()).not.toContain('Outline')

    // Outside the reader, the window keeps its own Select All.
    act(() => (window.document.activeElement as HTMLElement | null)?.blur())
    expect(setPreviewSelectAllActive).toHaveBeenLastCalledWith(false)
  })

  it('selects the document, not the window, on Ctrl+A from a focused outline or evidence control', async () => {
    const { container } = renderFile(REPORT)
    const outline = await openOutline(container)
    const button = within(outline).getByRole('button', { name: 'Density' })

    fireEvent.click(button)
    act(() => button.focus())
    expect(pressSelectAll(button)).toBe(false)

    const fromOutline = window.getSelection()!.toString()

    expect(fromOutline).toContain('Ice report')
    expect(fromOutline).not.toContain('Outline')
    expect(fromOutline).not.toContain('Sources cited here')
    expect(fromOutline).not.toContain('Sidebar')

    window.getSelection()!.removeAllRanges()

    const jump = within(container.querySelector<HTMLElement>('[data-slot="report-evidence"]')!).getByRole('button', {
      name: 'Go to paragraph 1'
    })

    act(() => jump.focus())
    expect(pressSelectAll(jump)).toBe(false)
    expect(window.getSelection()!.toString()).toContain('Ice report')
    expect(window.getSelection()!.toString()).not.toContain('Sources cited here')
  })

  it('lets the document scroller own the margin: it fills the document pane beside the outline', async () => {
    const { container } = renderFile(REPORT)
    const body = container.querySelector<HTMLElement>('[data-preview-body]')!
    const reader = container.querySelector<HTMLElement>('[data-slot="report-reader"]')!

    // The scroller, not the centered content, fills the pane, so a click in its margin focuses it.
    expect(body.className).toContain('h-full')
    expect(body.className).toContain('overflow-auto')
    expect(body.firstElementChild?.matches('[data-preview-markdown]')).toBe(true)
    expect(body.parentElement?.closest('[data-preview-body]')).toBeNull()
    expect(reader.contains(body)).toBe(true)

    fireEvent.mouseDown(body)
    act(() => body.focus())
    expect(pressSelectAll(body)).toBe(false)
    expect(window.getSelection()!.toString()).not.toContain('Outline')
  })

  it('keeps a plain note on the same single scroller and Find scope', () => {
    const { container } = renderFile('# Notes\n\nNothing cited here [1].')
    const content = container.querySelector('[data-preview-markdown]')!
    const body = content.parentElement!

    expect(container.querySelector('[data-slot="report-reader"]')).toBeNull()
    expect(body.matches('[data-preview-body][data-find-scope="preview"]')).toBe(true)
    expect(container.querySelectorAll('[data-preview-body], [data-find-scope]')).toHaveLength(1)
  })
})

// Colon-form Sources (`[1]: url`) are also Markdown definitions, so the
// renderer turns a bare `claim.[1]` into a link to that source.
const COLON_REPORT = [
  '# Ice report',
  '',
  '## Density',
  '',
  '### Findings',
  '',
  'Ice is less dense than liquid water.[1] So it floats.',
  '',
  '## Authored links',
  '',
  'See [the ice page][1] for more.',
  '',
  'Full.[1][1]',
  '',
  'Collapsed.[1][]',
  '',
  'Inline.[1](https://example.com/ice)',
  '',
  '## Sources',
  '',
  '[1]: https://example.com/ice'
].join('\n')

function claimLink() {
  return within(screen.getByText(/less dense than liquid water/)).getByRole('link', { name: '1' })
}

describe('cited report: colon-form sources', () => {
  it('credits a bare shortcut citation to its section and parent, with a matching tip, and finds its reads', async () => {
    $messages.set([
      {
        id: 'a1',
        parts: [
          {
            args: { urls: ['https://example.com/ice'] },
            result: JSON.stringify({ results: [{ content: 'ice', error: null, url: 'https://example.com/ice' }] }),
            toolCallId: 't1',
            toolName: 'web_extract',
            type: 'tool-call'
          }
        ],
        role: 'assistant'
      } as unknown as ChatMessage
    ])

    const { container } = renderFile(COLON_REPORT)

    // The shortcut renders as a real link to the listed source.
    expect(claimLink().getAttribute('href')).toBe('https://example.com/ice')

    const outline = await openOutline(container)

    fireEvent.click(within(outline).getByRole('button', { name: 'Findings' }))
    expect(citedParagraphs(container)).toEqual(['Go to paragraph 1'])

    const evidence = container.querySelector<HTMLElement>('[data-slot="report-evidence"]')!

    expect(
      evidence.querySelector('[data-citation-id="1"] [data-retrieval-status]')?.getAttribute('data-retrieval-status')
    ).toBe('ok')

    // A parent heading counts what its subsection cites.
    fireEvent.click(within(outline).getByRole('button', { name: 'Density' }))
    expect(citedParagraphs(container)).toEqual(['Go to paragraph 1'])

    const cited = container.querySelector<HTMLElement>('[data-slot="report-evidence"]')!
    const jump = within(cited).getByRole('button', { name: 'Go to paragraph 1' })

    // The tip is the paragraph without its marker: snippet and marker offsets agree.
    fireEvent.keyDown(cited, { key: 'Tab' })
    act(() => jump.focus())
    expect((await screen.findByRole('tooltip')).textContent).toBe('Ice is less dense than liquid water. So it floats.')

    fireEvent.click(jump)
    expect((window.document.activeElement as HTMLElement).textContent).toContain('less dense than liquid water')
  })

  it('never credits explicit authored links to the same source', async () => {
    const { container } = renderFile(COLON_REPORT)
    const outline = await openOutline(container)

    // Each explicit form still renders as a link to the listed source.
    for (const text of ['Full.', 'Collapsed.', 'Inline.']) {
      expect(within(screen.getByText(text)).getByRole('link', { name: '1' }).getAttribute('href')).toBe(
        'https://example.com/ice'
      )
    }

    fireEvent.click(within(outline).getByRole('button', { name: 'Authored links' }))
    expect(citedParagraphs(container)).toEqual([])
    expect(container.querySelector('[data-slot="report-section-evidence"]')?.textContent).toContain(
      'This section cites no listed source.'
    )
  })

  it('never credits a shortcut whose definition points somewhere other than the listed source', async () => {
    const text = [
      '# Ice report',
      '',
      '## Findings',
      '',
      'Ice is less dense than liquid water.[1]',
      '',
      '[1]: https://elsewhere.example/ice',
      '',
      '## Sources',
      '',
      '[1] https://example.com/ice — Why ice floats'
    ].join('\n')

    const { container } = renderFile(text)

    // The first definition wins, so the link opens the other address.
    expect(claimLink().getAttribute('href')).toBe('https://elsewhere.example/ice')

    const outline = await openOutline(container)

    fireEvent.click(within(outline).getByRole('button', { name: 'Findings' }))
    expect(citedParagraphs(container)).toEqual([])
  })
})
