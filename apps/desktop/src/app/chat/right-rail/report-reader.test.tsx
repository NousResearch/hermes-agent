import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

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

function renderReader(text: string) {
  return render(
    <ReportReader text={text}>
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

afterEach(() => cleanup())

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

    expect([...evidence.querySelectorAll('[data-citation-id]')].map(el => el.getAttribute('data-citation-id'))).toEqual([
      '2'
    ])
    expect(evidence.textContent).toContain('example.org')
    expect(evidence.textContent).toContain('liquid water is densest near four degrees')

    fireEvent.click(within(evidence).getByRole('button', { name: 'Go to paragraph 2' }))

    const paragraph = scrolled.at(-1) as HTMLElement

    expect(paragraph.tagName).toBe('P')
    expect(paragraph.textContent).toContain('densest near four degrees')
    expect(paragraph.ownerDocument.activeElement).toBe(paragraph)
  })

  it('leaves a plain note without a Sources list exactly as the preview renders it', () => {
    const { container } = renderReader('# Notes\n\n## Findings\n\nNothing cited here [1].')

    expect(container.querySelector('[data-slot="report-reader"]')).toBeNull()
    expect(screen.getByRole('heading', { name: 'Findings' })).toBeTruthy()
  })
})
