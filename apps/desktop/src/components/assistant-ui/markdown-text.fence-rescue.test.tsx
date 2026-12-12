import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { MarkdownTextContent } from './markdown-text'

function message(text: string, isRunning = false) {
  return <MarkdownTextContent isRunning={isRunning} text={text} />
}

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

const bunny = '```Heads up - a bunny got added'

it('shows a one-line reply even if no more tokens arrive', () => {
  const { container } = render(message(bunny))
  expect(container.textContent).toBe(bunny)
  expect(container.querySelector('pre')).toBeNull()
})

it.each(['', '\n'])('streams the first line through the real closer (separator %j)', separator => {
  const { container, rerender } = render(message(bunny, true))
  const body = '\n- **Added** a bunny'
  const closed = body + '\n' + separator + '```'
  for (const suffix of ['', '\n', body, closed.slice(0, -1), closed]) {
    rerender(message(bunny + suffix, true))
    const expectedRuns = suffix === closed ? (separator ? 2 : 0) : 1
    expect(container.textContent).toContain(expectedRuns ? bunny : bunny.slice(3))
    expect(container.textContent?.match(/`{3}/g) ?? []).toHaveLength(expectedRuns)
    if (suffix.includes('Added')) {
      const item = screen.getByText('Added').closest('li')
      expect(item).not.toBeNull()
      expect(item?.textContent).not.toContain('```')
    }
  }
})

it('keeps an invalid URL opener clickable without claiming the Python closer', async () => {
  const clipboard = { writeText: vi.fn().mockResolvedValue(undefined) }
  vi.stubGlobal('navigator', { ...navigator, clipboard })
  const { container } = render(message('``` http://localhost:8812/\n\n```python\nprint(1)\n```\n\n# After'))
  expect(screen.getByRole('link').getAttribute('href')).toBe('http://localhost:8812/')
  expect(screen.getByRole('heading', { name: 'After' }).closest('pre')).toBeNull()
  fireEvent.click(screen.getByRole('button', { name: 'Copy code' }))
  await waitFor(() => expect(clipboard.writeText).toHaveBeenCalledWith('print(1)\n'))
  expect(container.textContent).toContain('```')
})

it('keeps the shorter fence in a rescued body on the same code path as main', () => {
  const { container } = render(message('~~~~Heads up\n- **Start**\n~~~js\n42\n~~~~\n\n# After'))
  expect(screen.getByText('Start').closest('li')).not.toBeNull()
  expect(screen.getByText('Heads up').closest('p')).not.toBeNull()
  expect(container.querySelector('pre')?.textContent).toBe('42\n~~~~~~~js\n42\n\n# After\n')
})

it.each(['', '\n'])('keeps the closer out of the nested Tip item (separator %j)', separator => {
  const text = `- Example:\n\n  ~~~Heads up\n  - **Tip**\n${separator}  ~~~\n\n  End.`
  render(message(text))
  const example = screen.getByText('Example:').closest('li')
  expect(example?.querySelector('li')?.textContent).toBe('Tip')
  expect(example?.textContent).toContain('End.')
  expect(example?.textContent).toContain('Heads up')
  expect(example?.textContent?.match(/~~~/g) ?? []).toHaveLength(separator ? 2 : 0)
})

it('keeps a list-prefixed sentence in its own item', () => {
  render(message(`- ${bunny}\n- Pure white (\`#fff\`)\n- Ambient 0.18`))
  expect(screen.getAllByRole('listitem')[0].textContent).toBe(bunny)
})

it.each(['', '\n'])('keeps inline code in the opener and prose after the closer (separator %j)', separator => {
  const text = '```Heads up - I ran `npm install`\n- Added **bunny**\n- Ambient 0.18\n' + separator + '```\n\nNext, run `npm test`; it passes.'
  const { container } = render(message(text))
  expect(container.querySelector('p code')?.textContent).toBe('npm install')
  expect(screen.getByText('npm test').closest('p')).not.toBeNull()
  expect(container.querySelector('pre')).toBeNull()
  expect(container.textContent).toContain('Heads up - I ran')
  expect(container.textContent?.match(/```/g) ?? []).toHaveLength(separator ? 2 : 0)
})

it('keeps renderer-only rescue literal rather than parsing emphasis or math', () => {
  const body = '- **x** and $a$b'
  const { container } = render(message(`~~~widgettag\n${body}\n~~~~`))
  expect(container.querySelector('.aui-prose-fence')?.textContent).toBe(`${body}\n`)
  expect(container.querySelector('strong, math, pre')).toBeNull()
  expect(container.textContent).not.toContain('~~~')
})

it('does not restore a scrubbed non-rescued dangling fence', () => {
  const { container } = render(message('```\n42'))
  expect(container.textContent).toBe('42')
  expect(container.querySelector('pre')).toBeNull()
})

it('does not turn an ordered list starting at two into a paragraph', () => {
  const { container } = render(message('```\n2. First.\n3. Second.\n4. Third.\n\n```'))
  expect(container.querySelector('ol')?.getAttribute('start')).toBe('2')
  expect(screen.getAllByRole('listitem')).toHaveLength(3)
  expect(container.textContent).not.toContain('```')
})

it('shows both markers on an ordinary closed prose rescue', () => {
  const { container } = render(message('```\nOne.\nTwo.\nThree.\n```'))
  expect(container.textContent?.match(/```/g)).toHaveLength(2)
  expect(container.querySelector('pre')).toBeNull()
})
