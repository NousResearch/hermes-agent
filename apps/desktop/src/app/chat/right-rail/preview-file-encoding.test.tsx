import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { LocalFilePreview } from './preview-file'

vi.mock('@/components/chat/shiki-highlighter', () => ({
  LazyShiki: ({ code }: { code: string }) => <pre>{code}</pre>
}))

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

// Both readers (the Electron bridge and /api/fs/read-text) decode a file's bytes this way.
function renderFile(bytes: Buffer) {
  const path = '/workspace/clients.csv'

  vi.stubGlobal('hermesDesktop', {
    gitRoot: async () => null,
    readFileText: async () => ({
      binary: false,
      byteSize: bytes.length,
      path,
      text: bytes.toString('utf8'),
      truncated: false
    })
  })

  return render(
    <LocalFilePreview
      reloadKey={0}
      target={{ kind: 'file', label: 'clients.csv', path, previewKind: 'text', source: path, url: `file://${path}` }}
    />
  )
}

it('opens a file that is not UTF-8 read-only and says why', async () => {
  // "Иван;100" in Windows-1251. A save would write U+FFFD over every letter.
  const { container } = renderFile(Buffer.from([0xc8, 0xe2, 0xe0, 0xed, ...Buffer.from(';100')]))

  await screen.findByText(/;100/)
  fireEvent.mouseEnter(container.firstElementChild!)
  fireEvent.keyDown(window, { key: 'e' })

  expect(screen.queryAllByRole('button', { name: /Edit|Save/ })).toEqual([])
  expect(screen.getByText(/isn't UTF-8/)).toBeTruthy()
})

it.each(['Иван;100 日本語 😀', 'a literal \uFFFD'])('still offers editing for valid UTF-8: %s', async text => {
  renderFile(Buffer.from(text))

  expect(await screen.findByRole('button', { name: 'Edit' })).toBeTruthy()
  expect(screen.queryByText(/isn't UTF-8/)).toBeNull()
})
