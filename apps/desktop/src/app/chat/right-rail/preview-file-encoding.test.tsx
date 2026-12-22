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

// "Иван;100" and "Ольга;200" in Windows-1251. A save would write UTF-8 over every letter.
const WINDOWS_1251 = Buffer.from('c8e2e0ed3b3130300aceebfce3e03b3230300a', 'hex')

// Both readers (the Electron bridge and /api/fs/read-text) decode a file's bytes this way.
function renderFile(bytes: Buffer, readFileDataUrl = async () => `data:text/csv;base64,${bytes.toString('base64')}`) {
  const path = '/workspace/clients.csv'

  vi.stubGlobal('hermesDesktop', {
    gitRoot: async () => null,
    readFileDataUrl,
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

function expectReadOnly(container: HTMLElement) {
  fireEvent.mouseEnter(container.firstElementChild!)
  fireEvent.keyDown(window, { key: 'e' })

  expect(screen.queryAllByRole('button', { name: /Edit|Save/ })).toEqual([])
}

it('shows a file that is not UTF-8 in its own encoding, read-only', async () => {
  const { container } = renderFile(WINDOWS_1251)

  expect(await screen.findByText(/Иван;100\s+Ольга;200/)).toBeTruthy()
  expect(screen.getByText(/shown as windows-1251 and is read-only/)).toBeTruthy()
  expectReadOnly(container)
})

it('is still read-only when the raw bytes are not available', async () => {
  const { container } = renderFile(WINDOWS_1251, () => Promise.reject(new Error('File is too large')))

  await screen.findByText(/;100/)
  expect(screen.getByText(/Some bytes in this file aren't valid UTF-8/)).toBeTruthy()
  expectReadOnly(container)
})

it.each(['Иван;100 日本語 😀', 'a literal \uFFFD'])('still offers editing for valid UTF-8: %s', async text => {
  renderFile(Buffer.from(text))

  expect(await screen.findByRole('button', { name: 'Edit' })).toBeTruthy()
  expect(screen.queryByText(/UTF-8/)).toBeNull()
})
