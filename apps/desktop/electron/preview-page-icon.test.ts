import { EventEmitter } from 'node:events'

import { expect, it, vi } from 'vitest'

import { watchPreviewPageIcon } from './preview-page-icon'

const image = (bytes: number, type = 'image/png', url = 'https://a.example/icon.png') =>
  Object.defineProperty(new Response(new Uint8Array(bytes), { headers: { 'content-type': type } }), 'url', { value: url })

function guestAt(answers: Record<string, Response>) {
  const send = vi.fn()

  const guest = Object.assign(new EventEmitter(), {
    getURL: () => 'https://a.example/',
    hostWebContents: { send },
    id: 7,
    isDestroyed: () => false,
    mainFrame: { origin: 'https://a.example' },
    session: { fetch: vi.fn(async (url: string) => answers[url]) }
  })

  watchPreviewPageIcon(guest as never)

  return { guest, icons: () => send.mock.calls.map(([, { icon }]) => icon as null | string) }
}

it('hands over the bytes of the icon the page names, asked for in its own session', async () => {
  const { guest, icons } = guestAt({
    'https://a.example/big.png': image(300 * 1024),
    'https://a.example/page.html': image(4, 'text/html'),
    'https://a.example/small.png': image(3)
  })

  guest.emit('page-favicon-updated', {}, [
    'https://a.example/big.png',
    'https://a.example/page.html',
    'https://a.example/small.png'
  ])

  await vi.waitFor(() => expect(icons()).toEqual(['data:image/png;base64,AAAA']))
})

it('asks for nothing but web addresses', async () => {
  const { guest, icons } = guestAt({})

  guest.emit('page-favicon-updated', {}, ['file:///etc/passwd', 'chrome://favicon/'])

  await vi.waitFor(() => expect(icons()).toEqual([null]))
  expect(guest.session.fetch).not.toHaveBeenCalled()
})

it('refuses a redirect out of the web, and asks for an address once per page and for a few at most', async () => {
  const { guest, icons } = guestAt({
    'https://a.example/end': image(3),
    'https://a.example/out': image(3, 'image/png', 'hermes-media://local/secret.png')
  })

  guest.emit('page-favicon-updated', {}, ['https://a.example/out'])
  await vi.waitFor(() => expect(icons()).toEqual([null]))

  for (let n = 0; n < 3; n++) {
    guest.emit('page-favicon-updated', {}, ['https://a.example/end'])
  }

  await vi.waitFor(() => expect(icons().at(-1)).toBe('data:image/png;base64,AAAA'))
  expect(guest.session.fetch).toHaveBeenCalledTimes(2)

  for (let n = 0; n < 50; n++) {
    guest.emit('page-favicon-updated', {}, [`https://a.example/${n}`])
  }

  await vi.waitFor(() => expect(icons().at(-1)).toBeNull())
  expect(guest.session.fetch.mock.calls.length).toBeLessThanOrEqual(8)
})
