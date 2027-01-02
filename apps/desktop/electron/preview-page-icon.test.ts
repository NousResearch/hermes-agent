import { EventEmitter } from 'node:events'

import { beforeEach, expect, it, vi } from 'vitest'

import { watchPreviewPageIcon } from './preview-page-icon'

interface Answer {
  breaksOff?: boolean
  bytes?: number
  to?: string
  type?: string
}

const { answers, requested } = vi.hoisted(() => ({ answers: {} as Record<string, unknown>, requested: vi.fn() }))

vi.mock('electron', async () => {
  const { EventEmitter: Emitter } = await import('node:events')

  /** As Electron does with `redirect: 'manual'`: a redirect waits for `followRedirect`. */
  const request = (options: { url: string }) => {
    const sent = new Emitter()

    const ask = (url: string) => {
      const { breaksOff, bytes = 3, to, type = 'image/png' } = (answers[url] ?? {}) as Answer
      requested(url)

      if (to) {
        Object.assign(sent, { followRedirect: () => ask(to) })
        sent.emit('redirect', 302, 'GET', to)

        return
      }

      const response = Object.assign(new Emitter(), { headers: { 'content-type': type }, statusCode: 200 })
      sent.emit('response', response)
      response.emit('data', Buffer.alloc(bytes))

      if (breaksOff) {
        response.emit('error', new Error('net::ERR_CONTENT_LENGTH_MISMATCH'))

        return
      }

      response.emit('end')
    }

    return Object.assign(sent, {
      abort: vi.fn(),
      end: () => queueMicrotask(() => ask(options.url)),
      followRedirect: vi.fn(),
      options
    })
  }

  return { net: { request } }
})

const SMALL = 'data:image/png;base64,AAAA'

function openPage(found: Record<string, Answer> = {}) {
  Object.assign(answers, found)
  const send = vi.fn()

  const guest = Object.assign(new EventEmitter(), {
    hostWebContents: { send },
    id: 7,
    isDestroyed: () => false,
    mainFrame: { url: 'https://a.example/' },
    session: {}
  })

  watchPreviewPageIcon(guest as never)

  return {
    guest,
    icons: () => send.mock.calls.map(([, { icon }]) => icon as null | string),
    name: (...urls: string[]) => guest.emit('page-favicon-updated', {}, urls)
  }
}

beforeEach(() => {
  requested.mockClear()
  Object.keys(answers).forEach(url => delete answers[url])
})

it('hands over the bytes of the first icon the page names that is a small picture', async () => {
  const { icons, name } = openPage({
    'https://a.example/big.png': { bytes: 300 * 1024 },
    'https://a.example/page.html': { type: 'text/html' },
    'https://a.example/small.png': { to: 'https://cdn.example/small.png' }
  })

  name('https://a.example/big.png', 'https://a.example/page.html', 'https://a.example/small.png')

  await vi.waitFor(() => expect(icons()).toEqual([SMALL]))
})

it('asks for web addresses only, and follows no redirect out of the web', async () => {
  const { icons, name } = openPage({
    'https://a.example/app': { to: 'hermes-media://local/secret.png' },
    'https://a.example/file': { to: 'file:///home/me/secret.png' }
  })

  name('file:///etc/passwd', 'chrome://favicon/', 'https://a.example/file', 'https://a.example/app')

  await vi.waitFor(() => expect(icons()).toEqual([null]))
  expect(requested.mock.calls.flat()).toEqual(['https://a.example/file', 'https://a.example/app'])
})

it('tries an address once per page, and only a few on one page', async () => {
  const { guest, icons, name } = openPage()

  for (let n = 0; n < 3; n++) {
    name('https://a.example/same.png')
  }

  await vi.waitFor(() => expect(icons()).toEqual([SMALL]))
  expect(requested).toHaveBeenCalledOnce()

  for (let n = 0; n < 50; n++) {
    name(`https://a.example/${n}.png`)
  }

  await vi.waitFor(() => expect(icons().at(-1)).toBeNull())
  expect(requested).toHaveBeenCalledTimes(8)

  guest.emit('did-navigate')
  name('https://a.example/same.png')
  await vi.waitFor(() => expect(requested).toHaveBeenCalledTimes(9))
})

it('goes on to the next icon when a download breaks off', async () => {
  const { icons, name } = openPage({ 'https://a.example/broken.png': { breaksOff: true } })

  name('https://a.example/broken.png', 'https://a.example/whole.png')

  await vi.waitFor(() => expect(icons()).toEqual([SMALL]))
})
