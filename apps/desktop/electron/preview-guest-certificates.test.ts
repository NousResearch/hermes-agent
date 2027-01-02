import { createHash } from 'node:crypto'
import { EventEmitter } from 'node:events'
import tls from 'node:tls'

import type { WebContents } from 'electron'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { isLocalNetworkUrl } from './preview-certificate-policy'
import { acceptPreviewCertificate, watchPreviewGuestCertificates } from './preview-guest-certificates'

const UNKNOWN_CA = 'net::ERR_CERT_AUTHORITY_INVALID'
const DEV = 'https://localhost:8443/'
const owner = {} as WebContents

const jar = () => ({ resolveProxy: async () => 'DIRECT' })

function openTab(session = jar(), platform: NodeJS.Platform = 'darwin') {
  const guest = Object.assign(new EventEmitter(), {
    hostWebContents: owner,
    isDestroyed: () => false,
    session
  }) as unknown as EventEmitter & WebContents

  watchPreviewGuestCertificates(guest, platform)

  const load = (url: string, fingerprint = 'sha256/one', error = UNKNOWN_CA, isMainFrame = true) =>
    new Promise<boolean>(resolve =>
      guest.emit('certificate-error', { preventDefault: vi.fn() }, url, error, { fingerprint }, resolve, isMainFrame)
    )

  return { guest, load }
}

describe('isLocalNetworkUrl', () => {
  it.each(['localhost', '127.9.0.1', '[::1]', '10.1.2.3', '172.16.0.1', '172.31.0.1', '192.168.1.1', 'nas.local'])(
    'counts %s as local',
    host => expect(isLocalNetworkUrl(`https://${host}:8443/`)).toBe(true)
  )

  it.each([
    'example.com',
    '172.15.0.1',
    '172.32.0.1',
    '192.169.1.1',
    '8.8.8.8',
    '10.0.0.1.example.com',
    'localhost.example.com',
    'local'
  ])('counts %s as public', host => expect(isLocalNetworkUrl(`https://${host}/`)).toBe(false))
})

describe('watchPreviewGuestCertificates', () => {
  it('opens an untrusted local page only after the user accepts, for that host, port, certificate and profile', async () => {
    const session = jar()
    const { guest, load } = openTab(session)

    expect(await load(DEV)).toBe(false)
    expect(acceptPreviewCertificate({} as WebContents, guest)).toBe(false)
    expect(acceptPreviewCertificate(owner, guest)).toBe(true)

    expect(await load(DEV)).toBe(true)
    expect(await load('wss://localhost:8443/hmr', 'sha256/one', UNKNOWN_CA, false)).toBe(true)
    expect(await load(DEV, 'sha256/replaced')).toBe(false)
    expect(await load('https://localhost:9443/')).toBe(false)
    expect(await load('https://127.0.0.1:8443/')).toBe(false)
    expect(await load(DEV, 'sha256/one', 'net::ERR_CERT_REVOKED')).toBe(false)
    expect(await openTab(session).load(DEV)).toBe(true)
    expect(await openTab().load(DEV)).toBe(false)
  })

  it('has nothing to accept for a public site, or once the page has moved on', async () => {
    const { guest, load } = openTab()

    await load('https://example.com/')
    expect(acceptPreviewCertificate(owner, guest)).toBe(false)

    await load(DEV)
    guest.emit('did-start-navigation', { isMainFrame: true, isSameDocument: false })
    expect(acceptPreviewCertificate(owner, guest)).toBe(false)
  })
})

describe('certificates the system store trusts on Linux', () => {
  afterEach(() => vi.restoreAllMocks())

  const raw = Buffer.from('served certificate')
  const served = `sha256/${createHash('sha256').update(raw).digest('base64')}`

  function systemVerdict(authorized: boolean) {
    vi.spyOn(tls, 'getCACertificates').mockReturnValue([])
    vi.spyOn(tls, 'connect').mockImplementation((() => {
      const socket = Object.assign(new EventEmitter(), {
        authorized,
        destroy: vi.fn(),
        getPeerCertificate: () => ({ raw })
      })

      queueMicrotask(() => socket.emit('secureConnect'))

      return socket
    }) as unknown as typeof tls.connect)
  }

  it('loads the page without asking, for the very certificate the store vouched for', async () => {
    systemVerdict(true)
    const { load } = openTab(jar(), 'linux')

    expect(await load('https://intranet.example/', served)).toBe(true)
    expect(await load('https://intranet.example/', 'sha256/another')).toBe(false)
  })

  it('names the host it wants, as a server with several sites needs, and never sends an address as a name', async () => {
    systemVerdict(true)
    const { load } = openTab(jar(), 'linux')
    await load('https://wiki.intranet.example/', served)
    await load('https://10.0.0.8/', served)
    await load('https://[fd00::8]/', served)

    expect(vi.mocked(tls.connect).mock.calls.map(([options]) => (options as tls.ConnectionOptions).servername)).toEqual(
      ['wiki.intranet.example', undefined, undefined]
    )
  })

  it('leaves the offer of the page on screen alone when a check for a page the user left ends late', async () => {
    systemVerdict(false)
    let finish!: (proxy: string) => void
    const slow = new Promise<string>(resolve => (finish = resolve))
    const { guest, load } = openTab(
      { resolveProxy: (url: string) => (url.includes(':9443') ? slow : 'DIRECT') } as never,
      'linux'
    )
    const navigate = () => guest.emit('did-start-navigation', { isMainFrame: true, isSameDocument: false })

    navigate()
    const left = load('https://localhost:9443/', 'sha256/left')
    navigate()
    expect(await load(DEV)).toBe(false)
    finish('DIRECT')
    expect(await left).toBe(false)

    expect(acceptPreviewCertificate(owner, guest)).toBe(true)
    expect(await load(DEV)).toBe(true)
    expect(await load('https://localhost:9443/', 'sha256/left')).toBe(false)
  })

  it('asks the store again after a check that failed', async () => {
    systemVerdict(true)
    vi.mocked(tls.getCACertificates).mockImplementationOnce(() => {
      throw new Error('store unreadable')
    })
    const { load } = openTab(jar(), 'linux')

    expect(await load('https://flaky.example/', served)).toBe(false)
    expect(await load('https://flaky.example/', served)).toBe(true)
  })

  it('refuses when the store does not vouch for it, and never goes around a proxy', async () => {
    systemVerdict(false)
    expect(await openTab(jar(), 'linux').load('https://unknown.example/', served)).toBe(false)

    systemVerdict(true)
    const proxied = { resolveProxy: async () => 'PROXY proxy.example:3128' }
    expect(await openTab(proxied, 'linux').load('https://proxied.example/', served)).toBe(false)
  })
})
