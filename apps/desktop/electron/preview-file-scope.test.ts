import { EventEmitter } from 'node:events'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import type * as nodeUrl from 'node:url'
import { pathToFileURL } from 'node:url'

import type { Session, WebContents } from 'electron'
import { afterAll, afterEach, beforeAll, describe, expect, it, vi } from 'vitest'

// Windows turns a file:// URL with a host into a \\host\share path; POSIX refuses such URLs before
// any fs call. Tests that need the Windows shape flip this on.
const windowsUnc = vi.hoisted(() => ({ on: false }))

vi.mock('node:url', async importOriginal => {
  const actual = await importOriginal<typeof nodeUrl>()

  return {
    ...actual,
    fileURLToPath: (value: string | URL) => {
      const url = new URL(String(value))

      return windowsUnc.on && url.hostname
        ? `\\\\${url.hostname}${url.pathname.replaceAll('/', '\\')}`
        : actual.fileURLToPath(value)
    }
  }
})

import { setSensitiveHermesHome } from './hardening'
import {
  fileUrlHostOutsidePin,
  installPreviewFileScope,
  type PreviewFilePin,
  previewFilePinFor,
  previewFileVerdict
} from './preview-file-scope'
import { applyPreviewGuestAttachPrefs, PREVIEW_GUEST_PARTITION, previewPartitionForProfile } from './preview-guest-throttle'

type Listener = (
  details: { resourceType: string; url: string; webContents?: WebContents },
  callback: (response: { cancel: boolean }) => void
) => void

type HeadersListener = (
  details: { responseHeaders?: Record<string, string[]>; url: string },
  callback: (response: { responseHeaders?: Record<string, string[]> }) => void
) => void

function fakeSession() {
  let listener: Listener | undefined
  let headersListener: HeadersListener | undefined
  const onBeforeRequest = vi.fn((_filter: { urls: string[] }, next: Listener) => {
    listener = next
  })
  const onHeadersReceived = vi.fn((_filter: { urls: string[] }, next: HeadersListener) => {
    headersListener = next
  })
  // The preview attach path also installs the permission policy on the session it gates.
  const session = {
    setPermissionCheckHandler: vi.fn(),
    setPermissionRequestHandler: vi.fn(),
    getUserAgent: () => 'Chrome/152.0.0.0 Safari/537.36',
    setUserAgent: vi.fn(),
    webRequest: { onBeforeRequest, onHeadersReceived }
  } as unknown as Session

  // The response headers a file:// response leaves the gate with.
  const respond = (url: string, responseHeaders: Record<string, string[]>) =>
    new Promise<Record<string, string[]>>(resolve =>
      headersListener!({ responseHeaders, url }, r => resolve(r.responseHeaders ?? responseHeaders))
    )

  // Resolves true when the gate lets the load through.
  const load = (file: string, resourceType: string, guest?: WebContents) =>
    new Promise<boolean>(resolve =>
      listener!({ resourceType, url: file.startsWith('file:') ? file : pathToFileURL(file).href, webContents: guest }, r =>
        resolve(!r.cancel)
      )
    )

  return { load, onBeforeRequest, onHeadersReceived, respond, session }
}

let nextGuestId = 1000

function fakeGuest() {
  return Object.assign(new EventEmitter(), { id: nextGuestId++ }) as unknown as WebContents
}

let fixture: string
let linked = false
const at = (...parts: string[]) => path.join(fixture, ...parts)

function write(rel: string, text = 'x') {
  fs.mkdirSync(path.dirname(at(rel)), { recursive: true })
  fs.writeFileSync(at(rel), text)
}

beforeAll(() => {
  fixture = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'preview-file-scope-')))

  for (const rel of ['A/index.html', 'A/style.css', 'A/sub/data.json', 'A/.env', 'B/canary.txt', 'B/page.html']) {
    write(rel)
  }

  try {
    fs.symlinkSync(at('B', 'canary.txt'), at('A', 'link.txt'))
    write('C/index.html')
    write('C/config/local-secrets')
    fs.symlinkSync(path.join('config', 'local-secrets'), at('C', '.env'))
    fs.symlinkSync('.env', at('A', 'settings.txt'))
    fs.symlinkSync('sub', at('A', '.ssh'), 'dir')
    linked = true
  } catch (error) {
    // Windows without Developer Mode or elevation cannot create symlinks; only that row skips.
    if (process.platform !== 'win32' || (error as NodeJS.ErrnoException).code !== 'EPERM') {
      throw error
    }
  }
})

afterAll(() => fs.rmSync(fixture, { force: true, recursive: true }))

// os.homedir() reads HOME on POSIX and USERPROFILE on Windows.
function stubHome(home: string) {
  vi.stubEnv('HOME', home)
  vi.stubEnv('USERPROFILE', home)
}

// A guest whose committed document is `file` (the first navigation a real tab makes).
async function openedAt(file: string) {
  const gate = fakeSession()
  installPreviewFileScope(gate.session)
  const guest = fakeGuest()
  expect(await gate.load(file, 'mainFrame', guest)).toBe(true)
  guest.emit('did-navigate', {}, pathToFileURL(file).href)

  return { ...gate, guest }
}

describe('preview file:// gate', () => {
  it('lets a page load files from its own folder and subfolders only', async () => {
    const { guest, load } = await openedAt(at('A', 'index.html'))

    expect(await load(at('A', 'style.css'), 'stylesheet', guest)).toBe(true)
    expect(await load(at('A', 'sub', 'data.json'), 'xhr', guest)).toBe(true)
    expect(await load(pathToFileURL(at('A')).href + '/../B/canary.txt', 'xhr', guest)).toBe(false)
    expect(await load(at('B', 'canary.txt'), 'script', guest)).toBe(false)
    expect(await load(at('B', 'page.html'), 'subFrame', guest)).toBe(false)
    expect(await load(pathToFileURL(at('B')).href + '/', 'xhr', guest)).toBe(false)
  })

  it('judges a symlink by where it points', async context => {
    if (!linked) {
      context.skip('Windows symlinks require Developer Mode or elevation')
    }

    const { guest, load } = await openedAt(at('A', 'index.html'))

    expect(await load(at('A', 'link.txt'), 'xhr', guest)).toBe(false)
    expect(await load(at('A', 'settings.txt'), 'xhr', guest)).toBe(false)
  })

  it.for(['xhr', 'mainFrame'])('refuses a credential name linked to an innocuous one (%s)', async (resourceType, context) => {
    if (!linked) {
      context.skip('Windows symlinks require Developer Mode or elevation')
    }

    const { guest, load } = await openedAt(at('C', 'index.html'))

    expect(await load(at('C', 'config', 'local-secrets'), resourceType, guest)).toBe(true)
    expect(await load(at('C', '.env'), resourceType, guest)).toBe(false)
  })

  it('refuses a folder alias named like a credential folder', async context => {
    if (!linked) {
      context.skip('Windows symlinks require Developer Mode or elevation')
    }

    const { guest, load } = await openedAt(at('A', 'index.html'))

    expect(await load(at('A', 'sub', 'data.json'), 'xhr', guest)).toBe(true)
    expect(await load(at('A', '.ssh', 'data.json'), 'xhr', guest)).toBe(false)
    expect(await load(at('A', '.ssh', 'data.json'), 'mainFrame', guest)).toBe(false)
  })

  it('decodes a URL-encoded request name once before judging it', async () => {
    write('A/100%.txt')
    write('A/two words.txt')
    const { guest, load } = await openedAt(at('A', 'index.html'))
    const folder = pathToFileURL(at('A')).href

    expect(await load(`${folder}/100%25.txt`, 'xhr', guest)).toBe(true)
    expect(await load(`${folder}/two%20words.txt`, 'xhr', guest)).toBe(true)
    expect(await load(`${folder}/sub%2Fdata.json`, 'xhr', guest)).toBe(false)
    expect(await load(`${folder}/sub%2fdata.json`, 'mainFrame', guest)).toBe(false)

    for (const name of ['%2eenv', '%2e%65nv', '%2E%45NV']) {
      expect(await load(`${folder}/${name}`, 'xhr', guest)).toBe(false)
      expect(await load(`${folder}/${name}`, 'mainFrame', guest)).toBe(false)
    }
  })

  it('refuses sensitive names and missing files inside the folder', async () => {
    const { guest, load } = await openedAt(at('A', 'index.html'))

    expect(await load(at('A', '.env'), 'xhr', guest)).toBe(false)
    expect(await load(at('A', 'missing.txt'), 'image', guest)).toBe(false)
  })

  it('opens any non-sensitive file as the top-level page, but never a sensitive one', async () => {
    const { guest, load } = await openedAt(at('A', 'index.html'))

    expect(await load(at('B', 'page.html'), 'mainFrame', guest)).toBe(true)
    expect(await load(at('A', '.env'), 'mainFrame', guest)).toBe(false)
  })

  it('moves the folder with a real navigation but not with history.pushState', async () => {
    const { guest, load } = await openedAt(at('A', 'index.html'))

    guest.emit('did-navigate-in-page', {}, pathToFileURL(at('B', 'fake.html')).href, true)
    expect(await load(at('B', 'canary.txt'), 'xhr', guest)).toBe(false)
    expect(await load(at('A', 'style.css'), 'xhr', guest)).toBe(true)

    guest.emit('did-navigate', {}, pathToFileURL(at('B', 'page.html')).href)
    expect(await load(at('B', 'canary.txt'), 'xhr', guest)).toBe(true)
    expect(await load(at('A', 'style.css'), 'xhr', guest)).toBe(false)

    guest.emit('did-navigate', {}, 'https://example.test/')
    expect(await load(at('B', 'canary.txt'), 'xhr', guest)).toBe(false)
  })

  it('keeps a separate folder per tab on one session', async () => {
    const { guest: tabA, load, session } = await openedAt(at('A', 'index.html'))
    const tabB = fakeGuest()
    installPreviewFileScope(session)
    expect(await load(at('B', 'page.html'), 'mainFrame', tabB)).toBe(true)
    tabB.emit('did-navigate', {}, pathToFileURL(at('B', 'page.html')).href)

    expect(await load(at('B', 'canary.txt'), 'xhr', tabB)).toBe(true)
    expect(await load(at('A', 'style.css'), 'xhr', tabB)).toBe(false)
    expect(await load(at('A', 'style.css'), 'xhr', tabA)).toBe(true)
    expect(await load(at('B', 'canary.txt'), 'xhr', tabA)).toBe(false)
  })

  it('never resolves a file:// URL on another host for a local page, so no share is contacted', async () => {
    const { guest, load } = await openedAt(at('A', 'index.html'))
    const realpath = vi
      .spyOn(fs.promises, 'realpath')
      .mockImplementation((async (target: fs.PathLike) => String(target)) as never)
    windowsUnc.on = true

    try {
      for (const type of ['image', 'xhr', 'script', 'subFrame']) {
        expect(await load('file://share-host.test/share/probe.png', type, guest)).toBe(false)
      }

      expect(realpath.mock.calls.filter(([target]) => String(target).includes('share-host.test'))).toEqual([])
      expect(await load(at('A', 'style.css'), 'stylesheet', guest)).toBe(true)
    } finally {
      windowsUnc.on = false
      realpath.mockRestore()
    }
  })

  it('never resolves a top-level load onto another host from a local page, yet a new tab opens one', async () => {
    const { guest, load } = await openedAt(at('A', 'index.html'))
    const realpath = vi
      .spyOn(fs.promises, 'realpath')
      .mockImplementation((async (target: fs.PathLike) => String(target)) as never)
    windowsUnc.on = true

    try {
      expect(await load('file://share-host.test/share/x.html', 'mainFrame', guest)).toBe(false)
      expect(realpath.mock.calls.filter(([target]) => String(target).includes('share-host.test'))).toEqual([])
      expect(await load(at('B', 'page.html'), 'mainFrame', guest)).toBe(true)

      // A fresh tab has no document yet: opening a page from a share stays the user's choice.
      expect(await load('file://share-host.test/share/x.html', 'mainFrame', fakeGuest())).toBe(true)
      expect(realpath.mock.calls.some(([target]) => String(target).includes('share-host.test'))).toBe(true)
    } finally {
      windowsUnc.on = false
      realpath.mockRestore()
    }
  })

  it('refuses loads with no committed document or no tab', async () => {
    const { load, session } = fakeSession()
    installPreviewFileScope(session)
    const guest = fakeGuest()

    expect(await load(at('A', 'style.css'), 'xhr', guest)).toBe(false)
    expect(await load(at('A', 'style.css'), 'script')).toBe(false)
  })

  it('refuses a top-level load no tab owns, but not a tab opening its first page', async () => {
    const { load, session } = fakeSession()
    installPreviewFileScope(session)

    expect(await load(at('A', 'index.html'), 'mainFrame')).toBe(false)
    expect(await load(at('A', 'index.html'), 'mainFrame', fakeGuest())).toBe(true)
  })

  it('tells every local document it may not start workers, whose loads skip this gate', async () => {
    const { respond, session } = fakeSession()
    installPreviewFileScope(session)

    const headers = await respond(pathToFileURL(at('A', 'index.html')).href, { 'Content-Type': ['text/html'] })

    expect(headers['Content-Type']).toEqual(['text/html'])
    expect(headers['Content-Security-Policy']).toEqual(["worker-src 'none'"])
  })

  // Trailing spaces are legal in POSIX names (not on Windows); a name is never trimmed or folded.
  it.skipIf(process.platform === 'win32')('keeps folder names exactly as they are on disk', async () => {
    for (const rel of ['site /index.html', 'site /leaf.txt', 'site/leaf.txt']) {
      write(rel)
    }

    const { guest, load } = await openedAt(at('site ', 'index.html'))

    expect(await load(at('site ', 'leaf.txt'), 'xhr', guest)).toBe(true)
    expect(await load(at('site', 'leaf.txt'), 'xhr', guest)).toBe(false)
  })

  it('forgets a tab when it is destroyed', async () => {
    const { guest, load } = await openedAt(at('A', 'index.html'))

    guest.emit('destroyed')
    expect(await load(at('A', 'style.css'), 'xhr', guest)).toBe(false)
  })
})

describe('pages opened from a shared folder load only themselves', () => {
  let home: string
  let hermesHome: string

  beforeAll(() => {
    home = at('home')
    hermesHome = at('home', '.hermes')

    for (const rel of [
      'home/report.html',
      'home/notes.txt',
      'home/docs/a.txt',
      'home/.hermes/cache/documents/mail.html',
      'home/.hermes/cache/documents/other-chat.pdf',
      'home/.hermes/profiles/work/cache/documents/mail.html',
      'home/.hermes/profiles/work/cache/documents/other.txt',
      'home/.hermes/cache/scratch/page.html',
      'home/.hermes/cache/scratch/other.txt',
      'home/.hermes/attachments/uploaded.html',
      'home/.hermes/attachments/other-chat.pdf',
      'home/.hermes/profiles/work/attachments/uploaded.html',
      'home/.hermes/profiles/work/attachments/other-chat.txt',
      'home/.hermes/uploads/web-page.html',
      'home/.hermes/uploads/web-other.txt',
      'home/.hermes/cache/images/page.html',
      'home/.hermes/cache/images/other.png',
      'elsewhere/work/attachments/uploaded.html',
      'elsewhere/work/attachments/other-chat.txt'
    ]) {
      write(rel)
    }

    if (linked) {
      fs.symlinkSync(at('elsewhere', 'work'), at('home', '.hermes', 'profiles', 'linked'))
    }
  })

  afterEach(() => {
    vi.unstubAllEnvs()
    setSensitiveHermesHome(null)
  })

  it.each([
    ['home folder', 'home', 'report.html', 'notes.txt'],
    ['attachment cache', 'home/.hermes/cache/documents', 'mail.html', 'other-chat.pdf'],
    ['profile attachment cache', 'home/.hermes/profiles/work/cache/documents', 'mail.html', 'other.txt'],
    ['scratch folder', 'home/.hermes/cache/scratch', 'page.html', 'other.txt'],
    ['chat attachments', 'home/.hermes/attachments', 'uploaded.html', 'other-chat.pdf'],
    ['profile chat attachments', 'home/.hermes/profiles/work/attachments', 'uploaded.html', 'other-chat.txt'],
    ['browser uploads', 'home/.hermes/uploads', 'web-page.html', 'web-other.txt'],
    ['gateway image cache', 'home/.hermes/cache/images', 'page.html', 'other.png']
  ])('%s', async (_label, dir, page, neighbour) => {
    stubHome(home)
    setSensitiveHermesHome(hermesHome)
    const { guest, load } = await openedAt(path.join(fixture, dir, page))

    expect(await load(path.join(fixture, dir, page), 'subFrame', guest)).toBe(true)
    expect(await load(path.join(fixture, dir, neighbour), 'xhr', guest)).toBe(false)
  })

  // Trailing spaces are legal in POSIX names (not on Windows); a registered home is never trimmed.
  it.skipIf(process.platform === 'win32')('a registered Hermes home whose name ends in a space', async () => {
    for (const rel of ['spaced/hermes /attachments/uploaded.html', 'spaced/hermes /attachments/other-chat.txt']) {
      write(rel)
    }

    setSensitiveHermesHome(at('spaced', 'hermes '))
    const { guest, load } = await openedAt(at('spaced', 'hermes ', 'attachments', 'uploaded.html'))

    expect(await load(at('spaced', 'hermes ', 'attachments', 'uploaded.html'), 'subFrame', guest)).toBe(true)
    expect(await load(at('spaced', 'hermes ', 'attachments', 'other-chat.txt'), 'xhr', guest)).toBe(false)
  })

  it('an empty HOME names no shared folder, so a page in the working directory keeps its siblings', async () => {
    write('cwd-project/index.html')
    write('cwd-project/style.css')
    stubHome('')
    vi.spyOn(process, 'cwd').mockReturnValue(at('cwd-project'))

    try {
      const { guest, load } = await openedAt(at('cwd-project', 'index.html'))

      expect(await load(at('cwd-project', 'style.css'), 'stylesheet', guest)).toBe(true)
    } finally {
      vi.restoreAllMocks()
    }
  })

  it.skipIf(process.platform === 'win32')('a temp folder given as a relative path is still shared', async () => {
    write('cwd-root/rel-tmp/page.html')
    write('cwd-root/rel-tmp/other.txt')
    vi.spyOn(process, 'cwd').mockReturnValue(at('cwd-root'))
    vi.spyOn(os, 'tmpdir').mockReturnValue('rel-tmp')

    try {
      const { guest, load } = await openedAt(at('cwd-root', 'rel-tmp', 'page.html'))

      expect(await load(at('cwd-root', 'rel-tmp', 'other.txt'), 'xhr', guest)).toBe(false)
    } finally {
      vi.restoreAllMocks()
    }
  })

  it('a profile linked in after the gate was installed', async context => {
    if (!linked) {
      context.skip('Windows symlinks require Developer Mode or elevation')
    }

    write('later/attachments/uploaded.html')
    write('later/attachments/other-chat.txt')
    setSensitiveHermesHome(hermesHome)
    const { load, session } = fakeSession()
    installPreviewFileScope(session)

    // Before the link, the folder is an ordinary one and keeps folder access.
    const outside = at('later', 'attachments', 'uploaded.html')
    const before = fakeGuest()
    expect(await load(outside, 'mainFrame', before)).toBe(true)
    before.emit('did-navigate', {}, pathToFileURL(outside).href)
    expect(await load(at('later', 'attachments', 'other-chat.txt'), 'xhr', before)).toBe(true)

    fs.symlinkSync(at('later'), at('home', '.hermes', 'profiles', 'later'))
    const page = at('home', '.hermes', 'profiles', 'later', 'attachments', 'uploaded.html')
    const guest = fakeGuest()
    expect(await load(page, 'mainFrame', guest)).toBe(true)
    guest.emit('did-navigate', {}, pathToFileURL(page).href)

    expect(await load(at('later', 'attachments', 'other-chat.txt'), 'xhr', guest)).toBe(false)
  })

  it('a profile home linked from outside the Hermes home', async context => {
    if (!linked) {
      context.skip('Windows symlinks require Developer Mode or elevation')
    }

    setSensitiveHermesHome(hermesHome)
    const { guest, load } = await openedAt(at('home', '.hermes', 'profiles', 'linked', 'attachments', 'uploaded.html'))

    expect(await load(at('elsewhere', 'work', 'attachments', 'other-chat.txt'), 'xhr', guest)).toBe(false)
  })

  it('home subfolders and the temp folder', async () => {
    stubHome(home)
    const fromHome = await openedAt(at('home', 'report.html'))
    expect(await fromHome.load(at('home', 'docs', 'a.txt'), 'xhr', fromHome.guest)).toBe(false)

    const tmpPage = path.join(os.tmpdir(), `preview-file-scope-${process.pid}.html`)
    fs.writeFileSync(tmpPage, 'x')

    try {
      const fromTmp = await openedAt(tmpPage)
      expect(await fromTmp.load(at('A', 'style.css'), 'xhr', fromTmp.guest)).toBe(false)
      expect(await fromTmp.load(tmpPage, 'subFrame', fromTmp.guest)).toBe(true)
    } finally {
      fs.rmSync(tmpPage, { force: true })
    }
  })

  it('a listing of the filesystem root', async () => {
    const { guest, load } = await openedAt(path.parse(fixture).root)

    expect(await load(at('A', 'style.css'), 'xhr', guest)).toBe(false)
  })
})

describe('previewFileVerdict compares resolved paths exactly', () => {
  const pin = (root: string, fileOnly = false, file = `${root}/index.html`): PreviewFilePin => ({ file, fileOnly, root })

  it.each([
    ['/f/site /leaf.txt', pin('/f/site '), true],
    ['/f/site/leaf.txt', pin('/f/site '), false],
    ['/f/Site/leaf.txt', pin('/f/site'), false],
    ['/f/site-other/leaf.txt', pin('/f/site'), false],
    ['/f/other/leaf.txt', pin('/f/site'), false],
    ['/f/shared/page.html', pin('/f/shared', true, '/f/shared/page.html'), true],
    ['/f/shared/page.html ', pin('/f/shared', true, '/f/shared/page.html'), false],
    ['/f/shared/Page.html', pin('/f/shared', true, '/f/shared/page.html'), false]
  ])('%s', (target, scope, allowed) => {
    expect(previewFileVerdict(target, 'xhr', scope, 'linux')).toBe(allowed)
  })
})

// Inputs are fs.realpathSync.native output, which carries the on-disk (canonical) case on Windows,
// so a case variant is a different folder (per-directory case sensitivity), never the same one.
describe('previewFileVerdict on Windows paths', () => {
  const pin = (root: string, fileOnly = false): PreviewFilePin => ({ file: `${root}\\index.html`, fileOnly, root })

  it.each([
    ['C:\\Users\\Ana\\Site\\css\\app.css', pin('C:\\Users\\Ana\\Site'), true],
    ['C:\\Fixture\\Site\\leaf.txt', pin('C:\\Fixture\\site'), false],
    ['C:\\Users\\Ana\\Other\\x.txt', pin('C:\\Users\\Ana\\Site'), false],
    ['D:\\Users\\Ana\\Site\\x.txt', pin('C:\\Users\\Ana\\Site'), false],
    ['\\\\server\\share\\site\\app.js', pin('\\\\server\\share\\site'), true],
    ['\\\\server\\share\\other\\app.js', pin('\\\\server\\share\\site'), false],
    ['\\\\wsl.localhost\\Ubuntu\\home\\u\\site\\a.css', pin('\\\\wsl.localhost\\Ubuntu\\home\\u\\site'), true],
    ['C:\\Users\\Ana\\Site\\.env', pin('C:\\Users\\Ana\\Site'), false],
    ['C:\\Users\\Ana\\notes.txt', pin('C:\\Users\\Ana', true), false],
    ['C:\\Users\\Ana\\index.html', pin('C:\\Users\\Ana', true), true],
    ['C:\\Site\\a.css', pin('C:\\'), true]
  ])('%s', (target, scope, allowed) => {
    expect(previewFileVerdict(target, 'xhr', scope, 'win32')).toBe(allowed)
  })

  // A page on a share keeps loading from that share; it never reaches a host it was not opened from.
  it.each([
    ['file://server/share/site/app.js', 'xhr', pin('\\\\server\\share\\site'), false],
    ['file://SERVER/share/site/app.js', 'script', pin('\\\\server\\share\\site'), false],
    [
      'file://wsl.localhost/Ubuntu/home/u/site/a.css',
      'stylesheet',
      pin('\\\\wsl.localhost\\Ubuntu\\home\\u\\site'),
      false
    ],
    ['file:///C:/Users/Ana/Site/app.js', 'xhr', pin('C:\\Users\\Ana\\Site'), false],
    ['file://other-host/share/x.png', 'image', pin('\\\\server\\share\\site'), true],
    ['file://server/share/x.png', 'image', pin('C:\\Users\\Ana\\Site'), true],
    ['file://server/share/x.png', 'xhr', undefined, true],
    ['file://server/share/site/index.html', 'mainFrame', undefined, false],
    ['file://server/share/site/index.html', 'mainFrame', pin('C:\\Users\\Ana\\Site'), true],
    ['file://other-host/share/x.html', 'mainFrame', pin('\\\\server\\share\\site'), true],
    ['file://server/share/other/x.html', 'mainFrame', pin('\\\\server\\share\\site'), false],
    ['file:///C:/Users/Ana/page.html', 'mainFrame', pin('\\\\server\\share\\site'), false]
  ])('%s as %s', (url, type, scope, outside) => {
    expect(fileUrlHostOutsidePin(url, type, scope)).toBe(outside)
  })
})

describe('installPreviewFileScope wiring', () => {
  it('gates file:// once per preview session, and never a non-preview partition', () => {
    const preview = fakeSession()
    const other = fakeSession()
    const attach = (partition: string, gate: ReturnType<typeof fakeSession>) =>
      applyPreviewGuestAttachPrefs({}, partition, '/preload.js', () => installPreviewFileScope(gate.session))

    attach('persist:other', other)
    attach(PREVIEW_GUEST_PARTITION, preview)
    attach(PREVIEW_GUEST_PARTITION, preview)

    expect(other.onBeforeRequest).not.toHaveBeenCalled()
    expect(other.onHeadersReceived).not.toHaveBeenCalled()
    expect(preview.onBeforeRequest).toHaveBeenCalledTimes(1)
    expect(preview.onHeadersReceived).toHaveBeenCalledTimes(1)
    expect(preview.onBeforeRequest.mock.calls[0][0]).toEqual({ urls: ['file://*/*'] })

    const sibling = fakeSession()
    attach(previewPartitionForProfile('work'), sibling)
    expect(sibling.onBeforeRequest).toHaveBeenCalledTimes(1)
  })
})

function deferred<T>() {
  let resolve!: (value: T | PromiseLike<T>) => void
  const promise = new Promise<T>(res => {
    resolve = res
  })

  return { promise, resolve }
}

describe('preview file:// gate stays asynchronous on slow drives', () => {
  afterEach(() => {
    vi.restoreAllMocks()
    setSensitiveHermesHome(null)
  })

  it('makes no blocking fs.*Sync calls when opening a local HTML preview and its subresources', async () => {
    setSensitiveHermesHome(null)
    const blocking: string[] = []
    const syncNames = [
      'accessSync',
      'existsSync',
      'lstatSync',
      'openSync',
      'readdirSync',
      'readFileSync',
      'statSync'
    ] as const

    for (const name of syncNames) {
      const real = fs[name] as (...args: unknown[]) => unknown

      vi.spyOn(fs, name).mockImplementation(((...args: unknown[]) => {
        blocking.push(`${name}(${String(args[0])})`)

        return real(...args)
      }) as never)
    }

    const realNative = fs.realpathSync.native
    vi.spyOn(fs.realpathSync, 'native').mockImplementation(((...args: unknown[]) => {
      blocking.push(`realpathSync.native(${String(args[0])})`)

      return realNative(...(args as [fs.PathLike]))
    }) as never)

    const { guest, load } = await openedAt(at('A', 'index.html'))

    expect(await load(at('A', 'style.css'), 'stylesheet', guest)).toBe(true)
    expect(await load(at('A', 'sub', 'data.json'), 'xhr', guest)).toBe(true)
    expect(await load(at('B', 'canary.txt'), 'xhr', guest)).toBe(false)
    expect(await previewFilePinFor(pathToFileURL(at('A')).href)).toEqual({
      file: null,
      fileOnly: false,
      root: at('A')
    })
    expect(blocking).toEqual([])
  })

  it('waits for an in-flight did-navigate pin before judging subresources and keeps the loop responsive', async () => {
    const original = fs.promises.realpath.bind(fs.promises) as (target: fs.PathLike) => Promise<string>
    const slowPin = deferred<string>()
    let interceptPin = false

    vi.spyOn(fs.promises, 'realpath').mockImplementation((async (target: fs.PathLike) => {
      if (interceptPin && String(target) === at('A', 'index.html')) {
        return await slowPin.promise
      }

      return await original(target)
    }) as never)

    const gate = fakeSession()
    installPreviewFileScope(gate.session)
    const guest = fakeGuest()

    expect(await gate.load(at('A', 'index.html'), 'mainFrame', guest)).toBe(true)

    interceptPin = true
    guest.emit('did-navigate', {}, pathToFileURL(at('A', 'index.html')).href)

    const cssPromise = gate.load(at('A', 'style.css'), 'stylesheet', guest)
    const otherPromise = gate.load(at('B', 'canary.txt'), 'xhr', guest)

    let settledEarly = false
    void cssPromise.then(() => {
      settledEarly = true
    })

    // Unrelated timer ticks while the slow drive check is pending, and subresources wait for the pin.
    await new Promise<void>(resolve => setTimeout(resolve, 10))
    expect(settledEarly).toBe(false)

    slowPin.resolve(at('A', 'index.html'))
    expect(await cssPromise).toBe(true)
    expect(await otherPromise).toBe(false)
  })

  it('does not let a slow earlier navigation block or overwrite a newer navigation', async () => {
    const original = fs.promises.realpath.bind(fs.promises) as (target: fs.PathLike) => Promise<string>
    const slowA = deferred<string>()
    let interceptA = false

    vi.spyOn(fs.promises, 'realpath').mockImplementation((async (target: fs.PathLike) => {
      if (interceptA && String(target) === at('A', 'index.html')) {
        return await slowA.promise
      }

      return await original(target)
    }) as never)

    const gate = fakeSession()
    installPreviewFileScope(gate.session)
    const guest = fakeGuest()

    expect(await gate.load(at('A', 'index.html'), 'mainFrame', guest)).toBe(true)

    interceptA = true
    guest.emit('did-navigate', {}, pathToFileURL(at('A', 'index.html')).href)
    guest.emit('did-navigate', {}, pathToFileURL(at('B', 'page.html')).href)

    // The newer fast navigation settles without waiting on slow A.
    expect(await gate.load(at('B', 'canary.txt'), 'xhr', guest)).toBe(true)
    expect(await gate.load(at('A', 'style.css'), 'xhr', guest)).toBe(false)

    // When slow A finishes later, it must not clobber B's pin.
    slowA.resolve(at('A', 'index.html'))
    await new Promise<void>(resolve => setTimeout(resolve, 10))

    expect(await gate.load(at('B', 'canary.txt'), 'xhr', guest)).toBe(true)
    expect(await gate.load(at('A', 'style.css'), 'xhr', guest)).toBe(false)
  })

  it('cancels pending requests immediately when the tab is destroyed during a slow pin', async () => {
    const original = fs.promises.realpath.bind(fs.promises) as (target: fs.PathLike) => Promise<string>
    const slowPin = deferred<string>()
    let interceptPin = false

    vi.spyOn(fs.promises, 'realpath').mockImplementation((async (target: fs.PathLike) => {
      if (interceptPin && String(target) === at('A', 'index.html')) {
        return await slowPin.promise
      }

      return await original(target)
    }) as never)

    const gate = fakeSession()
    installPreviewFileScope(gate.session)
    const guest = fakeGuest()

    expect(await gate.load(at('A', 'index.html'), 'mainFrame', guest)).toBe(true)

    interceptPin = true
    guest.emit('did-navigate', {}, pathToFileURL(at('A', 'index.html')).href)

    const pendingLoad = gate.load(at('A', 'style.css'), 'stylesheet', guest)
    guest.emit('destroyed')

    // Resolves false right away without waiting for the stalled drive.
    expect(await pendingLoad).toBe(false)

    slowPin.resolve(at('A', 'index.html'))
    await new Promise<void>(resolve => setTimeout(resolve, 10))
  })
})
