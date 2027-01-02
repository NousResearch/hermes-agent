import { EventEmitter } from 'node:events'

import type { Session, WebContents } from 'electron'
import { describe, expect, it, vi } from 'vitest'

import {
  applyPreviewGuestAttachPrefs,
  applyPreviewGuestUserAgent,
  beginPreviewGuestActivity,
  endPreviewGuestActivity,
  executePreviewGuestScript,
  isPreviewGuestSession,
  isPreviewPartition,
  PREVIEW_GUEST_PARTITION,
  type PreviewGuestAttachPrefs,
  previewPartitionForProfile
} from './preview-guest-throttle'
import { createStreamThrottle } from './stream-throttle'

describe('applyPreviewGuestUserAgent', () => {
  it('reports the actual Chromium engine instead of custom application product tokens', () => {
    const session = {
      getUserAgent: vi.fn(
        () =>
          'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Hermes/0.0.0 Chrome/152.0.7977.167 Electron/44.9.3 Safari/537.36'
      ),
      setUserAgent: vi.fn()
    }

    applyPreviewGuestUserAgent(session, 'persist:hermes-preview')

    expect(session.setUserAgent).toHaveBeenCalledExactlyOnceWith(
      'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/152.0.7977.167 Safari/537.36'
    )
  })

  it.each([
    [
      'Hermes',
      'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Hermes/0.0.0 Chrome/152.0.7977.167 Safari/537.36'
    ],
    [
      'Electron',
      'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/152.0.7977.167 Electron/44.9.3 Safari/537.36'
    ],
    // The app token is the app's NAME, not a fixed word: dev, nightly and renamed builds differ.
    [
      'renamed-app',
      'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Hermes-Nightly/1.2.3-beta HermesHelper/9 Chrome/152.0.7977.167 Electron/44.9.3 Safari/537.36'
    ]
  ])('normalizes when only the %s product token remains', (_token, userAgent) => {
    const session = {
      getUserAgent: vi.fn(() => userAgent),
      setUserAgent: vi.fn()
    }

    applyPreviewGuestUserAgent(session, 'persist:hermes-preview')

    expect(session.setUserAgent).toHaveBeenCalledExactlyOnceWith(
      'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/152.0.7977.167 Safari/537.36'
    )
  })

  it('leaves sessions outside the preview partition untouched', () => {
    const session = {
      getUserAgent: vi.fn(),
      setUserAgent: vi.fn()
    }

    applyPreviewGuestUserAgent(session, 'persist:other')

    expect(session.getUserAgent).not.toHaveBeenCalled()
    expect(session.setUserAgent).not.toHaveBeenCalled()
  })

  it.each([
    [
      'an already-normalized descriptor',
      'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/152.0.7977.167 Safari/537.36'
    ],
    ['a descriptor without the expected Chromium engine', 'Mozilla/5.0 (compatible; Electron/44.9.3)']
  ])('leaves %s unchanged', (_description, userAgent) => {
    const session = {
      getUserAgent: vi.fn(() => userAgent),
      setUserAgent: vi.fn()
    }

    applyPreviewGuestUserAgent(session, 'persist:hermes-preview')

    expect(session.setUserAgent).not.toHaveBeenCalled()
  })
})

// Mirror of src/store/profile.ts normalizeProfileKey, to pin equivalence (the helper must derive the
// same key the renderer does, or the webview and the jar diverge).
const normalizeProfileKey = (name: string | null | undefined) => (name ?? '').trim() || 'default'

describe('previewPartitionForProfile (P1-3)', () => {
  it('keeps the launch jar for the default/empty profile (no sign-out on upgrade)', () => {
    for (const profile of [null, undefined, '', '   ', 'default']) {
      expect(previewPartitionForProfile(profile)).toBe(PREVIEW_GUEST_PARTITION)
    }
  })

  it('gives every other profile its own colon-free sibling jar', () => {
    expect(previewPartitionForProfile('work')).toBe(`${PREVIEW_GUEST_PARTITION}-work`)
    // The SANITIZED component (after the prefix) is colon- and %-free (the Windows jar invariant):
    // encodeURIComponent then %->_. The `persist:` scheme prefix is Electron's own, not on-disk.
    const component = previewPartitionForProfile('a:b/c d').slice(`${PREVIEW_GUEST_PARTITION}-`.length)
    expect(component).not.toContain(':')
    expect(component).not.toContain('%')
    expect(component).toBe('a_3Ab_2Fc_20d')
  })

  it('derives the same key as normalizeProfileKey (trim / empty→default)', () => {
    for (const name of ['', '  ', 'default', ' work ', 'Research-1']) {
      const key = normalizeProfileKey(name)
      const expected = key === 'default' ? PREVIEW_GUEST_PARTITION : previewPartitionForProfile(key)
      expect(previewPartitionForProfile(name)).toBe(expected)
    }
  })
})

describe('isPreviewPartition (FAMILY predicate)', () => {
  it('matches the launch jar and every per-profile sibling, nothing else', () => {
    expect(isPreviewPartition(PREVIEW_GUEST_PARTITION)).toBe(true)
    expect(isPreviewPartition(previewPartitionForProfile('work'))).toBe(true)
    expect(isPreviewPartition(`${PREVIEW_GUEST_PARTITION}-anything`)).toBe(true)
    expect(isPreviewPartition('persist:other')).toBe(false)
    expect(isPreviewPartition('persist:hermes-remote-oauth')).toBe(false)
    expect(isPreviewPartition('persist:hermes-previewX')).toBe(false)
    expect(isPreviewPartition(undefined)).toBe(false)
  })
})

describe('applyPreviewGuestAttachPrefs', () => {
  it('gives every other webview no preload, neither ours nor one it asked for', () => {
    for (const partition of ['persist:other', '', undefined]) {
      const webPreferences: PreviewGuestAttachPrefs = { preload: '/chosen-by-the-page.js' }

      applyPreviewGuestAttachPrefs(webPreferences, partition, '/preload.js')

      expect(webPreferences).not.toHaveProperty('preload')
      expect(webPreferences).not.toHaveProperty('backgroundThrottling')
    }
  })

  it('keeps web security on for every webview, whatever its attributes asked for', () => {
    for (const partition of [PREVIEW_GUEST_PARTITION, previewPartitionForProfile('work'), 'persist:other', undefined]) {
      const webPreferences: PreviewGuestAttachPrefs = { webSecurity: false }

      applyPreviewGuestAttachPrefs(webPreferences, partition, '/preload.js')

      expect(webPreferences.webSecurity).toBe(true)
    }
  })

  it('applies the preload to every preview-family jar, not only the launch jar', () => {
    const prefs: PreviewGuestAttachPrefs = { preload: '/chosen-by-the-page.js' }

    applyPreviewGuestAttachPrefs(prefs, previewPartitionForProfile('work'), '/preload.js')

    expect(prefs).toEqual({
      preload: '/preload.js',
      backgroundThrottling: true,
      nodeIntegrationInSubFrames: true,
      webSecurity: true
    })
  })

  it('installs the permission policy on preview-family jars only', () => {
    const preview = previewSession()

    applyPreviewGuestAttachPrefs({}, PREVIEW_GUEST_PARTITION, '/preload.js', () => preview)

    expect(vi.mocked(preview.setPermissionRequestHandler)).toHaveBeenCalledTimes(1)
    expect(vi.mocked(preview.setPermissionCheckHandler)).toHaveBeenCalledTimes(1)

    const other = previewSession()

    applyPreviewGuestAttachPrefs({}, 'persist:other', '/preload.js', () => other)

    expect(vi.mocked(other.setPermissionRequestHandler)).not.toHaveBeenCalled()
    expect(vi.mocked(other.setPermissionCheckHandler)).not.toHaveBeenCalled()
  })

  it('normalizes the native Chromium identity while admitting a per-profile preview jar', () => {
    const session = {
      getUserAgent: vi.fn(
        () =>
          'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Hermes/0.0.0 Chrome/152.0.7977.167 Electron/44.9.3 Safari/537.36'
      ),
      setUserAgent: vi.fn(),
      setPermissionRequestHandler: vi.fn(),
      setPermissionCheckHandler: vi.fn()
    }

    applyPreviewGuestAttachPrefs(
      {},
      previewPartitionForProfile('work'),
      '/preload.js',
      () => session as unknown as Session
    )

    expect(session.setUserAgent).toHaveBeenCalledExactlyOnceWith(
      'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/152.0.7977.167 Safari/537.36'
    )
  })
})

function previewSession() {
  return {
    setPermissionRequestHandler: vi.fn(),
    setPermissionCheckHandler: vi.fn(),
    getUserAgent: () => 'Chrome/152.0.0.0 Safari/537.36',
    setUserAgent: vi.fn()
  } as unknown as Session
}

function contents(
  type: 'window' | 'webview',
  owner?: WebContents,
  session = previewSession(),
  { registerPreview = true }: { registerPreview?: boolean } = {}
) {
  const emitter = new EventEmitter()
  let throttled = true
  let destroyed = false

  // A real preview guest rides a jar the attach gate admitted; register this
  // webview's session the same way so the activity gate recognizes it (F1).
  if (type === 'webview' && registerPreview) {
    applyPreviewGuestAttachPrefs({}, PREVIEW_GUEST_PARTITION, '/preload.js', () => session)
  }

  const guest = Object.assign(emitter, {
    getType: () => type,
    hostWebContents: owner,
    session,
    isDestroyed: () => destroyed,
    getBackgroundThrottling: () => throttled,
    getURL: () => 'https://preview.test',
    isLoadingMainFrame: vi.fn(() => false),
    executeJavaScript: vi.fn(async (_code: string): Promise<unknown> => 'answer'),
    setBackgroundThrottling: vi.fn((value: boolean) => {
      throttled = value
    }),
    destroy: () => {
      destroyed = true
      emitter.emit('destroyed')
    }
  })

  return guest as typeof guest & WebContents
}

function ownerFixture() {
  const owner = contents('window')
  const throttle = createStreamThrottle()
  const win = { isDestroyed: owner.isDestroyed, isVisible: () => true, isMinimized: () => false, webContents: owner }
  throttle.register(win)

  return { owner, hold: () => throttle.holdWindow(win) }
}

describe('preview script activity', () => {
  it('releases the owner and listeners when the guest cannot be woken', () => {
    const { owner, hold } = ownerFixture()
    const guest = contents('webview', owner)
    guest.setBackgroundThrottling.mockImplementationOnce(() => {
      throw new Error('guest disappeared')
    })
    expect(() => beginPreviewGuestActivity(owner, guest, hold)).toThrow('guest disappeared')
    expect(owner.getBackgroundThrottling()).toBe(true)
    expect(owner.listenerCount('destroyed')).toBe(0)
    const next = beginPreviewGuestActivity(owner, guest, hold)
    expect(owner.getBackgroundThrottling()).toBe(false)
    endPreviewGuestActivity(owner, next)
    expect(owner.getBackgroundThrottling()).toBe(true)
  })

  it('keeps the owner awake until work in every guest finishes, including navigation', () => {
    const { owner, hold } = ownerFixture()
    const first = contents('webview', owner)
    const second = contents('webview', owner)
    const a = beginPreviewGuestActivity(owner, first, hold)
    const b = beginPreviewGuestActivity(owner, second, hold)
    first.emit('did-navigate', {}, 'https://new.test', 200, 'OK')
    endPreviewGuestActivity(owner, a)
    expect(first.getBackgroundThrottling()).toBe(true)
    expect(owner.getBackgroundThrottling()).toBe(false)
    expect(second.getBackgroundThrottling()).toBe(false)
    endPreviewGuestActivity(owner, b)
    expect(owner.getBackgroundThrottling()).toBe(true)
    expect(second.getBackgroundThrottling()).toBe(true)
  })

  it('restores idle throttling only after the last owned lease, ignoring foreign and duplicate releases', () => {
    const { owner, hold } = ownerFixture()
    const guest = contents('webview', owner)
    const first = beginPreviewGuestActivity(owner, guest, hold)
    const second = beginPreviewGuestActivity(owner, guest, hold)
    expect(guest.getBackgroundThrottling()).toBe(false)
    expect(owner.getBackgroundThrottling()).toBe(false)
    endPreviewGuestActivity(contents('window'), first)
    endPreviewGuestActivity(owner, first)
    endPreviewGuestActivity(owner, first)
    expect(guest.getBackgroundThrottling()).toBe(false)
    endPreviewGuestActivity(owner, second)
    expect(guest.getBackgroundThrottling()).toBe(true)
    expect(owner.getBackgroundThrottling()).toBe(true)
    expect(owner.listenerCount('destroyed')).toBe(0)
    expect(guest.listenerCount('did-navigate')).toBe(0)
    guest.emit('did-navigate', {}, 'https://idle.test', 200, 'OK')
    expect(guest.getBackgroundThrottling()).toBe(true)
    expect(owner.getBackgroundThrottling()).toBe(true)
  })

  it('rejects other owners, partitions, and untrusted guest senders before changing scheduling', () => {
    const { owner, hold } = ownerFixture()
    const guest = contents('webview', owner)
    expect(() => beginPreviewGuestActivity(contents('window'), guest, hold)).toThrow('belong')
    const unregistered = contents('webview', owner, {} as Session, { registerPreview: false })
    expect(() => beginPreviewGuestActivity(owner, unregistered, hold)).toThrow('belong')
    expect(() => beginPreviewGuestActivity(guest, guest, hold)).toThrow('belong')
    expect(() => beginPreviewGuestActivity(owner, owner, hold)).toThrow('belong')
    expect(guest.setBackgroundThrottling).not.toHaveBeenCalled()
    expect(owner.getBackgroundThrottling()).toBe(true)
  })

  // F1: a named profile's guest rides a SIBLING preview jar, not the default one. The activity gate
  // must accept it (the attach gate already admits the whole family), or saved-login fill / page read
  // fail with "does not belong to this window". Pre-fix the gate compared against the default jar only.
  it('admits a named-profile guest riding a sibling preview partition', () => {
    const { owner, hold } = ownerFixture()
    const siblingSession = previewSession()
    // The sibling jar is admitted by the attach gate exactly as a real named-profile webview would be.
    applyPreviewGuestAttachPrefs({}, previewPartitionForProfile('work'), '/preload.js', () => siblingSession)
    expect(isPreviewGuestSession(siblingSession)).toBe(true)

    const guest = contents('webview', owner, siblingSession, { registerPreview: false })
    const token = beginPreviewGuestActivity(owner, guest, hold)

    expect(guest.getBackgroundThrottling()).toBe(false)
    endPreviewGuestActivity(owner, token)
    expect(owner.getBackgroundThrottling()).toBe(true)
  })

  it.each(['guest', 'owner'])('keeps overlapping work awake during cancelled provisional %s navigation', targetKind => {
    const { owner, hold } = ownerFixture()
    const guest = contents('webview', owner)
    const first = beginPreviewGuestActivity(owner, guest, hold)
    const second = beginPreviewGuestActivity(owner, guest, hold)
    const target = targetKind === 'owner' ? owner : guest

    target.emit('did-start-navigation', {}, 'https://slow.test', false, true)
    expect(guest.getBackgroundThrottling()).toBe(false)
    target.emit('did-fail-provisional-load', {}, -3, 'ERR_ABORTED', 'https://slow.test', true)
    target.emit('did-navigate-in-page', {}, 'https://old.test#section', true)
    target.emit('did-frame-navigate', {}, 'https://child.test', 200, 'OK', false, 1, 2)
    endPreviewGuestActivity(owner, first)
    expect(guest.getBackgroundThrottling()).toBe(false)
    endPreviewGuestActivity(owner, second)
    expect(guest.getBackgroundThrottling()).toBe(true)
    expect(guest.setBackgroundThrottling.mock.calls).toEqual([[false], [true]])
  })

  it.each(['owner-navigation', 'guest-crash', 'owner-crash', 'owner-destroyed', 'guest-destroyed'])(
    'retires overlapping leases on %s and ignores stale releases',
    event => {
      const { owner, hold } = ownerFixture()
      const guest = contents('webview', owner)
      const first = beginPreviewGuestActivity(owner, guest, hold)
      const second = beginPreviewGuestActivity(owner, guest, hold)
      const target = event.startsWith('owner') ? owner : guest

      if (event.endsWith('navigation')) {
        target.emit('did-navigate', {}, 'https://new.test', 200, 'OK')
      } else if (event.endsWith('crash')) {
        target.emit('render-process-gone', {}, {})
      } else {
        target.destroy()
      }

      expect(owner.listenerCount('destroyed')).toBe(0)
      expect(guest.listenerCount('destroyed')).toBe(0)
      expect(guest.listenerCount('did-navigate')).toBe(0)

      if (!guest.isDestroyed()) {
        expect(guest.getBackgroundThrottling()).toBe(true)
      }

      const calls = guest.setBackgroundThrottling.mock.calls.length
      endPreviewGuestActivity(owner, first)
      endPreviewGuestActivity(owner, second)
      expect(guest.setBackgroundThrottling).toHaveBeenCalledTimes(calls)

      if (!owner.isDestroyed()) {
        expect(owner.getBackgroundThrottling()).toBe(true)
      }
    }
  )

  it('keeps queued work awake through navigation and dispatches only once the new document is loaded', async () => {
    const { owner, hold } = ownerFixture()
    const guest = contents('webview', owner)
    guest.isLoadingMainFrame.mockReturnValue(true)
    const token = beginPreviewGuestActivity(owner, guest, hold)
    const running = executePreviewGuestScript(owner, token, 'await a frame')
    guest.emit('did-navigate', {}, 'https://new.test', 200, 'OK')
    expect(guest.executeJavaScript).not.toHaveBeenCalled()
    expect(guest.getBackgroundThrottling()).toBe(false)
    expect(owner.getBackgroundThrottling()).toBe(false)
    guest.emit('did-stop-loading')
    await expect(running).resolves.toBe('answer')
    expect(guest.getBackgroundThrottling()).toBe(true)
    expect(owner.getBackgroundThrottling()).toBe(true)
  })

  it('retires an abandoned document promise without retiring work waiting for its replacement', async () => {
    const { owner, hold } = ownerFixture()
    const guest = contents('webview', owner)
    guest.executeJavaScript.mockReturnValueOnce(new Promise(() => {}))
    const old = executePreviewGuestScript(owner, beginPreviewGuestActivity(owner, guest, hold), 'old')
    const rejected = expect(old).rejects.toThrow('navigated')
    guest.isLoadingMainFrame.mockReturnValue(true)
    const next = executePreviewGuestScript(owner, beginPreviewGuestActivity(owner, guest, hold), 'new')
    guest.emit('did-navigate', {}, 'https://new.test', 200, 'OK')
    await rejected
    expect(guest.getBackgroundThrottling()).toBe(false)
    guest.emit('did-stop-loading')
    await expect(next).resolves.toBe('answer')
    expect(guest.getBackgroundThrottling()).toBe(true)
    expect(owner.getBackgroundThrottling()).toBe(true)
  })

  it('cancels loading work without dispatch and rejects foreign execution without releasing the owner', async () => {
    const { owner, hold } = ownerFixture()
    const guest = contents('webview', owner)
    guest.isLoadingMainFrame.mockReturnValue(true)
    const token = beginPreviewGuestActivity(owner, guest, hold)
    await expect(executePreviewGuestScript(contents('window'), token, 'foreign')).rejects.toThrow('belong')
    expect(owner.getBackgroundThrottling()).toBe(false)
    const running = executePreviewGuestScript(owner, token, 'cancelled')
    const rejected = expect(running).rejects.toThrow('ended')
    endPreviewGuestActivity(owner, token)
    await rejected
    guest.emit('did-stop-loading')
    expect(guest.executeJavaScript).not.toHaveBeenCalled()
    expect(owner.getBackgroundThrottling()).toBe(true)
  })
})
