import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import type { Cookie, CookiesSetDetails, Session } from 'electron'
import { afterEach, describe, expect, it, vi } from 'vitest'

vi.mock('electron', () => ({ ipcMain: { handle: vi.fn() }, session: { fromPartition: vi.fn() } }))

import { type ExportVerdict, PreviewSigninsRecord, registerPreviewSigninsIpc, syncPreviewSignins } from './preview-signins'
import { PreviewSiteExclusions } from './preview-site-data'

// A per-profile jar: cookies keyed by (domain, path, name), and origin storage keyed by origin, so a
// clear can be checked for what it removed AND what it left (another site, another profile).
function fakeJar() {
  const cookies = new Map<string, CookiesSetDetails>()
  const storage = new Set<string>()
  const domainOf = (d: CookiesSetDetails) => d.domain ?? new URL(d.url).hostname
  const key = (domain: string, p: string, name: string) => `${domain.replace(/^\./, '')}${p}|${name}`

  const session = {
    cookies: {
      set: vi.fn(async (d: CookiesSetDetails) => void cookies.set(key(domainOf(d), d.path ?? '/', d.name ?? ''), d)),
      remove: vi.fn(async (url: string, name: string) => {
        const u = new URL(url)

        for (const [k, d] of cookies) {
          if ((d.name ?? '') === name && domainOf(d).replace(/^\./, '') === u.hostname && (d.path ?? '/') === u.pathname) {
            cookies.delete(k)
          }
        }
      }),
      get: vi.fn(async () =>
        [...cookies.values()].map(
          d => ({ name: d.name, value: d.value, domain: domainOf(d), path: d.path ?? '/', secure: Boolean(d.secure) }) as unknown as Cookie
        )
      )
    },
    clearStorageData: vi.fn(async ({ origin }: { origin: string }) => void storage.delete(origin))
  } as unknown as Session

  return { cookies, session, storage }
}

const dirs: string[] = []

afterEach(() => {
  for (const dir of dirs.splice(0)) {
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

function rig(verdict: ExportVerdict) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'preview-site-data-'))
  dirs.push(dir)
  const jars = new Map<string, ReturnType<typeof fakeJar>>()

  const jarFor = (profile: string) => {
    const k = profile.trim() || 'default'

    if (!jars.has(k)) {
      jars.set(k, fakeJar())
    }

    return jars.get(k)!
  }

  const handlers = new Map<string, (event: unknown, payload: unknown) => Promise<unknown>>()

  const deps = {
    session: (profile: string) => jarFor(profile).session,
    store: new PreviewSigninsRecord(path.join(dir, 'preview-signins.json')),
    exclusions: new PreviewSiteExclusions(path.join(dir, 'preview-signins-excluded.json')),
    resolveRoute: vi.fn(async (_s: unknown, profile: null | string) => ({ profile: profile || 'default', local: true })),
    exportSignins: vi.fn(async () => verdict),
    log: vi.fn()
  }

  registerPreviewSigninsIpc({ handle: (channel: string, fn: never) => void handlers.set(channel, fn) } as never, deps)
  const invoke = (channel: string, payload: unknown) => handlers.get(channel)!({ sender: {} }, payload)

  return { deps, invoke, jarFor }
}

const sender = {} as Electron.WebContents
const MAIL = { name: 'sid', value: 'mail-secret', domain: '.mail.test', path: '/', secure: true }
const DOCS = { name: 'sid', value: 'docs-secret', domain: 'docs.test', path: '/', secure: true }

describe('per-site data in the in-app browser', () => {
  it('clears one site in one profile and leaves another site and another profile signed in', async () => {
    const { deps, invoke, jarFor } = rig({ status: 'ok', cookies: [MAIL, DOCS] })
    await syncPreviewSignins(deps, sender, { connectionId: null, enabled: true, profile: 'work' })
    await syncPreviewSignins(deps, sender, { connectionId: null, enabled: true, profile: 'home' })
    // A sign-in the user made by hand inside the Browser tab, on the same site.
    await jarFor('work').session.cookies.set({ url: 'https://inbox.mail.test/', name: 'manual', value: 'typed' })
    jarFor('work').storage.add('https://inbox.mail.test:8443')

    const before = await invoke('hermes:preview-site-data:inspect', { profile: 'work', url: 'https://inbox.mail.test:8443/u/0' })
    expect(before).toEqual({ host: 'inbox.mail.test', cookies: 2, imported: 1, excluded: false })

    const result = await invoke('hermes:preview-site-data:clear', { profile: 'work', url: 'https://inbox.mail.test:8443/u/0' })
    expect(result).toEqual({ host: 'inbox.mail.test', cleared: 2, excluded: false })

    const work = [...jarFor('work').cookies.values()].map(c => c.value)
    expect(work).toEqual(['docs-secret'])
    expect(jarFor('work').storage.has('https://inbox.mail.test:8443')).toBe(false)
    expect([...jarFor('home').cookies.values()].map(c => c.value).sort()).toEqual(['docs-secret', 'mail-secret'])
    // The cleared cookies are no longer claimed, so a later consent-off has nothing of that site to remove.
    expect(JSON.stringify(deps.store.read().work)).not.toContain('mail.test')
  })

  it('a re-import restores a cleared site unless it was kept out, and only with consent on', async () => {
    const { deps, invoke, jarFor } = rig({ status: 'ok', cookies: [MAIL, DOCS] })
    await syncPreviewSignins(deps, sender, { connectionId: null, enabled: true, profile: 'work' })

    await invoke('hermes:preview-site-data:clear', { profile: 'work', url: 'https://mail.test/' })
    await syncPreviewSignins(deps, sender, { connectionId: null, enabled: true, profile: 'work' })
    expect([...jarFor('work').cookies.values()].map(c => c.value).sort()).toEqual(['docs-secret', 'mail-secret'])

    await invoke('hermes:preview-site-data:clear', { exclude: true, profile: 'work', url: 'https://mail.test/' })
    const reimport = await syncPreviewSignins(deps, sender, { connectionId: null, enabled: true, profile: 'work' })
    expect(reimport).toMatchObject({ status: 'imported', imported: 1, skipped: 1 })
    expect([...jarFor('work').cookies.values()].map(c => c.value)).toEqual(['docs-secret'])
    expect(await invoke('hermes:preview-site-data:inspect', { profile: 'work', url: 'https://mail.test/' })).toMatchObject({ excluded: true })

    // Consent off: the backend reports disabled, nothing is imported and the imported site is removed.
    deps.exportSignins.mockResolvedValueOnce({ status: 'disabled' })
    const off = await syncPreviewSignins(deps, sender, { connectionId: null, enabled: true, profile: 'work' })
    expect(off).toMatchObject({ status: 'disabled', imported: 0 })
    expect(jarFor('work').cookies.size).toBe(0)
  })
})
