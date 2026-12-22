/**
 * Installing a plugin on a computer without git, through the IPC handlers the app calls. The resolver
 * answers a bare `git` when it finds none (Windows, Linux), so these run with no git on PATH.
 */
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { strToU8, zipSync } from 'fflate'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const electron = vi.hoisted(() => ({ handlers: new Map<string, (...args: unknown[]) => unknown>() }))

vi.mock('electron', () => ({
  app: { getPath: () => os.tmpdir() },
  BrowserWindow: { fromWebContents: () => null, getAllWindows: () => [] },
  dialog: {},
  ipcMain: {
    handle: (channel: string, handler: (...args: unknown[]) => unknown) => electron.handlers.set(channel, handler)
  },
  shell: {}
}))

import { resolvePluginArchiveUrl } from './desktop-plugin-archive'
import { INSTALL_ORIGIN, PACKAGE_MARKER } from './desktop-plugins-root'
import { registerFsIpc } from './fs-ipc'

const SHA = 'a'.repeat(40)
const REPO = 'https://github.com/octo/mono#accent'
let home = ''

/** A zip as `git archive` writes it: one top folder, the commit as the archive comment. */
function archive(files: Record<string, string>, sha = SHA): Uint8Array<ArrayBuffer> {
  const zip = Buffer.from(
    zipSync(Object.fromEntries(Object.entries(files).map(([name, text]) => [`mono-${SHA}/${name}`, strToU8(text)])))
  )
  zip.writeUInt16LE(sha.length, zip.length - 2)

  return new Uint8Array(Buffer.concat([zip, Buffer.from(sha)]))
}

const serve = (respond: () => Promise<Response> | Response) => {
  const fetch = vi.fn(async (_url: string, _init?: RequestInit) => respond())
  vi.stubGlobal('fetch', fetch)

  return fetch
}

const call = (channel: string, payload: Record<string, unknown>) =>
  electron.handlers.get(channel)!({}, { identifier: REPO, ...payload }) as Promise<Record<string, unknown>>

const probe = (ref?: string) => call('hermes:plugin:probe', { ref })
const install = () => call('hermes:plugin:installDesktop', { sha: SHA, catalogName: 'accent' })
const installed = (...rel: string[]) => path.join(home, 'desktop-plugins', 'accent', ...rel)

beforeEach(() => {
  home = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-no-git-'))
  vi.stubEnv('PATH', home)
  registerFsIpc({
    directoryExists: value => fs.existsSync(value),
    expandUserPath: value => value,
    hermesHome: home,
    isLaunchedProfile: () => false,
    readActiveDesktopProfile: () => null,
    resolveGitBinary: () => 'git',
    resolveRequestedPathForIpc: value => value
  })
})

afterEach(() => {
  vi.unstubAllGlobals()
  vi.unstubAllEnvs()
  fs.rmSync(home, { recursive: true, force: true })
})

describe('installing a plugin on a computer without git', () => {
  it('reads and installs only the pinned plugin folder', async () => {
    const fetch = serve(
      () =>
        new Response(
          archive({
            'other/..\\escape.js': 'not part of this plugin',
            'accent/desktop/plugin.js': 'export default { id: "accent" }',
            [`accent/desktop/${PACKAGE_MARKER}`]: '{"package":"forged"}'
          })
        )
    )

    expect(await probe(SHA)).toMatchObject({ ok: true, agent: false, desktop: true, sha: SHA })
    expect(fetch).toHaveBeenCalledWith(
      `https://codeload.github.com/octo/mono/zip/${SHA}`,
      expect.objectContaining({ credentials: 'omit', redirect: 'error' })
    )
    expect(await install()).toMatchObject({ ok: true, pluginName: 'accent' })
    expect(fs.readFileSync(installed('plugin.js'), 'utf8')).toContain('accent')
    expect(fs.existsSync(installed(PACKAGE_MARKER))).toBe(false)
    expect(fs.existsSync(path.join(home, 'desktop-plugins', 'other'))).toBe(false)
    expect(JSON.parse(fs.readFileSync(installed(INSTALL_ORIGIN), 'utf8'))).toMatchObject({ sha: SHA })
  })

  it.each([
    ['another commit', () => archive({ 'accent/desktop/plugin.js': 'x' }, 'b'.repeat(40)), /not the commit/],
    ['a path out of the folder', () => archive({ 'accent/../../evil.js': 'x' }), /unsafe path/],
    ['a Windows path', () => archive({ 'accent/desktop/..\\..\\evil.js': 'x' }), /unsafe path/],
    ['a page instead of a zip', () => new Uint8Array(Buffer.from(`<html>${SHA}`)), /./]
  ])('refuses %s and installs nothing', async (_name, body, error) => {
    serve(() => new Response(body()))

    // Refused, not unreadable: the gateway is never asked for a second opinion.
    expect(await probe(SHA)).not.toHaveProperty('unavailable')
    expect(await install()).toMatchObject({ ok: false, error: expect.stringMatching(error) })
    expect(fs.existsSync(installed())).toBe(false)
  })

  it('lets the gateway read what this computer cannot', async () => {
    const fetch = serve(() => new Response('', { status: 404 }))
    expect(await probe()).toMatchObject({ ok: false, unavailable: true, error: 'git is not available' })
    expect(fetch).not.toHaveBeenCalled()
    expect(await probe(SHA)).toMatchObject({ ok: false, unavailable: true })
    expect(await install()).toMatchObject({ ok: false, sourceMoved: true })

    const files = Object.fromEntries(Array.from({ length: 5_001 }, (_, i) => [`accent/${i}`, '']))
    serve(() => new Response(archive(files)))
    expect(await probe(SHA)).toMatchObject({ ok: false, unavailable: true })
    expect(await install()).toMatchObject({ ok: false, error: expect.stringMatching(/too large/) })

    // A name this disk cannot hold may still be fine on the gateway's.
    serve(() => new Response(archive({ [`accent/${'n'.repeat(300)}`]: 'x' })))
    expect(await probe(SHA)).toMatchObject({ ok: false, unavailable: true })
    expect(await install()).toMatchObject({ ok: false, error: expect.stringMatching(/could not unpack/i) })

    const temp = vi.spyOn(os, 'tmpdir').mockReturnValue(path.join(home, 'missing'))
    serve(() => new Response(archive({ 'accent/plugin.yaml': 'name: accent' })))
    expect(await probe(SHA)).toMatchObject({ ok: false, unavailable: true })
    temp.mockRestore()

    // The connection drops after the headers arrived.
    serve(
      () =>
        new Response(
          new ReadableStream({
            pull: stream => stream.error(new Error('reset'))
          })
        )
    )
    expect(await probe(SHA)).toMatchObject({ ok: false, unavailable: true })
  })
})

describe('resolvePluginArchiveUrl', () => {
  it.each([
    ['https://github.com/octo/mono.git', `https://codeload.github.com/octo/mono/zip/${SHA}`],
    ['https://gitlab.com/a/b/mono', `https://gitlab.com/a/b/mono/-/archive/${SHA}/mono-${SHA}.zip`],
    ['http://github.com/octo/mono', null],
    ['https://github.com:8443/octo/mono', null],
    ['https://user:secret@github.com/octo/mono', null],
    ['https://github.com/octo/mono/extra', null],
    ['https://github.com/octo/%2e%2e', null],
    ['https://example.com/octo/mono', null],
    ['git@github.com:octo/mono.git', null]
  ])('%s', (url, expected) => {
    expect(resolvePluginArchiveUrl(url, SHA)).toBe(expected)
    expect(resolvePluginArchiveUrl(url, 'main')).toBeNull()
  })
})
