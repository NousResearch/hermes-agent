/**
 * Installing a plugin on a computer without git, through the IPC handlers the app calls. The resolver
 * answers a bare `git` when it finds none (Windows, Linux), so these run with no git on PATH.
 */
import { execFileSync } from 'node:child_process'
import fs from 'node:fs'
import http from 'node:http'
import type https from 'node:https'
import type { AddressInfo } from 'node:net'
import os from 'node:os'
import path from 'node:path'
import { pathToFileURL } from 'node:url'

import { strToU8, zipSync } from 'fflate'
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

const electron = vi.hoisted(() => ({ handlers: new Map<string, (...args: unknown[]) => unknown>() }))
const web = vi.hoisted(() => ({ port: 0 }))

// GitHub and GitLab, answered by the server below.
vi.mock('node:https', async importOriginal => {
  const real = await importOriginal<{ default: typeof https }>()

  const get = (url: string, options: http.RequestOptions, onResponse: (response: http.IncomingMessage) => void) => {
    const { host, pathname } = new URL(url)

    return http.get(
      { ...options, headers: { ...options.headers, host }, host: '127.0.0.1', path: pathname, port: web.port },
      onResponse
    )
  }

  return { ...real, default: { ...real.default, get } }
})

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

let respond: () => Response
let asked: string[] = []

const serve = (answer: () => Response) => {
  respond = answer
  asked = []
}

/** Like GitLab, refuses a request marked as coming from a page's `fetch`. */
const host = http.createServer((request, response) => {
  asked.push(`https://${request.headers.host}${request.url}`)
  const answer = request.headers['sec-fetch-mode'] ? new Response(null, { status: 406 }) : respond()
  response.writeHead(answer.status, Object.fromEntries(answer.headers))
  response.flushHeaders()
  answer.arrayBuffer().then(
    body => response.end(Buffer.from(body)),
    () => response.destroy()
  )
})

beforeAll(async () => {
  await new Promise<void>(resolve => host.listen(0, '127.0.0.1', resolve))
  web.port = (host.address() as AddressInfo).port
})
afterAll(() => host.close())

const call = (channel: string, payload: Record<string, unknown>) =>
  electron.handlers.get(channel)!({}, { identifier: REPO, ...payload }) as Promise<Record<string, unknown>>

const probe = (ref?: string) => call('hermes:plugin:probe', { ref })
const install = () => call('hermes:plugin:installDesktop', { sha: SHA, catalogName: 'accent' })
const installed = (...rel: string[]) => path.join(home, 'desktop-plugins', 'accent', ...rel)

const register = (resolveGitBinary = async () => 'git', unpackGit?: () => Promise<boolean>) =>
  registerFsIpc({
    directoryExists: value => fs.existsSync(value),
    expandUserPath: value => value,
    hermesHome: home,
    isLaunchedProfile: () => false,
    readActiveDesktopProfile: () => null,
    resolveGitBinary,
    resolveRequestedPathForIpc: value => value,
    unpackGit
  })

beforeEach(() => {
  home = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-no-git-'))
  vi.stubEnv('PATH', home)
  register()
})

afterEach(() => {
  vi.unstubAllEnvs()
  fs.rmSync(home, { recursive: true, force: true })
})

describe('installing a plugin on a computer without git', () => {
  it('reads and installs only the pinned plugin folder', async () => {
    serve(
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
    expect(asked).toEqual([`https://codeload.github.com/octo/mono/zip/${SHA}`])
    expect(await install()).toMatchObject({ ok: true, pluginName: 'accent' })
    expect(fs.readFileSync(installed('plugin.js'), 'utf8')).toContain('accent')
    expect(fs.existsSync(installed(PACKAGE_MARKER))).toBe(false)
    expect(fs.existsSync(path.join(home, 'desktop-plugins', 'other'))).toBe(false)
    expect(JSON.parse(fs.readFileSync(installed(INSTALL_ORIGIN), 'utf8'))).toMatchObject({ sha: SHA })
  })

  it('marks the page of a package as following the agent it is installed for', async () => {
    const follower = JSON.stringify(['spark', 'default'])
    serve(
      () =>
        new Response(
          archive({
            'accent/plugin.yaml': 'name: accent\nversion: 1.0.0\n',
            'accent/__init__.py': 'def register(ctx): pass\n',
            'accent/desktop/plugin.js': 'export default { id: "accent" }'
          })
        )
    )

    expect(await call('hermes:plugin:installDesktop', { sha: SHA, follower })).toMatchObject({ ok: true })
    expect(JSON.parse(fs.readFileSync(installed(PACKAGE_MARKER), 'utf8'))).toMatchObject({
      follows: follower,
      package: 'accent',
      sha: SHA
    })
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
    serve(() => new Response('', { status: 404 }))
    expect(await probe()).toMatchObject({ ok: false, unavailable: true, error: 'git is not available' })
    expect(asked).toEqual([])
    expect(await probe(SHA)).toMatchObject({ ok: false, unavailable: true })
    expect(await install()).toMatchObject({ ok: false, sourceMoved: true })

    // Nobody but the host asked for may answer.
    serve(() => new Response(null, { headers: { location: 'https://github.com/elsewhere' }, status: 302 }))
    expect(await probe(SHA)).toMatchObject({ ok: false, unavailable: true })
    expect(asked).toHaveLength(1)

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

  it('unpacks the Git a build carries only for a source that needs it', async () => {
    vi.unstubAllEnvs()
    const real = (process.env.PATH ?? '')
      .split(path.delimiter)
      .map(dir => path.join(dir, process.platform === 'win32' ? 'git.exe' : 'git'))
      .find(file => fs.existsSync(file))!
    const repo = path.join(home, 'private')
    fs.mkdirSync(repo)
    fs.writeFileSync(path.join(repo, 'plugin.js'), 'export default {}')
    const git = (...args: string[]) =>
      execFileSync(real, ['-c', 'user.name=t', '-c', 'user.email=t@example.test', ...args], { cwd: repo })
    git('init', '-q')
    git('add', '.')
    git('commit', '-qm', 'plugin')

    let current = 'git'
    const unpackGit = vi.fn(async () => Boolean((current = real)))
    vi.stubEnv('PATH', home)
    register(async () => current, unpackGit)
    serve(() => new Response(archive({ 'accent/desktop/plugin.js': 'x' })))
    expect(await probe(SHA)).toMatchObject({ ok: true })
    expect(unpackGit).not.toHaveBeenCalled()
    const own = await call('hermes:plugin:probe', { identifier: pathToFileURL(repo).href })
    expect(own).toMatchObject({ desktop: true, ok: true })
    expect(unpackGit).toHaveBeenCalledOnce()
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
