import { createHash } from 'node:crypto'
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { gzipSync } from 'node:zlib'

import { zipSync } from 'fflate'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { LightRipgrep, ripgrepPin } from './light-ripgrep'

const payload = Buffer.from('test member, never executed')
const release = 'ripgrep-1.0.0-aarch64-unknown-linux-musl'
function archive(name = 'rg') {
  const header = Buffer.alloc(512)
  header.write(`${release}/${name}`)
  header.write(payload.length.toString(8).padStart(11, '0'), 124)
  header.write('0', 156)
  return gzipSync(Buffer.concat([header, payload, Buffer.alloc(1536 - payload.length)]))
}
const bytes = archive()
const pin = {
  url: `https://github.com/BurntSushi/ripgrep/releases/download/1.0.0/${release}.tar.gz`,
  version: '1.0.0',
  sha256: createHash('sha256').update(bytes).digest('hex')
}
const request = vi.fn<typeof fetch>()
let dir: string
beforeEach(() => {
  dir = mkdtempSync(path.join(tmpdir(), 'light-rg-'))
  vi.stubGlobal('fetch', request)
})
afterEach(() => {
  vi.unstubAllGlobals()
  request.mockReset()
  rmSync(dir, { recursive: true, force: true })
})

it('uses the current PM release for supported targets and declines Windows ARM64 without its PM runtime DLL', () => {
  expect(ripgrepPin('linux-x64')).toMatchObject({
    sha256: expect.stringMatching(/^[0-9a-f]{64}$/),
    url: expect.stringMatching(/linux-musl\.tar\.gz$/)
  })
  expect(ripgrepPin('win32-arm64')).toBeUndefined()
  expect(ripgrepPin('other')).toBeUndefined()
})

it('waits for an explicit request, checks the pinned digest, retries, reopens offline, and removes only its own files', async () => {
  const keep = path.join(dir, 'unrelated')
  writeFileSync(keep, 'still here')
  const tool = new LightRipgrep(dir, pin)
  expect((await tool.act('state')).status).toBe('missing')
  expect(tool.executable()).toBeNull()
  expect(request).not.toHaveBeenCalled()
  request
    .mockResolvedValueOnce(new Response(Buffer.concat([bytes, Buffer.alloc(1)])))
    .mockResolvedValueOnce(new Response(bytes))
  expect((await tool.act('install')).status).toBe('failed')
  expect(tool.executable()).toBeNull()
  expect(readdirSync(dir)).toEqual(['unrelated'])
  expect((await tool.act('install')).status).toBe('installed')
  expect(readFileSync(tool.executable()!)).toEqual(payload)
  expect(request).toHaveBeenCalledWith(pin.url, expect.objectContaining({ signal: expect.any(AbortSignal) }))
  const reopened = new LightRipgrep(dir, pin)
  expect((await reopened.act('state')).status).toBe('installed')
  expect(reopened.executable()).toEqual(tool.executable())
  expect(request).toHaveBeenCalledTimes(2)
  expect((await reopened.act('remove')).status).toBe('missing')
  expect(reopened.executable()).toBeNull()
  expect(readdirSync(dir)).toEqual(['unrelated'])
})

it('cancels a single in-flight download, leaving no usable binary or staging files', async () => {
  const tool = new LightRipgrep(dir, pin)
  const started = Promise.withResolvers<AbortSignal>()
  request.mockImplementationOnce(async (_url, init) => {
    const signal = init!.signal!
    started.resolve(signal)
    return new Promise((_resolve, reject) => signal.addEventListener('abort', () => reject(signal.reason)))
  })
  const pending = tool.act('install')
  const signal = await started.promise
  expect((await tool.act('install')).status).toBe('installing')
  expect(tool.executable()).toBeNull()
  expect((await tool.act('cancel')).status).toBe('cancelled')
  expect(signal.aborted).toBe(true)
  expect((await pending).status).toBe('cancelled')
  expect(readdirSync(dir)).toEqual([])
  expect(request).toHaveBeenCalledTimes(1)
})

it('disables a replaced executable immediately and after restart without silently repairing it', async () => {
  const tool = new LightRipgrep(dir, pin)
  request.mockResolvedValueOnce(new Response(bytes))
  await tool.act('install')
  const file = tool.executable()!
  rmSync(file)
  writeFileSync(file, 'changed', { mode: 0o700 })
  expect(tool.executable()).toBeNull()
  const reopened = new LightRipgrep(dir, pin)
  expect((await reopened.act('state')).status).toBe('invalid')
  expect(reopened.executable()).toBeNull()
  expect(request).toHaveBeenCalledTimes(1)
  await reopened.act('remove')
  expect(readdirSync(dir)).toEqual([])
})

it('lets the user discard an interrupted install without contacting GitHub', async () => {
  const stage = path.join(dir, 'light-ripgrep.partial')
  mkdirSync(stage)
  writeFileSync(path.join(stage, 'archive'), bytes)
  const tool = new LightRipgrep(dir, pin)
  expect((await tool.act('state')).status).toBe('invalid')
  expect(tool.executable()).toBeNull()
  expect((await tool.act('remove')).status).toBe('missing')
  expect(readdirSync(dir)).toEqual([])
  expect(request).not.toHaveBeenCalled()
})

it('selects only the pinned Windows x64 zip member', async () => {
  const zip = zipSync({ 'ripgrep-win/rg.exe': payload, 'other.exe': Buffer.from('discard') })
  const tool = new LightRipgrep(dir, {
    ...pin,
    url: 'https://github.com/BurntSushi/ripgrep/releases/download/1.0.0/ripgrep-win.zip',
    sha256: createHash('sha256').update(zip).digest('hex')
  })
  request.mockResolvedValueOnce(new Response(Buffer.from(zip)))
  expect((await tool.act('install')).status).toBe('installed')
  expect(readFileSync(tool.executable()!)).toEqual(payload)
  expect(readdirSync(path.dirname(tool.executable()!))).not.toContain('other.exe')
})
