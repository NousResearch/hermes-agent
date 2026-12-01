import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

import { describe, expect, it, vi } from 'vitest'

import { readClipboardFilePaths } from './clipboard-files'

describe('native clipboard paths (#118181)', () => {
  it('preserves Windows paths and directory flags across PowerShell JSON', async () => {
    const entries = [{ Path: 'C:\\??\\a b.pdf', IsDirectory: false }, { Path: 'C:\\folder', IsDirectory: true }]
    const exec = vi.fn().mockResolvedValue({ stdout: JSON.stringify(entries) })
    const result = await readClipboardFilePaths({ platform: 'win32', exec })
    expect(result).toEqual({ status: 'files', files: entries.map(item => ({ path: item.Path, isDirectory: item.IsDirectory })) })
    expect(exec.mock.calls[0][1]).toContain('-STA')
    expect(exec.mock.calls[0][2]).toMatchObject({ windowsHide: true, timeout: 8000 })
  })

  it('reads AppleScript file paths and skips the trailing newline', async () => {
    const isDirectory = async (path: string) => path.endsWith('folder')

    const result = await readClipboardFilePaths({
      platform: 'darwin',
      isDirectory,
      exec: async () => ({ stdout: '/tmp/a b.pdf\n/tmp/folder\n' })
    })

    expect(result.status).toBe('files')
    expect(result.files).toEqual([
      { path: '/tmp/a b.pdf', isDirectory: false },
      { path: '/tmp/folder', isDirectory: true }
    ])
  })

  it('decodes Linux file URIs and skips malformed and non-file entries', async () => {
    const filePath = resolve('a b.pdf')
    const folderPath = resolve('folder')

    const uriList = [
      '# comment',
      'https://example.com',
      pathToFileURL(filePath).href,
      'file:///tmp/%ZZ',
      pathToFileURL(folderPath).href,
      ''
    ].join('\r\n')

    const isDirectory = async (path: string) => path.endsWith('folder')

    const result = await readClipboardFilePaths({
      platform: 'linux',
      isDirectory,
      clipboard: {
        read: async () => [{ types: ['text/uri-list'], getType: async () => new Blob([uriList]) }]
      }
    })

    expect(result).toEqual({
      status: 'files',
      files: [{ path: filePath, isDirectory: false }, { path: folderPath, isDirectory: true }]
    })
  })

  it('reports a rejected Linux clipboard read as failed', async () => {
    const result = await readClipboardFilePaths({
      platform: 'linux',
      clipboard: { read: async () => { throw new Error('clipboard busy') } }
    })

    expect(result).toEqual({ status: 'failed', files: [] })
  })

  it('reports an empty Linux file list when the clipboard has no URI list', async () => {
    const result = await readClipboardFilePaths({
      platform: 'linux',
      clipboard: {
        read: async () => [{ types: ['text/plain'], getType: async () => new Blob(['plain text']) }]
      }
    })

    expect(result).toEqual({ status: 'empty', files: [] })
  })

  it('distinguishes empty, unsupported, and failed reads', async () => {
    expect((await readClipboardFilePaths({ platform: 'win32', exec: async () => ({ stdout: '' }) })).status).toBe('empty')
    expect((await readClipboardFilePaths({ platform: 'win32', exec: async () => ({ stdout: 'broken' }) })).status).toBe('failed')

    const exec = async () => { throw new Error('clipboard busy') }
    expect((await readClipboardFilePaths({ platform: 'win32', exec })).status).toBe('failed')
    expect((await readClipboardFilePaths({ platform: 'darwin', exec })).status).toBe('unsupported')
    expect((await readClipboardFilePaths({ platform: 'other' })).status).toBe('unsupported')
  })
})