import fs from 'node:fs'

import { expect, test, vi } from 'vitest'

import { readFileDataUrlForIpc, resolvePreviewFilePath, resolveReadableFileForIpc } from './hardening'

// Exercise Windows resolution without accessing a share on any test host.
vi.mock('node:path', async importOriginal => {
  const { win32 } = await importOriginal<{ win32: unknown }>()

  return { default: win32 }
})

const share = String.raw`\\nas\share`

test('automatic preview checks skip shares on initial resolution and retries, but clicks still probe', async () => {
  const stat = vi.spyOn(fs.promises, 'stat').mockRejectedValue(new Error('missing'))

  try {
    const local = String.raw`C:\work`

    const probe = (raw: string, base: string, automatic = true) =>
      resolvePreviewFilePath(raw, raw, base, share, local, automatic)

    await expect(probe('notes.txt', share)).rejects.toThrow(/network share/i)
    expect(stat).not.toHaveBeenCalled()
    await probe('notes.txt', local)
    expect(stat).toHaveBeenCalledWith(`${local}\\notes.txt`)
    expect(stat.mock.calls.every(([name]) => String(name).startsWith(local))).toBe(true)
    stat.mockClear()
    await probe('notes.txt', share, false)
    expect(stat).toHaveBeenCalledWith(`${share}\\notes.txt`)
    stat.mockClear()
    await probe('notes.txt', String.raw`\\wsl.localhost\Ubuntu`)
    expect(stat).toHaveBeenCalledWith(String.raw`\\wsl.localhost\Ubuntu\notes.txt`)
  } finally {
    stat.mockRestore()
  }
})

// Windows takes about 21 s to give up on a share that is gone.
test('a path that answers late holds neither the main thread nor asks twice', async () => {
  const statSync = vi.spyOn(fs, 'statSync')
  let answer = () => {}

  const stat = vi
    .spyOn(fs.promises, 'stat')
    .mockImplementation(() => new Promise((_resolve, reject) => (answer = () => reject(new Error('missing')))))

  try {
    const file = String.raw`\\wsl.localhost\Ubuntu\tmp\report.html`
    const resolving = resolvePreviewFilePath(file, file, 'C:\\', 'C:\\Users\\me', 'C:\\hermes', true)

    // The caller gets control back while the path is still silent.
    await new Promise(resolve => setImmediate(resolve))
    expect(stat).toHaveBeenCalledTimes(1)
    answer()
    expect(await resolving).toEqual({ kind: null, path: file })
    expect(stat).toHaveBeenCalledTimes(1)
    expect(statSync).not.toHaveBeenCalled()
  } finally {
    stat.mockRestore()
    statSync.mockRestore()
  }
})

test('automatic thumbnail and stream reads stop before stat, including relative paths on a share', async () => {
  const stat = vi.fn().mockRejectedValue(Object.assign(new Error('missing'), { code: 'ENOENT' }))
  const options = { automatic: true, baseDir: share, fs: { promises: { stat } } as unknown as typeof fs }

  await expect(readFileDataUrlForIpc('chart.png', { ...options, mimeType: 'image/png' })).rejects.toMatchObject({
    code: 'EACCES'
  })
  await expect(resolveReadableFileForIpc(`${share}\\clip.mp4`, options)).rejects.toMatchObject({ code: 'EACCES' })
  expect(stat).not.toHaveBeenCalled()

  await expect(resolveReadableFileForIpc('chart.png', { ...options, automatic: false })).rejects.toMatchObject({
    code: 'ENOENT'
  })
  expect(stat).toHaveBeenCalledWith(`${share}\\chart.png`)
})
