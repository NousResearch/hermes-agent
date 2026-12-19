import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { pathToFileURL } from 'node:url'

import { test } from 'vitest'

import { readDirForIpc } from './fs-read-dir'

function mkTmpDir() {
  return fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-fs-read-dir-'))
}

function fakeDirent(name, flags: any = {}) {
  return {
    name,
    isDirectory: () => Boolean(flags.directory),
    isFile: () => Boolean(flags.file),
    isSymbolicLink: () => Boolean(flags.symlink)
  }
}

test('readDirForIpc hides noisy directories and files from the project tree', async () => {
  const root = mkTmpDir()

  try {
    fs.mkdirSync(path.join(root, 'node_modules'))
    fs.mkdirSync(path.join(root, 'src'))
    fs.writeFileSync(path.join(root, 'target'), 'hidden file')
    fs.writeFileSync(path.join(root, 'README.md'), 'visible file')

    const result = await readDirForIpc(root)

    assert.equal(result.error, undefined)
    assert.deepEqual(
      result.entries.map(entry => entry.name),
      ['src', 'README.md']
    )
  } finally {
    fs.rmSync(root, { recursive: true, force: true })
  }
})

test('readDirForIpc filters a hidden basename whether it is a file or directory', async () => {
  const dirRoot = mkTmpDir()
  const fileRoot = mkTmpDir()

  try {
    fs.mkdirSync(path.join(dirRoot, 'node_modules'))
    fs.writeFileSync(path.join(dirRoot, 'visible.txt'), 'visible')
    fs.writeFileSync(path.join(fileRoot, 'node_modules'), 'hidden file')
    fs.writeFileSync(path.join(fileRoot, 'visible.txt'), 'visible')

    assert.deepEqual(
      (await readDirForIpc(dirRoot)).entries.map(entry => entry.name),
      ['visible.txt']
    )
    assert.deepEqual(
      (await readDirForIpc(fileRoot)).entries.map(entry => entry.name),
      ['visible.txt']
    )
  } finally {
    fs.rmSync(dirRoot, { recursive: true, force: true })
    fs.rmSync(fileRoot, { recursive: true, force: true })
  }
})

test('readDirForIpc returns directories before files and sorts by name within groups', async () => {
  const root = mkTmpDir()

  try {
    fs.writeFileSync(path.join(root, 'z.txt'), 'z')
    fs.mkdirSync(path.join(root, 'src'))
    fs.writeFileSync(path.join(root, 'a.txt'), 'a')
    fs.mkdirSync(path.join(root, 'lib'))

    const result = await readDirForIpc(root)

    assert.equal(result.error, undefined)
    assert.deepEqual(
      result.entries.map(entry => entry.name),
      ['lib', 'src', 'a.txt', 'z.txt']
    )
  } finally {
    fs.rmSync(root, { recursive: true, force: true })
  }
})

test('readDirForIpc attaches mtimeMs and size so the Files panel can sort by date', async () => {
  const root = mkTmpDir()

  try {
    const older = path.join(root, 'older.txt')
    const newer = path.join(root, 'newer.txt')
    fs.writeFileSync(older, 'old')
    // Ensure distinct mtimes on filesystems with coarse resolution.
    const past = new Date(Date.now() - 60_000)
    fs.utimesSync(older, past, past)
    fs.writeFileSync(newer, 'brand-new-content')

    const result = await readDirForIpc(root)

    assert.equal(result.error, undefined)
    const olderEntry = result.entries.find(entry => entry.name === 'older.txt')
    const newerEntry = result.entries.find(entry => entry.name === 'newer.txt')
    assert.ok(olderEntry)
    assert.ok(newerEntry)
    assert.equal(typeof olderEntry.mtimeMs, 'number')
    assert.equal(typeof newerEntry.mtimeMs, 'number')
    assert.ok(newerEntry.mtimeMs > olderEntry.mtimeMs)
    assert.equal(typeof newerEntry.size, 'number')
    assert.ok(newerEntry.size > olderEntry.size)
  } finally {
    fs.rmSync(root, { recursive: true, force: true })
  }
})

test('readDirForIpc accepts file URLs for directories', async () => {
  const root = mkTmpDir()

  try {
    fs.mkdirSync(path.join(root, 'src'))
    fs.writeFileSync(path.join(root, 'README.md'), 'visible file')

    const result = await readDirForIpc(pathToFileURL(root).toString())

    assert.equal(result.error, undefined)
    assert.deepEqual(
      result.entries.map(entry => entry.name),
      ['src', 'README.md']
    )
  } finally {
    fs.rmSync(root, { recursive: true, force: true })
  }
})

test('readDirForIpc returns invalid-path for blank or non-string input', async () => {
  let readdirCalls = 0

  const fsImpl = {
    promises: {
      readdir: async () => {
        readdirCalls += 1

        return []
      }
    }
  }

  assert.deepEqual(await readDirForIpc('', { fs: fsImpl }), { entries: [], error: 'invalid-path' })
  assert.deepEqual(await readDirForIpc('   ', { fs: fsImpl }), { entries: [], error: 'invalid-path' })
  assert.deepEqual(await readDirForIpc(null, { fs: fsImpl }), { entries: [], error: 'invalid-path' })
  assert.equal(readdirCalls, 0)
})

test('readDirForIpc rejects Windows device paths before readdir', async () => {
  let readdirCalls = 0

  const fsImpl = {
    promises: {
      readdir: async () => {
        readdirCalls += 1

        return []
      }
    }
  }

  assert.deepEqual(await readDirForIpc('\\\\?\\C:\\secret', { fs: fsImpl }), {
    entries: [],
    error: 'device-path'
  })
  assert.equal(readdirCalls, 0)
})

test('readDirForIpc returns filesystem error codes instead of throwing', async () => {
  const root = mkTmpDir()

  try {
    const result = await readDirForIpc(path.join(root, 'missing'))

    assert.deepEqual(result, { entries: [], error: 'ENOENT' })
  } finally {
    fs.rmSync(root, { recursive: true, force: true })
  }
})

test('readDirForIpc marks a symlink to a directory as a directory', async t => {
  const root = mkTmpDir()

  try {
    fs.mkdirSync(path.join(root, 'actual-dir'))

    try {
      fs.symlinkSync(path.join(root, 'actual-dir'), path.join(root, 'linked-dir'), 'dir')
    } catch (error) {
      const code = error instanceof Object && 'code' in error ? error.code : undefined
      if (code === 'EPERM' || code === 'EACCES') {
        t.skip(`symlink creation is not permitted on this platform (${String(code)})`)

        return
      }

      throw error
    }

    const result = await readDirForIpc(root)
    const linked = result.entries.find(entry => entry.name === 'linked-dir')

    assert.equal(result.error, undefined)
    assert.equal(linked?.isDirectory, true)
  } finally {
    fs.rmSync(root, { recursive: true, force: true })
  }
})

test('readDirForIpc allows expanding symlink or junction directories outside the project root', async t => {
  const root = mkTmpDir()
  const outside = mkTmpDir()

  try {
    fs.writeFileSync(path.join(outside, 'outside.txt'), 'ok')

    const linkPath = path.join(root, 'outside-link')

    try {
      fs.symlinkSync(outside, linkPath, process.platform === 'win32' ? 'junction' : 'dir')
    } catch (error) {
      const code = error instanceof Object && 'code' in error ? error.code : undefined
      if (code === 'EPERM' || code === 'EACCES') {
        t.skip(`directory symlink creation is not permitted on this platform (${String(code)})`)

        return
      }

      throw error
    }

    const result = await readDirForIpc(linkPath)

    assert.equal(result.error, undefined)
    assert.equal(result.entries.length, 1)
    assert.equal(result.entries[0]?.name, 'outside.txt')
    assert.equal(result.entries[0]?.path, path.join(linkPath, 'outside.txt'))
    assert.equal(result.entries[0]?.isDirectory, false)
    assert.equal(typeof result.entries[0]?.mtimeMs, 'number')
    assert.equal(typeof result.entries[0]?.size, 'number')
  } finally {
    fs.rmSync(root, { recursive: true, force: true })
    fs.rmSync(outside, { recursive: true, force: true })
  }
})

test('readDirForIpc stats symbolic links and unknown entries without dropping the whole listing', async () => {
  const input = path.join('virtual-root')
  const resolved = path.resolve(input)
  const statCalls: string[] = []

  const fsImpl = {
    promises: {
      readdir: async () => [
        fakeDirent('unknown-entry'),
        fakeDirent('linked-dir', { symlink: true }),
        fakeDirent('broken-link', { symlink: true }),
        fakeDirent('plain.txt', { file: true })
      ],
      stat: async fullPath => {
        if (fullPath === resolved) {
          return { isDirectory: () => true, mtimeMs: 1, size: 0 }
        }

        statCalls.push(fullPath)

        if (fullPath.endsWith(`${path.sep}linked-dir`)) {
          return { isDirectory: () => true, mtimeMs: 2, size: 0 }
        }

        if (fullPath.endsWith(`${path.sep}plain.txt`)) {
          return { isDirectory: () => false, mtimeMs: 3, size: 4 }
        }

        throw Object.assign(new Error('gone'), { code: 'ENOENT' })
      }
    }
  }

  const result = await readDirForIpc(input, { fs: fsImpl })

  assert.equal(result.error, undefined)
  // Always-stat path: every visible entry is statted so mtime/size can sort.
  assert.deepEqual(
    statCalls.sort(),
    [
      path.join(resolved, 'broken-link'),
      path.join(resolved, 'linked-dir'),
      path.join(resolved, 'plain.txt'),
      path.join(resolved, 'unknown-entry')
    ].sort()
  )
  assert.deepEqual(
    result.entries.map(({ name, path: entryPath, isDirectory }) => ({ name, path: entryPath, isDirectory })),
    [
      { name: 'linked-dir', path: path.join(resolved, 'linked-dir'), isDirectory: true },
      { name: 'broken-link', path: path.join(resolved, 'broken-link'), isDirectory: false },
      { name: 'plain.txt', path: path.join(resolved, 'plain.txt'), isDirectory: false },
      { name: 'unknown-entry', path: path.join(resolved, 'unknown-entry'), isDirectory: false }
    ]
  )
  assert.equal(result.entries.find(entry => entry.name === 'plain.txt')?.mtimeMs, 3)
  assert.equal(result.entries.find(entry => entry.name === 'plain.txt')?.size, 4)
})

test('readDirForIpc bounds concurrent stats while preserving complete sorted output', async () => {
  const input = path.join('virtual-root')
  const resolved = path.resolve(input)
  const names = Array.from({ length: 105 }, (_, index) => `entry-${String(104 - index).padStart(3, '0')}`)
  const failedName = 'entry-100'
  const directoryNames = new Set(names.filter((_, index) => index % 10 === 4))
  const successfulDirectoryNames = new Set([...directoryNames].filter(name => name !== failedName))
  const statCalls: string[] = []
  let active = 0
  let peak = 0
  let releaseStats
  let markFirstStatStarted

  const statsReleased = new Promise(resolve => {
    releaseStats = resolve
  })

  const firstStatStarted = new Promise(resolve => {
    markFirstStatStarted = resolve
  })

  const fsImpl = {
    promises: {
      readdir: async () => [
        fakeDirent('node_modules', { symlink: true }),
        ...names.map((name, index) => fakeDirent(name, { symlink: index % 2 === 0 }))
      ],
      stat: async fullPath => {
        if (fullPath === resolved) {
          return { isDirectory: () => true }
        }

        statCalls.push(fullPath)
        active += 1
        peak = Math.max(peak, active)
        markFirstStatStarted()
        await statsReleased
        active -= 1

        const name = path.basename(fullPath)

        if (name === failedName) {
          throw Object.assign(new Error('gone'), { code: 'ENOENT' })
        }

        return { isDirectory: () => successfulDirectoryNames.has(name) }
      }
    }
  }

  const resultPromise = readDirForIpc(input, { fs: fsImpl })
  await firstStatStarted
  await new Promise(resolve => setImmediate(resolve))
  releaseStats()
  const result = await resultPromise

  const expectedNames = [
    ...names.filter(name => successfulDirectoryNames.has(name)).sort(),
    ...names.filter(name => !successfulDirectoryNames.has(name)).sort()
  ]

  assert.equal(result.error, undefined)
  assert.equal(result.entries.length, names.length)
  assert.equal(statCalls.length, names.length)
  assert.equal(
    statCalls.some(fullPath => fullPath.endsWith(`${path.sep}node_modules`)),
    false
  )
  assert.ok(peak > 1, `expected concurrent stats, observed peak ${peak}`)
  assert.ok(peak <= 16, `expected at most 16 concurrent stats, observed peak ${peak}`)
  assert.deepEqual(
    result.entries.map(entry => entry.name),
    expectedNames
  )
  assert.equal(result.entries.find(entry => entry.name === failedName)?.isDirectory, false)
  assert.equal(result.entries.filter(entry => entry.isDirectory).length, successfulDirectoryNames.size)
})
