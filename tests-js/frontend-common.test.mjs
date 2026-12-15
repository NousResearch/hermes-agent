import { expect, test, vi } from 'vitest'

// rmTree retries ENOTEMPTY from Finder/Spotlight dropping files into a
// directory mid-removal (#122803). Node's rmSync is the only seam that can
// reproduce that race deterministically, so replace it and keep the rest of
// node:fs real.
const { rmSync } = vi.hoisted(() => ({ rmSync: vi.fn() }))

vi.mock('node:fs', async (importOriginal) => {
  const actual = await importOriginal()
  return { ...actual, rmSync }
})

const enotempty = () => { throw Object.assign(new Error('directory not empty'), { code: 'ENOTEMPTY' }) }

test('rmTree retries ENOTEMPTY removals until the directory clears', async () => {
  const { rmTree } = await import('../scripts/build/frontend-common.mjs')
  rmSync.mockReset()
  rmSync.mockImplementationOnce(enotempty).mockImplementationOnce(enotempty).mockImplementationOnce(() => {})
  await expect(rmTree('/tmp/product-scratch')).resolves.toBeUndefined()
  expect(rmSync).toHaveBeenCalledTimes(3)
})

test('rmTree stops retrying after a bounded number of attempts', async () => {
  const { rmTree } = await import('../scripts/build/frontend-common.mjs')
  rmSync.mockReset()
  rmSync.mockImplementation(enotempty)
  await expect(rmTree('/tmp/product-scratch')).rejects.toThrow('directory not empty')
  expect(rmSync.mock.calls.length).toBeGreaterThanOrEqual(3)
  expect(rmSync.mock.calls.length).toBeLessThanOrEqual(5)
})

test('rmTree does not retry unrelated failures like ENOENT or EPERM', async () => {
  const { rmTree } = await import('../scripts/build/frontend-common.mjs')
  rmSync.mockReset()
  rmSync.mockImplementationOnce(() => { throw Object.assign(new Error('no such file'), { code: 'ENOENT' }) })
  await expect(rmTree('/tmp/product-scratch')).rejects.toThrow('no such file')
  expect(rmSync).toHaveBeenCalledTimes(1)
})

test('applyThreadCap and ensureHeapCapForFreshProcess cap threads and re-exec with V8 heap limit', async () => {
  const { spawnSync } = await import('node:child_process')
  const { fileURLToPath } = await import('node:url')
  const path = await import('node:path')
  const commonUrl = new URL('../scripts/build/frontend-common.mjs', import.meta.url).href
  const probeDir = path.dirname(fileURLToPath(import.meta.url))
  const probeScript = path.join(probeDir, '.tmp-heap-cap-probe.mjs')
  const actualFs = await vi.importActual('node:fs')
  actualFs.writeFileSync(
    probeScript,
    `import { applyThreadCap, ensureHeapCapForFreshProcess } from ${JSON.stringify(commonUrl)}\n` +
      `applyThreadCap()\n` +
      `await ensureHeapCapForFreshProcess()\n` +
      `console.log(JSON.stringify({ nodeOptions: process.env.NODE_OPTIONS, rayon: process.env.RAYON_NUM_THREADS }))\n`,
    'utf8',
  )
  try {
    const cleanEnv = { ...process.env, HERMES_WEB_BUILD_MAX_OLD_SPACE_SIZE: '1536', HERMES_WEB_BUILD_THREADS: '2' }
    delete cleanEnv.NODE_OPTIONS
    delete cleanEnv.RAYON_NUM_THREADS
    const res = spawnSync(process.execPath, [probeScript], { env: cleanEnv, encoding: 'utf8' })
    expect(res.status).toBe(0)
    const parsed = JSON.parse(res.stdout.trim().split(/\r?\n/).at(-1))
    expect(parsed.nodeOptions).toContain('--max-old-space-size=1536')
    expect(parsed.rayon).toBe('2')
  } finally {
    actualFs.rmSync(probeScript, { force: true })
  }
})
