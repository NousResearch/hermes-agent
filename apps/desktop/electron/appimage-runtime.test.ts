import fs from 'node:fs'
import path from 'node:path'

import { afterEach, describe, expect, it, vi } from 'vitest'

import { spawnTiedRuntime } from './appimage-runtime'

const roots: string[] = []

afterEach(() => {
  for (const root of roots.splice(0)) {
    fs.rmSync(root, { recursive: true, force: true })
  }
})

function runtime(body: string) {
  const root = fs.mkdtempSync(path.join(process.env.TMPDIR || '/tmp', 'appimage-runtime-'))
  roots.push(root)
  const image = path.join(root, 'Hermes.AppImage')
  fs.writeFileSync(image, `#!/bin/sh\necho $$ > '${root}/pid.tmp'; mv '${root}/pid.tmp' '${root}/pid'\n${body}\n`, {
    mode: 0o755
  })

  const alive = (): boolean => fs.existsSync(`/proc/${fs.readFileSync(path.join(root, 'pid'), 'utf8').trim()}`)

  return { image, alive, started: () => vi.waitFor(() => expect(fs.existsSync(path.join(root, 'pid'))).toBe(true)) }
}

describe.skipIf(process.platform !== 'linux')('running an AppImage runtime tied to this process', () => {
  it('stops one that would run for good once our end of the pipe closes', async () => {
    const { image, alive, started } = runtime('exec sleep 600')
    // A killed process closes its pipes and does nothing else.
    const child = spawnTiedRuntime(image, [])
    await started()
    expect(alive()).toBe(true)

    child.stdin.destroy()

    await vi.waitFor(() => expect(alive()).toBe(false), { timeout: 5000 })
  })

  it('passes on arguments, output and the exit status', async () => {
    const { image } = runtime('echo "out $1 $2"; echo err >&2; exit 7')
    const child = spawnTiedRuntime(image, ['--flag', 'a b'])
    let out = ''
    let err = ''
    child.stdout.on('data', chunk => (out += chunk))
    child.stderr.on('data', chunk => (err += chunk))

    expect(await new Promise(resolve => child.once('close', resolve))).toBe(7)
    expect([out, err]).toEqual(['out --flag a b\n', 'err\n'])
  })
})
