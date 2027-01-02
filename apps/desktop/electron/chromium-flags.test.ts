import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { test } from 'vitest'

import {
  applyChromiumFlags,
  crashPageRecovery,
  hasSoftwareRenderingFlag,
  readChromiumFlags,
  sanitizeChromiumFlags,
  splitChromiumFlag,
  withSoftwareRenderingFlags,
  writeChromiumFlags
} from './chromium-flags'

test('sanitizeChromiumFlags keeps only well-formed switches, deduped', () => {
  assert.deepEqual(
    sanitizeChromiumFlags([
      '--disable-gpu',
      ' --ozone-platform=wayland ',
      '--disable-gpu',
      'disable-gpu',
      '--has space',
      '--=novalue',
      'https://example.com',
      42,
      null,
      '--enable-features=Vulkan,UseSkiaRenderer'
    ]),
    ['--disable-gpu', '--ozone-platform=wayland', '--enable-features=Vulkan,UseSkiaRenderer']
  )
  assert.deepEqual(sanitizeChromiumFlags('--disable-gpu'), [])
})

test('read/write round-trip through chromium-flags.json; missing or malformed files yield none', () => {
  const userData = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-chromium-flags-'))

  assert.deepEqual(readChromiumFlags(userData), [])

  fs.writeFileSync(path.join(userData, 'chromium-flags.json'), '{ not json')
  assert.deepEqual(readChromiumFlags(userData), [])

  fs.writeFileSync(path.join(userData, 'chromium-flags.json'), JSON.stringify({ flags: 'nope' }))
  assert.deepEqual(readChromiumFlags(userData), [])

  const written = writeChromiumFlags(userData, withSoftwareRenderingFlags(['--ozone-platform=wayland', '--disable-gpu']))

  assert.deepEqual(written, ['--ozone-platform=wayland', '--disable-gpu', '--disable-gpu-compositing'])
  assert.deepEqual(readChromiumFlags(userData), written)
  // A crash mid-write leaves the previous list, never a torn file.
  const tornFs = {
    ...fs,
    writeFileSync: (file: string, data: string) => {
      fs.writeFileSync(file, data.slice(0, 5))
      throw new Error('power loss')
    }
  }

  assert.throws(() => writeChromiumFlags(userData, ['--ozone-platform=x11'], tornFs), /power loss/)
  assert.deepEqual(readChromiumFlags(userData), written)
  assert.equal(hasSoftwareRenderingFlag(written), true)
  assert.equal(hasSoftwareRenderingFlag(['--disable-gpu-compositing']), false)
  assert.deepEqual(splitChromiumFlag('--ozone-platform=wayland'), { name: 'ozone-platform', value: 'wayland' })
  assert.deepEqual(splitChromiumFlag('--disable-gpu'), { name: 'disable-gpu' })

  fs.rmSync(userData, { recursive: true, force: true })
})

test('the software-rendering restart turns the GPU off for that relaunch and for every later launch', () => {
  const userData = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-chromium-flags-'))
  const relaunches: string[][] = []

  const options = {
    argv: ['--profile=work'],
    gpuAlreadyOff: false,
    log: () => undefined,
    relaunch: (args: string[]) => void relaunches.push(args),
    userData
  }

  const launch = () => {
    const applied: string[] = []

    const software = applyChromiumFlags({
      commandLine: { appendSwitch: name => void applied.push(name) },
      disableHardwareAcceleration: () => void applied.push('hardware acceleration off'),
      getPath: () => userData
    })

    return { applied, software }
  }

  const recovery = crashPageRecovery(options)

  recovery.restart?.()
  assert.deepEqual(relaunches.pop(), ['--profile=work'], 'a plain restart changes nothing, the sandbox included')
  assert.deepEqual(launch(), { applied: [], software: false })

  recovery.softwareRendering?.()
  assert.deepEqual(relaunches.pop(), ['--profile=work'], 'the file carries the switches, so deleting it undoes them')
  assert.deepEqual(launch(), {
    applied: ['disable-gpu', 'disable-gpu-compositing', 'hardware acceleration off'],
    software: true
  })
  assert.equal(crashPageRecovery({ ...options, gpuAlreadyOff: true }).softwareRendering, undefined)

  // Nowhere to save: the switches still carry this one relaunch.
  const blocked = path.join(userData, 'file')
  fs.writeFileSync(blocked, '')
  crashPageRecovery({ ...options, userData: blocked }).softwareRendering?.()
  assert.deepEqual(relaunches.pop(), ['--profile=work', '--disable-gpu', '--disable-gpu-compositing'])

  fs.rmSync(userData, { recursive: true, force: true })
})
