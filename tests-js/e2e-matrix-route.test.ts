import { execFileSync } from 'node:child_process'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

import { expect, test } from 'vitest'

const script: string = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../scripts/sandbox/generate-e2e-matrix.mjs')
const TAGS: string = JSON.stringify([{ ref: 'v2026.6.19', desktop: true }])

interface Leg {
  name: string
}
type Matrices = Record<'linux' | 'windows' | 'macos' | 'macos_gui', { include: Leg[] }>

function generate(route: string, tags: string = TAGS): Matrices {
  return JSON.parse(execFileSync(process.execPath, [script, '--tags', tags, '--route', route], { encoding: 'utf8' })) as Matrices
}

function legNames(matrices: Matrices): string[] {
  return Object.values(matrices).flatMap(m => m.include.map(leg => leg.name))
}

test('a leg name, or the job name GitHub shows for it, runs exactly that leg', () => {
  const leg: Leg | undefined = generate('all').windows.include.find(l =>
    l.name.includes('installer-script+desktop -> desktop-installer@latest')
  )

  expect(leg).toBeDefined()
  expect(legNames(generate(leg!.name))).toEqual([leg!.name])
  expect(legNames(generate(`${leg!.name} / e2e`))).toEqual([leg!.name])
})

test('an OS preset runs that OS whole and no other', () => {
  const all: Matrices = generate('all')
  const windows: Matrices = generate('windows-desktop')

  expect(legNames(windows)).toEqual(all.windows.include.map(l => l.name))
  expect(windows.linux.include).toEqual([])
  expect(windows.macos.include).toEqual([])
  expect(windows.macos_gui.include).toEqual([])

  const macos: Matrices = generate('macos-desktop')
  expect(legNames(macos).sort()).toEqual([...all.macos.include, ...all.macos_gui.include].map(l => l.name).sort())
  expect(macos.linux.include).toEqual([])
  expect(macos.windows.include).toEqual([])
})

test('pre-desktop and unimplemented legs are filtered out before dispatch so no skipped ghost jobs spawn', () => {
  const mixedTags = JSON.stringify([
    { ref: 'v2026.3.12', desktop: false },
    { ref: 'v2026.6.19', desktop: true },
  ])
  const all: Matrices = generate('all', mixedTags)
  const names = legNames(all)
  expect(names.some(n => n.includes('v2026.3.12') && n.includes('desktop'))).toBe(false)
  expect(names.some(n => n.includes('installer-script -> open-app-update'))).toBe(false)
  expect(all.macos.include.every(l => !l.name.includes('desktop-installer@latest'))).toBe(true)
  expect(all.macos_gui.include.every(l => l.name.includes('desktop-installer@latest'))).toBe(true)
})

test('a route that selects nothing fails instead of running an empty green matrix', () => {
  expect(() => generate('windows: no-such-method')).toThrow()
})

test('the pr route runs one script install updated by hermes update per OS start, nothing else', () => {
  const pr: Matrices = generate('pr')

  expect(legNames(pr).sort()).toEqual([
    'linux: installer-script -> hermes-update (HEAD -> NEXT)',
    'linux: installer-script -> hermes-update (v2026.6.19 -> HEAD)',
    'macos: installer-script -> hermes-update (v2026.6.19 -> HEAD)',
    'windows: installer-script -> hermes-update (HEAD -> NEXT)',
  ])
})
