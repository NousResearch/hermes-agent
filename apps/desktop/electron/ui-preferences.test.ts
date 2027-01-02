import assert from 'node:assert/strict'
import { execFile, execFileSync } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { promisify } from 'node:util'

import { afterEach, test } from 'vitest'

import { resolveDesktopHermesHome } from './data-paths'
import {
  parseUiPreferencesWrite,
  readUiPreferences,
  uiPreferencesPath,
  uiPreferencesRoot,
  writeUiPreferences
} from './ui-preferences'

// Native Desktop (this module) and the Webapp's Python server must land on ONE
// file and merge into it without losing each other's keys (#145213).
const repo = path.resolve(import.meta.dirname, '../../..')
const python = process.env.HERMES_PYTHON || 'python3'
const homes: string[] = []

afterEach(() => {
  for (const home of homes.splice(0)) {
    fs.rmSync(home, { force: true, recursive: true })
  }
})

function scratchHome(): string {
  const home = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-ui-prefs-'))
  homes.push(home)

  return home
}

function pythonEnv(home: string, hermesHome: string): NodeJS.ProcessEnv {
  return { HERMES_HOME: hermesHome, HOME: home, PATH: process.env.PATH, PYTHONPATH: repo }
}

const PY_PATH = 'from hermes_cli.ui_preferences import store_path; print(store_path())'

/** The file main's IPC registers for this HERMES_HOME (registerUiPreferencesIpc). */
const electronStorePath = (home: string, hermesHome: string) =>
  uiPreferencesPath(uiPreferencesRoot(resolveDesktopHermesHome({ env: { HERMES_HOME: hermesHome }, home })))

test('native Desktop and the Webapp server resolve the same store from a profile home', () => {
  const home = scratchHome()
  const root = path.join(home, 'custom-root')
  const profileHome = path.join(root, 'profiles', 'coder')
  fs.mkdirSync(profileHome, { recursive: true })

  const electronFile = electronStorePath(home, profileHome)

  const pythonFile = execFileSync(python, ['-c', PY_PATH], {
    cwd: repo,
    encoding: 'utf8',
    env: pythonEnv(home, profileHome)
  }).trim()

  assert.equal(electronFile, path.join(fs.realpathSync(root), 'ui-preferences.json'))
  assert.equal(pythonFile, electronFile)
})

test.skipIf(process.platform === 'win32')(
  'a symlinked profile directory still resolves its root, the same store on both sides',
  () => {
    const home = scratchHome()
    const root = path.join(home, '.hermes')
    const elsewhere = path.join(home, 'elsewhere', 'coder')
    fs.mkdirSync(path.join(root, 'profiles'), { recursive: true })
    fs.mkdirSync(elsewhere, { recursive: true })
    fs.symlinkSync(elsewhere, path.join(root, 'profiles', 'coder'))
    const profileHome = path.join(root, 'profiles', 'coder')

    const pythonFile = execFileSync(python, ['-c', PY_PATH], {
      cwd: repo,
      encoding: 'utf8',
      env: pythonEnv(home, profileHome)
    }).trim()

    assert.equal(electronStorePath(home, profileHome), path.join(fs.realpathSync(root), 'ui-preferences.json'))
    assert.equal(pythonFile, electronStorePath(home, profileHome))
  }
)

test('a custom home inside the default home resolves the same store on both sides', () => {
  const home = scratchHome()
  const sandbox = path.join(home, '.hermes', 'sandbox')
  fs.mkdirSync(sandbox, { recursive: true })

  const electronFile = electronStorePath(home, sandbox)

  const pythonFile = execFileSync(python, ['-c', PY_PATH], {
    cwd: repo,
    encoding: 'utf8',
    env: pythonEnv(home, sandbox)
  }).trim()

  assert.equal(electronFile, path.join(fs.realpathSync(sandbox), 'ui-preferences.json'))
  assert.equal(fs.realpathSync(path.dirname(pythonFile)), fs.realpathSync(path.dirname(electronFile)))
})

test('concurrent native and Webapp writers keep every key the other wrote', async () => {
  const home = scratchHome()
  const root = path.join(home, 'root')
  fs.mkdirSync(root)
  const file = uiPreferencesPath(root)

  const pyWrites = `
from hermes_cli.ui_preferences import write_preferences
for n in range(25):
    write_preferences({f"hermes.desktop.py{n}": "web"})
`

  const pythonRun = promisify(execFile)(python, ['-c', pyWrites], { cwd: repo, env: pythonEnv(home, root) })

  for (let n = 0; n < 25; n += 1) {
    await writeUiPreferences(file, { values: { [`hermes.desktop.native${n}`]: 'native' } })
  }

  await pythonRun

  const { revision, values } = readUiPreferences(file)

  assert.equal(Object.keys(values).length, 50)
  assert.equal(revision, 50)

  for (let n = 0; n < 25; n += 1) {
    assert.equal(values[`hermes.desktop.native${n}`], 'native')
    assert.equal(values[`hermes.desktop.py${n}`], 'web')
  }

  assert.equal(fs.existsSync(`${file}.lock`), false)
})

test('a client’s localStorage import only adds the keys a store lacks', async () => {
  const root = scratchHome()
  const file = uiPreferencesPath(root)

  await writeUiPreferences(file, { values: { 'hermes-desktop-mode-v1': 'dark' } })

  const seeded = await writeUiPreferences(file, {
    seed: true,
    values: { 'hermes-desktop-mode-v1': 'light', 'hermes-desktop-theme-v2': 'nous' }
  })

  assert.deepEqual(seeded.values, { 'hermes-desktop-mode-v1': 'dark', 'hermes-desktop-theme-v2': 'nous' })
  assert.deepEqual(readUiPreferences(file).values, seeded.values)
})

// Only a missing file is "no store": merging over a store that exists but
// cannot be read (EACCES, a Windows AV lock, EMFILE) dropped every other key.
test.skipIf(process.platform === 'win32' || process.getuid?.() === 0)(
  'neither writer merges over a store it cannot read',
  async () => {
    const home = scratchHome()
    const file = uiPreferencesPath(home)
    await writeUiPreferences(file, { values: { 'hermes-desktop-theme-v2': 'nous', 'hermes.desktop.keybinds': '{}' } })
    const before = fs.readFileSync(file, 'utf8')
    fs.chmodSync(file, 0)

    try {
      await assert.rejects(writeUiPreferences(file, { values: { 'hermes-desktop-mode-v1': 'dark' } }), /unreadable/)

      const pythonWrite = promisify(execFile)(
        python,
        ['-c', 'from hermes_cli.ui_preferences import write_preferences as w; w({"hermes-desktop-mode-v1": "dark"})'],
        { cwd: repo, env: pythonEnv(home, home) }
      )

      await assert.rejects(pythonWrite, /PreferencesBusy: preferences store is unreadable/)
    } finally {
      fs.chmodSync(file, 0o600)
    }

    assert.equal(fs.readFileSync(file, 'utf8'), before)
  }
)

test('lock-atomic bases rebase concurrent JSON record and list writes across native and Python writers', async () => {
  const home = scratchHome()
  const root = path.join(home, 'root')
  fs.mkdirSync(root)
  const file = uiPreferencesPath(root)
  const GUIDANCE = 'hermes.desktop.guidance.v1'
  const FAVORITES = 'hermes.desktop.favorite-models'

  // Peer (Desktop) records both splash marks and stars B.
  await writeUiPreferences(file, {
    values: {
      [FAVORITES]: JSON.stringify(['host::A', 'peer::B']),
      [GUIDANCE]: JSON.stringify({ firstTimeSplash: 'not_applicable', renameSplash: 'seen' })
    }
  })

  // Stale native client writes from an older base without having seen the peer's write.
  const nativeMerged = await writeUiPreferences(file, {
    bases: {
      [FAVORITES]: JSON.stringify(['host::A']),
      [GUIDANCE]: null
    },
    values: {
      [FAVORITES]: JSON.stringify(['host::A', 'native::C']),
      [GUIDANCE]: JSON.stringify({ firstTimeSplash: 'not_applicable' })
    }
  })

  assert.deepEqual(JSON.parse(nativeMerged.values[GUIDANCE]), {
    firstTimeSplash: 'not_applicable',
    renameSplash: 'seen'
  })
  assert.deepEqual(JSON.parse(nativeMerged.values[FAVORITES]).sort(), ['host::A', 'native::C', 'peer::B'])

  // Stale Webapp client (Python writer) independently marks checkIn and stars D from the same stale base.
  const pyRebase = `
import json
from hermes_cli.ui_preferences import write_preferences
res = write_preferences(
    {
        "${GUIDANCE}": json.dumps({"firstTimeSplash": "not_applicable", "checkIn": "seen"}),
        "${FAVORITES}": json.dumps(["host::A", "web::D"]),
    },
    bases={
        "${GUIDANCE}": None,
        "${FAVORITES}": json.dumps(["host::A"]),
    },
)
print(json.dumps(res["values"]))
`
  const pyOut = execFileSync(python, ['-c', pyRebase], {
    cwd: repo,
    encoding: 'utf8',
    env: pythonEnv(home, root)
  }).trim()
  const pyValues = JSON.parse(pyOut) as Record<string, string>

  assert.deepEqual(JSON.parse(pyValues[GUIDANCE]), {
    checkIn: 'seen',
    firstTimeSplash: 'not_applicable',
    renameSplash: 'seen'
  })
  assert.deepEqual(JSON.parse(pyValues[FAVORITES]).sort(), ['host::A', 'native::C', 'peer::B', 'web::D'])
})

test('explicit null delete resets a preference even when bases is supplied and a peer edited the list', async () => {
  const home = scratchHome()
  const root = path.join(home, 'root')
  fs.mkdirSync(root)
  const file = uiPreferencesPath(root)
  const VISIBLE = 'hermes.desktop.visible-models'

  await writeUiPreferences(file, {
    values: { [VISIBLE]: JSON.stringify(['openai::gpt-5', 'anthropic::']) }
  })

  const afterReset = await writeUiPreferences(file, {
    bases: { [VISIBLE]: JSON.stringify(['openai::gpt-5']) },
    values: { [VISIBLE]: null }
  })

  assert.equal(VISIBLE in afterReset.values, false)
  assert.equal(VISIBLE in readUiPreferences(file).values, false)
})

test('a fill-only write keeps an entry another window saved between the read and the commit', async () => {
  const home = scratchHome()
  const file = path.join(home, 'ui-preferences.json')
  const bundled = 'hermes.desktop.bundledPluginDecisions.v1'

  await writeUiPreferences(file, { values: { [bundled]: JSON.stringify({}) } })
  // The migration read `{}`; another window turns Kanban off before its write lands.
  await writeUiPreferences(file, { values: { [bundled]: JSON.stringify({ kanban: false }) } })

  const filled = await writeUiPreferences(
    file,
    parseUiPreferencesWrite({
      bases: { [bundled]: JSON.stringify({}) },
      fillFields: { [bundled]: ['kanban'] },
      values: { [bundled]: JSON.stringify({ kanban: true, radio: true }) }
    })
  )

  // Kanban keeps the peer's answer; the still-missing Radio fills in.
  assert.deepEqual(JSON.parse(filled.values[bundled]), { kanban: false, radio: true })
})

test('a fill-only entry yields to the store even when the store has not moved since the read', async () => {
  const home = scratchHome()
  const file = path.join(home, 'ui-preferences.json')
  const bundled = 'hermes.desktop.bundledPluginDecisions.v1'
  const stored = JSON.stringify({ kanban: false })

  await writeUiPreferences(file, { values: { [bundled]: stored } })

  const written = await writeUiPreferences(
    file,
    parseUiPreferencesWrite({
      bases: { [bundled]: stored },
      fillFields: { [bundled]: ['kanban'] },
      values: { [bundled]: JSON.stringify({ kanban: true, radio: true }) }
    })
  )

  // The store has not moved since the read, yet the migrated Kanban entry still yields to it.
  assert.deepEqual(JSON.parse(written.values[bundled]), { kanban: false, radio: true })
})

test('list rebase handles large catalog lists in linear time while preserving order and edits', async () => {
  const home = scratchHome()
  const root = path.join(home, 'root')
  fs.mkdirSync(root)
  const file = uiPreferencesPath(root)
  const KNOWN = 'hermes.desktop.known-models'
  const n = 4000
  const base = Array.from({ length: n }, (_, i) => `p::m${i}`)
  const theirs = [...base, 'p::peer-added']
  const mine = [...base.slice(1), 'p::mine-added']

  await writeUiPreferences(file, { values: { [KNOWN]: JSON.stringify(theirs) } })

  const started = performance.now()
  const merged = await writeUiPreferences(file, {
    bases: { [KNOWN]: JSON.stringify(base) },
    values: { [KNOWN]: JSON.stringify(mine) }
  })
  const elapsedMs = performance.now() - started

  const result = JSON.parse(merged.values[KNOWN]) as string[]
  assert.equal(result.includes('p::m0'), false)
  assert.equal(result.includes('p::peer-added'), true)
  assert.equal(result.includes('p::mine-added'), true)
  assert.equal(result.length, n + 1)
  assert.ok(elapsedMs < 3000, `expected linear list rebase (<3000ms for n=${n}), took ${elapsedMs.toFixed(1)}ms`)
})
