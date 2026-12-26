import assert from 'node:assert/strict'
import { execFile, execFileSync } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { promisify } from 'node:util'

import { afterEach, test } from 'vitest'

import { resolveDesktopHermesHome } from './data-paths'
import {
  readUiPreferences,
  registerUiPreferencesIpc,
  uiPreferencesPath,
  uiPreferencesRoot,
  type UiPreferencesSnapshot,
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

// Every window open used to read + `JSON.parse` the store synchronously on the
// main thread for its preload's first paint. Main now keeps one parsed snapshot
// and replaces it on its own writes and when the stat watcher sees a change.
test('serves one cached snapshot until a write or the watcher replaces it', async () => {
  const root = scratchHome()
  const file = uiPreferencesPath(root)

  await writeUiPreferences(file, { values: { 'hermes.desktop.mode': 'dark' } })

  const handlers = new Map<string, (event: unknown, ...args: unknown[]) => unknown>()
  const watchers: Array<() => void> = []
  const broadcasts: UiPreferencesSnapshot[] = []

  const handle = registerUiPreferencesIpc({
    ipcMain: {
      handle: (channel, listener) => {
        handlers.set(channel, listener)
      }
    },
    hermesHome: root,
    broadcast: snapshot => broadcasts.push(snapshot),
    watchFile: (_file, onChange) => {
      watchers.push(onChange)

      return () => undefined
    }
  })

  try {
    const initial = handle.snapshot()

    assert.equal(initial?.values['hermes.desktop.mode'], 'dark')
    // Identity: a second window reuses the parsed store instead of reading it.
    assert.equal(handle.snapshot(), initial)

    const write = handlers.get('hermes:ui-preferences:write')!

    const written = (await write({}, { values: { 'hermes.desktop.mode': 'light' } })) as UiPreferencesSnapshot

    assert.equal(handle.snapshot(), written)
    assert.equal(handle.snapshot()?.values['hermes.desktop.mode'], 'light')

    // Another writer (the Webapp) landed on disk: open windows keep the cached
    // copy until the stat watcher notices, exactly like the old broadcast path.
    await writeUiPreferences(file, { values: { 'hermes.desktop.mode': 'system' } })

    assert.equal(handle.snapshot(), written)

    watchers.at(-1)!()

    assert.equal(handle.snapshot()?.values['hermes.desktop.mode'], 'system')
    assert.equal(broadcasts.at(-1)?.values['hermes.desktop.mode'], 'system')
  } finally {
    handle.dispose()
  }
})

test('a missing store reads as an empty snapshot rather than throwing', () => {
  const root = scratchHome()

  const handle = registerUiPreferencesIpc({
    ipcMain: { handle: () => undefined },
    hermesHome: root,
    broadcast: () => undefined,
    watchFile: () => () => undefined
  })

  try {
    // Same shape the old per-window IPC read returned: no store, no values.
    assert.deepEqual(handle.snapshot(), { exists: false, revision: 0, values: {} })
  } finally {
    handle.dispose()
  }
})

test('recovers from transient null reads, follows restored lower-revision files, and reads fresh after dispose', async () => {
  const root = scratchHome()
  const file = uiPreferencesPath(root)

  await writeUiPreferences(file, { values: { 'hermes.desktop.mode': 'dark' } })

  const handlers = new Map<string, (event: unknown, ...args: unknown[]) => unknown>()
  const watchers: Array<() => void> = []
  const broadcasts: UiPreferencesSnapshot[] = []

  const handle = registerUiPreferencesIpc({
    ipcMain: {
      handle: (channel, listener) => {
        handlers.set(channel, listener)
      }
    },
    hermesHome: root,
    broadcast: snapshot => broadcasts.push(snapshot),
    watchFile: (_file, onChange) => {
      watchers.push(onChange)

      return () => undefined
    }
  })

  const saved = fs.readFileSync(file, 'utf8')

  // Simulate a transient unreadable file (EISDIR) during an onStat poll so
  // tryReadUiPreferences returns null.
  fs.rmSync(file)
  fs.mkdirSync(file)
  watchers.at(-1)!()

  // Restore valid store without another stat event: snapshot() must recover.
  fs.rmdirSync(file)
  fs.writeFileSync(file, saved)
  assert.equal(handle.snapshot()?.values['hermes.desktop.mode'], 'dark')

  // Advance on-disk store to revision 5, then simulate restoring a backup with
  // a lower revision of the same generation: disk is authoritative, and the
  // following write (rev 4) must also be adopted and broadcast.
  const parsed = JSON.parse(saved) as { generation?: string; revision: number; values: Record<string, string> }
  const generation = parsed.generation ?? 'gen-1'

  fs.writeFileSync(
    file,
    JSON.stringify({ ...parsed, generation, revision: 5, values: { 'hermes.desktop.mode': 'light' } })
  )
  watchers.at(-1)!()
  assert.equal(handle.snapshot()?.revision, 5)

  fs.writeFileSync(
    file,
    JSON.stringify({ ...parsed, generation, revision: 3, values: { 'hermes.desktop.mode': 'dark' } })
  )
  watchers.at(-1)!()
  assert.equal(handle.snapshot()?.revision, 3)
  assert.equal(handle.snapshot()?.values['hermes.desktop.mode'], 'dark')
  assert.equal(broadcasts.at(-1)?.revision, 3)

  const writeHandler = handlers.get('hermes:ui-preferences:write')!
  await writeHandler(null, { values: { 'hermes.desktop.mode': 'system' } })
  assert.equal(handle.snapshot()?.revision, 4)
  assert.equal(handle.snapshot()?.values['hermes.desktop.mode'], 'system')
  assert.equal(broadcasts.at(-1)?.revision, 4)

  // After dispose(), snapshot() reads fresh from disk instead of freezing.
  handle.dispose()
  fs.writeFileSync(
    file,
    JSON.stringify({ ...parsed, generation, revision: 6, values: { 'hermes.desktop.mode': 'light' } })
  )
  assert.equal(handle.snapshot()?.revision, 6)
  assert.equal(handle.snapshot()?.values['hermes.desktop.mode'], 'light')
})
