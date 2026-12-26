import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { test, vi } from 'vitest'

import { createLocalSkinPayloadReader, localSkinHome, readLocalDisplaySkin, readLocalSkinPayload } from './local-skin'

function makeHome() {
  return fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-local-skin-'))
}

test('reads a configured custom skin without a live gateway', () => {
  const home = makeHome()

  try {
    fs.mkdirSync(path.join(home, 'skins'))
    fs.writeFileSync(path.join(home, 'config.yaml'), 'display:\n  skin: neon\n')
    fs.writeFileSync(
      path.join(home, 'skins', 'neon.yaml'),
      'name: neon\ndescription: neon after dark\ncolors:\n  background: "#101020"\n  ui_text: "#eeeeee"\n  ui_accent: "#ff33aa"\n'
    )

    const skin = readLocalDisplaySkin(home, null)

    assert.equal(skin?.name, 'neon')
    assert.equal(skin?.description, 'neon after dark')
    assert.equal(skin?.colors?.background, '#101020')
    assert.equal(skin?.colors?.ui_text, '#eeeeee')
    assert.equal(skin?.colors?.ui_accent, '#ff33aa')
    assert.equal(skin?.colors?.status_bar_bg, '#1a1a2e')
  } finally {
    fs.rmSync(home, { recursive: true, force: true })
  }
})

test('reads the active named profile instead of the root home', () => {
  const home = makeHome()
  const profileHome = localSkinHome(home, 'research')

  try {
    fs.mkdirSync(path.join(home, 'skins'))
    fs.mkdirSync(path.join(profileHome, 'skins'), { recursive: true })
    fs.writeFileSync(path.join(home, 'config.yaml'), 'display:\n  skin: root\n')
    fs.writeFileSync(path.join(profileHome, 'config.yaml'), 'display:\n  skin: profile\n')
    fs.writeFileSync(
      path.join(profileHome, 'skins', 'profile.yaml'),
      'name: profile\ncolors:\n  ui_accent: "#00ffff"\n'
    )

    const skin = readLocalDisplaySkin(home, 'research')

    assert.equal(skin?.name, 'profile')
    assert.equal(skin?.colors?.ui_accent, '#00ffff')
    assert.equal(skin?.colors?.status_bar_bg, '#1a1a2e')
  } finally {
    fs.rmSync(home, { recursive: true, force: true })
  }
})

test('uses a routed session or hud profile before any gateway can connect', () => {
  const home = makeHome()
  const profileHome = localSkinHome(home, 'research')

  try {
    fs.mkdirSync(path.join(profileHome, 'skins'), { recursive: true })
    fs.writeFileSync(path.join(profileHome, 'config.yaml'), 'display:\n  skin: research\n')
    fs.writeFileSync(
      path.join(profileHome, 'skins', 'research.yaml'),
      'name: research\ncolors:\n  ui_accent: "#00ffff"\n'
    )

    const payload = readLocalSkinPayload(home, 'research', 'default')

    assert.equal(payload?.profile, 'research')
    assert.equal(payload?.skin.name, 'research')
    assert.equal(payload?.skin.colors?.ui_accent, '#00ffff')
  } finally {
    fs.rmSync(home, { recursive: true, force: true })
  }
})

test('returns built-in names even though they have no local skin file', () => {
  const home = makeHome()

  try {
    fs.writeFileSync(path.join(home, 'config.yaml'), 'display: { skin: mono }\n')
    assert.deepEqual(readLocalDisplaySkin(home, null), { name: 'mono' })
  } finally {
    fs.rmSync(home, { recursive: true, force: true })
  }
})

test('passes customCSS through on the boot path and caps it at 32 KiB (HADESK-255)', () => {
  const home = makeHome()

  try {
    fs.mkdirSync(path.join(home, 'skins'))
    fs.writeFileSync(path.join(home, 'config.yaml'), 'display:\n  skin: loud\n')
    const css = 'body { outline: 4px solid magenta; }\n' + '/* pad */ '.repeat(4_000)
    fs.writeFileSync(
      path.join(home, 'skins', 'loud.yaml'),
      `name: loud\ncolors:\n  background: "#101020"\ncustomCSS: |\n  ${css.replaceAll('\n', '\n  ')}\n`
    )

    const skin = readLocalDisplaySkin(home, null)

    assert.ok(skin?.customCSS?.startsWith('body { outline: 4px solid magenta; }'))
    assert.equal(skin?.customCSS?.length, 32_768)
  } finally {
    fs.rmSync(home, { recursive: true, force: true })
  }
})

test('fails closed for malformed config and traversal-like skin names', () => {
  const home = makeHome()

  try {
    fs.writeFileSync(path.join(home, 'config.yaml'), 'display: [not, a, mapping]\n')
    assert.equal(readLocalDisplaySkin(home, null), null)

    fs.writeFileSync(path.join(home, 'config.yaml'), 'display:\n  skin: ../../config\n')
    assert.equal(readLocalDisplaySkin(home, null), null)
  } finally {
    fs.rmSync(home, { recursive: true, force: true })
  }
})

test('handles alias-heavy YAML without expanding exponentially', () => {
  const home = makeHome()

  try {
    const aliasHeavy = [
      'a: &a ["x","x","x","x","x","x","x","x"]',
      'b: &b [*a,*a,*a,*a,*a,*a,*a,*a]',
      'c: &c [*b,*b,*b,*b,*b,*b,*b,*b]',
      'd: &d [*c,*c,*c,*c,*c,*c,*c,*c]',
      'display:',
      '  skin: mono'
    ].join('\n')

    fs.writeFileSync(path.join(home, 'config.yaml'), aliasHeavy)
    assert.deepEqual(readLocalDisplaySkin(home, null), { name: 'mono' })
  } finally {
    fs.rmSync(home, { recursive: true, force: true })
  }
})

// Every secondary window open used to re-read and re-parse this profile's
// config.yaml and skin YAML synchronously on the main thread. The reader
// memoizes on (profile, config mtime, skin path, skin mtime): a plain window
// open costs two stats, and any write to either file invalidates the entry.
test('reuses the boot payload while the config and skin are unchanged', () => {
  const home = makeHome()

  try {
    fs.mkdirSync(path.join(home, 'skins'))
    fs.writeFileSync(path.join(home, 'config.yaml'), 'display:\n  skin: neon\n')
    fs.writeFileSync(path.join(home, 'skins', 'neon.yaml'), 'name: neon\ncolors:\n  ui_accent: "#ff33aa"\n')

    const read = createLocalSkinPayloadReader(home)
    const first = read(null, null)

    assert.equal(first?.skin.name, 'neon')
    // Same object: the second window did not parse either YAML again.
    assert.equal(read(undefined, null), first)
  } finally {
    fs.rmSync(home, { recursive: true, force: true })
  }
})

test('invalidates the boot payload when the skin file is rewritten', () => {
  const home = makeHome()

  try {
    fs.mkdirSync(path.join(home, 'skins'))
    fs.writeFileSync(path.join(home, 'config.yaml'), 'display:\n  skin: neon\n')
    const skinFile = path.join(home, 'skins', 'neon.yaml')
    fs.writeFileSync(skinFile, 'name: neon\ncolors:\n  ui_accent: "#ff33aa"\n')

    const read = createLocalSkinPayloadReader(home)
    const first = read(null, null)

    fs.writeFileSync(skinFile, 'name: neon\ncolors:\n  ui_accent: "#00ff00"\n')
    // Filesystems with coarse mtimes can land both writes in one tick; the
    // key is the mtime, so pin a visibly newer one like a later save would.
    fs.utimesSync(skinFile, new Date(), new Date(Date.now() + 5_000))

    const second = read(null, null)

    assert.notEqual(second, first)
    assert.equal(second?.skin.colors?.ui_accent, '#00ff00')
  } finally {
    fs.rmSync(home, { recursive: true, force: true })
  }
})

test('invalidates the boot payload when config.yaml points at another skin', () => {
  const home = makeHome()

  try {
    fs.mkdirSync(path.join(home, 'skins'))
    const configFile = path.join(home, 'config.yaml')
    fs.writeFileSync(configFile, 'display:\n  skin: neon\n')
    fs.writeFileSync(path.join(home, 'skins', 'neon.yaml'), 'name: neon\ncolors:\n  ui_accent: "#ff33aa"\n')
    fs.writeFileSync(path.join(home, 'skins', 'mono.yaml'), 'name: mono\n')

    const read = createLocalSkinPayloadReader(home)

    assert.equal(read(null, null)?.skin.name, 'neon')

    fs.writeFileSync(configFile, 'display:\n  skin: mono\n')
    fs.utimesSync(configFile, new Date(), new Date(Date.now() + 5_000))

    assert.equal(read(null, null)?.skin.name, 'mono')
  } finally {
    fs.rmSync(home, { recursive: true, force: true })
  }
})

test('does not reuse one profile skin for another profile', () => {
  const home = makeHome()
  const profileHome = localSkinHome(home, 'research')

  try {
    fs.mkdirSync(path.join(home, 'skins'))
    fs.mkdirSync(path.join(profileHome, 'skins'), { recursive: true })
    fs.writeFileSync(path.join(home, 'config.yaml'), 'display:\n  skin: root\n')
    fs.writeFileSync(path.join(home, 'skins', 'root.yaml'), 'name: root\n')
    fs.writeFileSync(path.join(profileHome, 'config.yaml'), 'display:\n  skin: research\n')
    fs.writeFileSync(path.join(profileHome, 'skins', 'research.yaml'), 'name: research\n')

    const read = createLocalSkinPayloadReader(home)
    const root = read(null, null)

    assert.equal(read(null, null), root)

    const profile = read('research', 'default')

    assert.equal(profile?.profile, 'research')
    assert.equal(profile?.skin.name, 'research')
    assert.equal(read(null, null), root)
  } finally {
    fs.rmSync(home, { recursive: true, force: true })
  }
})

test('invalidates the boot payload when a configured skin file is created later', () => {
  const home = makeHome()

  try {
    fs.mkdirSync(path.join(home, 'skins'))
    fs.writeFileSync(path.join(home, 'config.yaml'), 'display:\n  skin: neon\n')

    const read = createLocalSkinPayloadReader(home)
    const missing = read(null, null)

    assert.deepEqual(missing, { profile: 'default', skin: { name: 'neon' } })
    // Still absent and config untouched: served from cache.
    assert.equal(read(null, null), missing)

    // Creating skins/neon.yaml without touching config.yaml must invalidate.
    fs.writeFileSync(path.join(home, 'skins', 'neon.yaml'), 'name: neon\ncolors:\n  ui_accent: "#ff33aa"\n')

    const created = read(null, null)

    assert.notEqual(created, missing)
    assert.equal(created?.skin.colors?.ui_accent, '#ff33aa')
  } finally {
    fs.rmSync(home, { recursive: true, force: true })
  }
})

// A config that exists but fails to read right now (EBUSY, EACCES, a Windows
// sharing violation) is transient. The reader must not memoize that failure
// against the unchanged mtime, or every later window open stays skinless.
test('retries after a transient config read error instead of caching the null', () => {
  const home = makeHome()
  const configFile = path.join(home, 'config.yaml')

  try {
    fs.mkdirSync(path.join(home, 'skins'))
    fs.writeFileSync(configFile, 'display:\n  skin: neon\n')
    fs.writeFileSync(path.join(home, 'skins', 'neon.yaml'), 'name: neon\ncolors:\n  ui_accent: "#ff33aa"\n')

    const readFileSync = fs.readFileSync
    let failures = 1
    const spy = vi
      .spyOn(fs, 'readFileSync')
      .mockImplementation(((file: fs.PathOrFileDescriptor, ...rest: unknown[]) => {
        if (failures > 0 && String(file) === configFile) {
          failures -= 1

          throw Object.assign(new Error('EBUSY: resource busy or locked'), { code: 'EBUSY' })
        }

        return (readFileSync as (...args: unknown[]) => unknown)(file, ...rest)
      }) as typeof fs.readFileSync)

    try {
      const read = createLocalSkinPayloadReader(home)

      // The config's mtime is visible, but this read lost the race.
      assert.equal(read(null, null), null)
      // Unchanged mtime: only a real retry can find the skin again.
      assert.equal(read(null, null)?.skin.name, 'neon')
    } finally {
      spy.mockRestore()
    }
  } finally {
    fs.rmSync(home, { recursive: true, force: true })
  }
})
