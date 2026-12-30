import assert from 'node:assert/strict'
import fs, { existsSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { pathToFileURL } from 'node:url'
import { test } from 'vitest'

import { buildHudModifierMonitor } from '../scripts/build-hud-modifier-monitor.mjs'
import {
  ensureDevGetWindowsBinding,
  findHalfInstalledGetWindowsDir,
  installGetWindowsNativeBinding,
  stageGetWindows,
  stageGetWindowsInto,
  stageNodePtyInto,
  classifyNativeBinary,
  nativeTreeComplete
} from '../scripts/stage-native-deps.mjs'

const { join } = path

// ─── fixtures ──────────────────────────────────────────────────────
//
// Create minimal fake .node files with correct magic bytes so the
// binary classifier and the staging validator exercise real code paths
// without needing actual native modules.

/** Write a fake .node file with the given platform's magic bytes. */
function makeFakeNode(filePath, platform) {
  const headers = {
    linux:   Buffer.from([0x7f, 0x45, 0x4c, 0x46, 0x00, 0x00, 0x00, 0x00]), // ELF
    // On x64/arm64 Darwin, Mach-O binaries are stored little-endian on disk
    // (MH_CIGAM_64 = cffaedfe). This is the form node-pty's prebuilds ship in.
    darwin:  Buffer.from([0xcf, 0xfa, 0xed, 0xfe, 0x00, 0x00, 0x00, 0x00]), // Mach-O 64-bit LE (CIGAM_64)
    win32:   Buffer.from([0x4d, 0x5a, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]),  // MZ (PE)
  }
  fs.mkdirSync(path.dirname(filePath), { recursive: true })
  fs.writeFileSync(filePath, headers[platform] ?? headers.linux)
}

/** Create a minimal fake node-pty source tree in a temp dir. */
function makeFakeNodePty(srcRoot, { prebuildPlatform, prebuildArch } = {}) {
  fs.mkdirSync(srcRoot, { recursive: true })
  fs.writeFileSync(join(srcRoot, 'package.json'), JSON.stringify({ name: 'node-pty', main: 'lib/index.js' }))
  fs.mkdirSync(join(srcRoot, 'lib'), { recursive: true })
  fs.writeFileSync(join(srcRoot, 'lib', 'index.js'), 'module.exports = {};')

  if (prebuildPlatform && prebuildArch) {
    const prebuildDir = join(srcRoot, 'prebuilds', `${prebuildPlatform}-${prebuildArch}`)
    makeFakeNode(join(prebuildDir, 'pty.node'), prebuildPlatform)
  }
}

function makeFakeUnixTerminal(srcRoot) {
  fs.writeFileSync(
    join(srcRoot, 'lib', 'unixTerminal.js'),
    [
      "exports.resolveHelper = function (helperPath) {",
      "  helperPath = helperPath.replace('app.asar', 'app.asar.unpacked');",
      "  helperPath = helperPath.replace('node_modules.asar', 'node_modules.asar.unpacked');",
      '  return helperPath;',
      '};'
    ].join('\n')
  )
}

// ─── optional native helper tests ───────────────────────────────────

test.skipIf(process.platform !== 'linux')('a missing Linux HUD toolchain leaves no empty package directories', () => {
  const tmp = fs.mkdtempSync(join(os.tmpdir(), 'hermes-hud-'))
  const warnings = []
  const originalWarn = console.warn
  console.warn = message => warnings.push(String(message))
  try {
    const distDir = join(tmp, 'dist')
    assert.equal(buildHudModifierMonitor({ source: join(tmp, 'missing-source'), distDir }), null)
    assert.equal(existsSync(join(distDir, 'native')), false)
    assert.match(warnings.join('\n'), /desktop packaging continues/)
  } finally {
    console.warn = originalWarn
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

// ─── classifyNativeBinary tests ─────────────────────────────────────

test('classifyNativeBinary detects ELF as linux', () => {
  const tmp = fs.mkdtempSync(join(os.tmpdir(), 'hermes-stage-'))
  try {
    const f = join(tmp, 'test.node')
    fs.writeFileSync(f, Buffer.from([0x7f, 0x45, 0x4c, 0x46, 0x00, 0x00]))
    assert.equal(classifyNativeBinary(f), 'linux')
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

test('classifyNativeBinary detects Mach-O 64-bit BE as darwin', () => {
  const tmp = fs.mkdtempSync(join(os.tmpdir(), 'hermes-stage-'))
  try {
    const f = join(tmp, 'test.node')
    fs.writeFileSync(f, Buffer.from([0xfe, 0xed, 0xfa, 0xcf, 0x00, 0x00]))
    assert.equal(classifyNativeBinary(f), 'darwin')
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

test('classifyNativeBinary detects Mach-O 64-bit LE (CIGAM_64) as darwin', () => {
  const tmp = fs.mkdtempSync(join(os.tmpdir(), 'hermes-stage-'))
  try {
    const f = join(tmp, 'test.node')
    fs.writeFileSync(f, Buffer.from([0xcf, 0xfa, 0xed, 0xfe, 0x00, 0x00]))
    assert.equal(classifyNativeBinary(f), 'darwin')
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

test('classifyNativeBinary detects Mach-O 32-bit BE as darwin', () => {
  const tmp = fs.mkdtempSync(join(os.tmpdir(), 'hermes-stage-'))
  try {
    const f = join(tmp, 'test.node')
    fs.writeFileSync(f, Buffer.from([0xfe, 0xed, 0xfa, 0xce, 0x00, 0x00]))
    assert.equal(classifyNativeBinary(f), 'darwin')
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

test('classifyNativeBinary detects Mach-O 32-bit LE (CIGAM) as darwin', () => {
  const tmp = fs.mkdtempSync(join(os.tmpdir(), 'hermes-stage-'))
  try {
    const f = join(tmp, 'test.node')
    fs.writeFileSync(f, Buffer.from([0xce, 0xfa, 0xed, 0xfe, 0x00, 0x00]))
    assert.equal(classifyNativeBinary(f), 'darwin')
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

test('classifyNativeBinary detects Fat/Universal BE (cafebabe) as darwin', () => {
  const tmp = fs.mkdtempSync(join(os.tmpdir(), 'hermes-stage-'))
  try {
    const f = join(tmp, 'test.node')
    fs.writeFileSync(f, Buffer.from([0xca, 0xfe, 0xba, 0xbe, 0x00, 0x00]))
    assert.equal(classifyNativeBinary(f), 'darwin')
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

test('classifyNativeBinary detects Fat/Universal LE (bebafeca / FAT_CIGAM) as darwin', () => {
  const tmp = fs.mkdtempSync(join(os.tmpdir(), 'hermes-stage-'))
  try {
    const f = join(tmp, 'test.node')
    fs.writeFileSync(f, Buffer.from([0xbe, 0xba, 0xfe, 0xca, 0x00, 0x00]))
    assert.equal(classifyNativeBinary(f), 'darwin')
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

test('classifyNativeBinary detects PE (MZ) as win32', () => {
  const tmp = fs.mkdtempSync(join(os.tmpdir(), 'hermes-stage-'))
  try {
    const f = join(tmp, 'test.node')
    fs.writeFileSync(f, Buffer.from([0x4d, 0x5a, 0x00, 0x00, 0x00, 0x00]))
    assert.equal(classifyNativeBinary(f), 'win32')
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

test('classifyNativeBinary returns null for unrecognized magic', () => {
  const tmp = fs.mkdtempSync(join(os.tmpdir(), 'hermes-stage-'))
  try {
    const f = join(tmp, 'test.node')
    fs.writeFileSync(f, Buffer.from([0x00, 0x00, 0x00, 0x00, 0x00, 0x00]))
    assert.equal(classifyNativeBinary(f), null)
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

test('classifyNativeBinary returns null for a missing file', () => {
  assert.equal(classifyNativeBinary('/nonexistent/path/to/thing.node'), null)
})

// ─── cross-target regression tests ──────────────────────────────────
//
// The core bug: stageNodePty receives { platform, arch } from
// electron-builder but unconditionally copies host build/Release, staging
// a host binary for a foreign target. These tests prove the fix:
//
// 1. A host build/Release must NOT be staged for a foreign platform.
// 2. A matching prebuild IS staged for a foreign target.
// 3. A foreign target with no prebuild throws (fail closed).
// 4. A host build/Release IS staged for a matching target.
// 5. Validation rejects a binary whose magic bytes don't match the target.

test('cross-target: host build/Release is NOT staged for a foreign platform', () => {
  const tmp = fs.mkdtempSync(join(os.tmpdir(), 'hermes-stage-'))
  try {
    const srcRoot = join(tmp, 'node-pty')
    const destRoot = join(tmp, 'dest')

    // Create a node-pty tree with ONLY a host build/Release (no prebuild).
    makeFakeNodePty(srcRoot)
    const buildReleaseDir = join(srcRoot, 'build', 'Release')
    makeFakeNode(join(buildReleaseDir, 'pty.node'), process.platform)

    // Request a foreign platform (different from the host).
    const foreignPlatform = process.platform === 'linux' ? 'darwin' : 'linux'

    assert.throws(
      () => stageNodePtyInto(srcRoot, destRoot, { platform: foreignPlatform, arch: 'x64' }),
      /cannot cross-compile/i
    )

    // build/Release must NOT have been copied to the dest tree.
    assert.equal(
      existsSync(join(destRoot, 'build', 'Release', 'pty.node')),
      false,
      'host build/Release .node must not be staged for a foreign target'
    )
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

test('cross-target: matching prebuild IS staged for a foreign target', () => {
  const tmp = fs.mkdtempSync(join(os.tmpdir(), 'hermes-stage-'))
  try {
    const srcRoot = join(tmp, 'node-pty')
    const destRoot = join(tmp, 'dest')

    // Host is (say) darwin. Request linux-x64, which has a prebuild.
    const foreignPlatform = process.platform === 'linux' ? 'darwin' : 'linux'
    makeFakeNodePty(srcRoot, { prebuildPlatform: foreignPlatform, prebuildArch: 'x64' })

    // Also create a host build/Release that should NOT be staged.
    makeFakeNode(join(srcRoot, 'build', 'Release', 'pty.node'), process.platform)

    stageNodePtyInto(srcRoot, destRoot, { platform: foreignPlatform, arch: 'x64' })

    // The foreign prebuild must be staged.
    const stagedPrebuild = join(destRoot, 'prebuilds', `${foreignPlatform}-x64`, 'pty.node')
    assert.equal(existsSync(stagedPrebuild), true, 'foreign prebuild must be staged')

    // The host build/Release must NOT be staged.
    assert.equal(
      existsSync(join(destRoot, 'build', 'Release', 'pty.node')),
      false,
      'host build/Release must not be staged for a foreign target'
    )
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

test('host-target: host build/Release IS staged for a matching target', () => {
  const tmp = fs.mkdtempSync(join(os.tmpdir(), 'hermes-stage-'))
  try {
    const srcRoot = join(tmp, 'node-pty')
    const destRoot = join(tmp, 'dest')

    makeFakeNodePty(srcRoot)
    makeFakeNode(join(srcRoot, 'build', 'Release', 'pty.node'), process.platform)

    stageNodePtyInto(srcRoot, destRoot, { platform: process.platform, arch: process.arch })

    assert.equal(
      existsSync(join(destRoot, 'build', 'Release', 'pty.node')),
      true,
      'host build/Release must be staged for a matching target'
    )
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

test.skipIf(process.platform === 'win32')(
  'host-target: staged node-pty resolves an already-unpacked helper and preserves executable helpers',
  async () => {
    const tmp = fs.mkdtempSync(join(os.tmpdir(), 'hermes-stage-'))
    try {
      const srcRoot = join(tmp, 'node-pty')
      const destRoot = join(tmp, 'dest')
      const prebuildDir = join(srcRoot, 'prebuilds', `${process.platform}-${process.arch}`)
      const buildReleaseDir = join(srcRoot, 'build', 'Release')

      makeFakeNodePty(srcRoot, {
        prebuildPlatform: process.platform,
        prebuildArch: process.arch
      })
      makeFakeUnixTerminal(srcRoot)
      makeFakeNode(join(buildReleaseDir, 'pty.node'), process.platform)
      fs.writeFileSync(join(prebuildDir, 'spawn-helper'), 'prebuild helper')
      fs.writeFileSync(join(buildReleaseDir, 'spawn-helper'), 'build helper')
      fs.chmodSync(join(prebuildDir, 'spawn-helper'), 0o644)
      fs.chmodSync(join(buildReleaseDir, 'spawn-helper'), 0o644)

      stageNodePtyInto(srcRoot, destRoot, { platform: process.platform, arch: process.arch })

      const stagedUnixTerminalUrl = pathToFileURL(join(destRoot, 'lib', 'unixTerminal.js'))
      stagedUnixTerminalUrl.searchParams.set('t', String(Date.now()))
      const stagedUnixTerminal = await import(stagedUnixTerminalUrl.href)
      const unpackedHelper = join(
        tmp,
        'Hermes.app',
        'Contents',
        'Resources',
        'app.asar.unpacked',
        'dist',
        'node_modules',
        'node-pty',
        'prebuilds',
        `${process.platform}-${process.arch}`,
        'spawn-helper'
      )
      const nodeModulesUnpackedHelper = unpackedHelper.replace(
        `${path.sep}node_modules${path.sep}`,
        `${path.sep}node_modules.asar.unpacked${path.sep}`
      )

      assert.equal(stagedUnixTerminal.resolveHelper(unpackedHelper), unpackedHelper)
      assert.equal(
        stagedUnixTerminal.resolveHelper(nodeModulesUnpackedHelper),
        nodeModulesUnpackedHelper
      )
      assert.equal(
        fs.statSync(join(destRoot, 'prebuilds', `${process.platform}-${process.arch}`, 'spawn-helper')).mode & 0o777,
        0o755
      )
      assert.equal(fs.statSync(join(destRoot, 'build', 'Release', 'spawn-helper')).mode & 0o777, 0o755)
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true })
    }
  }
)

// ─── non-ASCII path regression tests ───────────────────────────────
//
// Node 24's native fs.cpSync/fs.rmSync mishandle non-ASCII Windows paths
// (accented user-profile dirs): recursive copies fail or crash, overwrite
// copies fail with a bogus errno-0 unlink error, and rmSync silently
// deletes nothing. Staging therefore uses libuv-backed primitives only.
// This test stages into an accented src/dest tree — twice, so the
// restage exercises the delete-then-recopy path — to keep it that way.

test('non-ASCII paths: staging into an accented tree works and restages cleanly', () => {
  const tmp = fs.mkdtempSync(join(os.tmpdir(), 'hermes-stage-'))
  try {
    const accented = join(tmp, 'áccentéd ünïcødé-pŕöfílé')
    const srcRoot = join(accented, 'node-pty')
    const destRoot = join(accented, 'dest')

    makeFakeNodePty(srcRoot, {
      prebuildPlatform: process.platform,
      prebuildArch: process.arch
    })
    // Windows prebuilds ship a nested conpty/ payload — cover the
    // recursive-directory branch on every platform.
    const conptyDir = join(srcRoot, 'prebuilds', `${process.platform}-${process.arch}`, 'conpty')
    fs.mkdirSync(conptyDir, { recursive: true })
    fs.writeFileSync(join(conptyDir, 'conpty.dll'), 'fake dll')
    fs.writeFileSync(join(conptyDir, 'OpenConsole.exe'), 'fake exe')

    for (let pass = 1; pass <= 2; pass++) {
      stageNodePtyInto(srcRoot, destRoot, { platform: process.platform, arch: process.arch })

      const stagedPrebuild = join(destRoot, 'prebuilds', `${process.platform}-${process.arch}`)
      assert.equal(existsSync(join(destRoot, 'package.json')), true, `pass ${pass}: package.json staged`)
      assert.equal(existsSync(join(destRoot, 'lib', 'index.js')), true, `pass ${pass}: lib staged`)
      assert.equal(existsSync(join(stagedPrebuild, 'pty.node')), true, `pass ${pass}: prebuild staged`)
      assert.equal(existsSync(join(stagedPrebuild, 'conpty', 'conpty.dll')), true, `pass ${pass}: conpty dir staged`)
      assert.equal(existsSync(join(stagedPrebuild, 'conpty', 'OpenConsole.exe')), true, `pass ${pass}: conpty exe staged`)
    }
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

test('validation rejects a staged binary with the wrong platform magic', () => {
  const tmp = fs.mkdtempSync(join(os.tmpdir(), 'hermes-stage-'))
  try {
    const srcRoot = join(tmp, 'node-pty')
    const destRoot = join(tmp, 'dest')

    // Create a prebuild dir that claims to be linux-x64 but contains
    // a darwin (Mach-O) binary. This simulates the original bug where
    // a host binary ends up in a foreign target's prebuild slot.
    makeFakeNodePty(srcRoot, { prebuildPlatform: 'linux', prebuildArch: 'x64' })
    // Overwrite the prebuild .node with the WRONG platform magic.
    makeFakeNode(join(srcRoot, 'prebuilds', 'linux-x64', 'pty.node'), 'darwin')

    assert.throws(
      () => stageNodePtyInto(srcRoot, destRoot, { platform: 'linux', arch: 'x64' }),
      /platform mismatch/i
    )
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

// ─── stageGetWindowsInto tests ──────────────────────────────────────

/** Create a minimal fake get-windows source tree in a temp dir. */
function makeFakeGetWindows(srcRoot, { version = '9.3.0', bindings = [] } = {}) {
  fs.mkdirSync(join(srcRoot, 'lib'), { recursive: true })
  fs.writeFileSync(join(srcRoot, 'package.json'), JSON.stringify({ name: 'get-windows', version, main: 'index.js' }))
  fs.writeFileSync(join(srcRoot, 'index.js'), 'export {};')
  fs.writeFileSync(join(srcRoot, 'lib', 'windows.js'), '// upstream pre-gyp loader')
  fs.writeFileSync(join(srcRoot, 'main'), '#!/bin/sh\n')

  for (const { dir, platform } of bindings) {
    makeFakeNode(join(srcRoot, 'lib', 'binding', dir, 'node-get-windows.node'), platform)
  }
}

test('win32 staging skips the darwin binding the tarball bundles on every platform', () => {
  const tmp = fs.mkdtempSync(join(os.tmpdir(), 'hermes-stage-'))
  try {
    const srcRoot = join(tmp, 'get-windows')
    const destRoot = join(tmp, 'dest')

    // The shape every real Windows build host has: the darwin binding
    // committed into the published tarball PLUS the win32 binding
    // node-pre-gyp downloaded at install time.
    makeFakeGetWindows(srcRoot, {
      bindings: [
        { dir: 'napi-9-darwin-unknown-arm64', platform: 'darwin' },
        { dir: 'napi-9-win32-unknown-x64', platform: 'win32' }
      ]
    })

    stageGetWindowsInto(srcRoot, destRoot, { platform: 'win32', arch: 'x64' })

    assert.ok(existsSync(join(destRoot, 'lib', 'binding', 'napi-9-win32-unknown-x64', 'node-get-windows.node')))
    assert.ok(!existsSync(join(destRoot, 'lib', 'binding', 'napi-9-darwin-unknown-arm64')))
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

test('win32 staging rejects a binding dir that claims win32 but holds a foreign binary', () => {
  const tmp = fs.mkdtempSync(join(os.tmpdir(), 'hermes-stage-'))
  try {
    const srcRoot = join(tmp, 'get-windows')
    const destRoot = join(tmp, 'dest')

    makeFakeGetWindows(srcRoot, {
      bindings: [{ dir: 'napi-9-win32-unknown-x64', platform: 'darwin' }]
    })

    assert.throws(
      () => stageGetWindowsInto(srcRoot, destRoot, { platform: 'win32', arch: 'x64' }),
      /expected win32, got darwin/
    )
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

test('win32-x64 staging degrades to the fail-soft JS surface when only foreign bindings exist', () => {
  const tmp = fs.mkdtempSync(join(os.tmpdir(), 'hermes-stage-'))
  const warnings = []
  const origWarn = console.warn
  console.warn = (msg) => warnings.push(String(msg))
  try {
    const srcRoot = join(tmp, 'get-windows')
    const destRoot = join(tmp, 'dest')

    // Half-extracted install (#90829): the package resolves, but lib/binding
    // holds only the darwin dir the tarball bundles and the installer is a no-op.
    makeFakeGetWindows(srcRoot, {
      bindings: [{ dir: 'napi-9-darwin-unknown-arm64', platform: 'darwin' }]
    })

    assert.equal(
      stageGetWindowsInto(srcRoot, destRoot, { platform: 'win32', arch: 'x64', install: () => {} }),
      destRoot
    )
    assert.ok(existsSync(join(destRoot, 'lib', 'windows.js')))
    assert.ok(!existsSync(join(destRoot, 'lib', 'binding')))
    assert.equal(warnings.length, 1)
    assert.match(warnings[0], /native installer produced no win32-x64 binding/)
  } finally {
    console.warn = origWarn
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

test('win32-arm64 staging omits incompatible bindings and keeps the fail-soft JS surface', () => {
  const tmp = fs.mkdtempSync(join(os.tmpdir(), 'hermes-stage-'))
  try {
    const srcRoot = join(tmp, 'get-windows')
    const destRoot = join(tmp, 'dest')

    makeFakeGetWindows(srcRoot, {
      bindings: [
        { dir: 'napi-9-darwin-unknown-arm64', platform: 'darwin' },
        { dir: 'napi-9-win32-unknown-x64', platform: 'win32' }
      ]
    })

    stageGetWindowsInto(srcRoot, destRoot, { platform: 'win32', arch: 'arm64' })

    assert.ok(existsSync(join(destRoot, 'lib', 'windows.js')))
    assert.ok(!existsSync(join(destRoot, 'lib', 'binding')))
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

test('win32 staging self-heals through the native installer when the binding is missing', () => {
  const tmp = fs.mkdtempSync(join(os.tmpdir(), 'hermes-stage-'))
  try {
    const srcRoot = join(tmp, 'get-windows')
    const destRoot = join(tmp, 'dest')

    // The bricked state a blocked install script leaves behind: the package is
    // present, lib/binding was never populated by node-pre-gyp.
    makeFakeGetWindows(srcRoot, { bindings: [] })

    let calls = 0
    const install = () => {
      calls += 1
      makeFakeNode(
        join(srcRoot, 'lib', 'binding', 'napi-9-win32-unknown-x64', 'node-get-windows.node'),
        'win32'
      )
    }

    stageGetWindowsInto(srcRoot, destRoot, { platform: 'win32', arch: 'x64', install })

    assert.equal(calls, 1)
    assert.ok(
      existsSync(join(destRoot, 'lib', 'binding', 'napi-9-win32-unknown-x64', 'node-get-windows.node'))
    )
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

// `pnpm run dev` loads get-windows from node_modules, where the install left no win32 binding.
test('a Windows dev run fetches the missing binding into the installed package once', () => {
  const tmp = fs.mkdtempSync(join(os.tmpdir(), 'hermes-stage-'))
  try {
    const srcRoot = join(tmp, 'get-windows')
    makeFakeGetWindows(srcRoot, { bindings: [{ dir: 'napi-9-darwin-unknown-arm64', platform: 'darwin' }] })
    const installed = []
    const install = root => {
      installed.push(root)
      makeFakeNode(join(root, 'lib', 'binding', 'napi-9-win32-unknown-x64', 'node-get-windows.node'), 'win32')
    }
    const run = (platform = 'win32', arch = 'x64') => ensureDevGetWindowsBinding({ platform, arch, resolveRoot: () => srcRoot, install, staged: join(tmp, 'staged') })
    run('linux')
    run('win32', 'arm64') // no prebuilt to fetch
    assert.deepEqual(installed, [])
    run()
    run()
    assert.deepEqual(installed, [srcRoot])
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

// window-below.ts prefers dist/node_modules/get-windows, so a copy staged by a Windows build whose
// fetch failed must not outlive the binding a later dev run fetches.
test('a Windows dev run restages a build-staged copy that has no binding', () => {
  const tmp = fs.mkdtempSync(join(os.tmpdir(), 'hermes-stage-'))
  try {
    const srcRoot = join(tmp, 'get-windows')
    const staged = join(tmp, 'dist', 'node_modules', 'get-windows')
    const binding = join('lib', 'binding', 'napi-9-win32-unknown-x64', 'node-get-windows.node')
    makeFakeGetWindows(srcRoot)
    stageGetWindowsInto(srcRoot, staged, { platform: 'win32', arch: 'x64' })
    assert.equal(existsSync(join(staged, binding)), false)
    const install = root => makeFakeNode(join(root, binding), 'win32')
    const run = () => ensureDevGetWindowsBinding({ platform: 'win32', arch: 'x64', resolveRoot: () => srcRoot, install, staged })
    run()
    assert.ok(existsSync(join(staged, binding)))
    // A staged copy that has its binding is left alone, and a dev run never creates one.
    fs.writeFileSync(join(staged, 'kept'), '')
    run()
    assert.ok(existsSync(join(staged, 'kept')))
    fs.rmSync(join(tmp, 'dist'), { recursive: true })
    run()
    assert.equal(existsSync(staged), false)
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

test('a dev run starts without window enumeration when the binding cannot be fetched', () => {
  const tmp = fs.mkdtempSync(join(os.tmpdir(), 'hermes-stage-'))
  const warnings = []
  const origWarn = console.warn
  console.warn = (msg) => warnings.push(String(msg))
  try {
    const srcRoot = join(tmp, 'get-windows')
    makeFakeGetWindows(srcRoot)
    const install = () => { throw new Error('get-windows native installer exited with 1') }
    ensureDevGetWindowsBinding({ platform: 'win32', arch: 'x64', resolveRoot: () => srcRoot, install, staged: join(tmp, 'staged') })
    ensureDevGetWindowsBinding({ platform: 'win32', arch: 'x64', resolveRoot: () => null, install, staged: join(tmp, 'staged') })
    assert.equal(warnings.length, 1)
    assert.match(warnings[0], /exited with 1.*read_window_below will be unavailable/)
  } finally {
    console.warn = origWarn
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

test('a dev run gives up on a hung binding fetch and starts without window enumeration', { timeout: 60_000 }, () => {
  const tmp = fs.mkdtempSync(join(os.tmpdir(), 'hermes-stage-'))
  const warnings = []
  const origWarn = console.warn
  console.warn = (msg) => warnings.push(String(msg))
  try {
    const srcRoot = join(tmp, 'get-windows')
    makeFakeGetWindows(srcRoot)
    // Stands in for node-pre-gyp waiting on a network that drops packets; exits 0 after 20 s so
    // an unbounded spawn fails the assertions below rather than hanging the suite.
    const hang = join(tmp, 'hang.mjs')
    fs.writeFileSync(hang, 'setTimeout(() => {}, 20_000)')
    const install = (root, options) =>
      installGetWindowsNativeBinding(root, { ...options, resolveInstaller: () => hang })
    const started = Date.now()
    ensureDevGetWindowsBinding({ platform: 'win32', arch: 'x64', resolveRoot: () => srcRoot, install, timeoutMs: 500, staged: join(tmp, 'staged') })
    assert.equal(warnings.length, 1)
    assert.ok(Date.now() - started < 10_000)
    assert.match(warnings[0], /timed out after 0\.5s.*read_window_below will be unavailable/)
  } finally {
    console.warn = origWarn
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

test('darwin staging fails when the helper binary is missing', () => {
  const tmp = fs.mkdtempSync(join(os.tmpdir(), 'hermes-stage-'))
  try {
    const srcRoot = join(tmp, 'get-windows')
    const destRoot = join(tmp, 'dest')

    makeFakeGetWindows(srcRoot)
    fs.rmSync(join(srcRoot, 'main'))

    assert.throws(() => stageGetWindowsInto(srcRoot, destRoot, { platform: 'darwin' }), /missing its macOS helper binary/)
    assert.ok(!existsSync(destRoot), 'a helper-less module must not ship half-staged')
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

test('get-windows native install invokes node-pre-gyp directly from the package root', () => {
  const tmp = fs.mkdtempSync(join(os.tmpdir(), 'hermes-stage-'))
  try {
    const srcRoot = join(tmp, 'get-windows')
    const installer = join(
      srcRoot,
      'node_modules',
      '@mapbox',
      'node-pre-gyp',
      'bin',
      'node-pre-gyp'
    )
    fs.mkdirSync(path.dirname(installer), { recursive: true })
    fs.writeFileSync(
      join(srcRoot, 'node_modules', '@mapbox', 'node-pre-gyp', 'package.json'),
      JSON.stringify({ name: '@mapbox/node-pre-gyp', version: '1.0.11' })
    )
    fs.writeFileSync(installer, '')

    const calls = []
    installGetWindowsNativeBinding(srcRoot, {
      spawn: (command, args, options) => {
        calls.push({ command, args, options })
        return { status: 0 }
      }
    })

    assert.deepEqual(calls, [
      {
        command: process.execPath,
        args: [fs.realpathSync(installer), 'install', '--fallback-to-build'],
        options: { cwd: srcRoot, stdio: 'inherit' }
      }
    ])
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

// The documented mirror key reaches the installer as npm_config_node_get_windows_binary_host_mirror
// (npm and source_build.py turn every '-' into '_'); node-pre-gyp 1.0.11 only reads
// npm_config_node_get-windows_binary_host_mirror.
test('get-windows native install hands node-pre-gyp the mirror under the name it reads', () => {
  const documented = 'npm_config_node_get_windows_binary_host_mirror'
  const read = 'npm_config_node_get-windows_binary_host_mirror'
  const saved = { [documented]: process.env[documented], [read]: process.env[read] }
  const envOf = () => {
    let env
    installGetWindowsNativeBinding('C:\\fake\\get-windows', {
      resolveInstaller: () => 'C:\\fake\\node-pre-gyp',
      spawn: (command, args, options) => {
        env = options.env ?? process.env
        return { status: 0 }
      }
    })
    return env
  }
  try {
    process.env[documented] = 'https://mirror.invalid/get-windows/'
    delete process.env[read]
    assert.equal(envOf()[read], 'https://mirror.invalid/get-windows/')
    process.env[read] = 'https://explicit.invalid/'
    assert.equal(envOf()[read], 'https://explicit.invalid/')
  } finally {
    for (const [key, value] of Object.entries(saved)) {
      if (value === undefined) delete process.env[key]
      else process.env[key] = value
    }
  }
})

test('get-windows native install surfaces node-pre-gyp failure', () => {
  assert.throws(
    () =>
      installGetWindowsNativeBinding('C:\\fake\\get-windows', {
        resolveInstaller: () => 'C:\\fake\\node-pre-gyp',
        spawn: () => ({ status: 1 })
      }),
    /native installer exited with 1/
  )
})

test('staging refuses a get-windows version the lib/windows.js rewrite was not verified against', () => {
  const tmp = fs.mkdtempSync(join(os.tmpdir(), 'hermes-stage-'))
  try {
    const srcRoot = join(tmp, 'get-windows')
    const destRoot = join(tmp, 'dest')

    makeFakeGetWindows(srcRoot, { version: '9.4.0' })

    assert.throws(
      () => stageGetWindowsInto(srcRoot, destRoot, { platform: 'darwin' }),
      /verified against 9\.3\.0/
    )
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

test('darwin staging ships the Swift helper executable and the rewritten windows.js', () => {
  const tmp = fs.mkdtempSync(join(os.tmpdir(), 'hermes-stage-'))
  try {
    const srcRoot = join(tmp, 'get-windows')
    const destRoot = join(tmp, 'dest')

    makeFakeGetWindows(srcRoot)

    stageGetWindowsInto(srcRoot, destRoot, { platform: 'darwin' })

    if (process.platform !== 'win32') assert.equal(fs.statSync(join(destRoot, 'main')).mode & 0o777, 0o755)
    const staged = fs.readFileSync(join(destRoot, 'lib', 'windows.js'), 'utf8')
    assert.match(staged, /Rewritten by stage-native-deps\.mjs/)
    assert.ok(!staged.includes('node-pre-gyp'), 'pre-gyp loader must not survive staging')
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

// ─── stageGetWindows (missing-package gate) ─────────────────────────
//
// A Windows in-place update can leave get-windows missing or half-extracted
// when a running Desktop holds files open (#90829), so staging there degrades
// with a warning and only read_window_below is lost. On macOS and Linux it is a
// regular dependency nothing holds open: a missing package fails the build.

test('staging degrades on win32 and fails elsewhere when get-windows is absent', () => {
  const warnings = []
  const origWarn = console.warn
  console.warn = (msg) => warnings.push(String(msg))
  try {
    for (const [platform, arch] of [['linux', 'x64'], ['darwin', 'arm64']]) {
      assert.throws(
        () => stageGetWindows({ platform, arch, resolveRoot: () => null, findHalfInstalledDir: () => null }),
        /get-windows not installed.*hermes desktop --force-build/,
        `${platform}-${arch} must fail`
      )
    }
    for (const arch of ['arm64', 'x64']) {
      assert.equal(
        stageGetWindows({ platform: 'win32', arch, resolveRoot: () => null, findHalfInstalledDir: () => null }),
        undefined,
        `win32-${arch} must degrade`
      )
    }
  } finally {
    console.warn = origWarn
  }
  assert.equal(warnings.length, 2)
  assert.ok(warnings.every((w) => w.includes('read_window_below will be unavailable')))
  assert.ok(warnings.every((w) => !w.includes('half-extracted')), 'no repair hint without a stale dir')
})

test('a half-installed get-windows dir is found and named in a repair hint', () => {
  const tmp = fs.mkdtempSync(join(os.tmpdir(), 'half-installed-'))
  try {
    // Reporter's state: node_modules/get-windows exists (binding extracted) but
    // package.json never was, so require.resolve fails while the dir is there.
    const app = join(tmp, 'apps', 'desktop')
    const stale = join(tmp, 'node_modules', 'get-windows', 'lib', 'binding')
    fs.mkdirSync(app, { recursive: true })
    fs.mkdirSync(stale, { recursive: true })
    assert.equal(findHalfInstalledGetWindowsDir(app), join(tmp, 'node_modules', 'get-windows'))

    const warnings = []
    const origWarn = console.warn
    console.warn = (msg) => warnings.push(String(msg))
    try {
      stageGetWindows({
        platform: 'win32',
        arch: 'x64',
        resolveRoot: () => null,
        findHalfInstalledDir: () => findHalfInstalledGetWindowsDir(app)
      })
    } finally {
      console.warn = origWarn
    }
    assert.equal(warnings.length, 1)
    assert.match(warnings[0], /hermes desktop --force-build/)
    assert.ok(warnings[0].includes(join(tmp, 'node_modules', 'get-windows')))

    fs.rmSync(join(tmp, 'node_modules'), { recursive: true, force: true })
    assert.equal(findHalfInstalledGetWindowsDir(app), null)
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

test('a native tree missing a piece this host could stage is incomplete; unfixable gaps are not', () => {
  const tmp = fs.mkdtempSync(join(os.tmpdir(), 'native-complete-'))
  const put = relative => { fs.mkdirSync(path.dirname(join(tmp, relative)), { recursive: true }); fs.writeFileSync(join(tmp, relative), '') }
  try {
    // Without a loadable node-pty binding no target is complete.
    put('get-windows/lib/windows.js')
    assert.equal(nativeTreeComplete(tmp, 'win32', 'arm64'), false)
    put('node-pty/prebuilds/any-target/pty.node')
    // Windows terminals load conpty.node; a tree with only the POSIX binding has no terminal there.
    fs.mkdirSync(join(tmp, 'get-windows/lib/binding'), { recursive: true })
    assert.equal(nativeTreeComplete(tmp, 'win32', 'arm64'), false)
    fs.rmSync(join(tmp, 'get-windows/lib/binding'), { recursive: true })
    put('node-pty/prebuilds/any-target/conpty.node')
    // A cross-target pack (here: win32 packed off Windows) never builds the HUD helper.
    const crossWin = (arch) => nativeTreeComplete(tmp, 'win32', arch)
    if (process.platform !== 'win32') {
      assert.equal(crossWin('x64'), false) // x64 can still get its prebuilt binding
      assert.equal(crossWin('arm64'), true) // arm64 has no prebuild: nothing a host fix adds
      fs.mkdirSync(join(tmp, 'get-windows/lib/binding'), { recursive: true })
      assert.equal(crossWin('x64'), true)
    } else {
      put('native/win32-arm64/hud-modifier-monitor.exe')
      assert.equal(crossWin('arm64'), false)
      put('native/win32-arm64/device-exec-host.exe')
      assert.equal(crossWin('arm64'), true)
    }
    if (process.platform === 'darwin') {
      assert.equal(nativeTreeComplete(tmp, 'darwin', process.arch), false) // no get-windows helper
      put('get-windows/main')
      assert.equal(nativeTreeComplete(tmp, 'darwin', process.arch), false) // HUD helper did not build
      put('native/darwin-universal/hud-modifier-monitor')
      // node-pty's binding without the spawn-helper beside it fails on the first terminal.
      assert.equal(nativeTreeComplete(tmp, 'darwin', process.arch), false)
      put('node-pty/prebuilds/any-target/spawn-helper')
      assert.equal(nativeTreeComplete(tmp, 'darwin', process.arch), true)
      // A locally built binding wins over the prebuild (node-pty's own search order), so its
      // directory must carry the helper too.
      put('node-pty/build/Release/pty.node')
      assert.equal(nativeTreeComplete(tmp, 'darwin', process.arch), false)
      put('node-pty/build/Release/spawn-helper')
      assert.equal(nativeTreeComplete(tmp, 'darwin', process.arch), true)
    }
    if (process.platform === 'linux') {
      assert.equal(nativeTreeComplete(tmp, 'linux', process.arch), false) // no X11 toolchain at stage time
      put(`native/linux-${process.arch}/hud-modifier-monitor`)
      assert.equal(nativeTreeComplete(tmp, 'linux', process.arch), true)
    }
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})
