import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { pathToFileURL } from 'node:url'

import { expect, test, vi } from 'vitest'

import {
  ATTACHMENT_UPLOAD_DEFAULT_MAX_BYTES,
  clampDataUrlReadMaxMb,
  DATA_URL_READ_DEFAULT_MAX_MB,
  dataUrlReadMaxBytesFromMb,
  DEFAULT_FETCH_TIMEOUT_MS,
  enableBasicPasswordStoreEncryption,
  encryptDesktopSecret,
  homeRelativeAttachmentCandidates,
  isMissingFileError,
  missingFileResult,
  openTextPreviewForIpc,
  readFileDataUrlForIpc,
  resolveDirectoryForIpc,
  resolvePersistedRemoteToken,
  resolvePreviewFilePath,
  resolveReadableFileForIpc,
  resolveRemoteTokenPlainText,
  resolveRequestedPathForIpc,
  resolveTimeoutMs,
  SAFE_STORAGE_ENCODING,
  SECRET_FILE_MODE,
  sensitiveFileBlockReason,
  setSensitiveHermesHome,
  tightenSecretFileMode,
  writeSecretFileAtomic
} from './hardening'

/**
 * Real temp dir per test: the property under test IS the on-disk mode after a
 * temp-file-then-rename, which a mocked fs would assert into existence rather
 * than verify. `platform` is still injected so the Windows branch is coverable
 * from a POSIX run.
 */
function withTempDir(run: (dir: string) => void) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-secret-file-'))

  try {
    run(dir)
  } finally {
    fs.rmSync(dir, { force: true, recursive: true })
  }
}

function modeOf(filePath: string) {
  return fs.statSync(filePath).mode & 0o777
}

/**
 * No file other than the target may survive a write, and nothing left in the
 * directory may contain the payload. Asserts the CONTRACT (no readable debris)
 * instead of a literal directory listing, so adding a lock file or renaming the
 * staging file does not break the test.
 */
function assertNoSecretDebris(dir: string, targetName: string, secret: string) {
  for (const name of fs.readdirSync(dir)) {
    if (name === targetName) {
      continue
    }

    // Substring, not RegExp: a real token can contain regex metacharacters.
    assert.equal(
      fs.readFileSync(path.join(dir, name), 'utf8').includes(secret),
      false,
      `leftover file ${name} still contains the secret`
    )
  }
}

async function rejectsWithCode(promise, code: string) {
  await assert.rejects(promise, (error: any) => {
    assert.equal(error?.code, code)

    return true
  })
}

test('clampDataUrlReadMaxMb defaults and bounds the attach size preference', () => {
  assert.equal(clampDataUrlReadMaxMb(undefined), DATA_URL_READ_DEFAULT_MAX_MB)
  assert.equal(clampDataUrlReadMaxMb(0), 1)
  assert.equal(clampDataUrlReadMaxMb(256), 256)
  assert.equal(clampDataUrlReadMaxMb(99999), 4096)
  assert.equal(dataUrlReadMaxBytesFromMb(16), 16 * 1024 * 1024)
})

test('attachment data URL helper reads bytes above the preview default without changing that limit', async () => {
  const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-desktop-large-attachment-'))
  const source = path.join(tempDir, 'large.bin')
  const previewLimit = dataUrlReadMaxBytesFromMb(DATA_URL_READ_DEFAULT_MAX_MB)
  const content = Buffer.alloc(previewLimit + 1024, 0x5a)

  try {
    fs.writeFileSync(source, content)

    await assert.rejects(
      resolveReadableFileForIpc(source, {
        maxBytes: previewLimit,
        purpose: 'File preview'
      }),
      /file is too large/
    )

    const dataUrl = await readFileDataUrlForIpc(source, {
      maxBytes: ATTACHMENT_UPLOAD_DEFAULT_MAX_BYTES,
      mimeType: 'application/octet-stream',
      purpose: 'Attachment upload'
    })

    assert.match(dataUrl, /^data:application\/octet-stream;base64,/)
    assert.deepEqual(Buffer.from(dataUrl.slice(dataUrl.indexOf(',') + 1), 'base64'), content)
  } finally {
    fs.rmSync(tempDir, { recursive: true, force: true })
  }
})

test('resolveTimeoutMs falls back to defaults and accepts overrides', () => {
  assert.equal(resolveTimeoutMs(undefined), DEFAULT_FETCH_TIMEOUT_MS)
  assert.equal(resolveTimeoutMs(0), DEFAULT_FETCH_TIMEOUT_MS)
  assert.equal(resolveTimeoutMs(-25), DEFAULT_FETCH_TIMEOUT_MS)
  assert.equal(resolveTimeoutMs('2750'), 2750)
})

test('encryptDesktopSecret requires available secure storage', () => {
  assert.equal(
    encryptDesktopSecret('', { isEncryptionAvailable: () => true, encryptString: () => Buffer.alloc(0) }),
    null
  )

  assert.throws(
    () => encryptDesktopSecret('token', { isEncryptionAvailable: () => false, encryptString: () => Buffer.alloc(0) }),
    /Secure token storage is unavailable/
  )
})

test('encryptDesktopSecret stores safeStorage base64 payload', () => {
  const secret = encryptDesktopSecret('token-123', {
    isEncryptionAvailable: () => true,
    encryptString: value => Buffer.from(`enc:${value}`, 'utf8')
  })

  // Contract: the payload is tagged with the SAME constant main's
  // decryptDesktopSecret dispatches on, and `value` is the keychain ciphertext
  // base64'd — not the token itself.
  assert.equal(secret?.encoding, SAFE_STORAGE_ENCODING)
  assert.equal(Buffer.from(String(secret?.value), 'base64').toString('utf8'), 'enc:token-123')
  assert.doesNotMatch(String(secret?.value), /token-123/, 'the plaintext is not recoverable from the payload')
})

// ─── Owner-only credential files (connection.json) ─────────────────────────

test.runIf(process.platform !== 'win32')(
  'writeSecretFileAtomic creates the file owner-only, not at the 0644 umask default',
  () => {
    withTempDir(dir => {
      const target = path.join(dir, 'connection.json')
      const payload = JSON.stringify({ remote: { token: { encoding: SAFE_STORAGE_ENCODING, value: 'BLOB' } } })

      writeSecretFileAtomic(target, payload)

      assert.equal(modeOf(target), SECRET_FILE_MODE)
      assert.equal(modeOf(target) & 0o077, 0, 'no group/other bits')
      assert.equal(fs.readFileSync(target, 'utf8'), payload, 'content round-trips')
      assertNoSecretDebris(dir, 'connection.json', 'BLOB')
    })
  }
)

test('encryptDesktopSecret allows plain-text opt-in when encryption is unavailable', () => {
  const secret = encryptDesktopSecret(
    'token',
    { isEncryptionAvailable: () => false, encryptString: () => Buffer.alloc(0) },
    { allowPlainText: true }
  )

  assert.deepEqual(secret, { encoding: 'plain', value: 'token' })
})

test('encryptDesktopSecret keeps encrypting when available even with the plain-text opt-in', () => {
  const secret = encryptDesktopSecret(
    'token-123',
    { isEncryptionAvailable: () => true, encryptString: value => Buffer.from(`enc:${value}`, 'utf8') },
    { allowPlainText: true }
  )

  assert.deepEqual(secret, {
    encoding: 'safeStorage',
    value: Buffer.from('enc:token-123', 'utf8').toString('base64')
  })
})

test('encryptDesktopSecret returns null for an empty value even with the plain-text opt-in', () => {
  assert.equal(
    encryptDesktopSecret(
      '',
      { isEncryptionAvailable: () => false, encryptString: () => Buffer.alloc(0) },
      { allowPlainText: true }
    ),
    null
  )
})

test('enableBasicPasswordStoreEncryption flips the flag once on linux with --password-store=basic', () => {
  const calls: boolean[] = []

  const safeStorageApi = {
    setUsePlainTextEncryption: (value: boolean) => calls.push(value)
  }

  const result = enableBasicPasswordStoreEncryption({
    platform: 'linux',
    passwordStoreSwitch: 'basic',
    safeStorageApi
  })

  assert.equal(result, true)
  assert.deepEqual(calls, [true])
})

test('enableBasicPasswordStoreEncryption ignores non-basic password-store values on linux', () => {
  for (const passwordStoreSwitch of ['gnome-libsecret', '', undefined]) {
    const calls: unknown[] = []

    const safeStorageApi = {
      setUsePlainTextEncryption: () => calls.push('called')
    }

    const result = enableBasicPasswordStoreEncryption({
      platform: 'linux',
      passwordStoreSwitch,
      safeStorageApi
    })

    assert.equal(result, false, `value ${JSON.stringify(passwordStoreSwitch)} must not enable plain text`)
    assert.deepEqual(calls, [])
  }
})

test('enableBasicPasswordStoreEncryption never enables plain text off linux even with --password-store=basic', () => {
  for (const platform of ['win32', 'darwin']) {
    const calls: unknown[] = []

    const safeStorageApi = {
      setUsePlainTextEncryption: () => calls.push('called')
    }

    const result = enableBasicPasswordStoreEncryption({
      platform,
      passwordStoreSwitch: 'basic',
      safeStorageApi
    })

    assert.equal(result, false, `platform ${platform} must not enable plain text`)
    assert.deepEqual(calls, [])
  }
})

test('enableBasicPasswordStoreEncryption tolerates a missing setUsePlainTextEncryption method', () => {
  assert.equal(
    enableBasicPasswordStoreEncryption({ platform: 'linux', passwordStoreSwitch: 'basic', safeStorageApi: {} }),
    false
  )
  assert.equal(
    enableBasicPasswordStoreEncryption({ platform: 'linux', passwordStoreSwitch: 'basic', safeStorageApi: undefined }),
    false
  )
})

test('enableBasicPasswordStoreEncryption swallows a throwing setUsePlainTextEncryption', () => {
  const safeStorageApi = {
    setUsePlainTextEncryption: () => {
      throw new Error('backend not ready')
    }
  }

  assert.equal(
    enableBasicPasswordStoreEncryption({ platform: 'linux', passwordStoreSwitch: 'basic', safeStorageApi }),
    false
  )
})

test('resolvePersistedRemoteToken stores plain text end-to-end only with the explicit opt-in', () => {
  const unavailableSafeStorage = { isEncryptionAvailable: () => false, encryptString: () => Buffer.alloc(0) }
  const encryptSecret = (value: string, options: any) => encryptDesktopSecret(value, unavailableSafeStorage, options)

  assert.deepEqual(
    resolvePersistedRemoteToken({
      incomingToken: 'token',
      persistToken: true,
      existingToken: undefined,
      allowPlainText: true,
      encryptSecret
    }),
    { encoding: 'plain', value: 'token' }
  )

  // Only strict boolean true opts in; undefined, false, and truthy-non-true
  // values must all keep the secure-storage requirement (which throws when the
  // keyring is unavailable).
  for (const allowPlainText of [undefined, false, 1, 'yes']) {
    assert.throws(
      () =>
        resolvePersistedRemoteToken({
          incomingToken: 'token',
          persistToken: true,
          existingToken: undefined,
          allowPlainText,
          encryptSecret
        }),
      /Secure token storage is unavailable/,
      `allowPlainText ${JSON.stringify(allowPlainText)} must not enable plain-text storage`
    )
  }
})

test('resolvePersistedRemoteToken keeps encrypting when the keyring is available even with the opt-in', () => {
  const availableSafeStorage = {
    isEncryptionAvailable: () => true,
    encryptString: (value: string) => Buffer.from(`enc:${value}`, 'utf8')
  }

  const encryptSecret = (value: string, options: any) => encryptDesktopSecret(value, availableSafeStorage, options)

  assert.deepEqual(
    resolvePersistedRemoteToken({
      incomingToken: 'token-123',
      persistToken: true,
      existingToken: undefined,
      allowPlainText: true,
      encryptSecret
    }),
    { encoding: 'safeStorage', value: Buffer.from('enc:token-123', 'utf8').toString('base64') }
  )
})

test('resolvePersistedRemoteToken passes the token through untouched on the transient path', () => {
  let called = false

  const encryptSecret = () => {
    called = true

    return null
  }

  assert.deepEqual(
    resolvePersistedRemoteToken({
      incomingToken: 'token',
      persistToken: false,
      existingToken: { encoding: 'safeStorage', value: 'stale' },
      allowPlainText: false,
      encryptSecret
    }),
    { encoding: 'plain', value: 'token' }
  )
  assert.equal(called, false, 'the transient test-connection path must not touch secure storage')
})

test('resolvePersistedRemoteToken keeps the existing token when no new token is supplied', () => {
  let called = false

  const encryptSecret = () => {
    called = true

    return null
  }

  const existingToken = { encoding: 'safeStorage', value: 'kept' }

  assert.equal(
    resolvePersistedRemoteToken({
      incomingToken: '',
      persistToken: true,
      existingToken,
      allowPlainText: true,
      encryptSecret
    }),
    existingToken
  )
  assert.equal(called, false, 'an empty incoming token must not re-encrypt anything')
})

test('resolveRemoteTokenPlainText stays silent in the keychain-opt-out default', () => {
  // #117269: with encryption opted out (the default), plain text is the CHOSEN
  // mode and probeSecureTokenStorage reports availability on purpose — every
  // saved token is plain here, so warning off the encoding alone would fire for
  // every default user.
  assert.equal(
    resolveRemoteTokenPlainText({
      envOverride: false,
      token: { encoding: 'plain', value: 'token' },
      secureTokenStorage: true
    }),
    false
  )
})

test('resolveRemoteTokenPlainText warns only when the token is plain and the machine cannot secure it', () => {
  // The genuine degraded state the banner is for: the keyring has gone away
  // (secureTokenStorage false) while a plain token sits on disk.
  assert.equal(
    resolveRemoteTokenPlainText({
      envOverride: false,
      token: { encoding: 'plain', value: 'token' },
      secureTokenStorage: false
    }),
    true
  )

  // An encrypted token never warns, whatever availability reports.
  for (const secureTokenStorage of [true, false]) {
    assert.equal(
      resolveRemoteTokenPlainText({
        envOverride: false,
        token: { encoding: 'safeStorage', value: 'blob' },
        secureTokenStorage
      }),
      false
    )
  }

  // A missing token, or an absent availability signal, never manufactures a
  // warning — the strict `=== false` match.
  assert.equal(resolveRemoteTokenPlainText({ envOverride: false, token: undefined, secureTokenStorage: false }), false)
  assert.equal(
    resolveRemoteTokenPlainText({ envOverride: false, token: { encoding: 'plain' }, secureTokenStorage: undefined }),
    false
  )
  assert.equal(resolveRemoteTokenPlainText({}), false)

  // The env override supplies its token from the environment, never the saved
  // block, so a plain stored blob must not warn while the override is active.
  assert.equal(
    resolveRemoteTokenPlainText({
      envOverride: true,
      token: { encoding: 'plain', value: 'token' },
      secureTokenStorage: false
    }),
    false
  )
})

test.runIf(process.platform !== 'win32')(
  'writeSecretFileAtomic does not inherit loose bits from a stale temp file',
  () => {
    // renameSync keeps the TEMP file's permissions, and writeFileSync's `mode`
    // is ignored when the path already exists — so a temp left by a crashed
    // earlier write would otherwise hand 0644 straight to the target.
    withTempDir(dir => {
      const target = path.join(dir, 'connection.json')
      fs.writeFileSync(`${target}.tmp`, 'stale', { mode: 0o666 })
      assert.notEqual(modeOf(`${target}.tmp`), SECRET_FILE_MODE)

      writeSecretFileAtomic(target, 'fresh')

      assert.equal(modeOf(target), SECRET_FILE_MODE)
      assert.equal(fs.readFileSync(target, 'utf8'), 'fresh')
    })
  }
)

/**
 * Owner-only is carried by two independent mechanisms — the create-time `mode`
 * and the chmod before the rename — because each covers a case the other
 * cannot. The next two tests knock out one mechanism at a time (with the REAL
 * fs doing the actual write, so the assertion is still the on-disk mode) and
 * require the survivor to hold the line on its own. Without them, either
 * mechanism could be deleted with every test still green.
 */
function fsWith(overrides: Record<string, unknown>) {
  return { ...fs, ...overrides } as any
}

test.runIf(process.platform !== 'win32')('the written file is owner-only even where chmod does nothing', () => {
  // A POSIX filesystem where chmod is unavailable. The create-time `mode` is what
  // covers this — there is no second chance to tighten.
  withTempDir(dir => {
    const target = path.join(dir, 'connection.json')
    // Pin a permissive umask so a mode-less create WOULD land
    // group/other-readable — otherwise a restrictive-umask host could pass this
    // for free. Synchronous and restored in `finally`, and the electron project
    // runs one process per file, so no other test observes it.
    const previousUmask = process.umask(0o022)

    try {
      const witness = path.join(dir, 'witness.json')
      fs.writeFileSync(witness, 'x')
      assert.notEqual(modeOf(witness), SECRET_FILE_MODE, 'the ambient default is NOT already owner-only')

      writeSecretFileAtomic(target, 'tok', { fs: fsWith({ chmodSync: () => void 0 }) })
    } finally {
      process.umask(previousUmask)
    }

    assert.equal(modeOf(target), SECRET_FILE_MODE, 'created owner-only, not tightened after the fact')
  })
})

test.runIf(process.platform !== 'win32')(
  'the written file is owner-only even when a stale temp cannot be removed',
  () => {
    // The unlink is best-effort; if the stale temp survives, writeFileSync's
    // `mode` is ignored on an existing path and only the chmod before the rename
    // can still fix the bits.
    withTempDir(dir => {
      const target = path.join(dir, 'connection.json')
      fs.writeFileSync(`${target}.tmp`, 'stale', { mode: 0o666 })

      writeSecretFileAtomic(target, 'tok', { fs: fsWith({ rmSync: () => void 0 }) })

      assert.equal(modeOf(target), SECRET_FILE_MODE, 'tightened before the rename handed the bits over')
      assert.equal(fs.readFileSync(target, 'utf8'), 'tok')
    })
  }
)

test('writeSecretFileAtomic cannot be redirected through a symlink planted at the temp path', context => {
  // A stale temp path is attacker-controllable in a shared temp/userData dir.
  // Following it would write the token into the victim file AND then rename the
  // link over connection.json, so every later write leaks too.
  withTempDir(dir => {
    const target = path.join(dir, 'connection.json')
    const victim = path.join(dir, 'victim.txt')
    fs.writeFileSync(victim, 'original', { mode: 0o644 })
    const victimMode = modeOf(victim)

    try {
      fs.symlinkSync(victim, `${target}.tmp`, 'file')
    } catch (error: any) {
      const code = error instanceof Object && 'code' in error ? error.code : undefined
    if (code === 'EPERM' || code === 'EACCES') {
        context.skip('creating a file symlink requires host permission')
      }

      throw error
    }

    writeSecretFileAtomic(target, 'tok-live-42')

    assert.equal(fs.readFileSync(victim, 'utf8'), 'original', 'the symlink target was not written through')
    assert.equal(modeOf(victim), victimMode, 'the victim file mode stays unchanged')
    assert.equal(fs.readFileSync(target, 'utf8'), 'tok-live-42')
    assert.equal(fs.lstatSync(target).isSymbolicLink(), false, 'the target is a real file, not the planted link')

    if (process.platform !== 'win32') {
      assert.equal(modeOf(target), SECRET_FILE_MODE)
    }
  })
})

test.runIf(process.platform !== 'win32')(
  'tightenSecretFileMode tightens a pre-existing world-readable config in place',
  () => {
    // The upgrade path: a connection.json written by an older build sits at 0644
    // with a real (encrypted) token in it. Tightening must change the mode and
    // nothing else — the token has to stay readable or the user loses their
    // configured gateway.
    withTempDir(dir => {
      const target = path.join(dir, 'connection.json')

      const legacy = JSON.stringify({
        mode: 'remote',
        remote: {
          url: 'https://gw.example.com',
          authMode: 'token',
          token: { encoding: SAFE_STORAGE_ENCODING, value: 'BLOB' }
        }
      })

      fs.writeFileSync(target, legacy, { mode: 0o644 })
      assert.equal(modeOf(target), 0o644)

      assert.equal(tightenSecretFileMode(target), true)

      assert.equal(modeOf(target), SECRET_FILE_MODE)
      assert.deepEqual(JSON.parse(fs.readFileSync(target, 'utf8')), JSON.parse(legacy), 'contents untouched')
    })
  }
)

test.runIf(process.platform !== 'win32')(
  'tightenSecretFileMode leaves a non-safeStorage token payload readable',
  () => {
    // A hand-edited config (or one from a pre-release build) can hold a
    // non-safeStorage token payload, which decryptDesktopSecret still reads
    // verbatim on purpose. Tightening the mode must not disturb that fallback —
    // it only narrows who can open the file.
    withTempDir(dir => {
      const target = path.join(dir, 'connection.json')

      const legacyPlain = JSON.stringify({
        mode: 'remote',
        remote: { url: 'https://gw.example.com', authMode: 'token', token: { encoding: 'plain', value: 'tok-live-42' } }
      })

      fs.writeFileSync(target, legacyPlain, { mode: 0o644 })

      tightenSecretFileMode(target)

      assert.equal(modeOf(target), SECRET_FILE_MODE)
      assert.equal(JSON.parse(fs.readFileSync(target, 'utf8')).remote.token.value, 'tok-live-42')
    })
  }
)

test.runIf(process.platform !== 'win32')(
  'tightenSecretFileMode is idempotent and never throws on an unusable path',
  () => {
    withTempDir(dir => {
      const target = path.join(dir, 'connection.json')
      writeSecretFileAtomic(target, '{}')

      assert.equal(tightenSecretFileMode(target), true)
      assert.equal(tightenSecretFileMode(target), true)
      assert.equal(modeOf(target), SECRET_FILE_MODE)

      // Missing file (fresh install, nothing saved yet) reports failure quietly
      // instead of breaking the read path it is called from.
      assert.equal(tightenSecretFileMode(path.join(dir, 'absent.json')), false)
    })
  }
)

test('tightenSecretFileMode never changes a symlink target', context => {
  // Matches readInstallationId in desktop-installation.ts. Without the lstat
  // guard a link planted at the config path sends the chmod to whatever it
  // resolves to — someone else's file gets its mode rewritten.
  withTempDir(dir => {
    const target = path.join(dir, 'connection.json')
    const victim = path.join(dir, 'victim.txt')
    fs.writeFileSync(victim, 'not mine', { mode: 0o644 })
    const victimMode = modeOf(victim)

    try {
      fs.symlinkSync(victim, target, 'file')
    } catch (error: any) {
      const code = error instanceof Object && 'code' in error ? error.code : undefined
    if (code === 'EPERM' || code === 'EACCES') {
        context.skip('creating a file symlink requires host permission')
      }

      throw error
    }

    assert.equal(tightenSecretFileMode(target), false, 'a symlink is never followed or rewritten')
    assert.equal(modeOf(victim), victimMode, 'the symlink target keeps its own mode')
  })
})

test.runIf(process.platform !== 'win32')(
  'tightenSecretFileMode only touches a regular file the current user owns',
  () => {
    // Directories, sockets, fifos and files owned by another account are all
    // "not ours to chmod". Injected lstat so the foreign-owner branch is
    // reachable without a second OS account.
    const chmodded: string[] = []

    const fakeFs = (stat: Record<string, unknown>) =>
      ({
        chmodSync: (filePath: string) => void chmodded.push(filePath),
        lstatSync: () => ({ isFile: () => true, isSymbolicLink: () => false, mode: 0o644, uid: 0, ...stat }),
        renameSync: () => void 0,
        rmSync: () => void 0,
        writeFileSync: () => void 0
      }) as any

    const uid = typeof process.getuid === 'function' ? process.getuid() : 0

    assert.equal(
      tightenSecretFileMode('/x/connection.json', { fs: fakeFs({ isFile: () => false }), platform: 'linux' }),
      false
    )
    assert.equal(
      tightenSecretFileMode('/x/connection.json', { fs: fakeFs({ uid: uid + 1 }), platform: 'linux' }),
      false,
      'a file owned by another user is left alone'
    )
    assert.deepEqual(chmodded, [], 'nothing was chmodded on the rejected paths')

    // The same fs shape, but ours and loose: now it tightens.
    assert.equal(tightenSecretFileMode('/x/connection.json', { fs: fakeFs({ uid }), platform: 'linux' }), true)
    assert.deepEqual(chmodded, ['/x/connection.json'])
  }
)

type ExecCall = { args: readonly string[]; file: string; options?: object }

function windowsExec(
  calls: ExecCall[],
  {
    sid = 'S-1-5-21-100-200-300-400',
    failIcacls = false,
    failWhoami = false
  }: { failIcacls?: boolean; failWhoami?: boolean; sid?: string } = {}
) {
  return (file: string, args: readonly string[], options?: object): Buffer | string => {
    calls.push({ args, file, options })

    if (file === 'whoami') {
      if (failWhoami) {
        throw new Error('whoami unavailable')
      }

      return `"CORP\\me","${sid}"\r\n`
    }

    if (failIcacls) {
      throw new Error('icacls failed')
    }

    return ''
  }
}

test('tightenSecretFileMode on win32 replaces inherited access with an owner-only DACL', () => {
  withTempDir(dir => {
    const target = path.join(dir, 'connection.json')
    fs.writeFileSync(target, '{}')
    const calls: ExecCall[] = []

    assert.equal(tightenSecretFileMode(target, { env: {}, execFileSync: windowsExec(calls), platform: 'win32' }), true)

    const whoami = calls.find(call => call.file === 'whoami')
    assert.deepEqual(whoami?.args, ['/user', '/fo', 'csv', '/nh'], 'the SID is read from the token, not an env name')
    assert.equal(whoami?.options && 'windowsHide' in whoami.options ? whoami.options.windowsHide : null, true)

    const acl = calls.find(call => call.file === 'icacls')
    assert.deepEqual(
      acl?.args,
      [
        target,
        '/inheritance:r',
        '/grant:r',
        '*S-1-5-21-100-200-300-400:F',
        '/grant:r',
        '*S-1-5-18:F',
        '/grant:r',
        '*S-1-5-32-544:F',
        '/L',
        '/Q'
      ],
      'each principal gets its own /grant:r flag alongside /inheritance:r, /L, and /Q'
    )
    assert.equal(acl?.options && 'windowsHide' in acl.options ? acl.options.windowsHide : null, true)
  })
})

test('tightenSecretFileMode on win32 falls back to DOMAIN\\USER when whoami fails', () => {
  withTempDir(dir => {
    const target = path.join(dir, 'connection.json')
    fs.writeFileSync(target, '{}')
    const calls: ExecCall[] = []

    const ok = tightenSecretFileMode(target, {
      env: { USERDOMAIN: 'CORP', USERNAME: 'Jane Doe' },
      execFileSync: windowsExec(calls, { failWhoami: true }),
      platform: 'win32'
    })

    assert.equal(ok, true)
    const acl = calls.find(call => call.file === 'icacls')
    assert.ok(acl?.args.includes('CORP\\Jane Doe:F'), 'spaces in the account name survive argv, no shell quoting')
  })
})

test('tightenSecretFileMode on win32 never runs icacls for a symlink or a directory', () => {
  withTempDir(dir => {
    const calls: ExecCall[] = []
    const execFileSync = windowsExec(calls)
    const options = { env: {}, execFileSync, platform: 'win32' }

    assert.equal(tightenSecretFileMode(dir, options), false, 'a directory is not a credential file')

    const target = path.join(dir, 'connection.json')
    const victim = path.join(dir, 'victim.txt')
    fs.writeFileSync(victim, 'not mine')

    try {
      fs.symlinkSync(victim, target, 'file')
    } catch {
      assert.deepEqual(calls, [], 'nothing was executed for the directory')

      return
    }

    assert.equal(tightenSecretFileMode(target, options), false, 'a symlink is never followed')
    assert.equal(fs.readFileSync(victim, 'utf8'), 'not mine')
    assert.deepEqual(calls, [], 'no whoami/icacls ran')
  })
})

test('tightenSecretFileMode on win32 reports failure instead of throwing when icacls fails', () => {
  withTempDir(dir => {
    const target = path.join(dir, 'connection.json')
    fs.writeFileSync(target, '{}')

    assert.equal(
      tightenSecretFileMode(target, {
        env: {},
        execFileSync: windowsExec([], { failIcacls: true }),
        platform: 'win32'
      }),
      false
    )
  })
})

test('writeSecretFileAtomic tightens the temp file before it is renamed on win32', () => {
  withTempDir(dir => {
    const target = path.join(dir, 'gateway-connections.json')
    const aclTargets: string[] = []
    let tempExisted = false
    let targetExisted = true

    const execFileSync = (file: string, args: readonly string[]): Buffer | string => {
      if (file === 'whoami') {
        return '"CORP\\me","S-1-5-21-100-200-300-400"\r\n'
      }

      const aclTarget = String(args[0])
      aclTargets.push(aclTarget)
      tempExisted = fs.existsSync(aclTarget)
      targetExisted = fs.existsSync(target)

      return ''
    }

    writeSecretFileAtomic(target, 'token', { env: {}, execFileSync, platform: 'win32' })

    assert.deepEqual(aclTargets, [`${target}.tmp`], 'the DACL is applied to the staging file')
    assert.equal(tempExisted, true, 'the staging file existed when icacls ran')
    assert.equal(targetExisted, false, 'the destination was not visible yet')
    assert.equal(fs.readFileSync(target, 'utf8'), 'token')
  })
})

test('a token is never persisted in plaintext when safeStorage is unavailable', () => {
  // The defined degradation for `isEncryptionAvailable() === false` (Linux with
  // no keyring): encryptDesktopSecret throws with an actionable message, so the
  // save aborts before any write. It must never fall back to a plaintext
  // payload — the file mode is defense in depth, not a substitute for the
  // keychain.
  const unavailable = {
    isEncryptionAvailable: () => false,
    encryptString: () => Buffer.from('unused', 'utf8')
  }

  assert.throws(
    () => encryptDesktopSecret('tok-live-42', unavailable),
    (error: unknown) => {
      assert.ok(error instanceof Error, 'aborts instead of returning a payload')
      assert.match(String((error as Error).message), /Secure token storage is unavailable/)
      assert.doesNotMatch(String((error as Error).message), /tok-live-42/, 'the secret is not echoed in the error')

      return true
    }
  )

  // And a throwing keychain (available, but encryptString fails) is the same
  // contract — no silent plaintext.
  assert.throws(
    () =>
      encryptDesktopSecret('tok-live-42', {
        isEncryptionAvailable: () => true,
        encryptString: () => {
          throw new Error('keyring locked')
        }
      }),
    /Failed to encrypt the remote gateway token/
  )
})

test('sensitiveFileBlockReason blocks obvious secret file patterns', () => {
  assert.match(String(sensitiveFileBlockReason('/tmp/.env')), /\.env/)
  assert.equal(sensitiveFileBlockReason('/tmp/.env.example'), null)
  assert.match(String(sensitiveFileBlockReason('/Users/me/.ssh/id_ed25519')), /SSH/)
  assert.match(String(sensitiveFileBlockReason('/tmp/server-cert.pem')), /\.pem/)
})

test('sensitiveFileBlockReason sees through the spellings Windows opens as the same file', () => {
  const refused = [
    'C:\\certs\\server.pem.',
    'C:\\certs\\server.pem::$DATA',
    'C:\\Users\\me\\keys\\id_ed25519::$DATA',
    'C:\\proj\\.env::$DATA',
    'C:\\proj\\.env ',
    'C:\\Users\\me\\.ssh.\\config',
    'C:\\Users\\me\\.ssh::$INDEX_ALLOCATION\\config',
    'C:\\Users\\me\\.aws\\credentials::$DATA',
    'C:\\Users\\me\\.npmrc.',
    '/home/me/.netrc. .'
  ]

  const allowed = [
    'C:\\proj\\.env.example',
    'C:\\proj\\.gitignore',
    'C:\\proj\\notes.md:Zone.Identifier',
    'C:\\proj\\...\\notes.md',
    '/home/me/proj/notes.',
    '/home/me/.npmrc/.',
    '/home/me/.npmrc/..'
  ]

  for (const filePath of refused) {
    assert.ok(sensitiveFileBlockReason(filePath, 'win32'), filePath)
  }

  for (const filePath of allowed) {
    assert.equal(sensitiveFileBlockReason(filePath, 'win32'), null, filePath)
  }

  // A drive root keeps its colon, so a store under a Hermes home on a drive is still found.
  const hermesHome = path.resolve('C:\\Users\\me\\.hermes')
  setSensitiveHermesHome(hermesHome)

  try {
    assert.ok(sensitiveFileBlockReason(`${hermesHome}\\auth.json::$DATA`, 'win32'))
    assert.equal(sensitiveFileBlockReason(`${hermesHome}\\notes.md::$DATA`, 'win32'), null)
  } finally {
    setSensitiveHermesHome(null)
  }
})

test('sensitiveFileBlockReason keeps such names apart where they are files of their own', () => {
  const hermesHome = path.resolve('/home/me/.hermes')
  setSensitiveHermesHome(hermesHome)

  try {
    for (const platform of ['linux', 'darwin'] as const) {
      for (const filePath of [
        `${hermesHome}:demo/vault/notes.md`,
        '/project/server.pem: renewal notes.md',
        '/home/me/.ssh./notes.md',
        '/home/me/.npmrc.'
      ]) {
        assert.equal(sensitiveFileBlockReason(filePath, platform), null, filePath)
      }

      assert.ok(sensitiveFileBlockReason('/home/me/.npmrc', platform))
    }
  } finally {
    setSensitiveHermesHome(null)
  }
})

test('path helpers reject blank non-string NUL and Windows device syntax', async () => {
  await rejectsWithCode(resolveReadableFileForIpc('', { purpose: 'File preview' }), 'invalid-path')
  await rejectsWithCode(resolveReadableFileForIpc('   ', { purpose: 'File preview' }), 'invalid-path')
  await rejectsWithCode(resolveReadableFileForIpc(null, { purpose: 'File preview' }), 'invalid-path')
  await rejectsWithCode(resolveReadableFileForIpc(`safe${String.fromCharCode(0)}name.txt`), 'invalid-path')

  const devicePaths = [
    '\\\\?\\C:\\secret.txt',
    '\\\\.\\C:\\secret.txt',
    '\\\\?\\UNC\\server\\share\\secret.txt',
    'GLOBALROOT/Device/HarddiskVolumeShadowCopy1/secret.txt'
  ]

  for (const devicePath of devicePaths) {
    assert.throws(
      () => resolveRequestedPathForIpc(devicePath, { purpose: 'File preview' }),
      (error: any) => {
        assert.equal(error?.code, 'device-path')

        return true
      }
    )
    await rejectsWithCode(resolveReadableFileForIpc(devicePath, { purpose: 'File preview' }), 'device-path')
  }

  assert.throws(
    () => resolveRequestedPathForIpc('file:///%E0%A4%A', { purpose: 'File preview' }),
    (error: any) => {
      assert.equal(error?.code, 'invalid-path')

      return true
    }
  )
  await rejectsWithCode(resolveReadableFileForIpc('file:///%E0%A4%A', { purpose: 'File preview' }), 'invalid-path')
})

test('resolveRequestedPathForIpc resolves relative paths from the trimmed base directory', () => {
  const baseDir = path.join(os.tmpdir(), 'hermes-desktop-base')

  assert.equal(
    resolveRequestedPathForIpc('notes.txt', {
      baseDir: `  ${baseDir}  `,
      purpose: 'File preview'
    }),
    path.resolve(baseDir, 'notes.txt')
  )
})

test('resolveRequestedPathForIpc expands ~ to the home directory', () => {
  assert.equal(resolveRequestedPathForIpc('~', { purpose: 'Directory read' }), path.resolve(os.homedir()))
  assert.equal(
    resolveRequestedPathForIpc('~/www/project', { purpose: 'Directory read' }),
    path.resolve(os.homedir(), 'www/project')
  )
  // `~user` shorthand is NOT expanded — only the caller's own home.
  assert.equal(
    resolveRequestedPathForIpc('~other/secret', { baseDir: os.tmpdir(), purpose: 'Directory read' }),
    path.resolve(os.tmpdir(), '~other/secret')
  )
})

test('resolveReadableFileForIpc validates existence type size and sensitivity', async () => {
  const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-desktop-hardening-'))

  try {
    const textPath = path.join(tempDir, 'notes.txt')
    fs.writeFileSync(textPath, 'hello world', 'utf8')

    const fromRelative = await resolveReadableFileForIpc('notes.txt', {
      baseDir: tempDir,
      maxBytes: 256,
      purpose: 'File preview'
    })

    assert.equal(fromRelative.resolvedPath, textPath)
    assert.equal(fromRelative.stat.size, 11)

    const fromFileUrl = await resolveReadableFileForIpc(pathToFileURL(textPath).toString(), {
      purpose: 'File preview'
    })

    assert.equal(fromFileUrl.resolvedPath, textPath)

    const spacedPath = path.join(tempDir, 'notes with spaces.txt')
    fs.writeFileSync(spacedPath, 'space ok', 'utf8')

    const fromSpacedFileUrl = await resolveReadableFileForIpc(pathToFileURL(spacedPath).toString(), {
      purpose: 'File preview'
    })

    assert.equal(fromSpacedFileUrl.resolvedPath, spacedPath)

    await assert.rejects(
      resolveReadableFileForIpc('missing.txt', {
        baseDir: tempDir,
        purpose: 'Text preview'
      }),
      /file does not exist/
    )

    const nestedDir = path.join(tempDir, 'directory')
    fs.mkdirSync(nestedDir)
    await assert.rejects(
      resolveReadableFileForIpc(nestedDir, {
        purpose: 'Text preview'
      }),
      /path points to a directory/
    )

    const largePath = path.join(tempDir, 'large.txt')
    fs.writeFileSync(largePath, 'x'.repeat(40), 'utf8')
    await assert.rejects(
      resolveReadableFileForIpc(largePath, {
        maxBytes: 8,
        purpose: 'File preview'
      }),
      /file is too large/
    )

    const envPath = path.join(tempDir, '.env')
    fs.writeFileSync(envPath, 'SECRET_TOKEN=123', 'utf8')
    await assert.rejects(
      resolveReadableFileForIpc(envPath, {
        purpose: 'File preview'
      }),
      /blocked for sensitive file/
    )

    const envTemplatePath = path.join(tempDir, '.env.example')
    fs.writeFileSync(envTemplatePath, 'EXAMPLE_TOKEN=value', 'utf8')

    const envTemplate = await resolveReadableFileForIpc(envTemplatePath, {
      purpose: 'File preview'
    })

    assert.equal(envTemplate.resolvedPath, envTemplatePath)
  } finally {
    fs.rmSync(tempDir, { recursive: true, force: true })
  }
})

test('resolveReadableFileForIpc blocks common sensitive files', async () => {
  const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-desktop-sensitive-'))

  try {
    const sshDir = path.join(tempDir, '.ssh')
    fs.mkdirSync(sshDir)

    const blockedFiles = [
      path.join(tempDir, '.env'),
      path.join(tempDir, '.npmrc'),
      path.join(sshDir, 'id_ed25519'),
      path.join(tempDir, 'cert.pem'),
      path.join(tempDir, 'cert.p12'),
      path.join(tempDir, 'cert.pfx')
    ]

    for (const filePath of blockedFiles) {
      fs.writeFileSync(filePath, 'secret', 'utf8')
      await rejectsWithCode(resolveReadableFileForIpc(filePath, { purpose: 'File preview' }), 'sensitive-file')
    }

    const allowed = path.join(tempDir, '.env.example')
    fs.writeFileSync(allowed, 'EXAMPLE_TOKEN=value', 'utf8')
    assert.equal((await resolveReadableFileForIpc(allowed, { purpose: 'File preview' })).resolvedPath, allowed)
  } finally {
    fs.rmSync(tempDir, { recursive: true, force: true })
  }
})

test('resolveReadableFileForIpc blocks Hermes credential stores in the home and every profile', async () => {
  const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-desktop-creds-'))
  const hermesHome = path.join(tempDir, 'hermes-home')

  try {
    setSensitiveHermesHome(hermesHome)

    const stores = [
      'auth.json',
      'auth.lock',
      '.anthropic_oauth.json',
      'webhook_subscriptions.json',
      'auth/google_oauth.json',
      'mcp-tokens/github.json',
      'browser-profile/Default/Cookies',
      'vault/vault.key',
      'webapp/session-token',
      'bws_cache.json',
      'cache/op_cache.json',
      'runtime/photon-sidecar.json'
    ]

    for (const base of [hermesHome, path.join(hermesHome, 'profiles', 'work')]) {
      for (const rel of stores) {
        const filePath = path.join(base, rel)
        fs.mkdirSync(path.dirname(filePath), { recursive: true })
        fs.writeFileSync(filePath, 'TOKEN_MARKER', 'utf8')
        await rejectsWithCode(resolveReadableFileForIpc(filePath, { purpose: 'File preview' }), 'sensitive-file')
      }
    }

    // Ordinary Hermes files and same-named project files stay previewable.
    const allowed = [path.join(hermesHome, 'config.yaml'), path.join(tempDir, 'project', 'auth.json')]

    for (const filePath of allowed) {
      fs.mkdirSync(path.dirname(filePath), { recursive: true })
      fs.writeFileSync(filePath, '{}', 'utf8')
      assert.equal((await resolveReadableFileForIpc(filePath, { purpose: 'File preview' })).resolvedPath, filePath)
    }
  } finally {
    setSensitiveHermesHome(null)
    fs.rmSync(tempDir, { recursive: true, force: true })
  }
})

// Symlink creation needs Developer Mode on Windows; false means skip.
function trySymlink(target: string, link: string, type?: 'dir' | 'file' | 'junction'): boolean {
  try {
    fs.symlinkSync(target, link, type)

    return true
  } catch (error) {
    const code = error instanceof Object && 'code' in error ? error.code : undefined
    if (code === 'EPERM' || code === 'EACCES') {
      return false
    }

    throw error
  }
}

test('automatic text previews respect a home-relative workspace', async () => {
  const home = fs.mkdtempSync(path.join(os.tmpdir(), 'preview-home-'))
  const homeDir = vi.spyOn(os, 'homedir').mockReturnValue(home)
  try {
    const page = path.join(home, 'project', 'card.html')
    fs.mkdirSync(path.dirname(page))
    fs.writeFileSync(page, 'inside')
    fs.writeFileSync(path.join(home, 'other.html'), 'outside')

    const options = { workspaceRoot: '~/project' }
    const file = await resolveReadableFileForIpc('~/project/card.html', options)
    assert.equal(file.realPath, await fs.promises.realpath(page))
    await rejectsWithCode(resolveReadableFileForIpc('~/other.html', options), 'EACCES')
  } finally {
    homeDir.mockRestore()
    fs.rmSync(home, { recursive: true, force: true })
  }
})

test('automatic text previews follow links only within the resolved workspace', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'preview-workspace-'))
  const root = path.join(dir, 'work')
  const sibling = path.join(dir, 'work-other')
  const workspaceRoot = path.join(dir, 'alias')
  const type = process.platform === 'win32' ? 'junction' : 'dir'

  try {
    fs.mkdirSync(root)
    fs.mkdirSync(sibling)
    fs.writeFileSync(path.join(root, 'card.html'), 'inside')
    fs.writeFileSync(path.join(sibling, 'card.html'), 'outside')
    fs.symlinkSync(root, workspaceRoot, type)
    fs.symlinkSync(root, path.join(root, 'local'), type)
    fs.symlinkSync(sibling, path.join(root, 'other'), type)

    const outside = path.join(workspaceRoot, 'other', 'card.html')
    await rejectsWithCode(resolveReadableFileForIpc(outside, { workspaceRoot }), 'EACCES')
    await rejectsWithCode(openTextPreviewForIpc(outside, workspaceRoot), 'EACCES')
    const local = path.join(workspaceRoot, 'local', 'card.html')
    for (const [file, scope, expected] of [[outside, undefined, 'outside'], [local, workspaceRoot, 'inside']] as const) {
      const { handle } = await openTextPreviewForIpc(file, scope)
      try {
        assert.equal(await handle.readFile('utf8'), expected)
      } finally {
        await handle.close()
      }
    }

    const open = fs.promises.open
    const spy = vi.spyOn(fs.promises, 'open').mockImplementationOnce(async target => {
      assert.equal(target, fs.realpathSync(path.join(root, 'card.html')))
      return open(outside, 'r')
    })
    try {
      await rejectsWithCode(openTextPreviewForIpc(local, workspaceRoot), 'EACCES')
    } finally {
      spy.mockRestore()
    }
  } finally {
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

test('resolveReadableFileForIpc blocks a link outside the home that resolves to a Hermes store', async () => {
  const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-desktop-creds-link-'))
  const hermesHome = path.join(tempDir, 'hermes-home')

  try {
    fs.mkdirSync(hermesHome)
    fs.writeFileSync(path.join(hermesHome, 'auth.json'), 'TOKEN_MARKER', 'utf8')
    setSensitiveHermesHome(hermesHome)

    const link = path.join(tempDir, 'innocent.json')

    if (!trySymlink(path.join(hermesHome, 'auth.json'), link, 'file')) {
      return
    }

    await rejectsWithCode(resolveReadableFileForIpc(link, { purpose: 'File preview' }), 'sensitive-file')
  } finally {
    setSensitiveHermesHome(null)
    fs.rmSync(tempDir, { recursive: true, force: true })
  }
})

test('resolveReadableFileForIpc blocks relocated Hermes stores read through their real path', async () => {
  const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-desktop-creds-moved-'))
  const hermesHome = path.join(tempDir, 'hermes-home')
  const workHome = path.join(tempDir, 'data', 'work-home')
  const vaultDir = path.join(tempDir, 'data', 'vault')
  const authFile = path.join(tempDir, 'data', 'auth-store.json')
  const envFile = path.join(tempDir, 'data', 'hermes-secrets')
  const workEnvFile = path.join(tempDir, 'data', 'work-secrets')

  try {
    fs.mkdirSync(path.join(hermesHome, 'profiles'), { recursive: true })
    fs.mkdirSync(workHome, { recursive: true })
    fs.mkdirSync(vaultDir, { recursive: true })
    fs.writeFileSync(path.join(workHome, 'auth.json'), 'TOKEN_MARKER', 'utf8')
    fs.writeFileSync(path.join(workHome, 'notes.md'), 'ok', 'utf8')
    fs.writeFileSync(path.join(vaultDir, 'vault.key'), 'TOKEN_MARKER', 'utf8')
    fs.writeFileSync(authFile, 'TOKEN_MARKER', 'utf8')
    fs.writeFileSync(envFile, 'TOKEN_MARKER', 'utf8')
    fs.writeFileSync(workEnvFile, 'TOKEN_MARKER', 'utf8')

    const linked =
      trySymlink(workHome, path.join(hermesHome, 'profiles', 'work'), 'junction') &&
      trySymlink(vaultDir, path.join(hermesHome, 'vault'), 'junction') &&
      trySymlink(authFile, path.join(hermesHome, 'auth.json'), 'file') &&
      trySymlink(envFile, path.join(hermesHome, '.env'), 'file') &&
      trySymlink(workEnvFile, path.join(workHome, '.env'), 'file')

    if (!linked) {
      return
    }

    setSensitiveHermesHome(hermesHome)

    for (const filePath of [
      path.join(workHome, 'auth.json'),
      path.join(vaultDir, 'vault.key'),
      authFile,
      envFile,
      workEnvFile
    ]) {
      await rejectsWithCode(resolveReadableFileForIpc(filePath, { purpose: 'File preview' }), 'sensitive-file')
    }

    const notes = path.join(workHome, 'notes.md')
    assert.equal((await resolveReadableFileForIpc(notes, { purpose: 'File preview' })).resolvedPath, notes)
  } finally {
    setSensitiveHermesHome(null)
    fs.rmSync(tempDir, { recursive: true, force: true })
  }
})

test('sensitiveFileBlockReason re-resolves relocated Hermes stores at most once per window', () => {
  const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-desktop-creds-ttl-'))
  const hermesHome = path.join(tempDir, 'hermes-home')
  const vaultDir = path.join(tempDir, 'data', 'vault')
  const notes = path.join(tempDir, 'project', 'notes.md')
  vi.useFakeTimers({ toFake: ['Date'] })
  const realpath = vi.spyOn(fs.realpathSync, 'native')

  try {
    fs.mkdirSync(path.join(hermesHome, 'profiles', 'work'), { recursive: true })
    fs.mkdirSync(vaultDir, { recursive: true })
    fs.mkdirSync(path.dirname(notes), { recursive: true })
    fs.writeFileSync(path.join(vaultDir, 'vault.key'), 'TOKEN_MARKER', 'utf8')
    fs.writeFileSync(notes, 'ok', 'utf8')
    setSensitiveHermesHome(hermesHome)
    assert.equal(sensitiveFileBlockReason(notes), null)

    const sweep = realpath.mock.calls.length

    for (let i = 0; i < 20; i++) {
      assert.equal(sensitiveFileBlockReason(notes), null)
    }

    assert.equal(realpath.mock.calls.length, sweep)

    if (!trySymlink(vaultDir, path.join(hermesHome, 'vault'), 'junction')) {
      return
    }

    vi.setSystemTime(Date.now() + 1_001)
    assert.ok(sensitiveFileBlockReason(path.join(vaultDir, 'vault.key')))
  } finally {
    realpath.mockRestore()
    vi.useRealTimers()
    setSensitiveHermesHome(null)
    fs.rmSync(tempDir, { recursive: true, force: true })
  }
})

test('resolveReadableFileForIpc blocks symlinks whose realpath is sensitive', async () => {
  const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-desktop-realpath-'))

  try {
    const envPath = path.join(tempDir, '.env')
    const linkPath = path.join(tempDir, 'safe-name.txt')
    fs.writeFileSync(envPath, 'SECRET_TOKEN=123', 'utf8')

    try {
      fs.symlinkSync(envPath, linkPath, 'file')
    } catch (error) {
      const code = error instanceof Object && 'code' in error ? error.code : undefined
    if (code === 'EPERM' || code === 'EACCES') {
        // symlink creation is not permitted on this platform — skip
        return
      }

      throw error
    }

    await rejectsWithCode(resolveReadableFileForIpc(linkPath, { purpose: 'File preview' }), 'sensitive-file')
  } finally {
    fs.rmSync(tempDir, { recursive: true, force: true })
  }
})

test('resolveDirectoryForIpc accepts directories and rejects invalid directory targets', async () => {
  const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-desktop-dir-'))

  try {
    const directory = path.join(tempDir, 'project')
    const filePath = path.join(tempDir, 'file.txt')
    fs.mkdirSync(directory)
    fs.writeFileSync(filePath, 'not a directory', 'utf8')

    const resolved = await resolveDirectoryForIpc(directory)
    assert.equal(resolved.resolvedPath, directory)
    assert.equal(resolved.stat.isDirectory(), true)

    await rejectsWithCode(resolveDirectoryForIpc(filePath), 'ENOTDIR')
    await rejectsWithCode(resolveDirectoryForIpc(path.join(tempDir, 'missing')), 'ENOENT')
    await rejectsWithCode(resolveDirectoryForIpc('\\\\?\\C:\\secret'), 'device-path')
  } finally {
    fs.rmSync(tempDir, { recursive: true, force: true })
  }
})

test('resolveDirectoryForIpc accepts directory symlinks or junctions', async () => {
  const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-desktop-dir-link-'))

  try {
    const directory = path.join(tempDir, 'actual-project')
    const linkPath = path.join(tempDir, 'linked-project')
    fs.mkdirSync(directory)

    try {
      fs.symlinkSync(directory, linkPath, process.platform === 'win32' ? 'junction' : 'dir')
    } catch (error) {
      const code = error instanceof Object && 'code' in error ? error.code : undefined
    if (code === 'EPERM' || code === 'EACCES') {
        // directory symlink creation is not permitted on this platform — skip
        return
      }

      throw error
    }

    const resolved = await resolveDirectoryForIpc(linkPath)
    assert.equal(resolved.resolvedPath, linkPath)
    assert.equal(resolved.stat.isDirectory(), true)
  } finally {
    fs.rmSync(tempDir, { recursive: true, force: true })
  }
})

// ---------------------------------------------------------------------------
// homeRelativeAttachmentCandidates (#115609)
// ---------------------------------------------------------------------------

test('homeRelativeAttachmentCandidates tries the home dir and the HERMES_HOME attachments dir', () => {
  const candidates = homeRelativeAttachmentCandidates(
    'AppData/Local/hermes/attachments/foo.xlsx',
    '/Users/alice',
    '/Users/alice/AppData/Local/hermes'
  )

  assert.deepEqual(candidates, [
    path.join('/Users/alice', 'AppData/Local/hermes/attachments/foo.xlsx'),
    path.join('/Users/alice/AppData/Local/hermes', 'attachments', 'foo.xlsx')
  ])
})

test('homeRelativeAttachmentCandidates normalizes Windows backslashes before joining', () => {
  const candidates = homeRelativeAttachmentCandidates(
    'AppData\\Local\\hermes\\attachments\\foo.xlsx',
    '/Users/alice',
    '/Users/alice/.hermes'
  )

  assert.equal(candidates[0], path.join('/Users/alice', 'AppData/Local/hermes/attachments/foo.xlsx'))
})

test('homeRelativeAttachmentCandidates returns nothing for an absolute path', () => {
  assert.deepEqual(
    homeRelativeAttachmentCandidates('/already/absolute/foo.xlsx', '/Users/alice', '/Users/alice/.hermes'),
    []
  )
})

test('homeRelativeAttachmentCandidates returns nothing for a file: URL', () => {
  assert.deepEqual(
    homeRelativeAttachmentCandidates('file:///already/resolved/foo.xlsx', '/Users/alice', '/Users/alice/.hermes'),
    []
  )
})

test('homeRelativeAttachmentCandidates returns nothing for empty input', () => {
  assert.deepEqual(homeRelativeAttachmentCandidates('', '/Users/alice', '/Users/alice/.hermes'), [])
  assert.deepEqual(homeRelativeAttachmentCandidates('   ', '/Users/alice', '/Users/alice/.hermes'), [])
})

test('homeRelativeAttachmentCandidates second candidate falls back to basename only', () => {
  // A ref that lost its directory prefix entirely still has a shot via the
  // well-known attachments dir + basename, matching the reported repro shape.
  const candidates = homeRelativeAttachmentCandidates('foo.xlsx', '/Users/alice', '/Users/alice/.hermes')

  assert.deepEqual(candidates, [
    path.join('/Users/alice', 'foo.xlsx'),
    path.join('/Users/alice/.hermes', 'attachments', 'foo.xlsx')
  ])
})

test('isMissingFileError classifies ENOENT/ENOTDIR as expected preview-read outcomes', () => {
  const missing = new Error('Text preview failed: file does not exist.')

  ;(missing as NodeJS.ErrnoException).code = 'ENOENT'
  assert.equal(isMissingFileError(missing), true)

  const missingDir = new Error('Text preview failed: file does not exist.')

  ;(missingDir as NodeJS.ErrnoException).code = 'ENOTDIR'
  assert.equal(isMissingFileError(missingDir), true)

  // Everything else — permission, size, invalid path — is a real error and
  // must keep rejecting so the renderer sees it as a genuine failure.
  for (const code of ['EACCES', 'EFBIG', 'EISDIR', 'invalid-path', 'sensitive-file', undefined]) {
    const error = new Error('some read failure')

    if (code !== undefined) {
      ;(error as NodeJS.ErrnoException).code = code
    }

    assert.equal(isMissingFileError(error), false, `code ${String(code)} must not be treated as missing-file`)
  }

  assert.equal(isMissingFileError(null), false)
  assert.equal(isMissingFileError('ENOENT'), false)
  assert.equal(isMissingFileError({ code: 'ENOENT' }), true)
  assert.equal(isMissingFileError({ code: 'EACCES' }), false)
})

test('missingFileResult builds the structured missing-file IPC answer', () => {
  const error = new Error("ENOENT: no such file or directory, open '/tmp/gone.txt'")

  ;(error as NodeJS.ErrnoException).code = 'ENOENT'

  assert.deepEqual(missingFileResult('/tmp/gone.txt', error), {
    ok: false,
    error: 'ENOENT',
    message: "ENOENT: no such file or directory, open '/tmp/gone.txt'",
    path: '/tmp/gone.txt'
  })

  // A non-Error throw (e.g. a string from a lower layer) still yields the
  // same shape with a fallback message and code.
  assert.deepEqual(missingFileResult(null, 'boom'), {
    ok: false,
    error: 'ENOENT',
    message: 'File does not exist.',
    path: ''
  })

  // The path echoes what was REQUESTED (not resolved) so the renderer can
  // match it back to the tab that probed it.
  const url = 'file:///tmp/gone.txt'
  assert.equal(missingFileResult(url, { code: 'ENOTDIR' }).path, url)
})

test.skipIf(path.sep !== '/')('decoded preview retries cannot add a second leading separator', async () => {
  const stat = vi.spyOn(fs.promises, 'stat').mockRejectedValue(new Error('missing'))

  try {
    const raw = '/%2Fnas/share/notes.txt'
    await resolvePreviewFilePath(raw, raw, '/', '/', '/', true)
    assert.ok(stat.mock.calls.length > 0)
    assert.ok(stat.mock.calls.every(([name]) => name === raw))
  } finally {
    stat.mockRestore()
  }
})

test('a path:line link opens the file, unless a file really has that name', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-line-link-'))

  try {
    const file = path.join(dir, 'main.py')
    fs.writeFileSync(file, 'x')
    const open = (raw: string) => resolvePreviewFilePath(raw, raw, dir, dir, dir, true)

    for (const ref of [`${file}:42`, `${file}:42:3`, `${file}#L42-L58`, 'main.py:42']) {
      assert.equal(await open(ref), file, ref)
    }

    assert.equal(await open(path.join(dir, 'gone.py:42')), path.join(dir, 'gone.py:42'))

    // ':' is not legal in Windows file names, so the literal-name half is '#' only.
    const literal = path.join(dir, 'main.py#L1')
    fs.writeFileSync(literal, 'y')
    assert.equal(await open(literal), literal)
  } finally {
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

// Runs `change` after every path check has passed and before the file is read.
const fsChangingAfterChecks = (change: () => void) =>
  ({
    ...fs,
    promises: {
      ...fs.promises,
      access: async (...args: Parameters<typeof fs.promises.access>) => {
        await fs.promises.access(...args)
        change()
      }
    }
  }) as typeof fs

test('readFileDataUrlForIpc refuses a file that grows past the cap after the check', async () => {
  const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-data-url-grow-'))

  try {
    const image = path.join(tempDir, 'shot.png')
    fs.writeFileSync(image, 'small')

    await assert.rejects(
      readFileDataUrlForIpc(image, {
        fs: fsChangingAfterChecks(() => fs.appendFileSync(image, 'x'.repeat(64))),
        maxBytes: 16,
        mimeType: 'image/png',
        purpose: 'File preview'
      }),
      /changed while opening/
    )
  } finally {
    fs.rmSync(tempDir, { recursive: true, force: true })
  }
})

// Windows can report different ids for a path and a handle, so the swap check is off there.
test.skipIf(process.platform === 'win32')('readFileDataUrlForIpc refuses a file swapped in late', async () => {
  const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-data-url-swap-'))

  try {
    const image = path.join(tempDir, 'shot.png')
    const other = path.join(tempDir, '.env')
    fs.writeFileSync(image, 'image')
    fs.writeFileSync(other, 'KEY=tok-TEST')

    await assert.rejects(
      readFileDataUrlForIpc(image, {
        fs: fsChangingAfterChecks(() => {
          fs.rmSync(image)
          fs.symlinkSync(other, image)
        }),
        maxBytes: 1024,
        mimeType: 'image/png',
        purpose: 'File preview'
      }),
      /changed while opening/
    )
  } finally {
    fs.rmSync(tempDir, { recursive: true, force: true })
  }
})

test.each([
  ['grows', (file: string) => fs.appendFileSync(file, 'x'.repeat(64)), 'small'],
  ['shrinks', (file: string) => fs.truncateSync(file, 2), 'sm']
])('readFileDataUrlForIpc keeps to the opened size when the file %s before the read', async (_name, change, text) => {
  const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-data-url-bound-'))
  const image = path.join(tempDir, 'shot.png')
  const open = fs.promises.open
  let closed = false

  // The open handle reports its size, then the file changes under it.
  const spy = vi.spyOn(fs.promises, 'open').mockImplementation(async (...args) => {
    const handle = await open(...args)
    const stat = handle.stat.bind(handle)
    const close = handle.close.bind(handle)

    return Object.assign(handle, {
      close: async () => {
        closed = true
        await close()
      },
      stat: async () => {
        const opened = await stat()
        change(image)

        return opened
      }
    })
  })

  try {
    fs.writeFileSync(image, 'small')

    const url = await readFileDataUrlForIpc(image, { maxBytes: 16, mimeType: 'image/png', purpose: 'File preview' })

    expect(Buffer.from(url.split(',')[1], 'base64').toString()).toBe(text)
    expect(closed).toBe(true)
  } finally {
    spy.mockRestore()
    fs.rmSync(tempDir, { recursive: true, force: true })
  }
})

test('readFileDataUrlForIpc decodes percent-encoded filenames on ENOENT without allowing traversal', async () => {
  const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-data-url-decode-'))

  try {
    const spaced = path.join(tempDir, 'Screenshot 2026-12-07.png')
    const pngBytes = Buffer.from('fake-png-bytes')
    fs.writeFileSync(spaced, pngBytes)

    const encodedPath = path.join(tempDir, 'Screenshot%202026-12-07.png')
    const dataUrl = await readFileDataUrlForIpc(encodedPath, {
      maxBytes: 1024,
      mimeType: 'image/png',
      purpose: 'Chat image'
    })

    assert.equal(dataUrl, `data:image/png;base64,${pngBytes.toString('base64')}`)

    // An exact literal filename with %20 on disk still wins over the decoded form.
    const literalBytes = Buffer.from('literal-percent-bytes')
    fs.writeFileSync(encodedPath, literalBytes)
    const literalDataUrl = await readFileDataUrlForIpc(encodedPath, {
      maxBytes: 1024,
      mimeType: 'image/png',
      purpose: 'Chat image'
    })
    assert.equal(literalDataUrl, `data:image/png;base64,${literalBytes.toString('base64')}`)

    // Encoded path separators or traversal segments must never be decoded.
    const nested = path.join(tempDir, 'sub')
    fs.mkdirSync(nested)
    await rejectsWithCode(
      readFileDataUrlForIpc(`${nested}${path.sep}%2e%2e%2fScreenshot%202026-12-07.png`, {
        maxBytes: 1024,
        mimeType: 'image/png',
        purpose: 'Chat image'
      }),
      'ENOENT'
    )

    // A1: a path whose percent-decoding introduces a scheme (`file://`) without
    // changing separator count must never be re-resolved as fresh IPC input.
    const schemePrefixed = `file%3A//${spaced}`
    await rejectsWithCode(
      readFileDataUrlForIpc(schemePrefixed, {
        baseDir: tempDir,
        maxBytes: 1024,
        mimeType: 'image/png',
        purpose: 'Chat image'
      }),
      'ENOENT'
    )

    // A2: ENOTDIR (encoded parent is a regular file while decoded parent is a
    // directory) must preserve ENOTDIR instead of retrying the decoded sibling.
    const encodedParentFile = path.join(tempDir, 'dir%20one')
    const decodedParentDir = path.join(tempDir, 'dir one')
    fs.writeFileSync(encodedParentFile, 'not a dir')
    fs.mkdirSync(decodedParentDir)
    fs.writeFileSync(path.join(decodedParentDir, 'shot.png'), pngBytes)
    await rejectsWithCode(
      readFileDataUrlForIpc(path.join(encodedParentFile, 'shot.png'), {
        maxBytes: 1024,
        mimeType: 'image/png',
        purpose: 'Chat image'
      }),
      'ENOTDIR'
    )

    // A8: decoded candidates must still pass rejectUnsafePathSyntax before any stat.
    const statCalls: string[] = []
    const spyFs = {
      promises: {
        ...fs.promises,
        stat: (async (target: fs.PathLike) => {
          statCalls.push(String(target))

          return fs.promises.stat(target)
        }) as typeof fs.promises.stat
      }
    } as typeof fs
    await rejectsWithCode(
      readFileDataUrlForIpc(path.join(tempDir, 'globalroot', 'dev%69ce', 'shot.png'), {
        fs: spyFs,
        maxBytes: 1024,
        mimeType: 'image/png',
        purpose: 'Chat image'
      }),
      'device-path'
    )
    assert.equal(
      statCalls.some(entry => entry.toLowerCase().includes('/globalroot/device/')),
      false,
      'decoded device path must be blocked before stat'
    )

    // A9: resolver-supplied baseDir prefixes stay literal; only caller-supplied
    // path segments are percent-decoded.
    const encodedBase = path.join(tempDir, 'run%201')
    const decodedBase = path.join(tempDir, 'run 1')
    fs.mkdirSync(encodedBase)
    fs.mkdirSync(decodedBase)
    fs.writeFileSync(path.join(decodedBase, 'shot.png'), pngBytes)
    fs.writeFileSync(path.join(decodedBase, 'shot 2.png'), pngBytes)
    fs.writeFileSync(path.join(encodedBase, 'local shot.png'), pngBytes)

    await rejectsWithCode(
      readFileDataUrlForIpc('shot.png', {
        baseDir: encodedBase,
        maxBytes: 1024,
        mimeType: 'image/png',
        purpose: 'Chat image'
      }),
      'ENOENT'
    )
    await rejectsWithCode(
      readFileDataUrlForIpc('shot%202.png', {
        baseDir: encodedBase,
        maxBytes: 1024,
        mimeType: 'image/png',
        purpose: 'Chat image'
      }),
      'ENOENT'
    )
    const relativeDecoded = await readFileDataUrlForIpc('local%20shot.png', {
      baseDir: encodedBase,
      maxBytes: 1024,
      mimeType: 'image/png',
      purpose: 'Chat image'
    })
    assert.equal(relativeDecoded, `data:image/png;base64,${pngBytes.toString('base64')}`)

    // A10: a relative path with literal `..` escaping baseDir still decodes the
    // caller-supplied tail while keeping any shared resolver prefix literal.
    const siblingShared = path.join(tempDir, 'shared')
    fs.mkdirSync(siblingShared)
    fs.writeFileSync(path.join(siblingShared, 'shot 1.png'), pngBytes)
    const escapedRelative = await readFileDataUrlForIpc('../shared/shot%201.png', {
      baseDir: encodedBase,
      maxBytes: 1024,
      mimeType: 'image/png',
      purpose: 'Chat image'
    })
    assert.equal(escapedRelative, `data:image/png;base64,${pngBytes.toString('base64')}`)

    // Walking up into an ancestor of baseDir (all segments came from baseDir)
    // must never decode baseDir's own segments.
    const nestedBase = path.join(encodedBase, 'nested')
    fs.mkdirSync(nestedBase)
    await rejectsWithCode(
      readFileDataUrlForIpc('sub%201/../..', {
        baseDir: nestedBase,
        maxBytes: 1024,
        mimeType: 'image/png',
        purpose: 'Chat image'
      }),
      'EISDIR'
    )
    const missingEncodedParent = path.join(tempDir, 'ghost%20dir')
    fs.writeFileSync(path.join(tempDir, 'ghost dir'), pngBytes)
    await rejectsWithCode(
      readFileDataUrlForIpc('sub%201/../..', {
        baseDir: path.join(missingEncodedParent, 'nested'),
        maxBytes: 1024,
        mimeType: 'image/png',
        purpose: 'Chat image'
      }),
      'ENOENT'
    )

    // A11: on POSIX, a backslash inside baseDir is a literal filename character,
    // not a separator, so commonDirectoryPrefix splits on path.sep.
    if (process.platform !== 'win32') {
      const backslashBase = path.join(tempDir, 'team\\captures')
      fs.mkdirSync(backslashBase)
      fs.writeFileSync(path.join(backslashBase, 'shot 1.png'), pngBytes)
      const fromBackslashBase = await readFileDataUrlForIpc('shot%201.png', {
        baseDir: backslashBase,
        maxBytes: 1024,
        mimeType: 'image/png',
        purpose: 'Chat image'
      })
      assert.equal(fromBackslashBase, `data:image/png;base64,${pngBytes.toString('base64')}`)
    }
  } finally {
    fs.rmSync(tempDir, { recursive: true, force: true })
  }
})
