import fs from 'node:fs'
import path from 'node:path'

import { modeIsRemoteLike } from './connection-config'
import { sanitizeConnectionProfiles } from './connection-profiles'
import { tightenSecretFileMode, writeSecretFileAtomic } from './hardening'

export function connectionFileStamp(stat: fs.Stats): string {
  return `${stat.mtimeMs}:${stat.size}:${stat.ino}`
}

// connection.json on disk: the remote gateway token next to its URL and SSH
// host/user/keyPath. Electron-free so the file's permissions can be tested on
// real files. Main supplies the path and owns one cache for all its readers.

const localConfig = () => ({ mode: 'local', remote: {}, profiles: {} })

export function createConnectionConfigStore(file: string) {
  type Config = ReturnType<typeof readConnectionConfigFile>
  let cache: Config | null = null
  let cacheStamp: string | null = null

  function read(strict = false) {
    let stamp: string | null

    try {
      stamp = connectionFileStamp(fs.statSync(file))
    } catch (error) {
      const missing = (error as NodeJS.ErrnoException).code === 'ENOENT'
      if (!missing && strict) {
        cacheStamp = null
        throw error
      }
      stamp = missing ? 'missing' : null
    }

    if (!strict && stamp !== null && cache && cacheStamp === stamp) {
      return cache
    }

    // Only cache a real read, including the documented missing/malformed
    // fallback. A transient I/O failure must not satisfy a later strict lookup.
    cacheStamp = null
    try {
      cache = readConnectionConfigFile(file, true)
      cacheStamp = stamp

      return cache
    } catch (error) {
      if (strict) {
        throw error
      }

      return localConfig()
    }
  }

  return {
    file,
    read: () => read(),
    localFallback() {
      cacheStamp = null

      return localConfig()
    },
    readObserved: (stamp: string | null) => (stamp !== null && cache && cacheStamp === stamp ? cache : read(true)),
    write(config: Config) {
      writeConnectionConfigFile(file, config)
      cache = config
      cacheStamp = connectionFileStamp(fs.statSync(file))
    }
  }
}

export function readConnectionConfigFile(filePath: string, strict = false) {
  let config = localConfig()

  try {
    const raw = fs.readFileSync(filePath, 'utf8')
    // Tighten an install written before this file was owner-only. Every write
    // now goes out at 0600, but a file already on disk keeps its old 0644 bits
    // until something chmods it, and waiting for the user's next Settings save
    // would leave it group/other-readable indefinitely. Runs on a cache miss
    // only (once per launch, plus after an external edit); chmod moves ctime,
    // not mtime, so it cannot invalidate the cache it sits inside.
    //
    // Deliberately BEFORE JSON.parse, not after: a truncated or hand-mangled
    // connection.json still contains the token bytes, and parse throws into the
    // catch below, which swallows the error and falls back to local mode. With
    // the tighten after the parse, exactly the file that is both corrupt AND
    // world-readable would be the one file never tightened — and nothing would
    // ever retry it, because the fallback config is not written back. The chmod
    // needs only the path, so it has no reason to wait for valid JSON.
    tightenSecretFileMode(filePath)

    const parsed = JSON.parse(raw)

    // NOT done here: migrating a legacy non-safeStorage token payload to
    // ciphertext at rest. Deferred deliberately — it has to honor the opt-in
    // plaintext choice PR #62319 adds (re-encrypting it converts a portable
    // credential into a keychain-bound one and can lose the token), write
    // through sanitizeConnectionProfiles below rather than persisting raw
    // `parsed`, and tell the user to ROTATE, since every existing backup copy
    // still holds the old secret. Do not add it without those three.

    if (parsed && typeof parsed === 'object') {
      const remote = parsed.remote && typeof parsed.remote === 'object' ? parsed.remote : {}
      // authMode lives on the remote sub-object: 'oauth' (cookie + ws-ticket)
      // or 'token' (legacy static session token). Default to 'token' for
      // backward compatibility with configs written before OAuth support.
      remote.authMode = remote.authMode === 'oauth' ? 'oauth' : 'token'
      config = {
        mode: parsed.mode === 'ssh' ? 'ssh' : modeIsRemoteLike(parsed.mode) ? parsed.mode : 'local',
        remote,
        // Per-profile remote overrides: each profile may point at its own
        // backend (local spawn or its own remote URL). Preserved verbatim so
        // profileRemoteOverride() can resolve them; normalized lazily on save.
        profiles: sanitizeConnectionProfiles(parsed.profiles)
      }
    }
  } catch (error) {
    if (strict && !(error instanceof SyntaxError) && (error as NodeJS.ErrnoException).code !== 'ENOENT') {
      throw error
    }
    // Missing or malformed connection settings should fall back to local.
  }

  return config
}

export function writeConnectionConfigFile(filePath: string, config: unknown): void {
  fs.mkdirSync(path.dirname(filePath), { recursive: true })
  // Owner-only, not writeFileAtomic: this is the single choke point for every
  // connection.json write (the IPC save/apply handlers and
  // persistSshConnectionToken all land here), and the file carries the
  // safeStorage-encrypted gateway token plus its URL and SSH host/user/keyPath.
  // safeStorage keeps the token opaque; 0600 keeps the whole record — and the
  // fields that are NOT encrypted — off other local accounts, matching
  // native-oauth-tokens.json and desktop-installation.json.
  writeSecretFileAtomic(filePath, JSON.stringify(config, null, 2))
}
