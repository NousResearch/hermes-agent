import { execFile, execFileSync } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'

// Relative, not `@hermes/shared`: the electron bundle is built by esbuild with
// no tsconfig path resolution (see scripts/bundle-electron-main.mjs), so a bare
// specifier would typecheck and then fail to bundle.
import {
  clampDataUrlReadMaxMb,
  DATA_URL_READ_DEFAULT_MAX_MB,
  DATA_URL_READ_MAX_MAX_MB,
  DATA_URL_READ_MIN_MAX_MB
} from '../../shared/src/data-url-read-max'
import { withoutLineReference } from '../../shared/src/file-url'

import { pathKind } from './fs-probes'
import { percentDecodedResolvedPathCandidate } from './percent-path-candidate'
import { shellMessages } from './shell-wording'

const DEFAULT_FETCH_TIMEOUT_MS = 30_000
// Remote file.attach sends one base64 JSON-RPC frame. Cap the dedicated attach
// reader so the payload still fits uvicorn's raised ws_max_size (384 MiB)
// after base64 + framing. Preview stays on the Settings-configurable path.
const ATTACHMENT_UPLOAD_DEFAULT_MAX_BYTES = 256 * 1024 * 1024
const TEXT_PREVIEW_SOURCE_MAX_BYTES = 64 * 1024 * 1024
// Renderer-supplied composer writes (pasted/dropped images, large text pastes)
// land on disk under userData/HERMES_HOME; cap them like the attach reader so
// one IPC call can't allocate or write unbounded bytes in the main process.
const COMPOSER_IMAGE_MAX_BYTES = ATTACHMENT_UPLOAD_DEFAULT_MAX_BYTES
const COMPOSER_PASTE_MAX_BYTES = TEXT_PREVIEW_SOURCE_MAX_BYTES

function dataUrlReadMaxBytesFromMb(maxMb) {
  return clampDataUrlReadMaxMb(maxMb) * 1024 * 1024
}

const SAFE_ENV_SUFFIXES = new Set(['dist', 'example', 'sample', 'template'])
const SENSITIVE_EXTENSIONS = new Set(['.kdbx', '.p12', '.pem', '.pfx'])

// Credential stores under a Hermes home or a profile home, relative POSIX paths.
// Mirrors agent/file_safety.py _CREDENTIAL_FILE_NAMES / _READ_DENIED_DIRS (the
// canonical read guard) plus hermes_cli/home_data_layout.py SECRET_CACHE_STORES.
const HERMES_CREDENTIAL_FILES = new Set([
  '.env',
  'auth.json',
  'auth.lock',
  '.anthropic_oauth.json',
  'webhook_subscriptions.json',
  'auth/google_oauth.json',
  'bws_cache.json',
  'bws_cache.enc.json',
  'op_cache.json',
  'photon-sidecar.json',
  'cache/bws_cache.json',
  'cache/bws_cache.enc.json',
  'cache/op_cache.json',
  'runtime/photon-sidecar.json'
])

const HERMES_CREDENTIAL_DIRS = ['mcp-tokens', 'browser-profile', 'vault', 'webapp']

// Owner-only mode for userData files that carry credentials (the encrypted
// gateway token in connection.json, and the URL/SSH fields alongside it).
// connection.json was the odd one out: its two credential-bearing neighbours
// under userData are already 0600 — desktop-installation.json
// (desktop-installation.ts) and native-oauth-tokens.json (main.ts
// `_nativeTokenStoreIo`) — while connection.json was written with no mode at
// all and landed at the 0644 umask default. This makes the three consistent.
const SECRET_FILE_MODE = 0o600

// Windows equivalents of owner-only. A protected DACL naming the user, SYSTEM
// and Administrators is exactly what the OS puts on a file created with
// `mode: 0o600` since CPython 3.13 / modern Node installers: the machine can
// still back the file up and service it, and no other account can read it.
// Matched by SID because every non-English Windows localizes the names.
const WINDOWS_SYSTEM_SID = 'S-1-5-18'
const WINDOWS_ADMINISTRATORS_SID = 'S-1-5-32-544'
const WINDOWS_SID_RE = /^S-\d+(?:-\d+)+$/
const WINDOWS_SID_SCAN_RE = /S-\d+(?:-\d+)+/
// Bounded so a wedged ACL call can never hang the synchronous main process.
const WINDOWS_ACL_TIMEOUT_MS = 10_000

// The SID is the same for the life of the process; resolving it on every
// secret write would spawn `whoami` on each keystroke-driven config save.
// `undefined` = not asked yet, `null` = lookup failed (fall back to the name).
let cachedWindowsUserSid: null | string | undefined

// The encoding tag that marks a payload as OS-encrypted. One constant because
// the writer (encryptDesktopSecret, here) and the reader
// (decryptDesktopSecret, in main.ts) have to agree on the exact string across
// a file boundary, and the native-token store round-trips the same shape.
const SAFE_STORAGE_ENCODING = 'safeStorage'

interface SecretFileFs {
  chmodSync: typeof fs.chmodSync
  lstatSync: typeof fs.lstatSync
  renameSync: typeof fs.renameSync
  rmSync: typeof fs.rmSync
  writeFileSync: typeof fs.writeFileSync
}

type SecretFileExecFileSync = (file: string, args: readonly string[], options?: object) => Buffer | string
type SecretFileExecFile = (file: string, args: readonly string[], options: object) => Promise<Buffer | string>

interface SecretFileOptions {
  /** Test seam: use this SID instead of asking `whoami`. */
  currentUserSid?: string
  encoding?: BufferEncoding
  /** Test seam: identity used when the SID lookup fails. */
  env?: NodeJS.ProcessEnv
  /** Injectable so the Windows path is testable without mocking node:child_process. */
  execFileSync?: SecretFileExecFileSync
  fs?: SecretFileFs
  platform?: string
}

export type SecretFileAsyncOptions = Pick<SecretFileOptions, 'currentUserSid' | 'encoding' | 'env' | 'platform'> & {
  /** Injectable so the Windows path is testable off Windows. */
  execFile?: SecretFileExecFile
  /** Once aborted, the write never replaces `targetPath`. */
  signal?: AbortSignal
}

/** `%SystemRoot%\System32\whoami.exe`, so Git for Windows' GNU `whoami` cannot shadow it. */
function windowsWhoamiExecutable(env: NodeJS.ProcessEnv): string {
  const root = String(env.SystemRoot || env.SYSTEMROOT || env.windir || '').trim()

  return root ? path.win32.join(root, 'System32', 'whoami.exe') : 'whoami'
}

/** `DOMAIN\user` or `user`; icacls accepts either when a SID could not be resolved. */
function windowsFallbackUser(env: NodeJS.ProcessEnv): string {
  const user = String(env.USERNAME || env.USER || '').trim()

  if (!user) {
    return ''
  }

  const domain = String(env.USERDOMAIN || '').trim()

  return domain ? `${domain}\\${user}` : user
}

const WHOAMI_ARGS = ['/user', '/fo', 'csv', '/nh']
const WHOAMI_OPTIONS = { encoding: 'utf8' as const, timeout: WINDOWS_ACL_TIMEOUT_MS, windowsHide: true }

function parseWhoamiSid(output: string): string | null {
  const last = output.trim().split(',').pop()?.trim().replace(/^"|"$/g, '') || ''

  return WINDOWS_SID_RE.test(last) ? last : (output.match(WINDOWS_SID_SCAN_RE)?.[0] ?? null)
}

/** The protected owner/SYSTEM/Administrators DACL as an icacls argv; null when nobody can be named. */
function icaclsOwnerOnlyArgs(filePath: string, sid: string | null, env: NodeJS.ProcessEnv): string[] | null {
  const user = sid ? `*${sid}` : windowsFallbackUser(env)

  if (!user) {
    return null
  }

  return [
    String(filePath),
    '/inheritance:r',
    '/grant:r',
    `${user}:F`,
    '/grant:r',
    `*${WINDOWS_SYSTEM_SID}:F`,
    '/grant:r',
    `*${WINDOWS_ADMINISTRATORS_SID}:F`,
    '/L',
    '/Q'
  ]
}

/**
 * The current user's SID, or null when it cannot be resolved.
 *
 * `whoami /user /fo csv /nh` prints `"DOMAIN\user","S-1-5-21-…"` — parse the
 * last cell rather than any fixed column so a localized header/label cannot
 * break it. Injecting a runner or an explicit environment is a test-only path
 * and must not poison the module-level cache.
 */
function windowsUserSid(options: SecretFileOptions): string | null {
  if (options.currentUserSid !== undefined) {
    return options.currentUserSid || null
  }

  const cacheable = !options.execFileSync && !options.env

  if (cacheable && cachedWindowsUserSid !== undefined) {
    return cachedWindowsUserSid
  }

  const env = options.env || process.env
  let sid: null | string = null

  try {
    const whoami = windowsWhoamiExecutable(env)
    const raw = options.execFileSync
      ? options.execFileSync(whoami, WHOAMI_ARGS, WHOAMI_OPTIONS)
      : execFileSync(whoami, WHOAMI_ARGS, WHOAMI_OPTIONS)

    sid = parseWhoamiSid(String(raw))
  } catch {
    sid = null
  }

  if (cacheable) {
    cachedWindowsUserSid = sid
  }

  return sid
}

/**
 * Replace a Windows file's DACL with a protected one: no inherited permissions,
 * full control for the current user, SYSTEM and Administrators only.
 *
 * `icacls` is the same tool the rest of Hermes uses on Windows (see
 * `hermes_dir_acl.py` and `windows-sandbox-fallback.ts`). `/L` keeps a link
 * swapped in after the caller's lstat from being followed, `/Q` keeps normal
 * saves quiet, `windowsHide` stops a console flash, and the timeout bounds the
 * synchronous spawn so a wedged ACL service cannot hang the main process.
 *
 * SIDs (`*S-1-5-…`) are locale-independent; the `%USERDOMAIN%\%USERNAME%`
 * fallback only exists for a host where `whoami` is unavailable.
 */
function tightenWindowsSecretFileAcl(filePath: string, options: SecretFileOptions): boolean {
  const args = icaclsOwnerOnlyArgs(filePath, windowsUserSid(options), options.env || process.env)

  if (!args) {
    return false
  }

  try {
    const execOptions = { stdio: 'ignore' as const, timeout: WINDOWS_ACL_TIMEOUT_MS, windowsHide: true }

    if (options.execFileSync) {
      options.execFileSync('icacls', args, execOptions)
    } else {
      execFileSync('icacls', args, execOptions)
    }

    return true
  } catch {
    return false
  }
}

/**
 * Tighten an existing credential file to owner-only (0600 on POSIX, a
 * protected current-user/SYSTEM/Administrators DACL on Windows), returning
 * whether the file now has that protection.
 *
 * Exists because `fs.writeFileSync(path, data, { mode })` only applies `mode`
 * when it CREATES the file — rewriting an existing path silently keeps the old
 * bits. So a file already on disk at 0644 (every connection.json written
 * before this change, since that write passed no mode at all) needs an explicit
 * chmod; a fresh `mode:` alone would never tighten it.
 *
 * Guards match `readInstallationId` in desktop-installation.ts, which does the
 * same job for the sibling userData credential file: only ever touch a regular
 * file we own, never a symlink and never another user's file. Without them a
 * symlink planted at the path would send the chmod/ACL write to whatever it
 * resolves to.
 *
 * Never throws: a chmod or ACL write can legitimately fail (read-only mount,
 * file owned by another user, policy-blocked DACL), and failing to tighten a
 * file is not a reason to lose the user's configured gateway.
 */
function tightenSecretFileMode(filePath, options: SecretFileOptions = {}) {
  const fsImpl = options.fs || fs
  const platform = options.platform || process.platform

  try {
    const stat = fsImpl.lstatSync(filePath)

    if (!stat.isFile() || stat.isSymbolicLink()) {
      return false
    }

    if (platform === 'win32') {
      return tightenWindowsSecretFileAcl(filePath, options)
    }

    if (typeof process.getuid === 'function' && stat.uid !== process.getuid()) {
      return false
    }

    if ((stat.mode & 0o777) === SECRET_FILE_MODE) {
      return true
    }

    fsImpl.chmodSync(filePath, SECRET_FILE_MODE)

    return true
  } catch {
    return false
  }
}

/**
 * Atomically write a credential file, owner-only from the moment it is visible
 * at `targetPath`.
 *
 * The temp-then-rename dance is what makes the mode subtle: `renameSync` keeps
 * the TEMP file's permissions, so writing the temp at the default umask (0644)
 * hands those bits to the destination — and a crashed earlier write can leave
 * a stale temp file whose `mode:` will not be applied again. So the temp is
 * created with the private mode, checked/tightened (chmod on POSIX, DACL on
 * Windows) before the rename, and written over a removed path so a planted
 * symlink cannot redirect it. NTFS rename preserves the source file's explicit,
 * non-inherited DACL, so the destination is owner-only as soon as it appears.
 */
function writeSecretFileAtomic(targetPath, data, options: SecretFileOptions = {}) {
  const fsImpl = options.fs || fs
  const tmp = targetPath + '.tmp'

  fsImpl.rmSync(tmp, { force: true })
  fsImpl.writeFileSync(tmp, data, { encoding: options.encoding, mode: SECRET_FILE_MODE })
  tightenSecretFileMode(tmp, options)
  fsImpl.renameSync(tmp, targetPath)
}

const execFileText: SecretFileExecFile = async (file, args, options) =>
  (await promisify(execFile)(file, [...args], options)).stdout

// Shared by concurrent first writers. The sync path's answer is reused and vice versa.
let windowsUserSidLookup: null | Promise<null | string> = null

async function windowsUserSidAsync(options: SecretFileAsyncOptions): Promise<null | string> {
  if (options.currentUserSid !== undefined) {
    return options.currentUserSid || null
  }

  const env = options.env || process.env
  const run = options.execFile || execFileText
  const lookup = () => run(windowsWhoamiExecutable(env), WHOAMI_ARGS, WHOAMI_OPTIONS).then(raw => parseWhoamiSid(String(raw)), () => null)

  if (options.execFile || options.env) {
    return lookup()
  }

  if (cachedWindowsUserSid !== undefined) {
    return cachedWindowsUserSid
  }

  windowsUserSidLookup ??= lookup()
  cachedWindowsUserSid = await windowsUserSidLookup

  return cachedWindowsUserSid
}

/**
 * writeSecretFileAtomic for callers that run while the app is in use. Same
 * steps, order and result; the difference is that `icacls` (one process start
 * per write on Windows, seconds under antivirus) never holds the main process,
 * and with it every window. The caller must not overlap two writes of one
 * `targetPath`: they share its temp name. That name is not the sync writer's,
 * so a sync write may take over from one still waiting here (see `signal`).
 */
async function writeSecretFileAtomicAsync(targetPath: string, data: string, options: SecretFileAsyncOptions = {}): Promise<void> {
  const tmp = targetPath + '.staged.tmp'

  await fs.promises.rm(tmp, { force: true })
  await fs.promises.writeFile(tmp, data, { encoding: options.encoding, mode: SECRET_FILE_MODE })

  if ((options.platform || process.platform) === 'win32') {
    const env = options.env || process.env
    const args = icaclsOwnerOnlyArgs(tmp, await windowsUserSidAsync(options), env)

    if (args) {
      // A DACL that cannot be set does not lose the write, as in tightenSecretFileMode.
      await (options.execFile || execFileText)('icacls', args, { timeout: WINDOWS_ACL_TIMEOUT_MS, windowsHide: true }).catch(() => '')
    }
  } else {
    tightenSecretFileMode(tmp, { platform: options.platform })
  }

  // In line with the check: a rename left to the thread pool could land after a write that took over.
  if (!options.signal?.aborted) {
    fs.renameSync(tmp, targetPath)
  }
}

function resolveTimeoutMs(timeoutMs, fallbackMs = DEFAULT_FETCH_TIMEOUT_MS) {
  const fallback =
    Number.isFinite(fallbackMs) && Number(fallbackMs) > 0 ? Math.round(Number(fallbackMs)) : DEFAULT_FETCH_TIMEOUT_MS

  const parsed = Number(timeoutMs)

  if (Number.isFinite(parsed) && parsed > 0) {
    return Math.round(parsed)
  }

  return fallback
}

function encryptDesktopSecret(value, safeStorageApi, options: { allowPlainText?: boolean } = {}) {
  const raw = String(value || '')

  if (!raw) {
    return null
  }

  // Opt-in escape hatch for keyring-less Linux (e.g. Hyprland/Sway with no
  // GNOME Keyring or KWallet): the renderer sets this once the user confirms
  // the plain-text storage prompt in Settings → Gateway.
  const allowPlainText = options?.allowPlainText === true

  let encryptionAvailable = false

  try {
    encryptionAvailable = Boolean(safeStorageApi?.isEncryptionAvailable?.())
  } catch {
    encryptionAvailable = false
  }

  if (!encryptionAvailable) {
    // Only downgrade to plain text when the user has explicitly opted in;
    // decryptDesktopSecret returns the raw value for any non-'safeStorage'
    // encoding, so this round-trips without any decrypt-side change.
    if (allowPlainText) {
      return { encoding: 'plain', value: raw }
    }

    throw new Error(
      'Secure token storage is unavailable (no OS keyring service was found), so Hermes Desktop cannot save remote gateway tokens. ' +
        'Either enable an OS keyring (e.g. GNOME Keyring or KWallet providing org.freedesktop.secrets) and try again, ' +
        shellMessages.plainTextStoragePrompt() +
        'or set HERMES_DESKTOP_REMOTE_URL and HERMES_DESKTOP_REMOTE_TOKEN in your environment.'
    )
  }

  try {
    return {
      encoding: SAFE_STORAGE_ENCODING,
      value: safeStorageApi.encryptString(raw).toString('base64')
    }
  } catch (error) {
    const detail = error instanceof Error && error.message ? ` (${error.message})` : ''
    throw new Error(
      `Failed to encrypt the remote gateway token for secure storage${detail}. ` +
        'Set HERMES_DESKTOP_REMOTE_URL and HERMES_DESKTOP_REMOTE_TOKEN in your environment as a fallback.'
    )
  }
}

// Keyring-less Linux (e.g. Hyprland/Sway with no GNOME Keyring or KWallet):
// `--password-store=basic` selects Electron's built-in "basic" backend, but
// Electron only counts it as available once setUsePlainTextEncryption(true) is
// called. The caller runs this on whenReady, before createWindow() and anything
// that could touch safeStorage, so the switch takes effect for the whole run.
//
// Semantics are deliberately narrow: only linux, only the exact 'basic' switch
// value (never 'gnome-libsecret', 'kwallet', '', etc.), and only when the
// method exists (older/mocked safeStorage may lack it) and does not throw.
// Anything else is a no-op. Returns true only when it actually flipped the flag,
// so the caller (and tests) can distinguish "enabled" from "left untouched".
// Never throws: a failure here is non-fatal — encryption simply stays
// unavailable and the user can fall back to the plain-text opt-in or the
// HERMES_DESKTOP_REMOTE_* env vars.
function enableBasicPasswordStoreEncryption({ platform, passwordStoreSwitch, safeStorageApi }: any = {}) {
  if (platform !== 'linux' || passwordStoreSwitch !== 'basic') {
    return false
  }

  try {
    if (typeof safeStorageApi?.setUsePlainTextEncryption === 'function') {
      safeStorageApi.setUsePlainTextEncryption(true)

      return true
    }
  } catch {
    // Non-fatal: fall through and report that encryption was not enabled.
  }

  return false
}

// The token-persistence seam shared by the connection-config save/apply IPC
// path. Given the incoming edit, decide what token block to persist:
//   - No incoming token: keep the existing block's token untouched (edits that
//     don't retype the token must not clear it).
//   - persistToken false (the transient test-connection path): store the raw
//     value as a plain block WITHOUT touching secure storage — it is never
//     written to disk, so there is nothing to protect.
//   - Otherwise: run the incoming token through the injected encryptSecret
//     (encryptDesktopSecret in production), forwarding the plain-text opt-in.
//
// The plain-text opt-in is coerced with `=== true` HERE so the strictness lives
// in one place: a truthy-but-not-true value (1, 'yes', etc.) must NOT silently
// enable plain-text storage. Callers pass `allowPlainText` through raw.
function resolvePersistedRemoteToken({
  incomingToken,
  persistToken,
  existingToken,
  allowPlainText,
  encryptSecret
}: any = {}) {
  if (!incomingToken) {
    return existingToken
  }

  if (!persistToken) {
    return { encoding: 'plain', value: incomingToken }
  }

  return encryptSecret(incomingToken, { allowPlainText: allowPlainText === true })
}

// The renderer-facing "the saved token is in plain text" warning signal for the
// connection-config IPC path. Plain text is the CHOSEN mode while keychain
// encryption is opted out — probeSecureTokenStorage reports availability in
// that mode on purpose — so the warning fires only for the genuinely degraded
// state: the token is plain AND the machine cannot secure it (the keyring-less
// opt-in path). The env override supplies its token from the environment, not
// the saved block, so it never warns; `secureTokenStorage === false` is matched
// strictly so an absent signal never manufactures a warning.
function resolveRemoteTokenPlainText({ envOverride, token, secureTokenStorage }: any = {}) {
  if (envOverride) {
    return false
  }

  return token?.encoding === 'plain' && secureTokenStorage === false
}

function normalizeSensitivePath(filePath) {
  return String(filePath || '')
    .replace(/\\/g, '/')
    .toLowerCase()
}

let hermesHomes: string[] = []
// Store targets only move when a home, profile or store is re-linked, so the
// realpath sweep runs at most once per window instead of on every preview,
// media-stream and image read (~17 realpaths per home and profile, one more per
// store found). A folder rename always sweeps.
const RELOCATED_STORES_TTL_MS = 1000
let relocatedStoresCache: null | { at: number; stores: string[] } = null

/** Register the Hermes home whose credential stores (and every profile's under
 *  `profiles/<name>/`) preview reads must refuse. Both the given spelling and
 *  its realpath are kept, since callers check the requested and the real path. */
function setSensitiveHermesHome(hermesHome: null | string | undefined) {
  relocatedStoresCache = null

  if (!hermesHome) {
    hermesHomes = []

    return
  }

  const homes = [path.resolve(hermesHome)]
  const real = realpathOrNull(hermesHome)

  if (real) {
    homes.push(real)
  }

  hermesHomes = [...new Set(homes)]
}

/** The Hermes homes registered with `setSensitiveHermesHome` (given spelling and realpath). */
function sensitiveHermesHomes(): readonly string[] {
  return hermesHomes
}

function realpathOrNull(filePath: string): null | string {
  try {
    return fs.realpathSync.native(filePath)
  } catch {
    return null
  }
}

function credentialStoreRel(normalized: string, root: string): null | string {
  if (!normalized.startsWith(`${root}/`)) {
    return null
  }

  const fromRoot = normalized.slice(root.length + 1)

  return fromRoot.match(/^profiles\/[^/]+\/(.+)$/)?.[1] ?? fromRoot
}

function isCredentialStoreRel(rel: string): boolean {
  return HERMES_CREDENTIAL_FILES.has(rel) || HERMES_CREDENTIAL_DIRS.some(dir => rel === dir || rel.startsWith(`${dir}/`))
}

// Where each home's and profile's stores really live: a symlinked profile home,
// vault/ or auth.json puts the secret outside every registered root, so the
// lexical match alone would let its real path through (Python's read guard
// resolves the same targets). The store's own path is listed too, as registered
// and under its real folder: a folder rename breaks the link there, not at the target.
function relocatedCredentialStores(): string[] {
  const now = Date.now()

  if (relocatedStoresCache && now - relocatedStoresCache.at < RELOCATED_STORES_TTL_MS) {
    return relocatedStoresCache.stores
  }

  const found = new Set<string>()

  for (const home of hermesHomes) {
    let profiles: string[] = []

    try {
      profiles = fs.readdirSync(path.join(home, 'profiles')).map(name => path.join(home, 'profiles', name))
    } catch {
      // No profiles directory.
    }

    for (const base of [home, ...profiles]) {
      for (const rel of [...HERMES_CREDENTIAL_FILES, ...HERMES_CREDENTIAL_DIRS]) {
        const store = path.join(base, rel)
        const real = realpathOrNull(store)

        if (real) {
          const folder = realpathOrNull(path.dirname(store)) ?? path.dirname(store)

          for (const spelling of [store, path.join(folder, path.basename(store)), real]) {
            found.add(normalizeSensitivePath(spelling).replace(/\/+$/, ''))
          }
        }
      }
    }
  }

  const stores = [...found]
  relocatedStoresCache = { at: now, stores }

  return stores
}

/** The Hermes credential stores that exist now under `dir`, as paths inside it. Looks at the
 *  disk again, so a store created since the last read counts. */
function hermesStoresUnder(dir: string): string[] {
  const root = normalizeSensitivePath(dir).replace(/\/+$/, '')
  relocatedStoresCache = null

  return relocatedCredentialStores()
    .filter(store => store.startsWith(`${root}/`))
    .map(store => store.slice(root.length + 1))
}

function hermesCredentialStoreReason(normalized: string): null | string {
  const reason = 'Hermes credential stores are blocked.'

  for (const home of hermesHomes) {
    const rel = credentialStoreRel(normalized, normalizeSensitivePath(home).replace(/\/+$/, ''))

    if (rel !== null && isCredentialStoreRel(rel)) {
      return reason
    }
  }

  return relocatedCredentialStores().some(store => normalized === store || normalized.startsWith(`${store}/`))
    ? reason
    : null
}

// Windows opens `name.`, `name ` and `name::$DATA` as `name`, in folder names too.
// Elsewhere each is a file of its own, so the fold is for Windows only.
function foldWindowsNameSpellings(normalized: string): string {
  return normalized
    .split('/')
    .map(part =>
      part === '.' || part === '..' || /^[a-z]:$/.test(part) ? part : part.replace(/:.*$/, '').replace(/[. ]+$/, '')
    )
    .join('/')
}

function sensitiveFileBlockReason(filePath, platform: NodeJS.Platform = process.platform) {
  const normalized = normalizeSensitivePath(filePath)

  return (
    sensitiveNameReason(normalized) ??
    (platform === 'win32' ? sensitiveNameReason(foldWindowsNameSpellings(normalized)) : null)
  )
}

function sensitiveNameReason(normalized: string): null | string {
  const basename = path.basename(normalized)
  const ext = path.extname(basename)

  if (!basename) {
    return null
  }

  if (normalized.includes('/.ssh/')) {
    return 'SSH key/config files are blocked.'
  }

  if (normalized.includes('/.gnupg/')) {
    return 'GPG key material is blocked.'
  }

  if (normalized.endsWith('/.aws/credentials')) {
    return 'AWS credential files are blocked.'
  }

  if (basename === '.env') {
    return '.env files are blocked because they commonly contain secrets.'
  }

  if (basename.startsWith('.env.')) {
    const suffix = basename.slice('.env.'.length)

    if (!SAFE_ENV_SUFFIXES.has(suffix)) {
      return `${basename} is blocked because it appears to contain environment secrets.`
    }
  }

  if (/^id_(rsa|dsa|ecdsa|ed25519)(?:\..+)?$/.test(basename) && !basename.endsWith('.pub')) {
    return 'SSH private key files are blocked.'
  }

  if (SENSITIVE_EXTENSIONS.has(ext)) {
    return `${ext} key/certificate files are blocked.`
  }

  if (basename === '.npmrc' || basename === '.netrc' || basename === '.pypirc') {
    return `${basename} is blocked because it may include auth credentials.`
  }

  return hermesCredentialStoreReason(normalized)
}

function ipcPathError(code: any, message: string): Error & { code: any } {
  const error = new Error(message) as Error & { code: any }

  ;(error as any).code = code

  return error
}

/** Validate saveImageBuffer's payload: raw bytes only, non-empty, size-capped. */
function composerImageBufferFromIpc(data: unknown, maxBytes = COMPOSER_IMAGE_MAX_BYTES): Buffer {
  let buffer: Buffer | null = null

  if (Buffer.isBuffer(data)) {
    buffer = data
  } else if (ArrayBuffer.isView(data)) {
    buffer = Buffer.from(data.buffer, data.byteOffset, data.byteLength)
  } else if (data instanceof ArrayBuffer) {
    buffer = Buffer.from(data)
  }

  if (!buffer || buffer.byteLength === 0) {
    throw ipcPathError('invalid-image-data', 'saveImageBuffer: missing data')
  }

  if (buffer.byteLength > maxBytes) {
    throw ipcPathError('EFBIG', `saveImageBuffer: image is too large (${buffer.byteLength} bytes; limit ${maxBytes}).`)
  }

  return buffer
}

/** Validate savePastedText's payload: a non-empty string under the paste cap. */
function composerPasteTextFromIpc(text: unknown, maxBytes = COMPOSER_PASTE_MAX_BYTES): string {
  if (typeof text !== 'string' || !text) {
    throw ipcPathError('invalid-text', 'savePastedText: missing text')
  }

  const size = Buffer.byteLength(text, 'utf8')

  if (size > maxBytes) {
    throw ipcPathError('EFBIG', `savePastedText: text is too large (${size} bytes; limit ${maxBytes}).`)
  }

  return text
}

function rejectUnsafePathSyntax(filePath, purpose = 'File read') {
  if (typeof filePath !== 'string') {
    throw ipcPathError('invalid-path', `${purpose} failed: file path is required.`)
  }

  const raw = filePath.trim()

  if (!raw) {
    throw ipcPathError('invalid-path', `${purpose} failed: file path is required.`)
  }

  if (raw.includes('\0')) {
    throw ipcPathError('invalid-path', `${purpose} failed: file path is invalid.`)
  }

  const normalized = raw.replace(/\\/g, '/').toLowerCase()

  if (
    normalized.startsWith('//?/') ||
    normalized.startsWith('//./') ||
    normalized.startsWith('globalroot/device/') ||
    normalized.includes('/globalroot/device/')
  ) {
    throw ipcPathError('device-path', `${purpose} blocked: Windows device paths are not allowed.`)
  }

  return raw
}

/**
 * Stat a resolved path before handing an `open` to the OS. The OS gives the
 * miss and the unclaimable file the SAME answer (macOS LaunchServices returns
 * `kLSApplicationNotFoundErr` for a non-existent path, so a deleted file is
 * reported as "No application found to open URL"; Electron's `shell.openPath`
 * resolves with an error for a miss and the caller then "reveals in folder" a
 * folder that isn't there). Only ENOENT/ENOTDIR count as missing — a path that
 * stats-fails for any other reason (EACCES on an existing file, root-owned
 * trees) must still reach the OS, so a stat failure here never fabricates a
 * miss.
 */
function assertExistingPathForOpen(resolvedPath: string, purpose = 'Open file') {
  try {
    fs.statSync(resolvedPath)
  } catch (error) {
    const code = error && typeof error === 'object' && 'code' in error ? (error as { code?: string }).code : undefined

    if (code === 'ENOENT' || code === 'ENOTDIR') {
      throw ipcPathError(
        'missing-file',
        `${purpose} failed: the file does not exist — it may have been deleted or moved, or it lives on another machine.`
      )
    }

    throw error
  }
}

function resolveRequestedPathForIpc(filePath, options: { purpose?: string; baseDir?: fs.PathOrFileDescriptor } = {}) {
  const purpose = String(options.purpose || 'File read')
  let raw = rejectUnsafePathSyntax(filePath, purpose)

  // Gateway-reported cwds (config `terminal.cwd`, remote sessions) routinely
  // arrive as `~/...`. Node's fs has no shell — without expansion the path
  // resolves under process.cwd() and every read "ENOENT"s forever.
  if (raw === '~' || raw.startsWith('~/') || raw.startsWith('~\\')) {
    raw = path.join(os.homedir(), raw.slice(1))
  }

  if (/^file:/i.test(raw)) {
    let resolvedPath

    try {
      const parsed = new URL(raw)

      if (parsed.protocol !== 'file:') {
        throw new Error('not a file URL')
      }

      resolvedPath = fileURLToPath(parsed)
    } catch {
      throw ipcPathError('invalid-path', `${purpose} failed: file URL is invalid.`)
    }

    rejectUnsafePathSyntax(resolvedPath, purpose)

    return path.resolve(resolvedPath)
  }

  const baseInput = typeof options.baseDir === 'string' && options.baseDir.trim() ? options.baseDir : process.cwd()
  const safeBaseInput = rejectUnsafePathSyntax(baseInput, purpose)
  const resolvedBase = path.resolve(safeBaseInput)
  rejectUnsafePathSyntax(resolvedBase, purpose)
  const resolvedPath = path.resolve(resolvedBase, raw)
  rejectUnsafePathSyntax(resolvedPath, purpose)

  return resolvedPath
}

/**
 * Candidate absolute paths to retry when a preview/download target could not
 * be resolved against the agent's working directory. Attachment references
 * stored in chat history are frequently HOME-relative (e.g.
 * "AppData/Local/hermes/attachments/foo.xlsx" on Windows, or
 * ".hermes/attachments/foo.xlsx" elsewhere) rather than relative to cwd
 * (#115609). Pure and DI-testable: takes `home`/`hermesHome` as arguments
 * instead of reaching for `app.getPath('home')` / a module-level constant.
 * Returns an empty array for absolute paths, `file:` URLs, and empty input —
 * those already had their one real resolution attempt upstream.
 */
function homeRelativeAttachmentCandidates(raw, home, hermesHome) {
  const trimmed = String(raw || '').trim()

  if (!trimmed || /^file:/i.test(trimmed) || path.isAbsolute(trimmed)) {
    return []
  }

  const normalized = trimmed.replace(/\\/g, '/')

  return [path.join(home, normalized), path.join(hermesHome, 'attachments', path.basename(normalized))]
}

/** Markdown hrefs must percent-encode spaces (`/my%20notes/x.md`), but the
 *  on-disk path is the decoded form. When the raw path misses, retry decoded
 *  so chat links to paths with spaces still open in the preview rail. */
function decodedPathIfMissing(resolvedPath: string) {
  if (!/%[0-9a-fA-F]{2}/.test(resolvedPath)) {
    return null
  }

  let decoded

  try {
    decoded = decodeURIComponent(resolvedPath)
  } catch {
    return null
  }

  return decoded !== resolvedPath ? decoded : null
}

// Check the resolved spelling before even a stat. The local WSL bridge
// uses UNC syntax too, but its two host names refer to this device.
export function isNetworkShare(value: string): boolean {
  return /^[\\/]{2}(?!(?:wsl\$|wsl\.localhost)[\\/])/i.test(value)
}

async function resolveLiteralPreviewPath(
  raw: string,
  target: string,
  base: string,
  home: string,
  hermesHome: string,
  automatic: boolean
): Promise<string> {
  let resolved = resolveRequestedPathForIpc(target, {
    baseDir: base,
    purpose: 'Preview target'
  })

  if (automatic && isNetworkShare(resolved)) {
    throw ipcPathError('EACCES', 'Preview requires opening the network share.')
  }

  // Attachment references stored in chat history are frequently HOME-relative
  // (e.g. "AppData/Local/hermes/attachments/foo.xlsx" on Windows, or
  // ".hermes/attachments/foo.xlsx" elsewhere) rather than relative to the
  // agent's working directory. The primary resolution above only tries
  // `base` (the working dir), so such a ref never exists there and the
  // preview/download 404s even though the file is present on disk (#115609).
  if (!(await pathKind(resolved))) {
    for (const candidate of homeRelativeAttachmentCandidates(raw, home, hermesHome)) {
      if ((!automatic || !isNetworkShare(candidate)) && (await pathKind(candidate)) === 'file') {
        resolved = candidate

        break
      }
    }
  }

  // Markdown hrefs must percent-encode spaces (`/my%20notes/x.md`), but the
  // on-disk path is the decoded form. When the encoded path misses, retry the
  // decoded form so chat links to paths with spaces still open in the preview
  // rail (#102782) — before the directory/missing classification below, so a
  // decoded target is typed by what it actually is.
  const decoded = decodedPathIfMissing(resolved)

  if (
    decoded &&
    !(await pathKind(resolved)) &&
    (!automatic || !isNetworkShare(decoded)) &&
    (await pathKind(decoded))
  ) {
    resolved = decoded
  }

  return resolved
}

/** Whether `target` names one place whatever the base folder is. A Windows path without a drive does not. */
function namesItsOwnPlace(target: string): boolean {
  return (
    /^(?:file:|~$|~[\\/])/i.test(target) ||
    (path.isAbsolute(target) && (path.sep === '/' || path.parse(target).root.length > 1))
  )
}

/** Agents point at code as `main.py:42`; when no file has that literal name, this is the file it names.
 *  `baseDir` is asked only for a target that needs it: looking up the default folder can take long. */
export async function resolvePreviewFilePath(
  raw: string,
  target: string,
  baseDir: string | (() => Promise<string>),
  home: string,
  hermesHome: string,
  automatic: boolean
): Promise<string> {
  const base = typeof baseDir === 'string' ? baseDir : namesItsOwnPlace(target) ? '' : await baseDir()
  const literal = await resolveLiteralPreviewPath(raw, target, base, home, hermesHome, automatic)
  const bare = withoutLineReference(raw)

  if (!bare || (await pathKind(literal))) {
    return literal
  }

  const bareTarget = withoutLineReference(target) ?? target
  const file = await resolveLiteralPreviewPath(bare, bareTarget, base, home, hermesHome, automatic)

  return (await pathKind(file)) === 'file' ? file : literal
}

async function statForIpc(fsImpl: { promises: { stat: typeof fs.promises.stat } }, resolvedPath, purpose, typeLabel) {
  try {
    return await fsImpl.promises.stat(resolvedPath)
  } catch (error) {
    const code = errorCode(error) || ''

    if (code === 'ENOENT' || code === 'ENOTDIR') {
      throw ipcPathError(code || 'ENOENT', `${purpose} failed: ${typeLabel} does not exist.`)
    }

    throw ipcPathError(
      code || 'read-error',
      `${purpose} failed: ${error instanceof Error ? error.message : String(error)}`
    )
  }
}

async function realpathForIpc(fsImpl, resolvedPath, purpose) {
  if (typeof fsImpl.promises.realpath !== 'function') {
    return resolvedPath
  }

  try {
    const realPath = await fsImpl.promises.realpath(resolvedPath)
    rejectUnsafePathSyntax(realPath, purpose)

    return realPath
  } catch (error) {
    const code = errorCode(error) || ''
    throw ipcPathError(
      code || 'read-error',
      `${purpose} failed: ${error instanceof Error ? error.message : String(error)}`
    )
  }
}

function rejectSensitiveFilePath(filePath, purpose) {
  const blockReason = sensitiveFileBlockReason(filePath)

  if (blockReason) {
    throw ipcPathError('sensitive-file', `${purpose} blocked for sensitive file: ${blockReason}`)
  }
}

async function resolveDirectoryForIpc(
  dirPath,
  options: {
    purpose?: string
    baseDir?: fs.PathOrFileDescriptor
    fs?: { promises: { stat: typeof fs.promises.stat } }
  } = {}
) {
  const purpose = String(options.purpose || 'Directory read')
  const fsImpl = options.fs || fs
  const resolvedPath = resolveRequestedPathForIpc(dirPath, { baseDir: options.baseDir, purpose })
  const stat = await statForIpc(fsImpl, resolvedPath, purpose, 'directory')

  if (!stat.isDirectory()) {
    throw ipcPathError('ENOTDIR', `${purpose} failed: path is not a directory.`)
  }

  const realPath = await realpathForIpc(fsImpl, resolvedPath, purpose)

  return { realPath, resolvedPath, stat }
}

async function validateReadableResolvedPathForIpc(
  resolvedPath: string,
  options: {
    purpose?: string
    fs?: typeof fs
    automatic?: boolean
    blockSensitive?: boolean
    maxBytes?: number
  } = {}
) {
  const purpose = String(options.purpose || 'File read')
  const fsImpl = options.fs || fs

  if (options.blockSensitive !== false) {
    rejectSensitiveFilePath(resolvedPath, purpose)
  }

  if (options.automatic && isNetworkShare(resolvedPath)) {
    throw ipcPathError('EACCES', `${purpose} requires opening the network share.`)
  }

  const stat = await statForIpc(fsImpl, resolvedPath, purpose, 'file')

  if (stat.isDirectory()) {
    throw ipcPathError('EISDIR', `${purpose} failed: path points to a directory.`)
  }

  if (!stat.isFile()) {
    throw ipcPathError('EINVAL', `${purpose} failed: only regular files can be read.`)
  }

  const realPath = await realpathForIpc(fsImpl, resolvedPath, purpose)

  if (options.blockSensitive !== false) {
    rejectSensitiveFilePath(realPath, purpose)
  }

  const maxBytes = Number.isFinite(options.maxBytes) && Number(options.maxBytes) > 0 ? Number(options.maxBytes) : null

  if (maxBytes && stat.size > maxBytes) {
    throw ipcPathError('EFBIG', `${purpose} failed: file is too large (${stat.size} bytes; limit ${maxBytes} bytes).`)
  }

  try {
    await fsImpl.promises.access(resolvedPath, fs.constants.R_OK)
  } catch {
    throw ipcPathError('EACCES', `${purpose} failed: file is not readable.`)
  }

  return { realPath, resolvedPath, stat }
}

async function resolveReadableFileForIpc(
  filePath,
  options: {
    purpose?: string
    baseDir?: fs.PathOrFileDescriptor
    fs?: typeof fs
    automatic?: boolean
    blockSensitive?: boolean
    maxBytes?: number
    workspaceRoot?: string
  } = {}
) {
  const purpose = String(options.purpose || 'File read')
  const resolvedPath = resolveRequestedPathForIpc(filePath, { baseDir: options.baseDir, purpose })

  const file = await validateReadableResolvedPathForIpc(resolvedPath, options)

  if (options.workspaceRoot !== undefined) {
    const root = await fs.promises.realpath(resolveRequestedPathForIpc(options.workspaceRoot, { purpose }))
    if (!file.realPath.startsWith(root.endsWith(path.sep) ? root : root + path.sep)) {
      throw ipcPathError('EACCES', 'Text preview is outside the workspace.')
    }
  }

  return file
}

export async function openTextPreviewForIpc(filePath: string, workspaceRoot?: string, automatic = false) {
  const file = await resolveReadableFileForIpc(filePath, {
    automatic: automatic || workspaceRoot !== undefined,
    maxBytes: TEXT_PREVIEW_SOURCE_MAX_BYTES,
    purpose: 'Text preview',
    workspaceRoot
  })
  // Keep the requested name for display, but read the checked file through one handle.
  const handle = await fs.promises.open(workspaceRoot === undefined ? file.resolvedPath : file.realPath, 'r')
  try {
    if (workspaceRoot !== undefined) {
      const opened = await handle.stat()
      if (opened.dev !== file.stat.dev || opened.ino !== file.stat.ino) {
        throw ipcPathError('EACCES', 'Text preview changed while opening.')
      }
    }
    return { ...file, handle }
  } catch (error) {
    await handle.close()
    throw error
  }
}

interface IpcFileReadOptions {
  purpose?: string
  baseDir?: fs.PathOrFileDescriptor
  fs?: typeof fs
  automatic?: boolean
  blockSensitive?: boolean
  maxBytes?: number
}

/** Check a file the renderer named; a missing percent-encoded name is retried decoded. */
async function resolveNamedFileForIpc(filePath, options: IpcFileReadOptions) {
  const purpose = String(options.purpose || 'File read')
  const initialResolvedPath = resolveRequestedPathForIpc(filePath, { baseDir: options.baseDir, purpose })

  try {
    return await validateReadableResolvedPathForIpc(initialResolvedPath, options)
  } catch (error) {
    const code = error && typeof error === 'object' ? (error as { code?: unknown }).code : undefined
    const decoded =
      code === 'ENOENT' ? percentDecodedResolvedPathCandidate(filePath, initialResolvedPath, options.baseDir) : null

    if (!decoded) {
      throw error
    }

    rejectUnsafePathSyntax(decoded, purpose)

    return await validateReadableResolvedPathForIpc(decoded, options)
  }
}

async function readFileDataUrlForIpc(filePath, options: IpcFileReadOptions & { mimeType: string }): Promise<string> {
  const { resolvedPath } = await resolveNamedFileForIpc(filePath, options)
  const data = await (options.fs || fs).promises.readFile(resolvedPath)

  return `data:${options.mimeType};base64,${data.toString('base64')}`
}

/** `readFileDataUrlForIpc`'s checks, then the file itself, open for reading. The caller closes it. */
export async function openFileForIpc(filePath: string, options: IpcFileReadOptions & { maxBytes: number }) {
  const { resolvedPath, stat } = await resolveNamedFileForIpc(filePath, options)
  const handle = await fs.promises.open(resolvedPath, 'r')

  try {
    const opened = await handle.stat()

    // The checked file, not one swapped in since. Windows may give a path and a handle different ids.
    const swapped = process.platform !== 'win32' && (opened.dev !== stat.dev || opened.ino !== stat.ino)

    if (swapped || !opened.isFile() || opened.size > options.maxBytes) {
      throw ipcPathError('EACCES', `${options.purpose || 'File read'} failed: the file changed while opening.`)
    }

    return { handle, size: opened.size }
  } catch (error) {
    await handle.close()
    throw error
  }
}

/** True when a read failed because the file (or its parent) is not on disk.
 *  Preview reads routinely race a file's lifecycle — a restored preview tab or
 *  a transcript reference can point at something that was deleted, moved, or
 *  lived in a cleared /tmp. Those are expected outcomes, not crashes: IPC
 *  handlers should answer them with a structured error result instead of
 *  rejecting (Electron logs every rejected handler as a stack trace even when
 *  the renderer handles the rejection gracefully). Everything else still
 *  throws as before. */
function isMissingFileError(error: unknown): boolean {
  if (!error || typeof error !== 'object') {
    return false
  }

  const code = (error as { code?: unknown }).code

  return code === 'ENOENT' || code === 'ENOTDIR'
}

/** The structured "file is not on disk" IPC answer built from a caught read
 *  error. Shared by every handler that converts expected absence into data
 *  (preview text/image reads, attachment reads, file watches) so all of them
 *  answer with the same shape. */
function missingFileResult(requestedPath: unknown, error: unknown) {
  return {
    ok: false as const,
    error: (error as NodeJS.ErrnoException).code || 'ENOENT',
    message: error instanceof Error ? error.message : 'File does not exist.',
    path: String(requestedPath ?? '')
  }
}

function errorMessage<T>(error: T): string {
  return error instanceof Error ? error.message : String(error)
}

function errorCode<T>(error: T): string | undefined {
  return error instanceof Object && 'code' in error && error.code ? String(error.code) : undefined
}

export {
  assertExistingPathForOpen,
  ATTACHMENT_UPLOAD_DEFAULT_MAX_BYTES,
  clampDataUrlReadMaxMb,
  COMPOSER_IMAGE_MAX_BYTES,
  COMPOSER_PASTE_MAX_BYTES,
  composerImageBufferFromIpc,
  composerPasteTextFromIpc,
  DATA_URL_READ_DEFAULT_MAX_MB,
  DATA_URL_READ_MAX_MAX_MB,
  DATA_URL_READ_MIN_MAX_MB,
  dataUrlReadMaxBytesFromMb,
  DEFAULT_FETCH_TIMEOUT_MS,
  enableBasicPasswordStoreEncryption,
  encryptDesktopSecret,
  errorCode,
  errorMessage,
  hermesStoresUnder,
  homeRelativeAttachmentCandidates,
  isMissingFileError,
  missingFileResult,
  readFileDataUrlForIpc,
  rejectUnsafePathSyntax,
  resolveDirectoryForIpc,
  resolvePersistedRemoteToken,
  resolveReadableFileForIpc,
  resolveRemoteTokenPlainText,
  resolveRequestedPathForIpc,
  resolveTimeoutMs,
  SAFE_STORAGE_ENCODING,
  SECRET_FILE_MODE,
  sensitiveFileBlockReason,
  sensitiveHermesHomes,
  setSensitiveHermesHome,
  TEXT_PREVIEW_SOURCE_MAX_BYTES,
  tightenSecretFileMode,
  writeSecretFileAtomic,
  writeSecretFileAtomicAsync
}
