import { type ChildProcess, spawn } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'

import { setAsideAppImage } from './previous-appimage'

// AppImage is Linux-only; POSIX semantics keep the answer identical on every test host.
const posix = path.posix

function isInside(dir: string, file: string): boolean {
  const inside = posix.relative(dir, file)

  return Boolean(inside) && !inside.startsWith('..') && !posix.isAbsolute(inside)
}

function realpathOrNull(target: string): string | null {
  try {
    return fs.realpathSync(target)
  } catch {
    return null
  }
}

/**
 * The AppImage file this executable runs from, or undefined when it is not one.
 *
 * The AppImage runtime exports APPIMAGE/APPDIR to every descendant: Hermes
 * started from a terminal or IDE AppImage inherits that app's values, and
 * acting on them would relaunch, or rm -rf on uninstall, the other app.
 * APPIMAGE is ours only when this executable runs from that image's mount:
 * - inside APPDIR when it is set (the FUSE mount, or the
 *   `appimage_extracted_<hash>` dir of --appimage-extract-and-run);
 * - otherwise inside a type-2 runtime mount, `$TMPDIR/.mount_<name><random>`
 *   (AppImage/type2-runtime src/runtime/runtime.c build_mount_point():
 *   "%s/.mount_%.*sXXXXXX", then mkdtemp).
 */
export function ownAppImage(execPath: string, env: NodeJS.ProcessEnv): string | undefined {
  const { APPDIR: appDir, APPIMAGE: appImage } = env

  if (!appImage || !execPath) {
    return undefined
  }

  const exe = posix.resolve(execPath)

  if (!appDir) {
    return posix
      .dirname(exe)
      .split('/')
      .some(segment => segment.startsWith('.mount_'))
      ? appImage
      : undefined
  }

  if (isInside(posix.resolve(appDir), exe)) {
    return appImage
  }

  // The runtime builds APPDIR from the raw $TMPDIR, while process.execPath has
  // its symlinks resolved: TMPDIR=~/tmp on Fedora Atomic (/home -> /var/home).
  const realAppDir = realpathOrNull(appDir)
  const realExe = realpathOrNull(exe)

  return realAppDir && realExe && isInside(realAppDir, realExe) ? appImage : undefined
}

/**
 * The file that starts this app again.
 *
 * process.execPath of a FUSE-mounted AppImage lives in this process's mount,
 * which the runtime unmounts as soon as we exit, so a mounted image relaunches
 * its image file. Under --appimage-extract-and-run APPDIR is a plain directory
 * and the image would need the FUSE those users lack, so the executable in it
 * is relaunched as usual.
 */
export function relaunchTarget(execPath: string = process.execPath, env: NodeJS.ProcessEnv = process.env): string {
  const image = ownAppImage(execPath, env)
  const extracted = env.APPDIR && posix.basename(posix.resolve(env.APPDIR)).startsWith('appimage_extracted_')

  return image && !extracted ? image : execPath
}

function executableError(file: string): string | null {
  try {
    fs.accessSync(file, fs.constants.X_OK)

    return null
  } catch (error) {
    return (error as NodeJS.ErrnoException).code ?? String(error)
  }
}

/**
 * The shell that runs EXEC_AFTER_EXIT. dash (Debian/Ubuntu /bin/sh)
 * cannot name fds above 9, and after `ready` Chromium holds dozens there, so
 * bash closes them where it exists. `-p` keeps BASH_ENV, ENV and exported
 * functions from running in it while still passing them to the image; bash
 * rewrites an exported SHELLOPTS/BASHOPTS for its children, so an env that
 * carries one keeps /bin/sh.
 */
function trampolineShell(env: NodeJS.ProcessEnv): { file: string; args: string[]; fallback?: string } {
  const bashOptsExported = env.SHELLOPTS !== undefined || env.BASHOPTS !== undefined

  if (!bashOptsExported && !executableError('/bin/bash')) {
    return { file: '/bin/bash', args: ['-p'] }
  }

  return {
    file: '/bin/sh',
    args: [],
    fallback: bashOptsExported ? 'SHELLOPTS/BASHOPTS exported' : '/bin/bash unavailable'
  }
}

/**
 * Whether `target` can start this app again. A spawn failure is reported
 * asynchronously, possibly after the caller has exited, so the target and the
 * shell that starts it are checked up front and a refusal is logged now with
 * what the caller does instead.
 */
export function canRelaunch(
  target: string,
  instead = 'continuing without the relaunch',
  env: NodeJS.ProcessEnv = process.env
): boolean {
  for (const file of [target, trampolineShell(env).file]) {
    const reason = executableError(file)

    if (reason) {
      console.error(`[hermes] cannot start ${file} (${reason}); ${instead}`)

      return false
    }
  }

  return true
}

// The helper starts before the caller's shutdown wait and execs the target
// once this process is gone, as Electron's relauncher would. EOF on its stdin
// (this process is that pipe's only writer) only means Node's teardown began:
// Chromium can still hold the DevTools port, storage locks and the GPU for
// seconds, longer if it dumps core. The helper then waits until the kernel
// reparents it, which happens after the dead process released its files. A
// stuck old process holds the restart back for 600 polls (~30 s) at most, and
// without /proc the read fails and the target starts at EOF.
//
// libuv's spawn keeps every descriptor this process inherited without
// O_CLOEXEC, which Chromium's launcher (app.relaunch) closes. Ours include the
// AppImage runtime's keepalive pipe, whose last reader keeps this process's
// FUSE mount and squashfuse daemon alive, and the launcher's ready pipe. The
// child therefore goes through a shell (trampolineShell), which drops every fd
// above 2 and then execs the target. POSIX only promises redirections on fds
// 0-9 and dash exits on `exec 10<&-`, so higher numbers are closed where the
// shell takes them (bash, busybox) and left in place under dash.
const EXEC_AFTER_EXIT_PREP = `while read -r _; do :; done
n=0
while [ $n -lt 600 ] && read -r _ _ _ cur _ </proc/self/stat && [ "$cur" = "$pp" ]; do
  sleep 0.05
  n=$((n + 1))
done
exec </dev/null
big=
(eval 'exec 10<&-') 2>/dev/null && big=1
for f in /proc/self/fd/*; do
  n=\${f##*/}
  case $n in
    0 | 1 | 2 | '' | *[!0-9]*) continue ;;
    [3-9]) ;;
    *) [ -n "$big" ] || continue ;;
  esac
  eval "exec $n<&-"
done`

/** Internal relaunch env carrying the rollback backup basename for the replacement AppImage to unlink once ready. */
export const APPIMAGE_ROLLBACK_BACKUP_ENV = 'HERMES_APPIMAGE_ROLLBACK_BACKUP'

/** electron-updater's name; every release's updater sets it on the AppImage it starts. */
export const APPIMAGE_IN_APP_UPDATE_ENV = 'APPIMAGE_SILENT_INSTALL'

/** That name's value on the old version the launch supervisor opens again after the new one crashed. */
const ROLLED_BACK = 'rolled-back'

/** Read before the launch guards delete it. */
export const ROLLED_BACK_LAUNCH = process.env[APPIMAGE_IN_APP_UPDATE_ENV] === ROLLED_BACK

/** A new version that cannot read the saved chats says so, and exits with this once the user quits. */
export const STATE_COMPAT_BLOCKED_EXIT = 4

const ROLLBACK_BACKUP_RE = /^\.(.+)\.hermes-rollback-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i
const ROLLBACK_REQUESTED_SUFFIX = '.rollback-requested'
const DEFAULT_ROLLBACK_MAX_POLLS = 1200
const DEFAULT_ROLLBACK_POLL_INTERVAL_SECONDS = 0.05
const DEFAULT_ROLLBACK_PAUSE_INTERVAL_SECONDS = 0.2

export interface RelaunchRollback {
  backup: string
  current: string
  removeOnRestore?: string
  /** Bounded poll count without a refusal marker before exiting (defaults to 1200, ~60 s at 0.05 s). */
  maxPolls?: number
  /** Sleep interval in seconds between supervisor polls (defaults to 0.05; 0.2 while paused). */
  pollIntervalSeconds?: number
}

export interface SpawnRelaunchOptions {
  rollback?: RelaunchRollback
}

function shellQuote(value: string): string {
  return `'${value.replace(/'/g, "'\\''")}'`
}

function rollbackRequestedMarkerPath(backupPath: string): string {
  return `${backupPath}${ROLLBACK_REQUESTED_SUFFIX}`
}

function lstatOrUndefined(filePath: string): fs.Stats | undefined {
  try {
    return fs.lstatSync(filePath, { throwIfNoEntry: false })
  } catch {
    return undefined
  }
}

function unlinkRegularFile(filePath: string): boolean {
  try {
    const stat = fs.lstatSync(filePath, { throwIfNoEntry: false })

    if (!stat?.isFile()) {
      return false
    }

    fs.unlinkSync(filePath)

    return true
  } catch {
    return false
  }
}

/** The path a backup's file had; the backup's name holds it. */
function originalAppImage(backup: string): string {
  return posix.join(posix.dirname(backup), posix.basename(backup).replace(ROLLBACK_BACKUP_RE, '$1'))
}

function resolvePendingAppImageRollback(
  execPath: string,
  env: NodeJS.ProcessEnv,
  name: string | undefined
): string | null {
  if (!name || name.includes('/') || name.includes('\\') || name.includes('\0') || !ROLLBACK_BACKUP_RE.test(name)) {
    return null
  }

  const runningImage = ownAppImage(execPath, env)

  if (
    !runningImage ||
    runningImage.includes('\0') ||
    !posix.isAbsolute(runningImage) ||
    posix.basename(runningImage) === name
  ) {
    return null
  }

  return posix.join(posix.dirname(runningImage), name)
}

/**
 * The rollback an update still owes while its new image restarts itself before the launch guards
 * finish (--no-sandbox, the GPU ladders). The first supervisor sees that restart as a clean exit and
 * stops watching, so the restarted process needs its own.
 */
export function pendingAppImageRollback(
  execPath: string = process.execPath,
  env: NodeJS.ProcessEnv = process.env
): RelaunchRollback | undefined {
  const backup = resolvePendingAppImageRollback(execPath, env, env[APPIMAGE_ROLLBACK_BACKUP_ENV])
  const running = ownAppImage(execPath, env)

  if (!backup || !running || !lstatOrUndefined(backup)?.isFile()) {
    return undefined
  }

  const current = originalAppImage(backup)

  return posix.resolve(running) === current ? { backup, current } : { backup, current, removeOnRestore: running }
}

function validateRollback(rollback: RelaunchRollback): void {
  for (const file of [rollback.backup, rollback.current, rollback.removeOnRestore]) {
    if (file !== undefined && (!file || file.includes('\0') || !posix.isAbsolute(file))) {
      throw new Error('Invalid AppImage rollback path')
    }
  }

  if (rollback.maxPolls !== undefined && (!Number.isInteger(rollback.maxPolls) || rollback.maxPolls < 1)) {
    throw new Error('Invalid AppImage rollback poll count')
  }

  if (
    rollback.pollIntervalSeconds !== undefined &&
    (!Number.isFinite(rollback.pollIntervalSeconds) ||
      rollback.pollIntervalSeconds < 0.001 ||
      rollback.pollIntervalSeconds > 3600)
  ) {
    throw new Error('Invalid AppImage rollback poll interval')
  }
}

// Launch the target under a bounded supervisor (up to ~60 s) instead of exec'ing over the shell
// so both failed exec (126/127) and immediate nonzero exit before startup cleanup restore the
// backup. A regular (non-symlink) sibling `.rollback-requested` marker pauses the timeout while a
// compatibility-refusal dialog awaits dismissal. Once the replacement removes the backup or fails,
// the supervisor removes any regular marker and exits without signalling the replacement. Reads
// /proc/<pid>/stat because kill -0 succeeds on unreaped zombies.
function supervisedRollbackLaunch(rollback: RelaunchRollback): string {
  const backup = shellQuote(rollback.backup)
  const marker = shellQuote(rollbackRequestedMarkerPath(rollback.backup))
  const current = shellQuote(rollback.current)
  const remove = rollback.removeOnRestore ? shellQuote(rollback.removeOnRestore) : null
  const maxPolls = rollback.maxPolls ?? DEFAULT_ROLLBACK_MAX_POLLS
  const pollInterval = String(rollback.pollIntervalSeconds ?? DEFAULT_ROLLBACK_POLL_INTERVAL_SECONDS)
  const pauseInterval = String(rollback.pollIntervalSeconds ?? DEFAULT_ROLLBACK_PAUSE_INTERVAL_SECONDS)
  const pathPrefix = 'PATH="${PATH:+$PATH:}/usr/bin:/bin"'
  const removeLine = remove ? `\n    ${pathPrefix} rm -f -- ${remove}` : ''

  return [
    '_hermes_rb() {',
    `  if [ -e ${backup} ] || [ -L ${backup} ]; then`,
    `    ${pathPrefix} mv -f -- ${backup} ${current} || return${removeLine}`,
    '    _back=1',
    '  fi',
    '}',
    '_hermes_rm_marker() {',
    `  if [ -f ${marker} ] && [ ! -L ${marker} ]; then`,
    `    ${pathPrefix} rm -f -- ${marker}`,
    '  fi',
    '}',
    '"$0" "$@" &',
    '_child=$!',
    '_m=0',
    `while [ $_m -lt ${maxPolls} ] || { [ -f ${marker} ] && [ ! -L ${marker} ]; }; do`,
    `  if [ ! -e ${backup} ] && [ ! -L ${backup} ]; then`,
    '    _hermes_rm_marker',
    '    exit 0',
    '  fi',
    '  if read -r _st <"/proc/$_child/stat" 2>/dev/null; then',
    '    case ${_st##*\\) } in',
    '      Z* | X*) _dead=1 ;;',
    '      *) _dead=0 ;;',
    '    esac',
    '  else',
    '    _dead=1',
    '  fi',
    '  if [ "$_dead" = 1 ]; then',
    '    wait "$_child" 2>/dev/null',
    '    _rc=$?',
    // A clean exit can be a self-restart, whose own supervisor now relies on the marker.
    '    [ $_rc -ne 0 ] || exit 0',
    '    _hermes_rb',
    '    _hermes_rm_marker',
    // Open the old version again, once: nothing watches it. Not when the user quit at a refusal or ended this start.
    `    case "\${_back:-}:$_rc" in 1:${STATE_COMPAT_BLOCKED_EXIT} | 1:129 | 1:130 | 1:143 | :*) exit $_rc ;; esac`,
    `    unset ${APPIMAGE_ROLLBACK_BACKUP_ENV}`,
    `    export ${APPIMAGE_IN_APP_UPDATE_ENV}=${ROLLED_BACK}`,
    `    exec ${current} "$@"`,
    '  fi',
    `  if [ -f ${marker} ] && [ ! -L ${marker} ]; then`,
    `    ${pathPrefix} sleep ${pauseInterval}`,
    '  else',
    `    ${pathPrefix} sleep ${pollInterval}`,
    '    _m=$((_m + 1))',
    '  fi',
    'done',
    '_hermes_rm_marker',
    'exit 0'
  ].join('\n')
}

/**
 * Best-effort removal of a regular (non-symlink) sibling `.rollback-requested` marker for `backupPath`.
 */
export function removeAppImageRollbackMarker(backupPath: string): boolean {
  if (!backupPath || backupPath.includes('\0') || !posix.isAbsolute(backupPath)) {
    return false
  }

  return unlinkRegularFile(rollbackRequestedMarkerPath(backupPath))
}

function openPendingAppImageRollbackMarker(
  execPath: string,
  env: NodeJS.ProcessEnv,
  platform: NodeJS.Platform,
  exclusive: boolean
): string | null {
  if (platform !== 'linux') {
    return null
  }

  const candidate = resolvePendingAppImageRollback(execPath, env, env[APPIMAGE_ROLLBACK_BACKUP_ENV])

  if (!candidate) {
    return null
  }

  try {
    const backupStat = fs.lstatSync(candidate, { throwIfNoEntry: false })

    if (!backupStat?.isFile()) {
      return null
    }

    const flags =
      fs.constants.O_CREAT |
      fs.constants.O_WRONLY |
      fs.constants.O_NOFOLLOW |
      fs.constants.O_NONBLOCK |
      (exclusive ? fs.constants.O_EXCL : 0)
    const fd = fs.openSync(rollbackRequestedMarkerPath(candidate), flags, 0o600)

    try {
      return fs.fstatSync(fd).isFile() ? candidate : null
    } finally {
      fs.closeSync(fd)
    }
  } catch {
    return null
  }
}

/**
 * Create a sibling `.rollback-requested` marker next to the pending rollback backup on Linux so the
 * launch supervisor pauses its timeout while a compatibility-refusal dialog awaits dismissal.
 * Never follows symlinks, never clears `APPIMAGE_ROLLBACK_BACKUP_ENV`, and never throws.
 */
export function markPendingAppImageRollbackRequested(
  execPath: string = process.execPath,
  env: NodeJS.ProcessEnv = process.env,
  platform: NodeJS.Platform = process.platform
): boolean {
  return openPendingAppImageRollbackMarker(execPath, env, platform, false) !== null
}

/**
 * Temporarily create the sibling `.rollback-requested` marker while a supervised Linux startup
 * prompt awaits user input. The returned callback removes the regular marker only when this call
 * created it, so a refusal marker created before the dialog stays until exit and the bounded
 * supervisor timeout resumes as soon as an interactive prompt closes.
 */
export function pausePendingAppImageRollbackTimeout(
  execPath: string = process.execPath,
  env: NodeJS.ProcessEnv = process.env,
  platform: NodeJS.Platform = process.platform
): () => void {
  const backupPath = openPendingAppImageRollbackMarker(execPath, env, platform, true)

  if (!backupPath) {
    return () => undefined
  }

  let released = false

  return () => {
    if (released) {
      return
    }

    released = true
    removeAppImageRollbackMarker(backupPath)
  }
}

/**
 * The start-up checks passed, so the launch supervisor stands down: it stops once the backup named by
 * `APPIMAGE_ROLLBACK_BACKUP_ENV` is gone. `retire` takes that backup away; it is not called when no
 * update is pending. Validates the basename and rejects symlinks/directories so untrusted env values
 * cannot touch unrelated files.
 */
export function releasePendingAppImageRollback(
  retire: (backup: string) => void,
  execPath: string = process.execPath,
  env: NodeJS.ProcessEnv = process.env
): void {
  const name = env[APPIMAGE_ROLLBACK_BACKUP_ENV]

  if (APPIMAGE_ROLLBACK_BACKUP_ENV in env) {
    delete env[APPIMAGE_ROLLBACK_BACKUP_ENV]
  }

  const candidate = resolvePendingAppImageRollback(execPath, env, name)

  if (!candidate) {
    return
  }

  const backupStat = lstatOrUndefined(candidate)

  if (backupStat && !backupStat.isFile()) {
    return
  }

  if (backupStat) {
    retire(candidate)
  }

  unlinkRegularFile(rollbackRequestedMarkerPath(candidate))
}

/** Give the updater's hidden backup its visible name, or remove it. */
export function retireAppImageBackup(backup: string, keep: boolean): string | null {
  if (!keep) {
    unlinkRegularFile(backup)

    return null
  }

  try {
    return setAsideAppImage(backup, { original: originalAppImage(backup) })
  } catch {
    // Still a way back under its hidden name; the supervisor stands down when its time is up.
    return backup
  }
}

/**
 * The root of the AppImage mount `execPath` runs from: APPDIR, or when that
 * was lost the `.mount_<name><random>` directory on the executable's path
 * (see ownAppImage).
 */
function mountRoot(execPath: string, env: NodeJS.ProcessEnv): string | undefined {
  if (env.APPDIR) {
    return posix.resolve(env.APPDIR)
  }

  const segments = posix.dirname(posix.resolve(execPath)).split('/')
  const mount = segments.findIndex(segment => segment.startsWith('.mount_'))

  return mount < 0 ? undefined : segments.slice(0, mount + 1).join('/')
}

/**
 * `env` without the PATH-style entries inside this mount, which the image's
 * AppRun prepended (PATH, LD_LIBRARY_PATH, XDG_DATA_DIRS, ...). The new
 * image's AppRun prepends its own, while this mount goes away as soon as the
 * child stops holding it: a lookup through it while its FUSE daemon exits
 * fails with ENOTCONN, which aborted the new AppRun's `env bash`.
 */
function withoutMountEntries(env: NodeJS.ProcessEnv, execPath: string): NodeJS.ProcessEnv {
  const appDir = mountRoot(execPath, env)

  if (!appDir) {
    return env
  }

  const inMount = (entry: string) => entry === appDir || entry.startsWith(`${appDir}/`)
  const cleaned: NodeJS.ProcessEnv = { ...env }

  for (const [key, value] of Object.entries(env)) {
    const entries = value?.split(':') ?? []

    if (!entries.some(inMount)) {
      continue
    }

    const kept = entries.filter(entry => !inMount(entry)).join(':')

    if (kept) {
      cleaned[key] = kept
    } else {
      delete cleaned[key]
    }
  }

  return cleaned
}

/**
 * A child run from outside this app's AppImage mount (the payload copy) outlives it, so it must not
 * load from it. A mount inherited from a terminal or IDE AppImage is that app's (see ownAppImage).
 * The runtime's ARGV0 and OWD go too: zsh runs every command under an exported ARGV0 as its argv[0],
 * which breaks multi-call binaries and version-manager shims.
 */
export function mountFreeEnv(
  env: NodeJS.ProcessEnv,
  command: string,
  execPath: string = process.execPath
): NodeJS.ProcessEnv {
  const appDir = ownAppImage(execPath, env) ? mountRoot(execPath, env) : undefined
  const resolved = posix.resolve(command)

  if (!appDir || resolved === appDir || resolved.startsWith(`${appDir}/`)) {
    return env
  }

  const { ARGV0: _argv0, OWD: _owd, ...cleaned } = withoutMountEntries(env, execPath)

  return cleaned
}

/**
 * Start `target` with `args` once this process is gone, as an ordinary
 * detached child: Electron's relauncher execs with PR_SET_NO_NEW_PRIVS, which
 * locks sudo, pkexec and FUSE out of the new app and all its descendants.
 * Check `canRelaunch(target)` first; kill the returned helper to cancel.
 */
export function spawnRelaunch(
  target: string,
  args: string[],
  env: NodeJS.ProcessEnv = process.env,
  execPath: string = process.execPath,
  options?: SpawnRelaunchOptions
): ChildProcess {
  const rollback = options?.rollback

  if (rollback) {
    validateRollback(rollback)
  }

  const shell = trampolineShell(env)

  if (shell.fallback) {
    console.warn(
      `[hermes] relaunching through /bin/sh (${shell.fallback}); file descriptors above 9 may stay open in the new process`
    )
  }

  // Only a restart of our own image file (relaunchTarget returns it only when
  // ownAppImage claims it) drops the dying mount. Any other target keeps the env
  // whole: the executable inside an extracted APPDIR (a plain directory, maybe
  // reached through a symlinked $TMPDIR) needs APPDIR/APPIMAGE, which no AppRun
  // restores, and another app's AppImage env is the user's, as app.relaunch kept it.
  const ownImage = env.APPIMAGE && posix.resolve(target) === posix.resolve(env.APPIMAGE)
  const baseEnv = ownImage ? withoutMountEntries(env, execPath) : env
  const childEnv = rollback ? { ...baseEnv, [APPIMAGE_ROLLBACK_BACKUP_ENV]: posix.basename(rollback.backup) } : baseEnv

  // This pid, not the shell's $PPID: if this process dies before the shell starts, $PPID is already the new parent.
  const script = rollback
    ? `pp=${process.pid}\n${EXEC_AFTER_EXIT_PREP}\n${supervisedRollbackLaunch(rollback)}`
    : `pp=${process.pid}\n${EXEC_AFTER_EXIT_PREP}\nexec "$0" "$@"`
  const child = spawn(shell.file, [...shell.args, '-c', script, target, ...args], {
    detached: true,
    stdio: ['pipe', 'ignore', 'ignore'],
    env: childEnv
  })

  child.on('error', error => console.error(`[hermes] relaunching ${target} failed: ${error.message}`))
  child.unref()

  return child
}
