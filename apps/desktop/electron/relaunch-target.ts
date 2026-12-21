import { type ChildProcess, spawn } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'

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

const ROLLBACK_BACKUP_RE = /^\..+\.hermes-rollback-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i

export interface RelaunchRollback {
  backup: string
  current: string
  removeOnRestore?: string
}

export interface SpawnRelaunchOptions {
  rollback?: RelaunchRollback
}

function shellQuote(value: string): string {
  return `'${value.replace(/'/g, "'\\''")}'`
}

function validateRollback(rollback: RelaunchRollback): void {
  for (const file of [rollback.backup, rollback.current, rollback.removeOnRestore]) {
    if (file !== undefined && (!file || file.includes('\0') || !posix.isAbsolute(file))) {
      throw new Error('Invalid AppImage rollback path')
    }
  }
}

// Launch the target under a bounded supervisor (up to ~60 s) instead of exec'ing over the shell
// so both failed exec (126/127) and immediate nonzero exit before startup cleanup restore the
// backup. Once the replacement removes the backup or exits 0, the supervisor exits without
// signalling the replacement. Reads /proc/<pid>/stat because kill -0 succeeds on unreaped zombies.
function supervisedRollbackLaunch(rollback: RelaunchRollback): string {
  const backup = shellQuote(rollback.backup)
  const current = shellQuote(rollback.current)
  const remove = rollback.removeOnRestore ? shellQuote(rollback.removeOnRestore) : null
  const pathPrefix = 'PATH="${PATH:+$PATH:}/usr/bin:/bin"'
  const removeLine = remove ? `\n    ${pathPrefix} rm -f -- ${remove}` : ''

  return [
    '_hermes_rb() {',
    `  if [ -e ${backup} ] || [ -L ${backup} ]; then`,
    `    ${pathPrefix} mv -f -- ${backup} ${current} || return${removeLine}`,
    '  fi',
    '}',
    '"$0" "$@" &',
    '_child=$!',
    '_m=0',
    'while [ $_m -lt 1200 ]; do',
    `  if [ ! -e ${backup} ] && [ ! -L ${backup} ]; then`,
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
    `    if [ $_rc -ne 0 ] && { [ -e ${backup} ] || [ -L ${backup} ]; }; then`,
    '      _hermes_rb',
    '    fi',
    '    exit $_rc',
    '  fi',
    `  ${pathPrefix} sleep 0.05`,
    '  _m=$((_m + 1))',
    'done',
    'exit 0'
  ].join('\n')
}

/**
 * Remove the rollback backup named by `APPIMAGE_ROLLBACK_BACKUP_ENV` next to this running AppImage
 * and clear the env var. Validates the basename and rejects symlinks/directories so untrusted env
 * values cannot unlink unrelated files.
 */
export function cleanupPendingAppImageRollback(
  execPath: string = process.execPath,
  env: NodeJS.ProcessEnv = process.env
): boolean {
  const name = env[APPIMAGE_ROLLBACK_BACKUP_ENV]

  if (APPIMAGE_ROLLBACK_BACKUP_ENV in env) {
    delete env[APPIMAGE_ROLLBACK_BACKUP_ENV]
  }

  if (!name || name.includes('/') || name.includes('\\') || name.includes('\0') || !ROLLBACK_BACKUP_RE.test(name)) {
    return false
  }

  const runningImage = ownAppImage(execPath, env)

  if (!runningImage || posix.basename(runningImage) === name) {
    return false
  }

  const candidate = posix.join(posix.dirname(runningImage), name)

  try {
    const stat = fs.lstatSync(candidate, { throwIfNoEntry: false })

    if (!stat?.isFile()) {
      return false
    }

    fs.unlinkSync(candidate)

    return true
  } catch {
    return false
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

  return withoutMountEntries(env, execPath)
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
