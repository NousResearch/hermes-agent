// Pure path/URL predicates for the main-process opener. Kept out of
// external-open.ts so `classifyOpenTarget`-style decisions stay testable
// without electron, and so protocol-relative `//host/path` can never silently
// fall through to shell.openPath (it is a URL, not a filesystem path).
//
// A bare local path here is one that `new URL()` either rejects outright
// (POSIX `/…`, `~/…`, UNC `\\server\…`) or mis-parses as a bogus scheme
// (`C:\…` parses as protocol `c:`, which the web allowlist must never see).
// Chat/media links and artifact values arrive at the opener carrying exactly
// these shapes when the renderer hands a raw path through instead of a
// canonical `file://` URL (hermes-agent 80946, 84361).

import fs from 'node:fs'
import path from 'node:path'

const LOCAL_FILESYSTEM_PATH_RE = /^(?:\/(?!\/)|\/\/\/|~\/|[a-zA-Z]:[\\/]|\\\\)/
const PROTOCOL_RELATIVE_RE = /^\/\/[^/\s]/

/**
 * POSIX `/…`, `///…`, `~/…`, Windows drive (`C:\…`, `C:/…`) and UNC
 * (`\\server\…`) paths. NOT `//host/…` — that is a protocol-relative URL.
 */
export function looksLikeLocalFilesystemPath(value: string): boolean {
  return LOCAL_FILESYSTEM_PATH_RE.test(value)
}

/**
 * `//cdn.example.com/img.png` is a URL, not a filesystem path. `new URL()`
 * rejects it without a base; open it as `https:` so it reaches the system
 * browser instead of being treated as (or falling through to) a local path.
 * `///tmp/foo` stays a POSIX path.
 */
export function absolutizeProtocolRelativeUrl(value: string): string {
  if (PROTOCOL_RELATIVE_RE.test(value)) {
    return `https:${value}`
  }

  return value
}

// File types the OS runs, installs, mounts or hands to an interpreter when a
// path is "opened". A link in chat text is agent-written, so one click on
// `C:\Users\me\Downloads\setup.exe` or `~/Downloads/run.command` must not
// launch it: the opener reveals these in the file manager instead, which is
// also what every `file://` link already does.
const LAUNCHABLE_EXTENSIONS = new Set(
  [
    // Windows executables, installers, scripts and shell shortcuts.
    '.exe .com .scr .pif .cpl .msc .msi .msp .mst .msix .msixbundle .appx .appxbundle .appinstaller',
    '.application .appref-ms .gadget .bat .cmd .ps1 .psm1 .psd1 .ps1xml .psc1 .vb .vbs .vbe .js .jse',
    '.ws .wsf .wsh .wsc .hta .chm .lnk .url .scf .inf .reg .settingcontent-ms',
    // macOS bundles, installers, disk images and launchers.
    '.app .pkg .mpkg .dmg .command .tool .terminal .workflow .action .scpt .scptd .applescript',
    '.prefpane .kext .saver .screensaver .webloc',
    // Linux launchers and packages.
    '.desktop .appimage .run .bin .deb .rpm .snap .flatpak .flatpakref',
    // Scripts any OS can associate with an interpreter.
    '.sh .bash .zsh .fish .csh .ksh .py .pyw .pyz .pl .rb .php .jar .jnlp'
  ].flatMap(group => group.split(' '))
)

export interface LocalPathStat {
  isFile: boolean
  mode: number
}

function statLocalPath(filePath: string): LocalPathStat | null {
  try {
    const stat = fs.statSync(filePath)

    return { isFile: stat.isFile(), mode: stat.mode }
  } catch {
    return null
  }
}

/**
 * True when opening `filePath` with the OS handler would run, install or mount
 * it: a launchable extension (directories too, since `.app` bundles are
 * folders), or on POSIX an extensionless regular file with an execute bit (a
 * compiled binary or shebang script). An executable `.md` stays openable, so
 * a mount that marks every file executable (WSL `/mnt/c`) keeps its documents.
 */
export function isLaunchableLocalPath(
  filePath: string,
  platform: NodeJS.Platform = process.platform,
  stat: (p: string) => LocalPathStat | null = statLocalPath
): boolean {
  const pathApi = platform === 'win32' ? path.win32 : path.posix
  // Win32 drops trailing dots/spaces and reads `name:stream` as the file
  // `name`, so `setup.exe.` and `setup.exe::$DATA` still run setup.exe.
  const base = pathApi.basename(String(filePath || '').replace(/[\\/]+$/, ''))
  const name = (platform === 'win32' ? base.split(':')[0] : base).replace(/[. ]+$/, '').toLowerCase()
  const ext = pathApi.extname(name)

  if (LAUNCHABLE_EXTENSIONS.has(ext)) {
    return true
  }

  if (platform === 'win32' || ext) {
    return false
  }

  const info = stat(filePath)

  return Boolean(info?.isFile && info.mode & 0o111)
}
