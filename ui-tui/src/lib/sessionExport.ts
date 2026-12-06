import { lstatSync, mkdirSync, writeFileSync } from 'node:fs'
import { homedir } from 'node:os'
import { basename, extname, isAbsolute, join, resolve } from 'node:path'

export interface SessionExportPayload {
  content: string
  filename?: string
  format: string
}

const pad = (n: number) => String(n).padStart(2, '0')

/** `hermes_conversation_YYYYMMDD_HHMMSS.<fmt>`: the classic CLI's /save default name. */
export const defaultSaveName = (format: string, now = new Date()) =>
  `hermes_conversation_${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}_` +
  `${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}.${format}`

const taken = (path: string) => {
  try {
    return Boolean(lstatSync(path)) // lstat: a dangling symlink is taken too
  } catch {
    return false
  }
}

/** `path` if free, else the first free `<stem>-N<ext>` beside it (the classic CLI's free_save_path). */
export function freeSavePath(path: string): string {
  const ext = extname(path)
  const stem = path.slice(0, path.length - ext.length)
  let candidate = path

  for (let n = 2; taken(candidate); n++) {
    candidate = `${stem}-${n}${ext}`
  }

  return candidate
}

/** Write a `session.export` payload on THIS machine (the client), never the gateway host: a named
 *  file resolves against `cwd` (the user's launch folder: the launcher starts Node inside the
 *  install), else `<HERMES_HOME>/sessions/saved/<the owner's filename>`. An existing file is kept
 *  and the export lands beside it as `<stem>-N` unless `overwrite`. Returns the written path, plus
 *  `kept` (the existing file's name) when it was renamed around one. */
export function writeSessionExport(
  payload: SessionExportPayload,
  filename?: string,
  cwd = process.cwd(),
  overwrite = false
): { kept?: string; path: string } {
  const home = process.env.HERMES_HOME ?? join(homedir(), '.hermes')

  const requested = filename
    ? isAbsolute(filename.replace(/^~(?=$|\/)/, homedir()))
      ? filename.replace(/^~(?=$|\/)/, homedir())
      : resolve(cwd, filename)
    : join(home, 'sessions', 'saved', basename(payload.filename || defaultSaveName(payload.format)))

  mkdirSync(join(requested, '..'), { recursive: true })
  const path = overwrite ? requested : freeSavePath(requested)
  writeFileSync(path, payload.content, 'utf8')

  return path === requested ? { path } : { kept: basename(requested), path }
}
