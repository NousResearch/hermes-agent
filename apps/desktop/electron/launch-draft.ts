import fs from 'node:fs'
import path from 'node:path'

/**
 * `--draft-file <path>` / `--draft-source <name>`: an external tool (an editor
 * task, a build script) hands Hermes a draft to review in a new chat.
 *
 * Local launch arguments only, never a URL: a web page can fire a `hermes://`
 * link but cannot put flags on our command line. A launch that also carries a
 * deep link is refused outright, so a URL can never smuggle these flags in.
 *
 * The draft is read here, size-capped, and handed to the renderer as literal
 * text that is shown unsent; nothing in this path sends, runs or attaches.
 */

/** Largest draft accepted. Bigger files are refused, never truncated. */
export const LAUNCH_DRAFT_MAX_BYTES = 32 * 1024

const SOURCE_MAX_CHARS = 60

export interface LaunchDraftArgs {
  file: string
  source: string | null
}

export type LaunchDraftPayload =
  | { ok: true; source: string; text: string }
  | { ok: false; limitBytes: number; reason: 'empty' | 'not-text' | 'too-large' | 'unreadable'; source: string }

function flagValue(argv: readonly string[], flag: string): string | null {
  for (let index = 0; index < argv.length; index++) {
    const arg = argv[index]

    if (arg === flag) {
      const next = argv[index + 1]

      return typeof next === 'string' ? next : null
    }

    if (typeof arg === 'string' && arg.startsWith(`${flag}=`)) {
      return arg.slice(flag.length + 1)
    }
  }

  return null
}

/** The draft flags on a launch argv, or null when absent or carried beside a URL. */
export function parseLaunchDraftArgs(argv: unknown): LaunchDraftArgs | null {
  if (!Array.isArray(argv) || !argv.every(arg => typeof arg === 'string')) {
    return null
  }

  if (argv.some(arg => /^[a-z][a-z0-9+.-]*:\/\//i.test(arg))) {
    return null
  }

  const file = flagValue(argv, '--draft-file')?.trim()

  if (!file) {
    return null
  }

  return { file, source: flagValue(argv, '--draft-source') }
}

/** A one-line label for the tool that sent the draft; the file name otherwise. */
export function launchDraftSourceLabel(args: LaunchDraftArgs): string {
  // eslint-disable-next-line no-control-regex -- strip control characters from a display label
  const cleaned = (args.source ?? '').replace(/[\u0000-\u001f\u007f]+/g, ' ').trim()
  const label = cleaned || path.basename(args.file) || 'an external tool'

  return label.length > SOURCE_MAX_CHARS ? `${label.slice(0, SOURCE_MAX_CHARS - 1)}…` : label
}

type DraftFs = Pick<typeof fs, 'readFileSync' | 'statSync'>

/** Read a launch draft: a regular UTF-8 file no larger than the cap, as literal text. */
export function readLaunchDraft(args: LaunchDraftArgs, cwd: string, io: DraftFs = fs): LaunchDraftPayload {
  const source = launchDraftSourceLabel(args)
  const refuse = (reason: 'empty' | 'not-text' | 'too-large' | 'unreadable'): LaunchDraftPayload => ({
    ok: false,
    limitBytes: LAUNCH_DRAFT_MAX_BYTES,
    reason,
    source
  })

  let bytes: Buffer

  try {
    const file = path.resolve(cwd, args.file)
    const stat = io.statSync(file)

    if (!stat.isFile()) {
      return refuse('unreadable')
    }

    if (stat.size > LAUNCH_DRAFT_MAX_BYTES) {
      return refuse('too-large')
    }

    bytes = io.readFileSync(file)
  } catch {
    return refuse('unreadable')
  }

  // The file can grow between stat and read.
  if (bytes.length > LAUNCH_DRAFT_MAX_BYTES) {
    return refuse('too-large')
  }

  let text: string

  try {
    text = new TextDecoder('utf-8', { fatal: true }).decode(bytes)
  } catch {
    return refuse('not-text')
  }

  if (text.includes('\u0000')) {
    return refuse('not-text')
  }

  text = text.replace(/^\uFEFF/, '').replace(/\r\n?/g, '\n')

  if (!text.trim()) {
    return refuse('empty')
  }

  return { ok: true, source, text }
}

interface LaunchDraftTarget {
  /** Whether the main window's renderer can hear the draft now. */
  ready: () => boolean
  send: (payload: LaunchDraftPayload) => void
  log: (message: string) => void
}

/** Reads `--draft-file` off a launch argv and delivers it, holding one until the renderer is ready. */
export function createLaunchDraftRouter(target: LaunchDraftTarget) {
  let pending: LaunchDraftPayload | null = null

  const deliver = (payload: LaunchDraftPayload) => {
    if (!target.ready()) {
      pending = payload

      return
    }

    try {
      target.send(payload)
    } catch (error) {
      target.log(`[launch-draft] delivery failed: ${error instanceof Error ? error.message : String(error)}`)
    }
  }

  return {
    handleArgv(argv: readonly string[], cwd: string): boolean {
      const args = parseLaunchDraftArgs(argv)

      if (!args) {
        return false
      }

      const payload = readLaunchDraft(args, cwd)
      target.log(`[launch-draft] ${payload.ok ? `read ${payload.text.length} chars` : `refused (${payload.reason})`}`)
      deliver(payload)

      return true
    },
    flush() {
      const queued = pending
      pending = null

      if (queued) {
        deliver(queued)
      }
    }
  }
}
