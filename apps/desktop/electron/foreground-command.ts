// The short name of the command in front of a terminal's shell, for its tab.
// Derived here, in the main process, so argv itself never reaches the renderer.
import { execFile } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'

const MAX_NAME = 40

// argv can hold passwords and tokens, so an argument is shown only where this file
// knows what it is: a script, a subcommand, a file to view, a host. Any other
// program shows its name alone, and the first option we don't know ends the search,
// because the word after it may be that option's value.
const INTERPRETERS = /^(?:python[\d.]*|pypy3?|node|nodejs|tsx|ruby|perl|php|lua|bash|zsh|sh|dash|fish)$/
const INTERPRETER_FLAGS = /^(?:-[uBlx]|--(?:inspect|inspect-brk|watch|enable-source-maps|no-warnings))$/
const RUNNERS = new Set(['npm', 'npx', 'pnpm', 'pnpx', 'yarn', 'bun', 'bunx', 'uv', 'uvx', 'poetry'])

const SUBCOMMANDS = new Set(
  'apt brew cargo deno docker gh git go hermes just kubectl make pip pip3 podman systemctl terraform'.split(' ')
)

const FILE_VIEWERS = new Set('bat emacs less man more nano nvim tail vi view vim'.split(' '))
const VIEWER_FLAGS = /^(?:-[fFqvRNX]+|-nw|-n\d*|-\d+|\+\d*|\d+|--follow|--retry)$/

/** A plain word, by its basename. Assignments, URLs and options answer ''. */
function word(arg = '', allowed = /^[\p{L}\p{N}_.+~ -]+$/u): string {
  const name = path.posix.basename(arg)

  return !/^-|=|:\/\//.test(arg) && allowed.test(name) ? name : ''
}

const scriptName = (arg?: string) => word(arg, /^[\w.:-]+$/)

function describe([head = '', ...rest]: string[]): string {
  const program = path.posix.basename(head.replace(/^-/, '')).replace(/\p{C}/gu, '')
  const join = (...words: string[]) => [program, ...words].filter(Boolean).join(' ')

  if (INTERPRETERS.test(program)) {
    const args = rest.slice(rest.findIndex(arg => !INTERPRETER_FLAGS.test(arg)))

    if (program.startsWith('py') && args[0] === '-m') {
      return word(args[1]) ? join('-m', word(args[1])) : program
    }

    const script = word(args[0])
    // `npm` is really `node …/npm-cli.js`, and an extensionless script is an installed command.
    const launcher = script.replace(/(?:-cli)?\.[cm]?js$/, '')

    return script && (RUNNERS.has(launcher) || !script.includes('.'))
      ? describe([launcher, ...args.slice(1)])
      : join(script)
  }

  if (RUNNERS.has(program)) {
    const first = scriptName(rest[0])

    return join(first, first === 'run' ? scriptName(rest[1]) : '')
  }

  if (SUBCOMMANDS.has(program)) {
    const first = word(rest[0])

    return join(first, first === 'compose' ? word(rest[1]) : '')
  }

  if (FILE_VIEWERS.has(program)) {
    return join(word(rest.find(arg => !VIEWER_FLAGS.test(arg))))
  }

  if (program === 'ssh') {
    return join(word(rest[0]?.replace(/^[^@]*@/, '')))
  }

  return program === 'sudo' && word(rest[0]) ? join(describe(rest)) : program
}

/** What a tab calls the process with this argv: `npm run dev`, `vim notes.md`, `mysql`. */
export function commandName(argv: string[]): null | string {
  // A program that set its own title (npm does) leaves one string instead of an argv.
  const name = describe(argv.length === 1 && !argv[0].startsWith('/') ? argv[0].trim().split(/\s+/) : argv)
  const chars = [...name]

  return (chars.length > MAX_NAME ? `${chars.slice(0, MAX_NAME - 1).join('')}…` : name) || null
}

const ps = (field: string, pid: number | string) =>
  new Promise<string>((resolve, reject) => {
    execFile('ps', ['-ww', '-o', `${field}=`, '-p', String(pid)], { timeout: 2000 }, (error, stdout) =>
      error ? reject(error) : resolve(stdout.trim())
    )
  })

/** argv of the process group in front of the shell `pid`, or null while the shell itself is. */
async function foregroundArgv(pid: number): Promise<null | string[]> {
  if (process.platform === 'linux') {
    const stat = await fs.promises.readFile(`/proc/${pid}/stat`, 'utf8')
    // Fields after the parenthesised comm: state ppid pgrp session tty_nr tpgid …
    const [, , pgrp, , , tpgid] = stat.slice(stat.lastIndexOf(')') + 2).split(' ')

    if (tpgid === pgrp || Number(tpgid) <= 0) {
      return null
    }

    return (await fs.promises.readFile(`/proc/${tpgid}/cmdline`, 'utf8')).replace(/\0+$/, '').split('\0')
  }

  const tpgid = Number(await ps('tpgid', pid))

  return tpgid > 0 && tpgid !== pid ? (await ps('args', tpgid)).split(/\s+/) : null
}

// Each macOS answer costs two `ps` forks, so one is reused for this long.
const PS_REUSE_MS = 2000
const psAnswers = new WeakMap<object, { at: number; name: null | string; process: string }>()

/** The command in front of a local pty's shell, or null when that is the shell itself
 *  or it cannot be known. Windows has no foreground process group to ask for. */
export async function readForegroundCommand(pty: { pid: number; process: string }): Promise<null | string> {
  if (process.platform !== 'linux' && process.platform !== 'darwin') {
    return null
  }

  const read = () => foregroundArgv(pty.pid).then(argv => argv && commandName(argv), () => null)

  if (process.platform === 'linux') {
    return read()
  }

  // node-pty reads the foreground process' name without a fork: the same program needs no new `ps`.
  const current = pty.process
  const last = psAnswers.get(pty)

  if (last && last.process === current && Date.now() - last.at < PS_REUSE_MS) {
    return last.name
  }

  const name = await read()
  psAnswers.set(pty, { at: Date.now(), name, process: current })

  return name
}
