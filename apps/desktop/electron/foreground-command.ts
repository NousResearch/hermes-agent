// The short name of the command in front of a terminal's shell, for its tab.
// Derived here, in the main process, so argv itself never reaches the renderer.
import { execFile } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'

const MAX_NAME = 40

// argv can hold passwords and tokens, so an argument is shown only where this file
// knows what it is: a script, a subcommand, a file to view, a host. Any other
// program shows its name alone, and the first option we don't know ends the search,
// because the word after it may be that option's value. An option is skipped only if
// no program it is skipped for gives it a value.
const INTERPRETERS = new Set('python pypy node nodejs tsx ruby perl php lua bash zsh sh dash fish'.split(' '))
const INTERPRETER_FLAGS = /^(?:-u|--(?:inspect|inspect-brk|watch|enable-source-maps|no-warnings))$/
const RUNNERS = new Set(['npm', 'npx', 'pnpm', 'pnpx', 'yarn', 'bun', 'bunx', 'uv', 'uvx', 'poetry'])

// Not `hermes`: its first word can be a chat prompt.
const SUBCOMMANDS = new Set(
  'apt brew cargo deno docker gh git go just kubectl make pip podman systemctl terraform'.split(' ')
)

const FILE_VIEWERS = new Set('bat emacs less man more nano nvim tail vi view vim'.split(' '))
// A manual section, and how much of a log to follow. Other viewers show a file only when it comes first.
const SECTION = /^\d$/
const TAIL_FLAGS = /^(?:-[fFqv]+|-n?\d*|\+?\d+|--follow|--retry)$/

/** A plain word, by its basename. Assignments, URLs and options answer ''. */
function word(arg = '', allowed = /^[\p{L}\p{N}_.+~-]+$/u): string {
  const name = path.posix.basename(arg)

  return !/^[-+]|=|:\/\//.test(arg) && allowed.test(name) ? name : ''
}

const scriptName = (arg?: string) => word(arg, /^[\w.:-]+$/)

/** `python3.12`, `pip3` and `ruby3.2` are python, pip and ruby. */
const unversioned = (name: string) => name.replace(/\d[\d.]*t?$/, '')

function describe([title = '', ...args]: string[]): string {
  // A program that set its own title (npm does) leaves one string instead of an argv,
  // so nothing after the first space is ever part of the program's name.
  const [head, ...rest] = [...title.trim().split(/\s+/), ...args]

  const program = path.posix
    .basename(head.replace(/^-/, ''))
    .replace(/\p{C}/gu, '')
    // What python3 becomes when it is a macOS framework build.
    .replace(/^Python$/, 'python3')

  const family = unversioned(program)
  const join = (...words: string[]) => [program, ...words].filter(Boolean).join(' ')

  if (INTERPRETERS.has(family)) {
    const [target, ...targetArgs] = rest.slice(rest.findIndex(arg => !INTERPRETER_FLAGS.test(arg)))

    if (family.startsWith('py') && target === '-m') {
      return word(targetArgs[0]) ? join('-m', word(targetArgs[0])) : program
    }

    const script = word(target)
    // `npm` is really `node …/npm-cli.js`, and an extensionless script is an installed command.
    const launcher = script.replace(/(?:-cli)?\.[cm]?js$/, '')

    return script && (RUNNERS.has(launcher) || !unversioned(script).includes('.'))
      ? describe([launcher, ...targetArgs])
      : join(script)
  }

  if (RUNNERS.has(program)) {
    const first = scriptName(rest[0])

    return join(first, first === 'run' ? scriptName(rest[1]) : '')
  }

  if (SUBCOMMANDS.has(family)) {
    const first = word(rest[0])

    return join(first, first === 'compose' && ['docker', 'podman'].includes(program) ? word(rest[1]) : '')
  }

  if (FILE_VIEWERS.has(program)) {
    const skipped = program === 'tail' ? TAIL_FLAGS : program === 'man' ? SECTION : null

    return join(word(rest.find(arg => !skipped?.test(arg)), /^[\p{L}\p{N}_.+~ -]+$/u))
  }

  if (program === 'ssh') {
    return join(word(rest[0], /^[\w.@-]+$/).replace(/^.*@/, ''))
  }

  return program === 'sudo' && word(rest[0]) ? join(describe(rest)) : program
}

/** What a tab calls the process with this argv: `npm run dev`, `vim notes.md`, `mysql`. */
export function commandName(argv: string[]): null | string {
  const name = describe(argv)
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

/** The command in front of a local pty's shell, or null when that is the shell itself
 *  or it cannot be known. Windows has no foreground process group to ask for. */
export async function readForegroundCommand(pty: { pid: number }): Promise<null | string> {
  if (process.platform !== 'linux' && process.platform !== 'darwin') {
    return null
  }

  return foregroundArgv(pty.pid).then(argv => argv && commandName(argv), () => null)
}
