/**
 * ssh-config.ts
 *
 * Pure, electron-free helpers for reading the user's OpenSSH client config:
 * `Host` aliases for the settings UI's suggestions, `Include` traversal
 * (read-only), and `ssh -G` output parsing. No `import 'electron'` so it's
 * unit-testable without Electron; main.ts wires the fs + `ssh -G` exec in.
 */

import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

// One config line as OpenSSH reads it: a case-insensitive keyword, then arguments
// separated by blanks. `Keyword=value` is the same line, a double-quoted argument
// may hold blanks, and an argument starting with `#` begins a comment.
function parseSshConfigLine(rawLine: string): { args: string[]; keyword: string } | null {
  const m = /^([a-z]\w*)(?:\s*=\s*|\s+)(.*)$/i.exec(rawLine.trim())

  if (!m) {
    return null
  }

  const args: string[] = []

  for (const [token, quoted] of m[2].matchAll(/"([^"]*)"|\S+/g)) {
    if (token.startsWith('#')) {
      break
    }

    args.push(quoted ?? token)
  }

  return { args, keyword: m[1].toLowerCase() }
}

function sshConfigArgs(text, keyword: string): string[] {
  return String(text || '')
    .split('\n')
    .flatMap(rawLine => {
      const line = parseSshConfigLine(rawLine)

      return line?.keyword === keyword ? line.args : []
    })
}

function parseSshConfigHosts(text) {
  const literal = sshConfigArgs(text, 'host').filter(pattern => pattern && !/[*?]|^!/.test(pattern))

  return [...new Set(literal)]
}

function parseSshConfigIncludes(text) {
  return sshConfigArgs(text, 'include').filter(Boolean)
}

// `Include config.d/*` is the usual way to split a config, so patterns are expanded
// the way OpenSSH does: sorted, and nothing when no file matches.
function expandIncludePattern(target: string): string[] {
  if (!/[*?[]/.test(target)) {
    return [target]
  }

  try {
    return fs.globSync(target).sort()
  } catch {
    return []
  }
}

function collectSshConfigHosts(rootPath = '', deps: any = {}) {
  const readFile =
    deps.readFile ||
    (p => {
      try {
        return fs.readFileSync(p, 'utf8')
      } catch {
        return null
      }
    })

  const homeDir = deps.homeDir || os.homedir()
  const root = rootPath || path.join(homeDir, '.ssh', 'config')
  const sshDir = path.join(homeDir, '.ssh')

  const out: string[] = []
  const seen = new Set()
  const visited = new Set()

  const resolveIncludePath = token => {
    if (token.startsWith('~/')) {
      return path.join(homeDir, token.slice(2))
    }

    if (path.isAbsolute(token)) {
      return token
    }

    return path.join(sshDir, token)
  }

  const walk = (filePath, depth) => {
    if (depth > 8 || visited.has(filePath)) {
      return
    }

    visited.add(filePath)
    const text = readFile(filePath)

    if (text == null) {
      return
    }

    for (const host of parseSshConfigHosts(text)) {
      if (!seen.has(host)) {
        seen.add(host)
        out.push(host)
      }
    }

    for (const token of parseSshConfigIncludes(text)) {
      const target = resolveIncludePath(token)
      const expanded = (deps.globSync || expandIncludePattern)(target)

      for (const p of expanded) {
        walk(p, depth + 1)
      }
    }
  }

  walk(root, 0)

  return out
}

function parseSshGOutput(text) {
  const out: { hostname: string | null; user: string | null; port: number | null; identityFile: string | null } = {
    hostname: null,
    user: null,
    port: null,
    identityFile: null
  }

  for (const rawLine of String(text || '').split('\n')) {
    const line = rawLine.trim()

    if (!line) {
      continue
    }

    const sp = line.indexOf(' ')

    if (sp === -1) {
      continue
    }

    const key = line.slice(0, sp).toLowerCase()
    const value = line.slice(sp + 1).trim()

    if (key === 'hostname' && !out.hostname) {
      out.hostname = value
    } else if (key === 'user' && !out.user) {
      out.user = value
    } else if (key === 'port' && !out.port) {
      out.port = Number.parseInt(value, 10) || null
    } else if (key === 'identityfile' && !out.identityFile) {
      out.identityFile = value
    }
  }

  return out
}

export { collectSshConfigHosts, parseSshConfigHosts, parseSshConfigIncludes, parseSshGOutput }
