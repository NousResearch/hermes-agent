import type fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

function decodeSegmentsPreservingStructure(input: string): string | null {
  if (!/%[0-9a-fA-F]{2}/.test(input)) {
    return null
  }

  let decoded: string

  try {
    decoded = decodeURIComponent(input)
  } catch {
    return null
  }

  if (decoded === input || decoded.includes('\0')) {
    return null
  }

  const rawSegments = input.split(/[/\\]/)
  const decodedSegments = decoded.split(/[/\\]/)

  if (rawSegments.length !== decodedSegments.length) {
    return null
  }

  for (let i = 0; i < decodedSegments.length; i += 1) {
    if ((decodedSegments[i] === '.' || decodedSegments[i] === '..') && rawSegments[i] !== decodedSegments[i]) {
      return null
    }
  }

  return decoded
}

function literalResolverPrefix(trimmedPath: string, baseDir?: fs.PathOrFileDescriptor): string | null {
  if (trimmedPath === '~' || trimmedPath.startsWith('~/') || trimmedPath.startsWith('~\\')) {
    return path.resolve(os.homedir())
  }

  if (!path.isAbsolute(trimmedPath)) {
    const baseInput = typeof baseDir === 'string' && baseDir.trim() ? baseDir : process.cwd()

    return path.resolve(baseInput)
  }

  return null
}

function commonDirectoryPrefix(resolverPrefix: string, resolvedPath: string): string | null {
  const parsedPrefix = path.parse(resolverPrefix)
  const parsedResolved = path.parse(resolvedPath)

  if (parsedPrefix.root !== parsedResolved.root) {
    return parsedResolved.root
  }

  const prefixParts = resolverPrefix.slice(parsedPrefix.root.length).split(path.sep).filter(Boolean)
  const resolvedParts = resolvedPath.slice(parsedResolved.root.length).split(path.sep).filter(Boolean)

  // Every segment of resolvedPath came from resolverPrefix itself (e.g. `..`
  // walked into baseDir or one of its ancestors): nothing caller-supplied left.
  if (resolvedParts.length <= prefixParts.length && resolvedParts.every((part, i) => part === prefixParts[i])) {
    return null
  }

  const shared: string[] = []
  const maxShared = Math.min(prefixParts.length, Math.max(0, resolvedParts.length - 1))

  for (let i = 0; i < maxShared; i += 1) {
    if (prefixParts[i] !== resolvedParts[i]) {
      break
    }

    shared.push(prefixParts[i]!)
  }

  return shared.length ? path.join(parsedResolved.root, ...shared) : parsedResolved.root
}

/** Markdown hrefs often percent-encode spaces (`/tmp/Screenshot%201.png`), while
 *  the file on disk keeps literal spaces. Mirror the gateway's `_decoded_candidate`
 *  (#103425): decode only caller-supplied segments of the already-resolved native
 *  path on ENOENT, keeping resolver-supplied prefixes (baseDir, cwd, home) literal,
 *  and refuse any candidate whose decoding changes the root, alters path segments,
 *  or introduces `.`/`..`. */
export function percentDecodedResolvedPathCandidate(
  rawFilePath: unknown,
  resolvedPath: string,
  baseDir?: fs.PathOrFileDescriptor
): string | null {
  if (typeof rawFilePath !== 'string') {
    return null
  }

  const trimmed = rawFilePath.trim()

  if (/^file:/i.test(trimmed) || !/%[0-9a-fA-F]{2}/.test(trimmed)) {
    return null
  }

  const prefix = literalResolverPrefix(trimmed, baseDir)

  if (prefix !== null) {
    const sharedPrefix = commonDirectoryPrefix(prefix, resolvedPath)

    if (sharedPrefix === null) {
      return null
    }

    const prefixWithSep = sharedPrefix.endsWith(path.sep) ? sharedPrefix : `${sharedPrefix}${path.sep}`

    if (!resolvedPath.startsWith(prefixWithSep)) {
      return null
    }

    const decodedTail = decodeSegmentsPreservingStructure(resolvedPath.slice(prefixWithSep.length))

    return decodedTail ? `${prefixWithSep}${decodedTail}` : null
  }

  const decoded = decodeSegmentsPreservingStructure(resolvedPath)

  return decoded && path.parse(decoded).root === path.parse(resolvedPath).root ? decoded : null
}
