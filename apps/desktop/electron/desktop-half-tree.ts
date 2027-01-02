/**
 * Whether a published desktop half still holds its source, judged by content alone: every source file
 * with its size, then the same bytes, and links by where they lead. No clock is consulted. The gateway's twin is
 * `_copy_holds` in `hermes_cli/desktop_plugin_halves.py`; both writers share the folder and this rule.
 */

import fs from 'node:fs'
import path from 'node:path'

import { PACKAGE_MARKER } from '../../shared/src/desktop-plugin-files'

/** The whole published folder (the Webapp's host-side install applies the same cap); the loader reads
 *  at most a 16 MB `plugin.js` from it. */
export const DESKTOP_TREE_MAX_BYTES = 64 * 1024 * 1024

const COMPARE_CHUNK = 1024 * 1024

/** One published entry: `[kind, size]`. */
type TreeEntry = readonly ['file' | 'link', number]

/** The files a publication of `folder` holds, by `/`-separated relative path: names `skip` (a root-layout
 *  half's `ROOT_LAYOUT_SKIP`) leaves out at any depth and the top-level marker are not part of the half, and
 *  a link is listed, not followed. `null` when the tree cannot be read or passes the copy's size cap. */
async function treeListing(folder: string, skip: ReadonlySet<string>): Promise<Map<string, TreeEntry> | null> {
  const listing = new Map<string, TreeEntry>()
  const pending: [string, string][] = [[folder, '']]
  let total = 0

  try {
    while (pending.length > 0) {
      const [dir, prefix] = pending.pop()!

      for (const entry of await fs.promises.readdir(dir, { withFileTypes: true })) {
        const rel = prefix + entry.name

        if (skip.has(entry.name) || rel === PACKAGE_MARKER) {
          continue
        }

        if (entry.isSymbolicLink()) {
          listing.set(rel, ['link', 0])
        } else if (entry.isDirectory()) {
          pending.push([path.join(dir, entry.name), `${rel}/`])
        } else {
          const { size } = await fs.promises.lstat(path.join(dir, entry.name))
          total += size

          if (total > DESKTOP_TREE_MAX_BYTES) {
            return null
          }

          listing.set(rel, ['file', size])
        }
      }
    }
  } catch {
    return null
  }

  return listing
}

/** Same bytes, read in chunks so a large file is never held twice in memory. Unreadable is no match. */
async function sameBytes(a: string, b: string, size: number): Promise<boolean> {
  let left: fs.promises.FileHandle | undefined
  let right: fs.promises.FileHandle | undefined

  try {
    left = await fs.promises.open(a, 'r')
    right = await fs.promises.open(b, 'r')
    // Most assets are small. Use the listing only to size the buffers, never
    // to infer EOF. Keep a usable read size even if an empty file has grown.
    const chunkSize = Math.min(COMPARE_CHUNK, Math.max(4096, size))
    const leftChunk = Buffer.alloc(chunkSize)
    const rightChunk = Buffer.alloc(chunkSize)

    for (;;) {
      const [l, r] = await Promise.all([left.read(leftChunk, 0, chunkSize), right.read(rightChunk, 0, chunkSize)])

      if (
        l.bytesRead !== r.bytesRead ||
        !leftChunk.subarray(0, l.bytesRead).equals(rightChunk.subarray(0, r.bytesRead))
      ) {
        return false
      }

      if (l.bytesRead === 0) {
        return true
      }
    }
  } catch {
    return false
  } finally {
    await left?.close()
    await right?.close()
  }
}

/** The copy at `target` holds the whole half at `sourceDir`: each of its files and sizes, then the same bytes.
 *  A file only the copy has is the plugin's own data (a cache it saved beside its code), not a difference.
 *  No clock is consulted: a network share's clock behind the client, a host clock stepped back or a
 *  timestamp-preserving rewrite can each make a timestamp lie. A `plain` source (an installed package or a
 *  root-layout half, held to the plain-tree rule) with any link never holds, so its refusal is reported on
 *  every pass while the old copy stays; the link rules apply to a linked dev checkout only (the gateway's
 *  `_copy_holds`). */
export async function copyHolds(
  sourceDir: string,
  target: string,
  skip: ReadonlySet<string>,
  plain: boolean
): Promise<boolean> {
  const [listing, copy] = await Promise.all([treeListing(sourceDir, skip), treeListing(target, skip)])

  if (
    !listing ||
    !copy ||
    [...listing].some(([rel, [kind, size]]) => copy.get(rel)?.[0] !== kind || copy.get(rel)?.[1] !== size) ||
    (plain && [...listing.values()].some(([kind]) => kind === 'link'))
  ) {
    return false
  }

  for (const [rel, entry] of listing) {
    if (!(await sameEntry(entry, sourceDir, target, rel))) {
      return false
    }
  }

  return true
}

/** Two links that resolve nowhere (dangling or looping) hold when they carry the same text (a verbatim copy)
 *  or name the same place once read against their own real folders (`fs.cp` writes the link resolved), as the
 *  gateway's `_same_unresolved_link` decides; anything else would re-copy the half on every pass. */
async function sameUnresolvedLink(
  source: string,
  sourceText: null | string,
  copy: string,
  copyText: null | string
): Promise<boolean> {
  if (sourceText === null || copyText === null) {
    return false
  }

  if (sourceText === copyText) {
    return true
  }

  // Read against each link's real folder: the source is usually reached through the package link.
  const [sourceDir, copyDir] = await Promise.all([
    fs.promises.realpath(path.dirname(source)).catch(() => null),
    fs.promises.realpath(path.dirname(copy)).catch(() => null)
  ])

  return (
    sourceDir !== null && copyDir !== null && path.resolve(sourceDir, sourceText) === path.resolve(copyDir, copyText)
  )
}

/** A file holds the same bytes. A link (only a linked dev checkout publishes one) holds when both resolve to
 *  the same place, when both keep the same relative text into the half (its target is then compared as part
 *  of the tree), or when both resolve to files with the same bytes: the copy may keep a link verbatim or
 *  resolved, and a checkout that repoints `plugin.js` at another build must still be re-copied. A link that
 *  resolves on neither side (dangling or looping) holds by its text alone (`sameUnresolvedLink`; the
 *  gateway's `_same_entry`). */
async function sameEntry([kind, size]: TreeEntry, sourceDir: string, target: string, rel: string): Promise<boolean> {
  const source = path.join(sourceDir, rel)
  const copy = path.join(target, rel)

  if (kind === 'file') {
    return sameBytes(source, copy, size)
  }

  const [sourceReal, copyReal, half] = await Promise.all([
    fs.promises.realpath(source).catch(() => null),
    fs.promises.realpath(copy).catch(() => null),
    fs.promises.realpath(sourceDir).catch(() => null)
  ])

  if (sourceReal !== null && sourceReal === copyReal) {
    return true
  }

  const [sourceText, copyText] = await Promise.all([
    fs.promises.readlink(source).catch(() => null),
    fs.promises.readlink(copy).catch(() => null)
  ])

  if (sourceReal === null && copyReal === null) {
    return await sameUnresolvedLink(source, sourceText, copy, copyText)
  }

  if (
    sourceText !== null &&
    !path.isAbsolute(sourceText) &&
    sourceText === copyText &&
    half !== null &&
    sourceReal !== null &&
    !path.relative(half, sourceReal).startsWith('..') &&
    !path.isAbsolute(path.relative(half, sourceReal))
  ) {
    return true
  }

  const [sourceStat, copyStat] = await Promise.all([
    fs.promises.stat(source).catch(() => null),
    fs.promises.stat(copy).catch(() => null)
  ])

  return sourceStat?.isFile() && copyStat?.isFile() ? sameBytes(source, copy, sourceStat.size) : false
}
