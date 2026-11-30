// appimage-payload-shared.mjs — pure AppImage payload key and Linux mountinfo
// parsing helpers, shared by the desktop app (via appimage-payload.ts) and the
// CI smoke driver (which runs under Node's type-stripping and cannot import
// extensionless TypeScript modules). No Electron imports here; only node:path.

import path from 'node:path'

/** Matches write-build-stamp.mjs's all-zero placeholder for non-git builds. */
function isFallbackCommit(commit) {
  return /^0{7,40}$/.test(commit)
}

/** One directory per build, so a rebuild at the same commit never runs an older copy. */
export function payloadCopyKey(stamp) {
  if (!stamp?.commit || !stamp.builtAt || stamp.source === 'fallback' || isFallbackCommit(stamp.commit)) {
    return null
  }
  const version = stamp.displayVersion ? `${stamp.displayVersion}-` : ''
  return `${version}${stamp.commit.slice(0, 12)}-${stamp.builtAt}`.replace(/[^\w.+-]/g, '')
}

function unescapeMountPath(value) {
  return value.replace(/\\([0-7]{3})/g, (_match, octal) => String.fromCharCode(Number.parseInt(octal, 8)))
}

/** The filesystem type of the innermost mount holding `target`, from /proc/self/mountinfo. */
export function mountTypeFor(target, mountinfo) {
  let best = null
  for (const line of mountinfo.split('\n')) {
    const [mount, filesystem] = line.split(' - ')
    const point = unescapeMountPath(mount?.split(' ')[4] ?? '')
    const relative = path.posix.relative(point, target)
    if (!filesystem || !point || relative.startsWith('..') || path.posix.isAbsolute(relative)) {
      continue
    }
    if (!best || point.length >= best.point.length) {
      best = { point, type: filesystem.split(' ')[0] }
    }
  }
  return best?.type ?? null
}
