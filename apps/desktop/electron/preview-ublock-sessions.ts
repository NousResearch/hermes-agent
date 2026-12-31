// Every named profile browses in its own Preview session, and Electron loads extensions and request
// listeners per session. This mirrors the default session's uBlock state into each of the others,
// so a profile is filtered without sharing its browsing state.

import type { Session } from 'electron'

import type { PreviewUblockExtension } from './preview-ublock'
import type { PreviewUblockRequestBlocker } from './preview-ublock-request-blocker'

export interface PreviewUblockSessions {
  attach(session: Session): void
  dispose(): void
  reloadRules(session: Session): void
  /** Resolves once the session's extension matches the last `sync`. */
  ready(session: Session): Promise<void>
  /** The extension directory to filter with, or null when content blocking is off. */
  sync(extensionPath: null | string): void
}

interface Mirror {
  blocker: PreviewUblockRequestBlocker
  extension: null | PreviewUblockExtension
  work: Promise<void>
}

export function createPreviewUblockSessions({
  createBlocker,
  log,
  reconcile
}: {
  createBlocker: (session: Session) => PreviewUblockRequestBlocker
  log: (message: string) => void
  reconcile: (session: Session, extension: PreviewUblockExtension) => Promise<boolean>
}): PreviewUblockSessions {
  const mirrors = new Map<Session, Mirror>()
  let wanted: null | string = null

  // Reads `wanted` when it runs, not when it was queued: a disable during a load still wins.
  const load = async (session: Session, mirror: Mirror): Promise<void> => {
    if (mirror.extension && mirror.extension.path !== wanted) {
      session.extensions.removeExtension(mirror.extension.id)
      mirror.extension = null
    }

    if (!wanted || mirror.extension) {
      return
    }

    mirror.extension = await session.extensions.loadExtension(wanted, { allowFileAccess: false })
    const ready = await reconcile(session, mirror.extension)
    // Loading an extension can replace the session's listener, so put the policy back.
    mirror.blocker.loadRules(mirror.extension.path)

    if (!ready) {
      log('[preview] uBlock Origin Lite did not come up in a profile Preview session')
    }
  }

  const apply = (session: Session, mirror: Mirror): void => {
    // Request blocking needs only the files on disk, so it starts before the extension has loaded.
    mirror.blocker.setActive(Boolean(wanted && mirror.blocker.loadRules(wanted)))
    mirror.work = mirror.work
      .then(() => load(session, mirror))
      .catch(error => log(`[preview] uBlock profile session failed: ${error instanceof Error ? error.message : error}`))
  }

  return {
    attach(session) {
      if (mirrors.has(session)) {
        return
      }

      const mirror: Mirror = { blocker: createBlocker(session), extension: null, work: Promise.resolve() }
      mirrors.set(session, mirror)
      apply(session, mirror)
    },
    dispose() {
      wanted = null

      for (const [session, mirror] of mirrors) {
        apply(session, mirror)
        mirror.blocker.dispose()
      }

      mirrors.clear()
    },
    reloadRules(session) {
      mirrors.get(session)?.blocker.reloadRules()
    },
    ready(session) {
      return mirrors.get(session)?.work ?? Promise.resolve()
    },
    sync(extensionPath) {
      wanted = extensionPath

      for (const [session, mirror] of mirrors) {
        apply(session, mirror)
      }
    }
  }
}
