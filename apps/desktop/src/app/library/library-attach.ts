import { ambientOwnerConnectionId, sessionFileOwnerScope } from '@/api/client'
import { type ArtifactRecord } from '@/app/artifacts/artifact-utils'
import type { IndexedChat } from '@/app/artifacts/item-index-snapshot'
import { formatRefValue } from '@/components/assistant-ui/directive-text'
import { getRuntimeI18nLocale } from '@/i18n/runtime'
import { attachmentId } from '@/lib/chat-runtime'
import { desktopFsGatewayApi } from '@/lib/desktop-fs'
import { isArtifactFilePath } from '@/lib/media'
import {
  type ComposerAttachment,
  type LibraryRevision,
  requestComposerDraftSync,
  stashSessionDraft,
  takeSessionDraft
} from '@/store/composer'
import { confirmInScope } from '@/store/confirm'
import { notify, notifyError } from '@/store/notifications'
import { normalizeProfileKey, resolveNewChatOwnerRoute } from '@/store/profile'
import { $connection, $selectedStoredSessionId, $sessions, resolveComposerSessionKey } from '@/store/session'

import { libraryCopy } from './library-copy'

/** A file's change metadata from the owning gateway's `/api/fs/stat`. SSH workspaces omit mtime. */
interface FileStat {
  mtimeMs?: number
  stamp: string
}

interface Route {
  connectionId: string
  profile: string
}

/** A file written this long after its Library entry counts as a later revision (clock/rounding slack). */
const REVISION_SLACK_MS = 2_000

const routeKey = (route: Route) => `${route.connectionId}\u0000${normalizeProfileKey(route.profile)}`
const ambientConnection = () => ambientOwnerConnectionId() || 'local'

/** Only a gateway file is eligible: links have no revision, and an image chip would read this
 *  machine's disk at send time instead of the owner's. */
export const canAttachLibraryItem = (item: ArtifactRecord) => item.kind === 'file' && isArtifactFilePath(item.value)

/** The machine and profile that hold the item: its chat's owner. */
export function libraryItemRoute(item: ArtifactRecord, chat: IndexedChat | undefined): Route {
  return {
    connectionId: chat?.connectionId || 'local',
    profile: normalizeProfileKey(chat?.profile ?? item.profile)
  }
}

/** The main composer's draft and the machine/profile its send goes to: the selected chat's owner,
 *  else the owner a new chat would get. */
export function mainDraftTarget(): { key: null | string; route: Route } {
  const key = resolveComposerSessionKey($selectedStoredSessionId.get(), $sessions.get())
  const ambient = { connectionId: ambientConnection(), profile: normalizeProfileKey($connection.get()?.profile) }

  if (key) {
    const owner = sessionFileOwnerScope(key)

    return {
      key,
      route: owner
        ? { connectionId: owner.connectionId || ambient.connectionId, profile: normalizeProfileKey(owner.profile) }
        : ambient
    }
  }

  const fresh = resolveNewChatOwnerRoute()

  return {
    key: null,
    route: fresh ? { connectionId: fresh.connectionId, profile: normalizeProfileKey(fresh.profile) } : ambient
  }
}

const statOnOwner = (path: string, revision: Pick<LibraryRevision, 'owner' | 'sessionId'>) =>
  desktopFsGatewayApi<FileStat>('stat', path, { owner: revision.owner, sessionId: revision.sessionId })

/** Whether the file now differs from the Library entry: written after the turn that listed it, or
 *  a gateway that cannot say when it was written. */
export const isLaterRevision = (item: Pick<ArtifactRecord, 'timestamp'>, stat: FileStat) =>
  typeof stat.mtimeMs !== 'number' || stat.mtimeMs > item.timestamp + REVISION_SLACK_MS

/** Add `attachment` to the main composer's draft without touching its text: flush a mounted
 *  composer's edits into the stash, add the chip there, then repaint the composer from it. An
 *  unmounted composer picks the chip up from the stash when it mounts. */
function addToMainDraft(key: null | string, attachment: ComposerAttachment): void {
  requestComposerDraftSync('flush', 'main')
  const draft = takeSessionDraft(key)
  const kept = draft.attachments.filter(existing => existing.id !== attachment.id)
  stashSessionDraft(key, draft.text, [...kept, attachment])
  requestComposerDraftSync('reload', 'main')
}

/** Attach a Library file to the current unsent draft as an `@file:` reference the owning gateway
 *  expands at send (its workspace guard, size caps and binary stub apply; no bytes cross here).
 *  Refuses a file another machine or profile owns, warns before attaching a later revision, and
 *  never sends. */
export async function attachLibraryItemToDraft(item: ArtifactRecord, chat: IndexedChat | undefined): Promise<boolean> {
  const copy = libraryCopy(getRuntimeI18nLocale()).attach

  if (!canAttachLibraryItem(item)) {
    return false
  }

  const owner = libraryItemRoute(item, chat)
  const target = mainDraftTarget()

  if (routeKey(owner) !== routeKey(target.route)) {
    notify({ kind: 'warning', message: copy.otherOwner(owner.profile) })

    return false
  }

  const revision: LibraryRevision = { owner, sessionId: item.sessionId, stamp: '' }
  let stat: FileStat

  try {
    stat = await statOnOwner(item.value, revision)
  } catch (error) {
    notifyError(error, copy.failed)

    return false
  }

  if (isLaterRevision(item, stat)) {
    const ok = await confirmInScope({
      confirmLabel: copy.confirm,
      description: copy.changedBody(item.label),
      title: copy.changedTitle
    })

    if (!ok) {
      return false
    }
  }

  // The draft may have moved (another chat selected) while the stat or dialog was out.
  const now = mainDraftTarget()

  if (now.key !== target.key || routeKey(now.route) !== routeKey(owner)) {
    notify({ kind: 'warning', message: copy.otherOwner(owner.profile) })

    return false
  }

  const refText = `@file:${formatRefValue(item.value)}`

  addToMainDraft(target.key, {
    detail: item.value,
    id: attachmentId('file', refText),
    kind: 'file',
    label: item.label,
    libraryRevision: { ...revision, stamp: stat.stamp },
    refText
  })
  notify({ kind: 'info', message: copy.attached(item.label) })

  return true
}

/** Recheck every Library chip right before a send: a file rewritten since it was attached (or now
 *  unreadable) stops the send and keeps the draft, instead of sending a revision nobody picked. */
export async function libraryRevisionsCurrent(attachments: readonly ComposerAttachment[]): Promise<boolean> {
  const pinned = attachments.filter(
    (attachment): attachment is ComposerAttachment & { libraryRevision: LibraryRevision } =>
      Boolean(attachment.libraryRevision)
  )

  if (pinned.length === 0) {
    return true
  }

  const target = mainDraftTarget()
  const destination = routeKey(target.route)
  const copy = libraryCopy(getRuntimeI18nLocale()).attach
  const foreign = pinned.find(a => routeKey(a.libraryRevision.owner) !== destination)

  if (foreign) {
    notify({ kind: 'warning', message: copy.otherOwner(foreign.libraryRevision.owner.profile) })

    return false
  }

  const stale: string[] = []

  await Promise.all(
    pinned.map(async attachment => {
      try {
        if (!attachment.detail || !attachment.libraryRevision.stamp) {
          stale.push(attachment.label)

          return
        }

        const stat = await statOnOwner(attachment.detail, attachment.libraryRevision)

        if (stat.stamp !== attachment.libraryRevision.stamp) {
          stale.push(attachment.label)
        }
      } catch {
        stale.push(attachment.label)
      }
    })
  )

  const now = mainDraftTarget()

  if (now.key !== target.key || routeKey(now.route) !== destination) {
    notify({ kind: 'warning', message: copy.otherOwner(target.route.profile) })

    return false
  }

  if (stale.length > 0) {
    notify({ kind: 'warning', message: copy.sendChanged(stale.join(', ')) })

    return false
  }

  return true
}
