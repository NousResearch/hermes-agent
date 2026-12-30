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
import {
  freshSessionServed,
  newSessionInAgent,
  normalizeProfileKey,
  requestFreshSession,
  resolveNewChatOwnerRoute
} from '@/store/profile'
import { $connection, $selectedStoredSessionId, $sessions, resolveComposerSessionKey } from '@/store/session'

import { libraryCopy } from './library-copy'
import { librarySelectionCopy } from './library-selection-copy'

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

const ambientRoute = (): Route => ({
  connectionId: ambientConnection(),
  profile: normalizeProfileKey($connection.get()?.profile)
})

/** The owner a new chat started now would get. */
function newChatRoute(): Route {
  const fresh = resolveNewChatOwnerRoute()

  return fresh ? { connectionId: fresh.connectionId, profile: normalizeProfileKey(fresh.profile) } : ambientRoute()
}

/** The main composer's draft and the machine/profile its send goes to: the selected chat's owner,
 *  else the owner a new chat would get. */
export function mainDraftTarget(): { key: null | string; route: Route } {
  const key = resolveComposerSessionKey($selectedStoredSessionId.get(), $sessions.get())

  if (key) {
    const ambient = ambientRoute()
    const owner = sessionFileOwnerScope(key)

    return {
      key,
      route: owner
        ? { connectionId: owner.connectionId || ambient.connectionId, profile: normalizeProfileKey(owner.profile) }
        : ambient
    }
  }

  return { key: null, route: newChatRoute() }
}

const statOnOwner = (path: string, revision: Pick<LibraryRevision, 'owner' | 'sessionId'>) =>
  desktopFsGatewayApi<FileStat>('stat', path, { owner: revision.owner, sessionId: revision.sessionId })

/** Whether the file now differs from the Library entry: written after the turn that listed it, or
 *  a gateway that cannot say when it was written. */
export const isLaterRevision = (item: Pick<ArtifactRecord, 'timestamp'>, stat: FileStat) =>
  typeof stat.mtimeMs !== 'number' || stat.mtimeMs > item.timestamp + REVISION_SLACK_MS

/** Add `attachments` to a chat's draft without touching its text: flush a mounted composer's edits
 *  into the stash, add the chips there, then repaint the composer from it. An unmounted composer
 *  picks the chips up from the stash when it mounts. `key` null is the new-chat draft. */
function addToDraft(
  key: null | string,
  attachments: readonly ComposerAttachment[],
  composers: readonly string[]
): void {
  composers.forEach(composer => requestComposerDraftSync('flush', composer))
  const draft = takeSessionDraft(key)
  const added = new Set(attachments.map(attachment => attachment.id))
  const kept = draft.attachments.filter(existing => !added.has(existing.id))
  stashSessionDraft(key, draft.text, [...kept, ...attachments])
  composers.forEach(composer => requestComposerDraftSync('reload', composer))
}

/** A Library item with the chat that lists it. */
export interface LibraryPick {
  chat: IndexedChat | undefined
  item: ArtifactRecord
}

/** The one machine and profile that own every pick, or null (with a notice) when they differ: one
 *  draft goes to one owner, and only that owner can read the files. */
function sharedOwner(picks: readonly LibraryPick[]): null | Route {
  const owners = picks.map(({ chat, item }) => libraryItemRoute(item, chat))
  const first = owners[0]

  if (!first) {
    return null
  }

  if (owners.some(owner => routeKey(owner) !== routeKey(first))) {
    notify({ kind: 'warning', message: librarySelectionCopy(getRuntimeI18nLocale()).mixedOwners })

    return null
  }

  return first
}

/** Stat every pick on its owner and ask once about the ones written after their chat listed them.
 *  All or nothing: null when a file cannot be read or the user declines. */
async function pinPicks(picks: readonly LibraryPick[], owner: Route): Promise<ComposerAttachment[] | null> {
  const copy = libraryCopy(getRuntimeI18nLocale()).attach
  const later: string[] = []
  let chips: ComposerAttachment[]

  try {
    chips = await Promise.all(
      picks.map(async ({ item }) => {
        const revision: LibraryRevision = { owner, sessionId: item.sessionId, stamp: '' }
        const stat = await statOnOwner(item.value, revision)
        const refText = `@file:${formatRefValue(item.value)}`

        if (isLaterRevision(item, stat)) {
          later.push(item.label)
        }

        return {
          detail: item.value,
          id: attachmentId('file', refText),
          kind: 'file' as const,
          label: item.label,
          libraryRevision: { ...revision, stamp: stat.stamp },
          refText
        }
      })
    )
  } catch (error) {
    notifyError(error, copy.failed)

    return null
  }

  if (later.length > 0) {
    const ok = await confirmInScope({
      confirmLabel: copy.confirm,
      description: copy.changedBody(later.join(', ')),
      title: copy.changedTitle
    })

    if (!ok) {
      return null
    }
  }

  return chips
}

function noteAttached(chips: readonly ComposerAttachment[]): void {
  const locale = getRuntimeI18nLocale()
  const only = chips.length === 1 ? chips[0] : null

  notify({
    kind: 'info',
    message: only
      ? libraryCopy(locale).attach.attached(only.label)
      : librarySelectionCopy(locale).attached(chips.length)
  })
}

/** Commit pinned chips to the main composer's draft if it is still the destination they were
 *  checked for (another chat may have been selected while a stat or dialog was out). */
function commitToMainDraft(chips: readonly ComposerAttachment[], key: null | string, owner: Route): boolean {
  const now = mainDraftTarget()

  if (now.key !== key || routeKey(now.route) !== routeKey(owner)) {
    notify({ kind: 'warning', message: libraryCopy(getRuntimeI18nLocale()).attach.otherOwner(owner.profile) })

    return false
  }

  addToDraft(key, chips, ['main'])
  noteAttached(chips)

  return true
}

const attachable = (picks: readonly LibraryPick[]) => picks.filter(({ item }) => canAttachLibraryItem(item))

/** Attach Library files to the current unsent draft as `@file:` references the owning gateway
 *  expands at send (its workspace guard, size caps and binary stub apply; no bytes cross here).
 *  Refuses files another machine or profile owns, warns before attaching a later revision, and
 *  never sends. */
export async function attachLibraryPicksToDraft(picks: readonly LibraryPick[]): Promise<boolean> {
  const files = attachable(picks)
  const owner = sharedOwner(files)
  const target = mainDraftTarget()

  if (!owner) {
    return false
  }

  if (routeKey(owner) !== routeKey(target.route)) {
    notify({ kind: 'warning', message: libraryCopy(getRuntimeI18nLocale()).attach.otherOwner(owner.profile) })

    return false
  }

  const chips = await pinPicks(files, owner)

  return chips ? commitToMainDraft(chips, target.key, owner) : false
}

export const attachLibraryItemToDraft = (item: ArtifactRecord, chat: IndexedChat | undefined): Promise<boolean> =>
  attachLibraryPicksToDraft([{ chat, item }])

/** Start a new chat on the files' own machine and profile with them in its draft. Never sends. */
export async function askAboutLibraryPicks(picks: readonly LibraryPick[]): Promise<boolean> {
  const files = attachable(picks)
  const owner = sharedOwner(files)
  // Checked before the new chat opens, so declining leaves the user in the Library.
  const chips = owner && (await pinPicks(files, owner))

  if (!owner || !chips) {
    return false
  }

  if (routeKey(newChatRoute()) === routeKey(owner)) {
    requestFreshSession()
  } else {
    newSessionInAgent(owner)
  }

  await freshSessionServed()

  return commitToMainDraft(chips, null, owner)
}

/** Put the files in the draft of the chat they came from, beside anything typed there, then `open`
 *  that chat. Needs every file from one chat. Never sends. */
export async function continueWithLibraryPicks(picks: readonly LibraryPick[], open: () => void): Promise<boolean> {
  const files = attachable(picks)
  const owner = sharedOwner(files)
  const sessionId = files[0]?.item.sessionId
  const chips = owner && sessionId ? await pinPicks(files, owner) : null

  if (!chips || !sessionId) {
    return false
  }

  // The chat may be on screen in the main composer or in its own split.
  addToDraft(resolveComposerSessionKey(sessionId, $sessions.get()), chips, ['main', `tile:${sessionId}`])
  open()
  noteAttached(chips)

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
