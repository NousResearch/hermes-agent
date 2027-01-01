import { ambientOwnerConnectionId, sessionFileOwnerScope } from '@/api/client'
import { type ArtifactRecord } from '@/app/artifacts/artifact-utils'
import type { IndexedChat } from '@/app/artifacts/item-index-snapshot'
import { refuseLibraryChipsInQueue } from '@/app/chat/composer/hooks/library-chip-queue'
import { chatReturnTile } from '@/app/chat/sidebar/chat-return'
import { formatRefValue } from '@/components/assistant-ui/directive-text'
import { getRuntimeI18nLocale } from '@/i18n/runtime'
import { BROWSER_UPLOAD_MAX_BYTES } from '@/lib/browser-uploads'
import { attachmentId } from '@/lib/chat-runtime'
import { desktopFsGatewayApi } from '@/lib/desktop-fs'
import { isArtifactFilePath } from '@/lib/media'
import { isWindowsAbsolutePath } from '@/lib/path-compare'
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

import { libraryItemBytes } from './library-bytes'
import { libraryCopy } from './library-copy'
import { librarySelectionCopy } from './library-selection-copy'

/** A file's change metadata from the owning gateway's `/api/fs/stat`. SSH workspaces omit mtime. */
interface FileStat {
  mtimeMs?: number
  path?: string
  size?: number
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

/** A chat's draft and the machine/profile its send goes to: the chat's own owner, whether it is in
 *  the main view or a split; with no chat, the owner a new one would get. */
export function draftTarget(storedSessionId: null | string): { key: null | string; route: Route } {
  const key = resolveComposerSessionKey(storedSessionId, $sessions.get())

  if (key) {
    const ambient = ambientRoute()
    // A split is filed under its own id, which a resumed chat's draft key can differ from.
    const owner = (storedSessionId && sessionFileOwnerScope(storedSessionId)) || sessionFileOwnerScope(key)

    return {
      key,
      route: owner
        ? { connectionId: owner.connectionId || ambient.connectionId, profile: normalizeProfileKey(owner.profile) }
        : ambient
    }
  }

  return { key: null, route: newChatRoute() }
}

const mainDraftTarget = () => draftTarget($selectedStoredSessionId.get())

const sameTarget = (a: ReturnType<typeof draftTarget>, b: ReturnType<typeof draftTarget>) =>
  a.key === b.key && routeKey(a.route) === routeKey(b.route)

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
): boolean {
  if (composers.some(composer => !requestComposerDraftSync('flush', composer, key))) {
    refuseLibraryChipsInQueue(attachments)

    return false
  }

  const draft = takeSessionDraft(key)
  const added = new Set(attachments.map(attachment => attachment.id))
  const kept = draft.attachments.filter(existing => !added.has(existing.id))
  stashSessionDraft(key, draft.text, [...kept, ...attachments])
  composers.forEach(composer => requestComposerDraftSync('reload', composer, key))

  return true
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
          // A path alone is only unique inside its chat: two chats can list the same relative
          // path, and the draft keeps one chip per id.
          id: attachmentId('file', `${item.sessionId}\u0000${refText}`),
          kind: 'file' as const,
          label: item.label,
          libraryRevision: { ...revision, size: stat.size, stamp: stat.stamp },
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

/** A draft and the composer that shows it when mounted. */
interface DraftDestination extends ReturnType<typeof draftTarget> {
  composer: string
}

const mainDestination = (): DraftDestination => ({ ...mainDraftTarget(), composer: 'main' })

/** The chat the Chats rail returns to: the split or tab it would front, else the main chat. */
function returnDestination(): DraftDestination {
  const tile = chatReturnTile()

  return tile ? { ...draftTarget(tile.storedSessionId), composer: `tile:${tile.storedSessionId}` } : mainDestination()
}

/** Commit pinned chips to `destination`'s draft if it is still the one they were checked for
 *  (another chat may have come to the front while a stat or dialog was out). */
function commitToDraft(
  chips: readonly ComposerAttachment[],
  key: null | string,
  owner: Route,
  destination: () => DraftDestination
): boolean {
  const now = destination()

  if (now.key !== key || routeKey(now.route) !== routeKey(owner)) {
    notify({ kind: 'warning', message: libraryCopy(getRuntimeI18nLocale()).attach.otherOwner(owner.profile) })

    return false
  }

  if (!addToDraft(key, chips, [now.composer])) {
    return false
  }

  noteAttached(chips)

  return true
}

const attachable = (picks: readonly LibraryPick[]) => picks.filter(({ item }) => canAttachLibraryItem(item))

/** Attach Library files to the unsent draft of the chat the user returns to. No bytes move until the
 *  send stages them (`libraryChipSource`). Refuses files another machine or profile owns, warns
 *  before attaching a later revision, and never sends. */
export async function attachLibraryPicksToDraft(picks: readonly LibraryPick[]): Promise<boolean> {
  const files = attachable(picks)
  const owner = sharedOwner(files)
  const target = returnDestination()

  if (!owner) {
    return false
  }

  if (routeKey(owner) !== routeKey(target.route)) {
    notify({ kind: 'warning', message: libraryCopy(getRuntimeI18nLocale()).attach.otherOwner(owner.profile) })

    return false
  }

  const chips = await pinPicks(files, owner)

  return chips ? commitToDraft(chips, target.key, owner, returnDestination) : false
}

/** An image model input takes these bytes; an SVG or icon is a file the agent reads instead. */
const sendsAsImage = (item: ArtifactRecord) =>
  item.kind === 'image' && !/^data:image\/(svg|x-icon)|\.(svg|ico)$/i.test(item.value)

/** The composer a drop landed on. */
export interface LibraryDropDestination {
  editingQueue?: boolean
  add: (attachment: ComposerAttachment) => void
  /** The composer's own drop pipeline, for image bytes. */
  attachFiles: (files: { file: File; path: string }[], isCurrent: () => boolean) => unknown
  /** False once the composer shows another draft. */
  isCurrent: () => boolean
  target: () => ReturnType<typeof draftTarget>
}

/** Drop Library items on a visible composer: files as `@file:` references pinned to their revision,
 *  images as the bytes an ordinary image drop attaches. The composer's own chat must live on the
 *  items' machine and profile. All or nothing until the composer takes over; never sends. */
export async function dropLibraryPicks(
  picks: readonly LibraryPick[],
  { add, attachFiles, editingQueue, isCurrent, target }: LibraryDropDestination
): Promise<boolean> {
  const owner = sharedOwner(picks)
  const started = target()
  const locale = getRuntimeI18nLocale()

  if (!owner) {
    return false
  }

  const refuse = () => {
    notify({ kind: 'warning', message: libraryCopy(locale).attach.otherOwner(owner.profile) })

    return false
  }

  if (routeKey(owner) !== routeKey(started.route)) {
    return refuse()
  }

  // An image kept inside the transcript has no path, so no revision to check.
  const stored = picks.filter(({ item }) => isArtifactFilePath(item.value))
  const chips = await pinPicks(stored, owner)

  if (!chips) {
    return false
  }

  const files = chips.filter((_, index) => !sendsAsImage(stored[index]!.item))

  if (editingQueue && refuseLibraryChipsInQueue(files)) {
    return false
  }

  let images: { file: File; path: string }[]

  try {
    images = await Promise.all(
      picks
        .filter(({ item }) => sendsAsImage(item) || !isArtifactFilePath(item.value))
        .map(async pick => {
          const { bytes, mime } = await libraryItemBytes(pick)

          return { file: new File([bytes], pick.item.label, { type: mime }), path: '' }
        })
    )
  } catch (error) {
    notifyError(error, libraryCopy(locale).attach.failed)

    return false
  }

  if (!isCurrent() || !sameTarget(target(), started)) {
    return refuse()
  }

  files.forEach(add)

  if (images.length > 0) {
    await attachFiles(images, isCurrent)
  }

  return true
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

  return commitToDraft(chips, null, owner, mainDestination)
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
  const key = resolveComposerSessionKey(sessionId, $sessions.get())

  if (!addToDraft(key, chips, ['main', `tile:${sessionId}`])) {
    return false
  }

  open()
  noteAttached(chips)

  return true
}

/** Recheck every Library chip right before a send: a file rewritten since it was attached (or now
 *  unreadable) stops the send and keeps the draft, instead of sending a revision nobody picked.
 *  `sendsTo` is the chat being sent, which for a split is not the main view's. */
export async function libraryRevisionsCurrent(
  attachments: readonly ComposerAttachment[],
  sendsTo: () => ReturnType<typeof draftTarget> = mainDraftTarget
): Promise<boolean> {
  const pinned = attachments.filter(
    (attachment): attachment is ComposerAttachment & { libraryRevision: LibraryRevision } =>
      Boolean(attachment.libraryRevision)
  )

  if (pinned.length === 0) {
    return true
  }

  const target = sendsTo()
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

  if (!sameTarget(sendsTo(), target)) {
    notify({ kind: 'warning', message: copy.otherOwner(target.route.profile) })

    return false
  }

  if (stale.length > 0) {
    notify({ kind: 'warning', message: copy.sendChanged(stale.join(', ')) })

    return false
  }

  return true
}

/** The gateway returns a canonical host path and mtime for its own files. SSH stat has no mtime:
 *  its path is on another filesystem and must never be sent as a gateway-local attachment. */
export function largeLibrarySource(stat: FileStat): string | null {
  const { mtimeMs, path, size } = stat

  if (!path || typeof mtimeMs !== 'number' || !size || size <= BROWSER_UPLOAD_MAX_BYTES) {
    return null
  }

  return path.startsWith('/') || isWindowsAbsolutePath(path) ? path : null
}

/** The source a send stages for a Library chip, read through the chat that lists the file: its path
 *  can name another file, or nothing, in the workspace of the chat being sent (`sendsTo`). Refuses
 *  when that chat has another owner, or the bytes are not the revision the user picked. */
export async function libraryChipSource(
  { detail, label, libraryRevision: revision }: ComposerAttachment,
  sendsTo: string
): Promise<{ dataUrl: string } | { path: string; recheck: () => Promise<void> }> {
  const copy = libraryCopy(getRuntimeI18nLocale()).attach

  if (!detail || !revision) {
    throw new Error(copy.failed)
  }

  if (routeKey(revision.owner) !== routeKey(draftTarget(sendsTo).route)) {
    throw new Error(copy.otherOwner(revision.owner.profile))
  }

  const checkedStat = async () => {
    const stat = await statOnOwner(detail, revision)

    if (!revision.stamp || stat.stamp !== revision.stamp) {
      throw new Error(copy.sendChanged(label))
    }

    return stat
  }

  // An oversized host file can stay on its gateway. Resolve it again from the source chat;
  // never trust a saved path as an upload source or resolve it against the destination folder.
  if (revision.size && revision.size > BROWSER_UPLOAD_MAX_BYTES) {
    const path = largeLibrarySource(await checkedStat())

    if (path) {
      return { path, recheck: async () => void (await checkedStat()) }
    }
  }

  const { dataUrl } = await desktopFsGatewayApi<{ dataUrl: string }>('read-data-url', detail, {
    owner: revision.owner,
    sessionId: revision.sessionId
  })
  await checkedStat()

  if (!dataUrl) {
    throw new Error(copy.failed)
  }

  return { dataUrl }
}
