import { useEffect, useRef, useState } from 'react'

import { accountName, distinctAccountNames, type KeptAccountName } from '../data/join'
import type { WriteOutcome } from '../data/mutations'
import type { AccountsReadStatus } from '../data/queries'
import { asConnectorError } from '../data/rpc'
import type { AccountRow } from '../types'

import type { SheetBannerState } from './connection-sheet-parts'
import type { ConnectionsCopy } from './connections-copy'

/** The accounts an app-wide confirmation names, by id and by the label shown for each. */
interface RemovalSnapshot {
  ids: readonly string[]
  /** Read from a loaded, non-empty list. An unknown snapshot can never be confirmed, and never counts as done. */
  known: boolean
  labels: readonly string[]
}

/** The line a Disconnect confirmation shows above its actions, when it has one. */
export interface DisconnectNotice {
  kind: 'error' | 'status'
  retry?: () => void
  text: string
}

type RemovalIntent =
  | { ids: readonly string[]; kind: 'all' }
  | { account: AccountRow; ids: readonly string[]; kind: 'one'; label: string }

const sameMembers = (now: readonly string[], frozen: readonly string[]) =>
  now.length === frozen.length && now.every(id => frozen.includes(id))

/** The intent's ids the current list still has; until a list has loaded, all of them (the parent re-reads). */
const liveIds = (intent: RemovalIntent, listed: readonly AccountRow[], loaded: boolean) =>
  loaded ? intent.ids.filter(id => listed.some(row => row.connection_id === id)) : intent.ids

function sendRemoval(
  intent: RemovalIntent,
  live: readonly string[],
  disconnectApp: (ids: readonly string[]) => Promise<WriteOutcome>,
  removeAccount: (account: AccountRow) => Promise<WriteOutcome>
): Promise<WriteOutcome> {
  // Nothing confirmed is never "done": only a retry whose confirmed accounts are all gone counts as success.
  if (intent.ids.length === 0) {
    return Promise.resolve({ error: asConnectorError(new Error('no confirmed accounts')), ok: false })
  }

  if (live.length === 0) {
    return Promise.resolve({ ok: true })
  }

  return intent.kind === 'all' ? disconnectApp(live) : removeAccount(intent.account)
}

const accountLine = (intent: RemovalIntent, text: (label: string) => string): SheetBannerState['account'] =>
  intent.kind === 'one'
    ? { base: accountName(intent.account), captured: intent.label, id: intent.account.connection_id, text }
    : undefined

function disconnectNotice({
  appName,
  changed,
  copy,
  known,
  refetch,
  status
}: {
  appName: string
  changed: boolean
  copy: ConnectionsCopy
  known: boolean
  refetch: () => void
  status: AccountsReadStatus
}): DisconnectNotice | null {
  if (known) {
    return changed ? { kind: 'status', text: copy.disconnect.changed } : null
  }

  // A read underway says so; a failed read, or a connected app listing no account, offers a new read.
  return status === 'pending'
    ? { kind: 'status', text: copy.disconnect.loading }
    : { kind: 'error', retry: refetch, text: copy.disconnect.unavailable(appName) }
}

interface RemovalIntentsInput {
  accounts: readonly AccountRow[]
  appName: string
  busy: boolean
  copy: ConnectionsCopy
  initialDisconnect: boolean
  loaded: boolean
  onClose: () => void
  onDisconnectApp: (connectionIds: readonly string[]) => Promise<WriteOutcome>
  onRemoveAccount: (account: AccountRow) => Promise<WriteOutcome>
  /** Reads the account list again (the confirmation's Try again when it could not be read). */
  refetch: () => void
  /** Where the account list stands: a snapshot is known only from a `ready`, non-empty list. */
  status: AccountsReadStatus
  setBanner: (next: SheetBannerState | null | ((current: SheetBannerState | null) => SheetBannerState | null)) => void
  setBusy: (busy: boolean) => void
  setDisconnectOpen: (open: boolean) => void
}

/**
 * Every account removal in the drawer, one account or the whole app: the names shown for each account (held
 * to its id), the app-wide confirmation's frozen snapshot, and the one path a removal and its retry run.
 */
export function useRemovalIntents({
  accounts,
  appName,
  busy,
  copy,
  initialDisconnect,
  loaded,
  onClose,
  onDisconnectApp,
  onRemoveAccount,
  refetch,
  setBanner,
  setBusy,
  setDisconnectOpen,
  status
}: RemovalIntentsInput) {
  // Shown names stay with their account ids across reorders and new accounts (banner and dialogs too).
  const keptNames = useRef(new Map<string, KeptAccountName>())
  const shownNames = distinctAccountNames(accounts, copy.sheet.numberedAccount, keptNames.current)
  const namesById = new Map(accounts.map((account, index) => [account.connection_id, shownNames[index]]))
  // What the app-wide confirmation names, frozen when it opens: confirming signs out exactly these.
  const snapshotNow = (): RemovalSnapshot => ({
    ids: accounts.map(account => account.connection_id),
    known: status === 'ready' && accounts.length > 0,
    labels: shownNames
  })
  const [confirming, setConfirming] = useState<RemovalSnapshot | null>(() => (initialDisconnect ? snapshotNow() : null))
  // The accounts changed under the open confirmation: said out loud, even when the names read the same.
  const [changed, setChanged] = useState(false)
  // A confirmation opened before the list loaded fills in once it has: nothing could be confirmed meanwhile,
  // so this shows the user the accounts before the first click rather than widening a confirmed set.
  const fillUnknown = useRef(() => undefined as void)
  fillUnknown.current = () => setConfirming(current => (current && !current.known ? snapshotNow() : current))

  useEffect(() => {
    if (status === 'ready' && accounts.length > 0) {
      fillUnknown.current()
    }
  }, [accounts, status])
  const latest = useRef({ accounts, loaded: loaded })
  latest.current = { accounts, loaded: loaded }
  // The newest removal intent. Any new one (opening the app-wide confirmation, choosing one account instead,
  // picking an account's Remove) or the drawer going away moves it on: an older attempt's answer neither
  // paints a banner nor closes the drawer, and its Try again is taken down.
  const removalAttempt = useRef(0)
  const retryBanner = useRef<SheetBannerState | null>(null)

  useEffect(
    () => () => {
      removalAttempt.current += 1
    },
    []
  )

  const newIntent = () => {
    const stale = retryBanner.current
    removalAttempt.current += 1
    retryBanner.current = null
    setBanner(current => (current !== null && current === stale ? null : current))
  }

  const openDisconnect = () => {
    newIntent()
    setChanged(false)
    setConfirming(snapshotNow())
    setDisconnectOpen(true)
  }

  // A Tools page Disconnect request can arrive while the sheet is already mounted: open on the
  // flip to true, with no `key` churn and no remount.
  const openDisconnectNow = useRef(openDisconnect)
  openDisconnectNow.current = openDisconnect

  // Only the flip of the request opens it; the snapshot is taken from that render's accounts.
  useEffect(() => {
    if (initialDisconnect) {
      openDisconnectNow.current()
    }
  }, [initialDisconnect])

  // The one way a removal runs, one account or all, first try or retry. The ids were fixed when the user
  // confirmed; an id the current list (a read after the last change) no longer has is done, never resent.
  const runRemoval = async (intent: RemovalIntent) => {
    if (busy) {
      return
    }

    const attempt = ++removalAttempt.current
    const live = liveIds(intent, latest.current.accounts, latest.current.loaded)
    setBanner(null)
    setDisconnectOpen(false)
    setBusy(true)

    try {
      const outcome = await sendRemoval(intent, live, onDisconnectApp, onRemoveAccount)

      if (attempt !== removalAttempt.current) {
        return
      }

      if (!outcome.ok) {
        const failure: SheetBannerState = {
          account: accountLine(intent, copy.sheet.removeFailed),
          kind: 'error',
          retry: () => void runRemoval(intent),
          text: intent.kind === 'all' ? copy.sheet.disconnectFailed(appName) : copy.sheet.removeFailed(intent.label)
        }

        retryBanner.current = failure
        setBanner(failure)

        return
      }

      if (intent.kind === 'one') {
        setBanner({
          account: accountLine(intent, copy.sheet.removedSuccess),
          kind: 'success',
          text: copy.sheet.removedSuccess(intent.label)
        })
      }
    } finally {
      setBusy(false)
    }

    if (intent.kind === 'all' && attempt === removalAttempt.current) {
      onClose()
    }
  }

  const frozen = confirming ?? snapshotNow()
  const blocked = !frozen.known

  const confirmDisconnect = () => {
    if (blocked) {
      return
    }

    if (
      !sameMembers(
        accounts.map(account => account.connection_id),
        frozen.ids
      )
    ) {
      // The accounts changed under the open confirmation: show the new set and ask again, never widen.
      setConfirming(snapshotNow())
      setChanged(true)

      return
    }

    void runRemoval({ ids: frozen.ids, kind: 'all' })
  }

  // A banner naming one account shows the label that account's id has now. Gone from the list, it keeps the
  // label it was removed under, unless another account shows that label now: then the account's own name.
  const resolveBanner = (banner: SheetBannerState | null): SheetBannerState | null => {
    if (!banner?.account) {
      return banner
    }

    const { base, captured, id, text } = banner.account
    const label = namesById.get(id) ?? (shownNames.includes(captured) ? base : captured)

    return { ...banner, text: text(label) }
  }

  return {
    blocked,
    confirmDisconnect,
    confirmingLabels: frozen.labels,
    disconnectNotice: disconnectNotice({ appName, changed, copy, known: frozen.known, refetch, status }),
    namesById,
    resolveBanner,
    newIntent,
    openDisconnect,
    runRemoval
  }
}
