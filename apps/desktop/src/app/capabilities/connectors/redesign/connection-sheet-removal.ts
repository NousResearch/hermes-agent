import { useEffect, useRef, useState } from 'react'

import { distinctAccountNames, type KeptAccountName } from '../data/join'
import type { WriteOutcome } from '../data/mutations'
import type { AccountRow } from '../types'

import type { SheetBannerState } from './connection-sheet-parts'
import type { ConnectionsCopy } from './connections-copy'

/** The accounts an app-wide confirmation names, by id and by the label shown for each. */
interface RemovalSnapshot {
  ids: readonly string[]
  labels: readonly string[]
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
  if (live.length === 0) {
    return Promise.resolve({ ok: true })
  }

  return intent.kind === 'all' ? disconnectApp(live) : removeAccount(intent.account)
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
  setBanner,
  setBusy,
  setDisconnectOpen
}: RemovalIntentsInput) {
  // Shown names stay with their account ids across reorders and new accounts (banner and dialogs too).
  const keptNames = useRef(new Map<string, KeptAccountName>())
  const shownNames = distinctAccountNames(accounts, copy.sheet.numberedAccount, keptNames.current)
  const namesById = new Map(accounts.map((account, index) => [account.connection_id, shownNames[index]]))
  // What the app-wide confirmation names, frozen when it opens: confirming signs out exactly these.
  const snapshotNow = (): RemovalSnapshot => ({
    ids: accounts.map(account => account.connection_id),
    labels: shownNames
  })
  const [confirming, setConfirming] = useState<RemovalSnapshot | null>(() => (initialDisconnect ? snapshotNow() : null))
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
          kind: 'error',
          retry: () => void runRemoval(intent),
          text: intent.kind === 'all' ? copy.sheet.disconnectFailed(appName) : copy.sheet.removeFailed(intent.label)
        }

        retryBanner.current = failure
        setBanner(failure)

        return
      }

      if (intent.kind === 'one') {
        setBanner({ kind: 'success', text: copy.sheet.removedSuccess(intent.label) })
      }
    } finally {
      setBusy(false)
    }

    if (intent.kind === 'all' && attempt === removalAttempt.current) {
      onClose()
    }
  }

  const confirmDisconnect = () => {
    const frozen = confirming ?? snapshotNow()
    if (
      !sameMembers(
        accounts.map(account => account.connection_id),
        frozen.ids
      )
    ) {
      // The accounts changed under the open confirmation: show the new set and ask again, never widen.
      setConfirming(snapshotNow())

      return
    }

    void runRemoval({ ids: frozen.ids, kind: 'all' })
  }

  return {
    confirmDisconnect,
    confirmingLabels: (confirming ?? snapshotNow()).labels,
    namesById,
    newIntent,
    openDisconnect,
    runRemoval
  }
}
