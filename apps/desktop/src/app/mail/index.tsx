import { useStore } from '@nanostores/react'
import type * as React from 'react'
import { useCallback, useEffect, useRef, useState } from 'react'

import { $apiRequestScope } from '@/api/client'
import { PageLoader } from '@/components/page-loader'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { ErrorBanner, ErrorState } from '@/components/ui/error-state'
import { writeClipboardText } from '@/lib/clipboard'
import { cn } from '@/lib/utils'
import { requestGatewayForAgent } from '@/store/gateway'
import { setMailAvailableFromStatus } from '@/store/mail'
import { notify, notifyError } from '@/store/notifications'

import { PageHeader } from '../redesign/page-header'

import {
  ApprovalsTabPanel,
  ClaimInboxCard,
  ComposeTabPanel,
  HeldTabPanel,
  InboxTabPanel,
  type MailCalendarLinks,
  type MailRpcResult,
  type MailViewData,
  SettingsTabPanel
} from './panels'
import {
  $mailComposeDrafts,
  $mailScopeMeta,
  adjustWriting,
  clearScopedComposeIfUnchanged,
  dismissUncertain,
  EMPTY_COMPOSE,
  EMPTY_META,
  isScopeWriting,
  isUncertainCode,
  markWriteUncertain,
  mayHaveRun,
  setScopedComposeField,
  settleWriteSuccess,
  setTrustCodeSentTo,
  submitScopedCompose
} from './scope-store'

const MAIL_RPC_TIMEOUT_MS = 40_000
const READ_ACTION_KINDS = new Set(['get_thread', 'list_threads', 'status'])

type MailTab = 'approvals' | 'compose' | 'held' | 'inbox' | 'settings'
type MailFolder = 'all' | 'inbox' | 'sent'
type MailViewProps = React.ComponentProps<'section'>

function currentScopeKey(): string {
  const s = $apiRequestScope.get()
  return `${s.connectionId ?? 'local'}:${s.profile ?? 'default'}`
}

interface RequestGuard {
  activeFolderRef: React.MutableRefObject<MailFolder>
  folderReqRef: React.MutableRefObject<number>
  selectedThreadRef: React.MutableRefObject<null | string>
  threadReqRef: React.MutableRefObject<number>
  writeSeqRef: React.MutableRefObject<number>
}

function isStaleReply(
  guard: RequestGuard,
  capturedScope: string,
  action: Record<string, unknown>,
  folderSeq: number,
  threadSeq: number,
  capturedWriteSeq: number
): boolean {
  if (currentScopeKey() !== capturedScope) {
    return true
  }
  if (action.kind === 'status') {
    return guard.writeSeqRef.current !== capturedWriteSeq
  }
  if (action.kind === 'list_threads') {
    return guard.folderReqRef.current !== folderSeq || action.folder !== guard.activeFolderRef.current
  }
  if (action.kind === 'get_thread') {
    return guard.threadReqRef.current !== threadSeq || action.threadId !== guard.selectedThreadRef.current
  }
  return false
}

function mergeThreadsPage(
  prev: MailViewData['threads'],
  next: MailViewData['threads'],
  append: boolean
): MailViewData['threads'] {
  if (!append || !prev?.items?.length) {
    return next ?? null
  }
  const seen = new Set(prev.items.map(t => t.threadId))
  const combined = [...prev.items, ...(next?.items ?? []).filter(t => !seen.has(t.threadId))]
  return { items: combined, nextPageToken: next?.nextPageToken ?? null }
}

function mergeViewReply(prev: MailViewData | null, next: MailViewData, action: Record<string, unknown>): MailViewData {
  const isAppend = action.kind === 'list_threads' && Boolean(action.pageToken)
  return {
    ...prev,
    ...next,
    thread: action.kind === 'get_thread' ? (next.thread ?? null) : prev?.thread,
    threads: action.kind === 'list_threads' ? mergeThreadsPage(prev?.threads, next.threads, isAppend) : prev?.threads
  }
}

interface ActiveTabProps {
  activeThread: MailViewData['thread']
  composeBody: string
  composeSendAt: string
  composeSubject: string
  composeTo: string
  copyText: (text: string, label: string) => void
  folder: MailFolder
  handleCompose: (event: React.FormEvent) => Promise<void>
  heldMessages: NonNullable<MailViewData['inboxes']>[number]['held']
  inbox: NonNullable<MailViewData['inboxes']>[number]
  links: MailCalendarLinks | null
  loadFolder: (next: MailFolder) => void
  loadMoreThreads: () => void
  nextPageToken: null | string
  pendingDrafts: NonNullable<MailViewData['inboxes']>[number]['drafts']
  reading: boolean
  releaseReasons: Record<string, string>
  resetTrust: () => void
  runAction: (action: Record<string, unknown>, successMsg?: string) => Promise<MailRpcResult | null>
  selectedThreadId: null | string
  selectThread: (threadId: string) => void
  setComposeBody: (v: string) => void
  setComposeSendAt: (v: string) => void
  setComposeSubject: (v: string) => void
  setComposeTo: (v: string) => void
  setReleaseReasons: React.Dispatch<React.SetStateAction<Record<string, string>>>
  setTrustCode: (v: string) => void
  setTrustEmail: (v: string) => void
  tab: MailTab
  threads: NonNullable<NonNullable<MailViewData['threads']>['items']>
  trustCode: string
  trustCodeSentTo: null | string
  trustEmail: string
  writing: boolean
}

function ActiveMailTab(p: ActiveTabProps) {
  if (p.tab === 'inbox') {
    return (
      <InboxTabPanel
        activeThread={p.activeThread ?? null}
        busy={p.reading}
        folder={p.folder}
        nextPageToken={p.nextPageToken}
        onLoadMore={p.loadMoreThreads}
        onSelectFolder={p.loadFolder}
        onSelectThread={p.selectThread}
        selectedThreadId={p.selectedThreadId}
        threads={p.threads}
      />
    )
  }
  if (p.tab === 'compose') {
    return (
      <ComposeTabPanel
        body={p.composeBody}
        busy={p.writing}
        onChangeBody={p.setComposeBody}
        onChangeSendAt={p.setComposeSendAt}
        onChangeSubject={p.setComposeSubject}
        onChangeTo={p.setComposeTo}
        onSubmit={e => void p.handleCompose(e)}
        sendAt={p.composeSendAt}
        subject={p.composeSubject}
        to={p.composeTo}
      />
    )
  }
  if (p.tab === 'approvals') {
    return (
      <ApprovalsTabPanel
        busy={p.writing}
        inboxId={p.inbox.inboxId}
        pendingDrafts={p.pendingDrafts ?? []}
        runAction={p.runAction}
      />
    )
  }
  if (p.tab === 'held') {
    return (
      <HeldTabPanel
        busy={p.writing}
        heldMessages={p.heldMessages ?? []}
        inboxId={p.inbox.inboxId}
        onChangeReason={(id, value) => p.setReleaseReasons(prev => ({ ...prev, [id]: value }))}
        releaseReasons={p.releaseReasons}
        runAction={p.runAction}
      />
    )
  }
  return (
    <SettingsTabPanel
      busy={p.writing}
      copyText={p.copyText}
      inbox={p.inbox}
      links={p.links}
      onChangeTrustCode={p.setTrustCode}
      onChangeTrustEmail={p.setTrustEmail}
      onResetTrust={p.resetTrust}
      runAction={p.runAction}
      trustCode={p.trustCode}
      trustCodeSentTo={p.trustCodeSentTo}
      trustEmail={p.trustEmail}
    />
  )
}

function applyActionOutcome(
  res: MailRpcResult,
  action: Record<string, unknown>,
  setView: React.Dispatch<React.SetStateAction<MailViewData | null>>,
  setLinks: React.Dispatch<React.SetStateAction<MailCalendarLinks | null>>
): void {
  if (res.view) {
    setView(prev => mergeViewReply(prev, res.view!, action))
  }
  if (res.links) {
    setLinks(res.links)
  }
}

/** Every outcome as one reply: a request that threw reads as `timeout` when it may still have run. */
async function requestMail(
  connectionId: null | string,
  profile: string,
  action: Record<string, unknown>
): Promise<MailRpcResult> {
  const isStatus = action.kind === 'status'
  try {
    const res = await requestGatewayForAgent<MailRpcResult>(
      connectionId,
      profile,
      isStatus ? 'hermes_mail.status' : 'hermes_mail.control',
      isStatus ? {} : { action },
      MAIL_RPC_TIMEOUT_MS
    )
    if (isStatus) {
      setMailAvailableFromStatus(res, `${connectionId ?? 'local'}:${profile}`)
    }
    return res
  } catch (err) {
    return {
      available: true,
      error_code: mayHaveRun(err) ? 'timeout' : 'unavailable',
      error_message: err instanceof Error ? err.message : String(err)
    }
  }
}

/** Settle a write for the account that asked, before anything looks at which one is on screen. */
function settleWrite(
  scopeKey: string,
  action: Record<string, unknown>,
  res: MailRpcResult,
  successMsg: string | undefined,
  onWritten: (() => void) | undefined
): void {
  if (res.error_message) {
    if (isUncertainCode(res.error_code)) {
      markWriteUncertain(scopeKey, action)
    }
    notifyError('Hermes Mail', res.error_message)
    return
  }
  settleWriteSuccess(scopeKey, action)
  onWritten?.()
  if (successMsg) {
    notify({ kind: 'success', message: successMsg })
  }
}

function MailStatusBanner({
  address,
  onCopy,
  outboundMode,
  wakePolicy
}: {
  address: string
  onCopy: () => void
  outboundMode: 'direct_send' | 'draft_first' | undefined
  wakePolicy: 'autonomous' | 'trusted_only' | undefined
}) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-border bg-card px-4 py-3">
      <div className="flex flex-wrap items-center gap-2.5">
        <span className="font-mono text-sm font-semibold">{address}</span>
        <Badge variant={outboundMode === 'draft_first' ? 'warn' : 'success'}>
          {outboundMode === 'draft_first' ? 'Draft-first approval' : 'Direct send'}
        </Badge>
        <Badge variant="outline">Wake: {wakePolicy ?? 'trusted_only'}</Badge>
      </div>
      <Button onClick={onCopy} size="sm" variant="ghost">
        <Codicon name="copy" />
        Copy address
      </Button>
    </div>
  )
}

export function MailView({ className, ...props }: MailViewProps) {
  const scope = useStore($apiRequestScope)
  const scopeKey = `${scope.connectionId ?? 'local'}:${scope.profile ?? 'default'}`
  return <MailWorkspace className={className} key={scopeKey} scope={scope} scopeKey={scopeKey} {...props} />
}

function MailWorkspace({
  className,
  scope,
  scopeKey,
  ...props
}: MailViewProps & { scope: ReturnType<typeof $apiRequestScope.get>; scopeKey: string }) {
  const writeSeqRef = useRef(0)
  const folderReqRef = useRef(0)
  const threadReqRef = useRef(0)
  const activeFolderRef = useRef<MailFolder>('inbox')
  const selectedThreadRef = useRef<null | string>(null)

  const [loading, setLoading] = useState(true)
  const [pendingReads, setPendingReads] = useState(0)
  const [error, setError] = useState<null | string>(null)
  const [view, setView] = useState<MailViewData | null>(null)
  const [links, setLinks] = useState<MailCalendarLinks | null>(null)
  const [tab, setTab] = useState<MailTab>('inbox')
  const [folder, setFolder] = useState<MailFolder>('inbox')
  const [selectedThreadId, setSelectedThreadId] = useState<null | string>(null)

  const [claimHandle, setClaimHandle] = useState('')
  const composeDrafts = useStore($mailComposeDrafts)
  const composeDraft = composeDrafts[scopeKey] ?? EMPTY_COMPOSE
  const [releaseReasons, setReleaseReasons] = useState<Record<string, string>>({})
  const [trustEmail, setTrustEmail] = useState('')
  const [trustCode, setTrustCode] = useState('')

  const reading = pendingReads > 0
  const meta = useStore($mailScopeMeta)[scopeKey] ?? EMPTY_META
  const writing = meta.writingCount > 0

  const request = useCallback(
    (action: Record<string, unknown>) => requestMail(scope.connectionId, scope.profile ?? 'default', action),
    [scope.connectionId, scope.profile]
  )

  const refreshStatusAfterTimeout = useCallback(
    async (capturedWriteSeq: number) => {
      const { view: fresh } = await request({ kind: 'status' })
      if (fresh && currentScopeKey() === scopeKey && writeSeqRef.current === capturedWriteSeq) {
        setView(prev => mergeViewReply(prev, fresh, { kind: 'status' }))
      }
    },
    [request, scopeKey]
  )

  const runAction = useCallback(
    async (
      action: Record<string, unknown>,
      successMsg?: string,
      onWritten?: () => void
    ): Promise<MailRpcResult | null> => {
      const isRead = READ_ACTION_KINDS.has(String(action.kind ?? ''))
      const capturedWriteSeq = isRead ? writeSeqRef.current : ++writeSeqRef.current
      const folderSeq = action.kind === 'list_threads' ? ++folderReqRef.current : folderReqRef.current
      const threadSeq = action.kind === 'get_thread' ? ++threadReqRef.current : threadReqRef.current
      const guard: RequestGuard = { activeFolderRef, folderReqRef, selectedThreadRef, threadReqRef, writeSeqRef }
      const trackPending = (delta: -1 | 1) =>
        isRead ? setPendingReads(c => Math.max(0, c + delta)) : adjustWriting(scopeKey, delta)

      trackPending(1)
      if (action.kind === 'rotate_subscribe_link') {
        setLinks(null)
      }
      setError(null)
      const res = await request(action)
      if (!isRead) {
        settleWrite(scopeKey, action, res, successMsg, onWritten)
      }
      const stale = isStaleReply(guard, scopeKey, action, folderSeq, threadSeq, capturedWriteSeq)
      if (!stale && res.error_message) {
        setError(res.error_message)
        if (isRead) {
          notifyError('Hermes Mail', res.error_message)
        } else if (isUncertainCode(res.error_code)) {
          await refreshStatusAfterTimeout(capturedWriteSeq)
        }
      } else if (!stale) {
        applyActionOutcome(res, action, setView, setLinks)
      }
      trackPending(-1)
      setLoading(false)
      return stale ? null : res
    },
    [refreshStatusAfterTimeout, request, scopeKey]
  )

  const handleRefresh = useCallback(() => {
    const startFolderSeq = folderReqRef.current
    void runAction({ kind: 'status' }).then(res => {
      // If the user switched folders while status was in flight, their own folder fetch already owns the list.
      if (folderReqRef.current !== startFolderSeq) {
        return
      }
      const id = res?.view?.inboxes?.[0]?.inboxId
      if (id) {
        void runAction({ folder: activeFolderRef.current, inboxId: id, kind: 'list_threads', limit: 30 })
      }
    })
  }, [runAction])

  useEffect(() => handleRefresh(), [handleRefresh])

  // A write an earlier mount of this page started updates no view here: read the mailbox once it settles.
  useEffect(() => {
    if (!isScopeWriting(scopeKey)) {
      return
    }
    const stop = $mailScopeMeta.listen(() => {
      if (!isScopeWriting(scopeKey)) {
        stop()
        handleRefresh()
      }
    })
    return stop
  }, [handleRefresh, scopeKey])

  const inbox = view?.inboxes?.[0] ?? null
  const pendingDrafts = inbox?.drafts ?? []
  const heldMessages = inbox?.held ?? []
  const threads = view?.threads?.items ?? []
  const nextPageToken = view?.threads?.nextPageToken ?? null
  const activeThread = view?.thread ?? null
  const domain = view?.defaultDomain ?? ''
  const address = inbox?.address ?? inbox?.inboxId ?? ''

  const copyText = (text: string, label: string) => {
    void writeClipboardText(text)
      .then(() => notify({ kind: 'success', message: `Copied ${label}` }))
      .catch(err => notifyError('Hermes Mail', err instanceof Error ? err.message : `Could not copy ${label}`))
  }

  const handleClaim = async (event: React.FormEvent) => {
    event.preventDefault()
    const clean = claimHandle.trim().toLowerCase()
    if (!clean) {
      return
    }
    const res = await runAction({ kind: 'claim', username: clean }, `Claimed ${clean}${domain ? `@${domain}` : ''}`)
    if (res && !res.error_message) {
      setClaimHandle('')
    }
  }

  const handleCompose = async (event: React.FormEvent) => {
    event.preventDefault()
    if (!inbox?.inboxId || isScopeWriting(scopeKey)) {
      return
    }
    const to = composeDraft.to
      .split(',')
      .map(part => part.trim())
      .filter(Boolean)
    if (!to.length) {
      notifyError('Hermes Mail', 'Enter at least one recipient email address.')
      return
    }
    const submitted = submitScopedCompose(scopeKey)
    const sendAt = submitted.sendAt.trim()
    const payload: Record<string, unknown> = {
      idempotencyKey: submitted.idempotencyKey,
      inboxId: inbox.inboxId,
      kind: 'compose',
      mode: sendAt ? 'schedule' : 'send',
      subject: submitted.subject.trim(),
      text: submitted.body.trim(),
      to,
      ...(sendAt ? { sendAt } : {})
    }
    await runAction(payload, sendAt ? 'Scheduled draft created' : 'Email sent', () =>
      clearScopedComposeIfUnchanged(scopeKey, submitted)
    )
  }

  const loadFolder = (nextFolder: MailFolder) => {
    activeFolderRef.current = nextFolder
    selectedThreadRef.current = null
    setFolder(nextFolder)
    setSelectedThreadId(null)
    setView(prev => (prev ? { ...prev, thread: null, threads: { items: [], nextPageToken: null } } : prev))
    if (inbox?.inboxId) {
      void runAction({ folder: nextFolder, inboxId: inbox.inboxId, kind: 'list_threads', limit: 30 })
    }
  }

  const loadMoreThreads = () => {
    if (!inbox?.inboxId || !nextPageToken) {
      return
    }
    void runAction({
      folder: activeFolderRef.current,
      inboxId: inbox.inboxId,
      kind: 'list_threads',
      limit: 30,
      pageToken: nextPageToken
    })
  }

  const selectThread = (threadId: string) => {
    selectedThreadRef.current = threadId
    setSelectedThreadId(threadId)
    if (inbox?.inboxId) {
      void runAction({ inboxId: inbox.inboxId, kind: 'get_thread', threadId })
    }
  }

  const tabs: ReadonlyArray<readonly [MailTab, string]> = [
    ['inbox', `Inbox (${threads.length})`],
    ['compose', 'Compose & Schedule'],
    ['approvals', `Approvals (${pendingDrafts.length})`],
    ['held', `Held Mail (${heldMessages.length})`],
    ['settings', 'Settings & Calendar']
  ]

  return (
    <section
      className={cn('flex h-full min-h-0 flex-1 flex-col overflow-hidden bg-background text-foreground', className)}
      data-slot="mail-view"
      {...props}
    >
      <PageHeader
        actions={
          <Button disabled={reading || writing} onClick={handleRefresh} size="sm" variant="outline">
            <Codicon name="refresh" />
            Refresh
          </Button>
        }
        description={
          address
            ? `Permanent agent address ${address} — read threads, compose/schedule mail, approve drafts, release held mail, and sync calendars right in Hermes.`
            : 'Claim your agent’s permanent email address and manage mail, approvals, held messages, and calendar right in Hermes.'
        }
        title="Hermes Mail"
      />

      <div className="min-h-0 flex-1 overflow-y-auto px-6 pb-8">
        {loading ? (
          <PageLoader />
        ) : error && !view ? (
          <ErrorState description={error} title="Could not load Hermes Mail">
            <Button onClick={handleRefresh} size="sm" variant="outline">
              Retry
            </Button>
          </ErrorState>
        ) : !inbox ? (
          <ClaimInboxCard
            busy={writing}
            claimHandle={claimHandle}
            domain={domain}
            error={error}
            onChangeHandle={setClaimHandle}
            onSubmit={e => void handleClaim(e)}
          />
        ) : (
          <div className="mx-auto mt-4 flex max-w-5xl flex-col gap-5">
            <MailStatusBanner
              address={address}
              onCopy={() => copyText(address, 'address')}
              outboundMode={inbox.outboundMode}
              wakePolicy={inbox.wakePolicy}
            />

            <div className="flex flex-wrap gap-2 border-b border-border pb-2">
              {tabs.map(([id, label]) => (
                <Button key={id} onClick={() => setTab(id)} size="sm" variant={tab === id ? 'default' : 'ghost'}>
                  {label}
                </Button>
              ))}
            </div>

            {meta.uncertainSend ? (
              <div className="flex flex-wrap items-center gap-3">
                <ErrorBanner className="flex-1">{meta.uncertainSend}</ErrorBanner>
                <Button disabled={writing} onClick={() => dismissUncertain(scopeKey)} size="sm" variant="outline">
                  I checked
                </Button>
              </div>
            ) : null}

            {error ? (
              <div className="rounded-lg border border-destructive/40 bg-destructive/10 px-3 py-2 text-xs text-destructive">
                {error}
              </div>
            ) : null}

            <ActiveMailTab
              activeThread={activeThread}
              composeBody={composeDraft.body}
              composeSendAt={composeDraft.sendAt}
              composeSubject={composeDraft.subject}
              composeTo={composeDraft.to}
              copyText={copyText}
              folder={folder}
              handleCompose={handleCompose}
              heldMessages={heldMessages}
              inbox={inbox}
              links={links}
              loadFolder={loadFolder}
              loadMoreThreads={loadMoreThreads}
              nextPageToken={nextPageToken}
              pendingDrafts={pendingDrafts}
              reading={reading}
              releaseReasons={releaseReasons}
              resetTrust={() => {
                setTrustEmail('')
                setTrustCode('')
                setTrustCodeSentTo(scopeKey, null)
              }}
              runAction={runAction}
              selectedThreadId={selectedThreadId}
              selectThread={selectThread}
              setComposeBody={v => setScopedComposeField(scopeKey, 'body', v)}
              setComposeSendAt={v => setScopedComposeField(scopeKey, 'sendAt', v)}
              setComposeSubject={v => setScopedComposeField(scopeKey, 'subject', v)}
              setComposeTo={v => setScopedComposeField(scopeKey, 'to', v)}
              setReleaseReasons={setReleaseReasons}
              setTrustCode={setTrustCode}
              setTrustEmail={setTrustEmail}
              tab={tab}
              threads={threads}
              trustCode={trustCode}
              trustCodeSentTo={meta.trustCodeSentTo}
              trustEmail={trustEmail}
              writing={writing}
            />
          </div>
        )}
      </div>
    </section>
  )
}
