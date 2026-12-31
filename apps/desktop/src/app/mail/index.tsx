import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'
import type * as React from 'react'
import { useCallback, useEffect, useRef, useState } from 'react'

import { $apiRequestScope } from '@/api/client'
import { PageLoader } from '@/components/page-loader'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { ErrorState } from '@/components/ui/error-state'
import { writeClipboardText } from '@/lib/clipboard'
import { cn } from '@/lib/utils'
import { requestGatewayForAgent } from '@/store/gateway'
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

const MAIL_RPC_TIMEOUT_MS = 40_000
const READ_ACTION_KINDS = new Set(['get_thread', 'list_threads', 'status'])

type MailTab = 'approvals' | 'compose' | 'held' | 'inbox' | 'settings'
type MailFolder = 'all' | 'inbox' | 'sent'
type MailViewProps = React.ComponentProps<'section'>

interface ComposeDraftState {
  body: string
  sendAt: string
  subject: string
  to: string
}

const EMPTY_COMPOSE: ComposeDraftState = { body: '', sendAt: '', subject: '', to: '' }
const $mailComposeDrafts = atom<Record<string, ComposeDraftState>>({})

function setScopedComposeField(scopeKey: string, field: keyof ComposeDraftState, value: string): void {
  const all = $mailComposeDrafts.get()
  const next: ComposeDraftState = { ...(all[scopeKey] ?? EMPTY_COMPOSE), [field]: value }
  if (!next.to && !next.subject && !next.body && !next.sendAt) {
    const rest = { ...all }
    delete rest[scopeKey]
    $mailComposeDrafts.set(rest)
    return
  }
  $mailComposeDrafts.set({ ...all, [scopeKey]: next })
}

function clearScopedComposeIfUnchanged(scopeKey: string, submitted: ComposeDraftState): void {
  const all = $mailComposeDrafts.get()
  const cur = all[scopeKey] ?? EMPTY_COMPOSE
  if (
    cur.to !== submitted.to ||
    cur.subject !== submitted.subject ||
    cur.body !== submitted.body ||
    cur.sendAt !== submitted.sendAt
  ) {
    return
  }
  const rest = { ...all }
  delete rest[scopeKey]
  $mailComposeDrafts.set(rest)
}

function currentScopeKey(): string {
  const s = $apiRequestScope.get()
  return `${s.connectionId ?? 'local'}:${s.profile ?? 'default'}`
}

interface RequestGuard {
  activeFolderRef: React.MutableRefObject<MailFolder>
  folderReqRef: React.MutableRefObject<number>
  selectedThreadRef: React.MutableRefObject<null | string>
  threadReqRef: React.MutableRefObject<number>
}

function isStaleReply(
  guard: RequestGuard,
  capturedScope: string,
  action: Record<string, unknown>,
  folderSeq: number,
  threadSeq: number
): boolean {
  if (currentScopeKey() !== capturedScope) {
    return true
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

function mergeViewReply(
  prev: MailViewData | null,
  next: MailViewData,
  action: Record<string, unknown>
): MailViewData {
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
  runAction: (action: Record<string, unknown>, successMsg?: string) => Promise<MailRpcResult | null>
  selectedThreadId: null | string
  selectThread: (threadId: string) => void
  setComposeBody: (v: string) => void
  setComposeSendAt: (v: string) => void
  setComposeSubject: (v: string) => void
  setComposeTo: (v: string) => void
  setReleaseReasons: React.Dispatch<React.SetStateAction<Record<string, string>>>
  setTrustCode: (v: string) => void
  setTrustCodeSentTo: (v: null | string) => void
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
      onResetTrust={() => {
        p.setTrustEmail('')
        p.setTrustCode('')
        p.setTrustCodeSentTo(null)
      }}
      onTrustCodeSent={p.setTrustCodeSentTo}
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
  successMsg: string | undefined,
  setView: React.Dispatch<React.SetStateAction<MailViewData | null>>,
  setLinks: React.Dispatch<React.SetStateAction<MailCalendarLinks | null>>
): void {
  if (res.view) {
    setView(prev => mergeViewReply(prev, res.view!, action))
  }
  if (res.links) {
    setLinks(res.links)
  }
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
  const [pendingWrites, setPendingWrites] = useState(0)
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
  const [trustCodeSentTo, setTrustCodeSentTo] = useState<null | string>(null)
  const [trustCode, setTrustCode] = useState('')

  const reading = pendingReads > 0
  const writing = pendingWrites > 0

  const refreshStatusAfterTimeout = useCallback(
    async (capturedScope: string, capturedWriteSeq: number) => {
      try {
        const refreshed = await requestGatewayForAgent<MailRpcResult>(
          scope.connectionId,
          scope.profile ?? 'default',
          'hermes_mail.status',
          {},
          MAIL_RPC_TIMEOUT_MS
        )
        if (
          currentScopeKey() === capturedScope &&
          writeSeqRef.current === capturedWriteSeq &&
          refreshed.view
        ) {
          setView(prev => mergeViewReply(prev, refreshed.view!, { kind: 'status' }))
        }
      } catch {
        // Ignore recovery failure — the original timeout error is already shown.
      }
    },
    [scope.connectionId, scope.profile]
  )

  const runAction = useCallback(
    async (action: Record<string, unknown>, successMsg?: string): Promise<MailRpcResult | null> => {
      const capturedScope = currentScopeKey()
      const isRead = READ_ACTION_KINDS.has(String(action.kind ?? ''))
      const capturedWriteSeq = isRead ? writeSeqRef.current : ++writeSeqRef.current
      const folderSeq = action.kind === 'list_threads' ? ++folderReqRef.current : folderReqRef.current
      const threadSeq = action.kind === 'get_thread' ? ++threadReqRef.current : threadReqRef.current
      const guard: RequestGuard = { activeFolderRef, folderReqRef, selectedThreadRef, threadReqRef }

      if (isRead) {
        setPendingReads(c => c + 1)
      } else {
        setPendingWrites(c => c + 1)
      }
      setError(null)
      try {
        const res = await requestGatewayForAgent<MailRpcResult>(
          scope.connectionId,
          scope.profile ?? 'default',
          action.kind === 'status' ? 'hermes_mail.status' : 'hermes_mail.control',
          action.kind === 'status' ? {} : { action },
          MAIL_RPC_TIMEOUT_MS
        )
        if (isStaleReply(guard, capturedScope, action, folderSeq, threadSeq)) {
          return null
        }
        if (res.error_message) {
          setError(res.error_message)
          notifyError('Hermes Mail', res.error_message)
          if (res.error_code === 'timeout' && !isRead) {
            await refreshStatusAfterTimeout(capturedScope, capturedWriteSeq)
          }
          return res
        }
        applyActionOutcome(res, action, successMsg, setView, setLinks)
        return res
      } catch (err) {
        if (currentScopeKey() !== capturedScope) {
          return null
        }
        const msg = err instanceof Error ? err.message : String(err)
        setError(msg)
        notifyError('Hermes Mail', msg)
        return null
      } finally {
        if (currentScopeKey() === capturedScope) {
          if (isRead) {
            setPendingReads(c => Math.max(0, c - 1))
          } else {
            setPendingWrites(c => Math.max(0, c - 1))
          }
          setLoading(false)
        }
      }
    },
    [refreshStatusAfterTimeout, scope.connectionId, scope.profile]
  )

  useEffect(() => {
    void runAction({ kind: 'status' }).then(res => {
      const firstId = res?.view?.inboxes?.[0]?.inboxId
      if (firstId) {
        void runAction({ folder: activeFolderRef.current, inboxId: firstId, kind: 'list_threads', limit: 30 })
      }
    })
  }, [runAction])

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
    if (!inbox?.inboxId || writing) {
      return
    }
    const submitted: ComposeDraftState = { ...composeDraft }
    const to = submitted.to.split(',').map(part => part.trim()).filter(Boolean)
    if (!to.length) {
      notifyError('Hermes Mail', 'Enter at least one recipient email address.')
      return
    }
    const sendAt = submitted.sendAt.trim()
    const payload: Record<string, unknown> = {
      inboxId: inbox.inboxId,
      kind: 'compose',
      mode: sendAt ? 'schedule' : 'send',
      subject: submitted.subject.trim(),
      text: submitted.body.trim(),
      to,
      ...(sendAt ? { sendAt } : {})
    }
    const res = await runAction(payload, sendAt ? 'Scheduled draft created' : 'Email sent')
    if (res && !res.error_message) {
      clearScopedComposeIfUnchanged(scopeKey, submitted)
    }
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

  const handleRefresh = () => {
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
            <Button onClick={() => void runAction({ kind: 'status' })} size="sm" variant="outline">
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
              runAction={runAction}
              selectedThreadId={selectedThreadId}
              selectThread={selectThread}
              setComposeBody={v => setScopedComposeField(scopeKey, 'body', v)}
              setComposeSendAt={v => setScopedComposeField(scopeKey, 'sendAt', v)}
              setComposeSubject={v => setScopedComposeField(scopeKey, 'subject', v)}
              setComposeTo={v => setScopedComposeField(scopeKey, 'to', v)}
              setReleaseReasons={setReleaseReasons}
              setTrustCode={setTrustCode}
              setTrustCodeSentTo={setTrustCodeSentTo}
              setTrustEmail={setTrustEmail}
              tab={tab}
              threads={threads}
              trustCode={trustCode}
              trustCodeSentTo={trustCodeSentTo}
              trustEmail={trustEmail}
              writing={writing}
            />
          </div>
        )}
      </div>
    </section>
  )
}
