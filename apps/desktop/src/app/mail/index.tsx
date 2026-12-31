import { useStore } from '@nanostores/react'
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

type MailTab = 'approvals' | 'compose' | 'held' | 'inbox' | 'settings'
type MailFolder = 'all' | 'inbox' | 'sent'
type MailViewProps = React.ComponentProps<'section'>

interface RequestGuard {
  activeFolderRef: React.MutableRefObject<MailFolder>
  folderReqRef: React.MutableRefObject<number>
  scopeKeyRef: React.MutableRefObject<string>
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
  if (guard.scopeKeyRef.current !== capturedScope) {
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

function mergeViewReply(prev: MailViewData | null, next: MailViewData, actionKind: unknown): MailViewData {
  return {
    ...prev,
    ...next,
    thread: actionKind === 'get_thread' ? (next.thread ?? null) : prev?.thread,
    threads: actionKind === 'list_threads' ? (next.threads ?? null) : prev?.threads
  }
}

interface ActiveTabProps {
  activeThread: MailViewData['thread']
  busy: boolean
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
  pendingDrafts: NonNullable<MailViewData['inboxes']>[number]['drafts']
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
}

function ActiveMailTab(p: ActiveTabProps) {
  if (p.tab === 'inbox') {
    return (
      <InboxTabPanel
        activeThread={p.activeThread ?? null}
        folder={p.folder}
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
        busy={p.busy}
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
    return <ApprovalsTabPanel busy={p.busy} inboxId={p.inbox.inboxId} pendingDrafts={p.pendingDrafts ?? []} runAction={p.runAction} />
  }
  if (p.tab === 'held') {
    return (
      <HeldTabPanel
        busy={p.busy}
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
      busy={p.busy}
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

export function MailView({ className, ...props }: MailViewProps) {
  const scope = useStore($apiRequestScope)
  const scopeKey = `${scope.connectionId ?? 'local'}:${scope.profile ?? 'default'}`
  const scopeKeyRef = useRef(scopeKey)
  scopeKeyRef.current = scopeKey
  const folderReqRef = useRef(0)
  const threadReqRef = useRef(0)
  const activeFolderRef = useRef<MailFolder>('inbox')
  const selectedThreadRef = useRef<null | string>(null)

  const [loading, setLoading] = useState(true)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<null | string>(null)
  const [view, setView] = useState<MailViewData | null>(null)
  const [links, setLinks] = useState<MailCalendarLinks | null>(null)
  const [tab, setTab] = useState<MailTab>('inbox')
  const [folder, setFolder] = useState<MailFolder>('inbox')
  const [selectedThreadId, setSelectedThreadId] = useState<null | string>(null)

  const [claimHandle, setClaimHandle] = useState('')
  const [composeTo, setComposeTo] = useState('')
  const [composeSubject, setComposeSubject] = useState('')
  const [composeBody, setComposeBody] = useState('')
  const [composeSendAt, setComposeSendAt] = useState('')
  const [releaseReasons, setReleaseReasons] = useState<Record<string, string>>({})
  const [trustEmail, setTrustEmail] = useState('')
  const [trustCodeSentTo, setTrustCodeSentTo] = useState<null | string>(null)
  const [trustCode, setTrustCode] = useState('')

  const refreshStatusAfterTimeout = useCallback(
    (capturedScope: string) => {
      void requestGatewayForAgent<MailRpcResult>(
        scope.connectionId,
        scope.profile ?? 'default',
        'hermes_mail.status',
        {},
        MAIL_RPC_TIMEOUT_MS
      )
        .then(refreshed => {
          if (scopeKeyRef.current === capturedScope && refreshed.view) {
            setView(prev => mergeViewReply(prev, refreshed.view!, 'status'))
          }
        })
        .catch(() => {})
    },
    [scope.connectionId, scope.profile]
  )

  const runAction = useCallback(
    async (action: Record<string, unknown>, successMsg?: string): Promise<MailRpcResult | null> => {
      const capturedScope = scopeKeyRef.current
      const folderSeq = action.kind === 'list_threads' ? ++folderReqRef.current : folderReqRef.current
      const threadSeq = action.kind === 'get_thread' ? ++threadReqRef.current : threadReqRef.current
      const guard: RequestGuard = { activeFolderRef, folderReqRef, scopeKeyRef, selectedThreadRef, threadReqRef }

      setBusy(true)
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
          if (res.error_code === 'timeout' && action.kind !== 'status') {
            refreshStatusAfterTimeout(capturedScope)
          }
          return res
        }
        if (res.view) {
          setView(prev => mergeViewReply(prev, res.view!, action.kind))
        }
        if (res.links) {
          setLinks(res.links)
        }
        if (successMsg) {
          notify({ kind: 'success', message: successMsg })
        }
        return res
      } catch (err) {
        if (scopeKeyRef.current !== capturedScope) {
          return null
        }
        const msg = err instanceof Error ? err.message : String(err)
        setError(msg)
        notifyError('Hermes Mail', msg)
        return null
      } finally {
        if (scopeKeyRef.current === capturedScope) {
          setBusy(false)
          setLoading(false)
        }
      }
    },
    [refreshStatusAfterTimeout, scope.connectionId, scope.profile]
  )

  useEffect(() => {
    folderReqRef.current += 1
    threadReqRef.current += 1
    activeFolderRef.current = 'inbox'
    selectedThreadRef.current = null
    setLoading(true)
    setError(null)
    setView(null)
    setLinks(null)
    setFolder('inbox')
    setSelectedThreadId(null)
    setClaimHandle('')
    setComposeTo('')
    setComposeSubject('')
    setComposeBody('')
    setComposeSendAt('')
    setReleaseReasons({})
    setTrustEmail('')
    setTrustCodeSentTo(null)
    setTrustCode('')

    void runAction({ kind: 'status' }).then(res => {
      const firstId = res?.view?.inboxes?.[0]?.inboxId
      if (firstId) {
        void runAction({ folder: 'inbox', inboxId: firstId, kind: 'list_threads', limit: 30 })
      }
    })
  }, [runAction, scopeKey])

  const inbox = view?.inboxes?.[0] ?? null
  const pendingDrafts = inbox?.drafts ?? []
  const heldMessages = inbox?.held ?? []
  const threads = view?.threads?.items ?? []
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
    if (!inbox?.inboxId) {
      return
    }
    const to = composeTo.split(',').map(part => part.trim()).filter(Boolean)
    if (!to.length) {
      notifyError('Hermes Mail', 'Enter at least one recipient email address.')
      return
    }
    const sendAt = composeSendAt.trim()
    const payload: Record<string, unknown> = {
      inboxId: inbox.inboxId,
      kind: 'compose',
      mode: sendAt ? 'schedule' : 'send',
      subject: composeSubject.trim(),
      text: composeBody.trim(),
      to,
      ...(sendAt ? { sendAt } : {})
    }
    const res = await runAction(payload, sendAt ? 'Scheduled draft created' : 'Email sent')
    if (res && !res.error_message) {
      setComposeTo('')
      setComposeSubject('')
      setComposeBody('')
      setComposeSendAt('')
    }
  }

  const loadFolder = (nextFolder: MailFolder) => {
    activeFolderRef.current = nextFolder
    selectedThreadRef.current = null
    setFolder(nextFolder)
    setSelectedThreadId(null)
    setView(prev => (prev ? { ...prev, thread: null, threads: { items: [] } } : prev))
    if (inbox?.inboxId) {
      void runAction({ folder: nextFolder, inboxId: inbox.inboxId, kind: 'list_threads', limit: 30 })
    }
  }

  const selectThread = (threadId: string) => {
    selectedThreadRef.current = threadId
    setSelectedThreadId(threadId)
    if (inbox?.inboxId) {
      void runAction({ inboxId: inbox.inboxId, kind: 'get_thread', threadId })
    }
  }

  const handleRefresh = () => {
    void runAction({ kind: 'status' }).then(res => {
      const id = res?.view?.inboxes?.[0]?.inboxId
      if (id) {
        void runAction({ folder, inboxId: id, kind: 'list_threads', limit: 30 })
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
          <Button disabled={busy} onClick={handleRefresh} size="sm" variant="outline">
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
            busy={busy}
            claimHandle={claimHandle}
            domain={domain}
            error={error}
            onChangeHandle={setClaimHandle}
            onSubmit={e => void handleClaim(e)}
          />
        ) : (
          <div className="mx-auto mt-4 flex max-w-5xl flex-col gap-5">
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-border bg-card px-4 py-3">
              <div className="flex flex-wrap items-center gap-2.5">
                <span className="font-mono text-sm font-semibold">{address}</span>
                <Badge variant={inbox.outboundMode === 'draft_first' ? 'warn' : 'success'}>
                  {inbox.outboundMode === 'draft_first' ? 'Draft-first approval' : 'Direct send'}
                </Badge>
                <Badge variant="outline">Wake: {inbox.wakePolicy ?? 'trusted_only'}</Badge>
              </div>
              <Button onClick={() => copyText(address, 'address')} size="sm" variant="ghost">
                <Codicon name="copy" />
                Copy address
              </Button>
            </div>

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
              busy={busy}
              composeBody={composeBody}
              composeSendAt={composeSendAt}
              composeSubject={composeSubject}
              composeTo={composeTo}
              copyText={copyText}
              folder={folder}
              handleCompose={handleCompose}
              heldMessages={heldMessages}
              inbox={inbox}
              links={links}
              loadFolder={loadFolder}
              pendingDrafts={pendingDrafts}
              releaseReasons={releaseReasons}
              runAction={runAction}
              selectedThreadId={selectedThreadId}
              selectThread={selectThread}
              setComposeBody={setComposeBody}
              setComposeSendAt={setComposeSendAt}
              setComposeSubject={setComposeSubject}
              setComposeTo={setComposeTo}
              setReleaseReasons={setReleaseReasons}
              setTrustCode={setTrustCode}
              setTrustCodeSentTo={setTrustCodeSentTo}
              setTrustEmail={setTrustEmail}
              tab={tab}
              threads={threads}
              trustCode={trustCode}
              trustCodeSentTo={trustCodeSentTo}
              trustEmail={trustEmail}
            />
          </div>
        )}
      </div>
    </section>
  )
}
