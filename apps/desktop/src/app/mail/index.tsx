import { useStore } from '@nanostores/react'
import type * as React from 'react'
import { useCallback, useEffect, useState } from 'react'

import { $apiRequestScope } from '@/api/client'
import { PageLoader } from '@/components/page-loader'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { ErrorState } from '@/components/ui/error-state'
import { cn } from '@/lib/utils'
import { requestGatewayForAgent } from '@/store/gateway'
import { notify, notifyError } from '@/store/notifications'

import { PageHeader } from '../redesign/page-header'

interface PendingDraftRow {
  draftId?: string
  preview?: string
  state?: string
  subject?: string
  to?: string[]
}

interface HeldMessageRow {
  eventId?: string
  from?: string
  preview?: string
  subject?: string
}

interface ThreadSummary {
  lastMessageAt?: string
  messageCount?: number
  preview?: string
  senders?: string[]
  subject?: string
  threadId: string
  unread?: boolean
}

interface ThreadMessage {
  extractedText?: string
  from?: string
  messageId: string
  receivedAt?: string
  subject?: string
  text?: string
  to?: string[]
}

interface ThreadDetail {
  messages: ThreadMessage[]
  subject?: string
  threadId: string
}

interface MailInboxView {
  address?: string
  drafts?: PendingDraftRow[]
  held?: HeldMessageRow[]
  inboxId?: string
  outboundMode?: 'direct_send' | 'draft_first'
  trustedSenders?: string[]
  wakePolicy?: 'autonomous' | 'trusted_only'
}

interface MailViewData {
  defaultDomain?: string
  inboxes?: MailInboxView[]
  thread?: ThreadDetail | null
  threads?: { items?: ThreadSummary[] } | null
}

interface MailCalendarLinks {
  googleCalendarUrl?: string
  icsUrl?: string
  webcalUrl?: string
}

interface MailRpcResult {
  available: boolean
  error_code?: null | string
  error_message?: null | string
  expires_at?: null | string
  links?: MailCalendarLinks | null
  view?: MailViewData | null
}

type MailTab = 'approvals' | 'compose' | 'held' | 'inbox' | 'settings'

type MailViewProps = React.ComponentProps<'section'>

export function MailView({ className, ...props }: MailViewProps) {
  const scope = useStore($apiRequestScope)
  const [loading, setLoading] = useState(true)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<null | string>(null)
  const [view, setView] = useState<MailViewData | null>(null)
  const [links, setLinks] = useState<MailCalendarLinks | null>(null)
  const [tab, setTab] = useState<MailTab>('inbox')
  const [folder, setFolder] = useState<'all' | 'inbox' | 'sent'>('inbox')
  const [selectedThreadId, setSelectedThreadId] = useState<null | string>(null)

  // Claim form state
  const [claimHandle, setClaimHandle] = useState('')

  // Compose / schedule form state
  const [composeTo, setComposeTo] = useState('')
  const [composeSubject, setComposeSubject] = useState('')
  const [composeBody, setComposeBody] = useState('')
  const [composeSendAt, setComposeSendAt] = useState('')

  // Held-mail release reason keyed by eventId
  const [releaseReasons, setReleaseReasons] = useState<Record<string, string>>({})

  // Trusted sender OTP state
  const [trustEmail, setTrustEmail] = useState('')
  const [trustCodeSentTo, setTrustCodeSentTo] = useState<null | string>(null)
  const [trustCode, setTrustCode] = useState('')

  const runAction = useCallback(
    async (action: Record<string, unknown>, successMsg?: string): Promise<MailRpcResult | null> => {
      setBusy(true)
      setError(null)
      try {
        const res = await requestGatewayForAgent<MailRpcResult>(
          scope.connectionId,
          scope.profile ?? 'default',
          action.kind === 'status' ? 'hermes_mail.status' : 'hermes_mail.control',
          action.kind === 'status' ? {} : { action }
        )
        if (res.error_message) {
          setError(res.error_message)
          notifyError('Hermes Mail', res.error_message)
        } else {
          if (res.view) {
            setView(prev => ({
              ...prev,
              ...res.view,
              threads: res.view?.threads !== undefined ? res.view.threads : prev?.threads,
              thread: res.view?.thread !== undefined ? res.view.thread : prev?.thread
            }))
          }
          if (res.links) {
            setLinks(res.links)
          }
          if (successMsg) {
            notify({ kind: 'success', message: successMsg })
          }
        }
        return res
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err)
        setError(msg)
        notifyError('Hermes Mail', msg)
        return null
      } finally {
        setBusy(false)
        setLoading(false)
      }
    },
    [scope.connectionId, scope.profile]
  )

  useEffect(() => {
    setLoading(true)
    void runAction({ kind: 'status' }).then(res => {
      const firstId = res?.view?.inboxes?.[0]?.inboxId
      if (firstId) {
        void runAction({ folder: 'inbox', inboxId: firstId, kind: 'list_threads', limit: 30 })
      }
    })
  }, [runAction])

  const inbox = view?.inboxes?.[0] ?? null
  const pendingDrafts = inbox?.drafts ?? []
  const heldMessages = inbox?.held ?? []
  const threads = view?.threads?.items ?? []
  const activeThread = view?.thread ?? null
  const domain = view?.defaultDomain ?? ''
  const address = inbox?.address ?? inbox?.inboxId ?? ''

  const copyText = (text: string, label: string) => {
    void navigator.clipboard?.writeText(text).then(() => notify({ kind: 'success', message: `Copied ${label}` }))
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
    const to = composeTo
      .split(',')
      .map(part => part.trim())
      .filter(Boolean)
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
      to
    }
    if (sendAt) {
      payload.sendAt = sendAt
    }
    const res = await runAction(payload, sendAt ? 'Scheduled draft created' : 'Email sent')
    if (res && !res.error_message) {
      setComposeTo('')
      setComposeSubject('')
      setComposeBody('')
      setComposeSendAt('')
    }
  }

  const loadFolder = (nextFolder: 'all' | 'inbox' | 'sent') => {
    setFolder(nextFolder)
    setSelectedThreadId(null)
    if (inbox?.inboxId) {
      void runAction({ folder: nextFolder, inboxId: inbox.inboxId, kind: 'list_threads', limit: 30 })
    }
  }

  return (
    <section
      className={cn('flex h-full min-h-0 flex-1 flex-col overflow-hidden bg-background text-foreground', className)}
      data-slot="mail-view"
      {...props}
    >
      <PageHeader
        actions={
          <Button
            disabled={busy}
            onClick={() => {
              void runAction({ kind: 'status' }).then(res => {
                const id = res?.view?.inboxes?.[0]?.inboxId
                if (id) {
                  void runAction({ folder, inboxId: id, kind: 'list_threads', limit: 30 })
                }
              })
            }}
            size="sm"
            variant="outline"
          >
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
          <form
            className="mx-auto mt-6 max-w-lg rounded-xl border border-border bg-card p-6 shadow-xs"
            onSubmit={e => void handleClaim(e)}
          >
            <div className="flex items-center gap-2 text-base font-semibold">
              <Codicon name="mail" />
              <span>Claim your permanent Hermes Mail address</span>
            </div>
            <p className="mt-2 text-sm text-muted-foreground">
              Choose the handle Hermes will send and receive email from. Addresses are permanent and cannot be renamed
              or deleted once claimed.
            </p>

            <label className="mt-4 block text-xs font-medium text-muted-foreground" htmlFor="hermes-mail-handle">
              Permanent handle
            </label>
            <div className="mt-1.5 flex items-center rounded-lg border border-input bg-background px-3 py-2 focus-within:ring-2 focus-within:ring-ring">
              <input
                autoComplete="off"
                className="min-w-0 flex-1 bg-transparent text-sm outline-none"
                disabled={busy}
                id="hermes-mail-handle"
                onChange={e => setClaimHandle(e.target.value)}
                placeholder="alex-agent"
                required
                value={claimHandle}
              />
              {domain ? <span className="ml-1 shrink-0 text-sm text-muted-foreground">@{domain}</span> : null}
            </div>

            {error ? <p className="mt-2 text-xs text-destructive">{error}</p> : null}

            <div className="mt-5 flex justify-end">
              <Button disabled={busy || !claimHandle.trim()} type="submit">
                {busy ? 'Claiming…' : 'Claim permanent address'}
              </Button>
            </div>
          </form>
        ) : (
          <div className="mx-auto mt-4 flex max-w-5xl flex-col gap-5">
            {/* Address & status strip */}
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

            {/* Tabs */}
            <div className="flex flex-wrap gap-2 border-b border-border pb-2">
              {(
                [
                  ['inbox', `Inbox (${threads.length})`],
                  ['compose', 'Compose & Schedule'],
                  ['approvals', `Approvals (${pendingDrafts.length})`],
                  ['held', `Held Mail (${heldMessages.length})`],
                  ['settings', 'Settings & Calendar']
                ] as const
              ).map(([id, label]) => (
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

            {tab === 'inbox' ? (
              <div className="flex flex-col gap-3">
                <div className="flex gap-2">
                  {(['inbox', 'sent', 'all'] as const).map(f => (
                    <Button
                      key={f}
                      onClick={() => loadFolder(f)}
                      size="sm"
                      variant={folder === f ? 'outline' : 'ghost'}
                    >
                      {f === 'inbox' ? 'Inbox' : f === 'sent' ? 'Sent' : 'All mail'}
                    </Button>
                  ))}
                </div>
                <div className="grid gap-4 lg:grid-cols-5">
                  <div className="flex flex-col gap-2 lg:col-span-2">
                    {threads.length === 0 ? (
                      <div className="rounded-xl border border-border bg-card p-5 text-sm text-muted-foreground">
                        No messages in this folder yet.
                      </div>
                    ) : (
                      threads.map(thread => {
                        const selected = selectedThreadId === thread.threadId
                        return (
                          <button
                            className={cn(
                              'flex flex-col gap-1 rounded-xl border p-3 text-left transition-colors',
                              selected
                                ? 'border-primary bg-primary/5'
                                : 'border-border bg-card hover:bg-muted/40'
                            )}
                            key={thread.threadId}
                            onClick={() => {
                              setSelectedThreadId(thread.threadId)
                              if (inbox.inboxId) {
                                void runAction({
                                  inboxId: inbox.inboxId,
                                  kind: 'get_thread',
                                  threadId: thread.threadId
                                })
                              }
                            }}
                            type="button"
                          >
                            <div className="flex items-center justify-between gap-2">
                              <span className="truncate text-sm font-semibold">
                                {thread.subject || '(no subject)'}
                              </span>
                              {thread.unread ? <Badge variant="default">New</Badge> : null}
                            </div>
                            <span className="truncate text-xs text-muted-foreground">
                              {(thread.senders ?? []).join(', ') || 'Unknown sender'}
                            </span>
                            {thread.preview ? (
                              <span className="line-clamp-2 text-xs text-muted-foreground">{thread.preview}</span>
                            ) : null}
                          </button>
                        )
                      })
                    )}
                  </div>

                  <div className="rounded-xl border border-border bg-card p-5 lg:col-span-3">
                    {!activeThread || activeThread.threadId !== selectedThreadId ? (
                      <p className="text-sm text-muted-foreground">Select a thread on the left to read it.</p>
                    ) : (
                      <div className="flex flex-col gap-4">
                        <h3 className="text-base font-semibold">{activeThread.subject || '(no subject)'}</h3>
                        {activeThread.messages.map(msg => (
                          <div className="rounded-lg border border-border/70 bg-background p-3.5" key={msg.messageId}>
                            <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted-foreground">
                              <span className="font-medium text-foreground">{msg.from || '(unknown)'}</span>
                              {msg.receivedAt ? <span>{msg.receivedAt}</span> : null}
                            </div>
                            {msg.to?.length ? (
                              <div className="mt-0.5 text-xs text-muted-foreground">To: {msg.to.join(', ')}</div>
                            ) : null}
                            <pre className="mt-3 whitespace-pre-wrap font-sans text-sm leading-relaxed text-foreground">
                              {msg.extractedText || msg.text || '(empty body)'}
                            </pre>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              </div>
            ) : null}

            {tab === 'compose' ? (
              <form
                className="flex flex-col gap-3 rounded-xl border border-border bg-card p-5"
                onSubmit={e => void handleCompose(e)}
              >
                <div className="grid gap-3 sm:grid-cols-2">
                  <div>
                    <label className="text-xs font-medium text-muted-foreground" htmlFor="hm-to">
                      To (comma-separated)
                    </label>
                    <input
                      className="mt-1 w-full rounded-lg border border-input bg-background px-3 py-2 text-sm outline-none focus:ring-2 focus:ring-ring"
                      disabled={busy}
                      id="hm-to"
                      onChange={e => setComposeTo(e.target.value)}
                      placeholder="friend@example.com"
                      required
                      value={composeTo}
                    />
                  </div>
                  <div>
                    <label className="text-xs font-medium text-muted-foreground" htmlFor="hm-send-at">
                      Schedule UTC ISO (optional, up to 7 days)
                    </label>
                    <input
                      className="mt-1 w-full rounded-lg border border-input bg-background px-3 py-2 text-sm outline-none focus:ring-2 focus:ring-ring"
                      disabled={busy}
                      id="hm-send-at"
                      onChange={e => setComposeSendAt(e.target.value)}
                      placeholder="2026-12-31T18:00:00Z"
                      value={composeSendAt}
                    />
                  </div>
                </div>
                <div>
                  <label className="text-xs font-medium text-muted-foreground" htmlFor="hm-subject">
                    Subject
                  </label>
                  <input
                    className="mt-1 w-full rounded-lg border border-input bg-background px-3 py-2 text-sm outline-none focus:ring-2 focus:ring-ring"
                    disabled={busy}
                    id="hm-subject"
                    onChange={e => setComposeSubject(e.target.value)}
                    placeholder="Quick update"
                    value={composeSubject}
                  />
                </div>
                <div>
                  <label className="text-xs font-medium text-muted-foreground" htmlFor="hm-body">
                    Message
                  </label>
                  <textarea
                    className="mt-1 min-h-32 w-full rounded-lg border border-input bg-background px-3 py-2 text-sm outline-none focus:ring-2 focus:ring-ring"
                    disabled={busy}
                    id="hm-body"
                    onChange={e => setComposeBody(e.target.value)}
                    placeholder="Write your message…"
                    value={composeBody}
                  />
                </div>
                <div className="flex justify-end">
                  <Button disabled={busy || !composeTo.trim()} type="submit">
                    {composeSendAt.trim() ? 'Schedule email' : 'Send email'}
                  </Button>
                </div>
              </form>
            ) : null}

            {tab === 'approvals' ? (
              <div className="flex flex-col gap-3">
                {pendingDrafts.length === 0 ? (
                  <div className="rounded-xl border border-border bg-card p-6 text-sm text-muted-foreground">
                    No drafts waiting for approval.
                  </div>
                ) : (
                  pendingDrafts.map((draft, i) => (
                    <div
                      className="flex flex-col gap-2 rounded-xl border border-border bg-card p-4"
                      key={draft.draftId ?? i}
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div>
                          <div className="text-sm font-semibold">{draft.subject || '(no subject)'}</div>
                          <div className="text-xs text-muted-foreground">To: {(draft.to ?? []).join(', ')}</div>
                        </div>
                        <div className="flex gap-2">
                          <Button
                            disabled={busy || !draft.draftId || !inbox.inboxId}
                            onClick={() =>
                              void runAction(
                                { draftId: draft.draftId, inboxId: inbox.inboxId, kind: 'approve' },
                                'Draft approved and sent'
                              )
                            }
                            size="sm"
                          >
                            Approve & send
                          </Button>
                          <Button
                            disabled={busy || !draft.draftId || !inbox.inboxId}
                            onClick={() =>
                              void runAction(
                                { draftId: draft.draftId, inboxId: inbox.inboxId, kind: 'discard' },
                                'Draft discarded'
                              )
                            }
                            size="sm"
                            variant="outline"
                          >
                            Discard
                          </Button>
                        </div>
                      </div>
                      {draft.preview ? <p className="text-xs text-muted-foreground">{draft.preview}</p> : null}
                    </div>
                  ))
                )}
              </div>
            ) : null}

            {tab === 'held' ? (
              <div className="flex flex-col gap-3">
                {heldMessages.length === 0 ? (
                  <div className="rounded-xl border border-border bg-card p-6 text-sm text-muted-foreground">
                    No held messages right now.
                  </div>
                ) : (
                  heldMessages.map((msg, i) => {
                    const id = msg.eventId ?? String(i)
                    return (
                      <div className="flex flex-col gap-3 rounded-xl border border-border bg-card p-4" key={id}>
                        <div className="flex flex-wrap items-start justify-between gap-2">
                          <div>
                            <div className="text-sm font-semibold">{msg.subject || '(no subject)'}</div>
                            <div className="text-xs text-muted-foreground">From: {msg.from || '(unknown)'}</div>
                            {msg.preview ? <p className="mt-1 text-xs text-muted-foreground">{msg.preview}</p> : null}
                          </div>
                          <Button
                            disabled={busy || !msg.eventId || !inbox.inboxId}
                            onClick={() =>
                              void runAction(
                                { eventId: msg.eventId, inboxId: inbox.inboxId, kind: 'block' },
                                'Sender blocked'
                              )
                            }
                            size="sm"
                            variant="outline"
                          >
                            Block sender
                          </Button>
                        </div>
                        <div className="flex gap-2">
                          <input
                            className="min-w-0 flex-1 rounded-lg border border-input bg-background px-3 py-1.5 text-xs outline-none focus:ring-2 focus:ring-ring"
                            disabled={busy}
                            onChange={e => setReleaseReasons(prev => ({ ...prev, [id]: e.target.value }))}
                            placeholder="Reason to release (e.g. Verified safe by owner)"
                            value={releaseReasons[id] ?? ''}
                          />
                          <Button
                            disabled={busy || !msg.eventId || !inbox.inboxId}
                            onClick={() =>
                              void runAction(
                                {
                                  eventId: msg.eventId,
                                  inboxId: inbox.inboxId,
                                  kind: 'release',
                                  reason: (releaseReasons[id] ?? '').trim() || 'Verified safe by owner'
                                },
                                'Message released'
                              )
                            }
                            size="sm"
                          >
                            Release
                          </Button>
                        </div>
                      </div>
                    )
                  })
                )}
              </div>
            ) : null}

            {tab === 'settings' ? (
              <div className="flex flex-col gap-4">
                <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-border bg-card p-4">
                  <div>
                    <div className="text-sm font-semibold">Outbound safety mode</div>
                    <p className="text-xs text-muted-foreground">
                      Draft-first holds agent sends here for your approval before leaving Hermes Mail.
                    </p>
                  </div>
                  <Button
                    disabled={busy || !inbox.inboxId}
                    onClick={() => {
                      const nextMode = inbox.outboundMode === 'draft_first' ? 'direct_send' : 'draft_first'
                      void runAction(
                        {
                          inboxId: inbox.inboxId,
                          kind: 'settings',
                          outboundMode: nextMode,
                          wakePolicy: inbox.wakePolicy ?? 'trusted_only'
                        },
                        `Outbound mode set to ${nextMode}`
                      )
                    }}
                    size="sm"
                    variant="outline"
                  >
                    Switch to {inbox.outboundMode === 'draft_first' ? 'Direct send' : 'Draft-first'}
                  </Button>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-border bg-card p-4">
                  <div>
                    <div className="text-sm font-semibold">Inbound wake policy</div>
                    <p className="text-xs text-muted-foreground">
                      Choose whether only trusted senders or all verified inbound mail can wake Hermes.
                    </p>
                  </div>
                  <Button
                    disabled={busy || !inbox.inboxId}
                    onClick={() => {
                      const nextWake = inbox.wakePolicy === 'autonomous' ? 'trusted_only' : 'autonomous'
                      void runAction(
                        {
                          inboxId: inbox.inboxId,
                          kind: 'settings',
                          outboundMode: inbox.outboundMode ?? 'draft_first',
                          wakePolicy: nextWake
                        },
                        `Wake policy set to ${nextWake}`
                      )
                    }}
                    size="sm"
                    variant="outline"
                  >
                    Switch to {inbox.wakePolicy === 'autonomous' ? 'Trusted only' : 'Autonomous'}
                  </Button>
                </div>

                {/* Trusted senders OTP */}
                <div className="flex flex-col gap-3 rounded-xl border border-border bg-card p-4">
                  <div className="text-sm font-semibold">Trusted personal senders</div>
                  <p className="text-xs text-muted-foreground">
                    Current: {inbox.trustedSenders?.length ? inbox.trustedSenders.join(', ') : '(none)'}
                  </p>
                  <div className="flex flex-wrap gap-2">
                    <input
                      className="min-w-56 flex-1 rounded-lg border border-input bg-background px-3 py-1.5 text-sm outline-none focus:ring-2 focus:ring-ring"
                      disabled={busy}
                      onChange={e => setTrustEmail(e.target.value)}
                      placeholder="you@example.com"
                      value={trustEmail}
                    />
                    <Button
                      disabled={busy || !trustEmail.trim() || !inbox.inboxId}
                      onClick={() => {
                        const email = trustEmail.trim()
                        void runAction(
                          { email, inboxId: inbox.inboxId, kind: 'request_trust_code' },
                          `Verification code sent to ${email}`
                        ).then(res => {
                          if (res && !res.error_message) {
                            setTrustCodeSentTo(email)
                          }
                        })
                      }}
                      size="sm"
                    >
                      Send 6-digit code
                    </Button>
                  </div>
                  {trustCodeSentTo ? (
                    <div className="flex flex-wrap gap-2">
                      <input
                        className="w-40 rounded-lg border border-input bg-background px-3 py-1.5 font-mono text-sm outline-none focus:ring-2 focus:ring-ring"
                        disabled={busy}
                        onChange={e => setTrustCode(e.target.value)}
                        placeholder="123456"
                        value={trustCode}
                      />
                      <Button
                        disabled={busy || !trustCode.trim() || !inbox.inboxId}
                        onClick={() =>
                          void runAction(
                            {
                              code: trustCode.trim(),
                              email: trustCodeSentTo,
                              inboxId: inbox.inboxId,
                              kind: 'verify_trust_code'
                            },
                            `${trustCodeSentTo} is now trusted`
                          ).then(res => {
                            if (res && !res.error_message) {
                              setTrustEmail('')
                              setTrustCode('')
                              setTrustCodeSentTo(null)
                            }
                          })
                        }
                        size="sm"
                      >
                        Verify code
                      </Button>
                    </div>
                  ) : null}
                </div>

                {/* Calendar subscription */}
                <div className="flex flex-col gap-3 rounded-xl border border-border bg-card p-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <div className="text-sm font-semibold">Inbox Calendar subscription (no OAuth)</div>
                      <p className="text-xs text-muted-foreground">
                        Subscribe in Google Calendar, Apple Calendar, or Outlook using your private token URL.
                      </p>
                    </div>
                    <div className="flex gap-2">
                      <Button
                        disabled={busy || !inbox.inboxId}
                        onClick={() =>
                          void runAction(
                            { inboxId: inbox.inboxId, kind: 'subscribe_link' },
                            'Loaded calendar subscribe links'
                          )
                        }
                        size="sm"
                        variant="outline"
                      >
                        Load links
                      </Button>
                      <Button
                        disabled={busy || !inbox.inboxId}
                        onClick={() =>
                          void runAction(
                            { inboxId: inbox.inboxId, kind: 'rotate_subscribe_link' },
                            'Rotated calendar subscribe link'
                          )
                        }
                        size="sm"
                        variant="ghost"
                      >
                        Rotate token
                      </Button>
                    </div>
                  </div>
                  {links ? (
                    <div className="flex flex-col gap-2 text-xs">
                      {links.googleCalendarUrl ? (
                        <div className="flex items-center justify-between gap-2 rounded-lg bg-muted/40 px-3 py-2">
                          <span className="truncate font-mono">Google: {links.googleCalendarUrl}</span>
                          <Button
                            onClick={() => copyText(links.googleCalendarUrl!, 'Google Calendar URL')}
                            size="sm"
                            variant="ghost"
                          >
                            Copy
                          </Button>
                        </div>
                      ) : null}
                      {links.webcalUrl ? (
                        <div className="flex items-center justify-between gap-2 rounded-lg bg-muted/40 px-3 py-2">
                          <span className="truncate font-mono">Webcal: {links.webcalUrl}</span>
                          <Button
                            onClick={() => copyText(links.webcalUrl!, 'Webcal URL')}
                            size="sm"
                            variant="ghost"
                          >
                            Copy
                          </Button>
                        </div>
                      ) : null}
                      {links.icsUrl ? (
                        <div className="flex items-center justify-between gap-2 rounded-lg bg-muted/40 px-3 py-2">
                          <span className="truncate font-mono">ICS: {links.icsUrl}</span>
                          <Button onClick={() => copyText(links.icsUrl!, 'ICS URL')} size="sm" variant="ghost">
                            Copy
                          </Button>
                        </div>
                      ) : null}
                    </div>
                  ) : null}
                </div>
              </div>
            ) : null}
          </div>
        )}
      </div>
    </section>
  )
}
