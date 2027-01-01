import type * as React from 'react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { cn } from '@/lib/utils'

export interface PendingDraftRow {
  draftId?: string
  fingerprint?: string
  preview?: string
  state?: string
  subject?: string
  to?: string[]
}

export interface HeldMessageRow {
  eventId?: string
  from?: string
  preview?: string
  subject?: string
}

export interface ThreadSummary {
  lastMessageAt?: string
  messageCount?: number
  preview?: string
  senders?: string[]
  subject?: string
  threadId: string
  unread?: boolean
}

export interface ThreadMessage {
  extractedText?: string
  from?: string
  messageId: string
  receivedAt?: string
  subject?: string
  text?: string
  to?: string[]
}

export interface ThreadDetail {
  messages: ThreadMessage[]
  subject?: string
  threadId: string
}

export interface MailInboxView {
  address?: string
  drafts?: PendingDraftRow[]
  held?: HeldMessageRow[]
  inboxId?: string
  outboundMode?: 'direct_send' | 'draft_first'
  trustedSenders?: string[]
  wakePolicy?: 'autonomous' | 'trusted_only'
}

export interface MailViewData {
  defaultDomain?: string
  inboxes?: MailInboxView[]
  thread?: ThreadDetail | null
  threads?: { items?: ThreadSummary[]; nextPageToken?: null | string } | null
}

export interface MailCalendarLinks {
  googleCalendarUrl?: string
  icsUrl?: string
  webcalUrl?: string
}

export interface MailRpcResult {
  available: boolean
  error_code?: null | string
  error_message?: null | string
  expires_at?: null | string
  links?: MailCalendarLinks | null
  view?: MailViewData | null
}

export type RunMailAction = (action: Record<string, unknown>, successMsg?: string) => Promise<MailRpcResult | null>

export function ClaimInboxCard({
  busy,
  claimHandle,
  domain,
  error,
  onChangeHandle,
  onSubmit
}: {
  busy: boolean
  claimHandle: string
  domain: string
  error: null | string
  onChangeHandle: (value: string) => void
  onSubmit: (event: React.FormEvent) => void
}) {
  return (
    <form className="mx-auto mt-6 max-w-lg rounded-xl border border-border bg-card p-6 shadow-xs" onSubmit={onSubmit}>
      <div className="flex items-center gap-2 text-base font-semibold">
        <Codicon name="mail" />
        <span>Claim your permanent Hermes Mail address</span>
      </div>
      <p className="mt-2 text-sm text-muted-foreground">
        Choose the handle Hermes will send and receive email from. Addresses are permanent and cannot be renamed or
        deleted once claimed.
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
          onChange={e => onChangeHandle(e.target.value)}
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
  )
}

export function InboxTabPanel({
  activeThread,
  busy,
  folder,
  nextPageToken,
  onLoadMore,
  onSelectFolder,
  onSelectThread,
  selectedThreadId,
  threads
}: {
  activeThread: ThreadDetail | null
  busy: boolean
  folder: 'all' | 'inbox' | 'sent'
  nextPageToken: null | string
  onLoadMore: () => void
  onSelectFolder: (next: 'all' | 'inbox' | 'sent') => void
  onSelectThread: (threadId: string) => void
  selectedThreadId: null | string
  threads: ThreadSummary[]
}) {
  return (
    <div className="flex flex-col gap-3">
      <div className="flex gap-2">
        {(['inbox', 'sent', 'all'] as const).map(f => (
          <Button key={f} onClick={() => onSelectFolder(f)} size="sm" variant={folder === f ? 'outline' : 'ghost'}>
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
                    selected ? 'border-primary bg-primary/5' : 'border-border bg-card hover:bg-muted/40'
                  )}
                  key={thread.threadId}
                  onClick={() => onSelectThread(thread.threadId)}
                  type="button"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate text-sm font-semibold">{thread.subject || '(no subject)'}</span>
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
          {nextPageToken ? (
            <Button disabled={busy} onClick={onLoadMore} size="sm" variant="outline">
              Load older threads
            </Button>
          ) : null}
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
  )
}

export function ComposeTabPanel({
  body,
  busy,
  onChangeBody,
  onChangeSendAt,
  onChangeSubject,
  onChangeTo,
  onSubmit,
  sendAt,
  subject,
  to
}: {
  body: string
  busy: boolean
  onChangeBody: (value: string) => void
  onChangeSendAt: (value: string) => void
  onChangeSubject: (value: string) => void
  onChangeTo: (value: string) => void
  onSubmit: (event: React.FormEvent) => void
  sendAt: string
  subject: string
  to: string
}) {
  return (
    <form className="flex flex-col gap-3 rounded-xl border border-border bg-card p-5" onSubmit={onSubmit}>
      <div className="grid gap-3 sm:grid-cols-2">
        <div>
          <label className="text-xs font-medium text-muted-foreground" htmlFor="hm-to">
            To (comma-separated)
          </label>
          <input
            className="mt-1 w-full rounded-lg border border-input bg-background px-3 py-2 text-sm outline-none focus:ring-2 focus:ring-ring"
            disabled={busy}
            id="hm-to"
            onChange={e => onChangeTo(e.target.value)}
            placeholder="friend@example.com"
            required
            value={to}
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
            onChange={e => onChangeSendAt(e.target.value)}
            placeholder="2026-12-31T18:00:00Z"
            value={sendAt}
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
          onChange={e => onChangeSubject(e.target.value)}
          placeholder="Quick update"
          value={subject}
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
          onChange={e => onChangeBody(e.target.value)}
          placeholder="Write your message…"
          value={body}
        />
      </div>
      <div className="flex justify-end">
        <Button disabled={busy || !to.trim()} type="submit">
          {sendAt.trim() ? 'Schedule email' : 'Send email'}
        </Button>
      </div>
    </form>
  )
}

export function ApprovalsTabPanel({
  busy,
  inboxId,
  pendingDrafts,
  runAction
}: {
  busy: boolean
  inboxId: string | undefined
  pendingDrafts: PendingDraftRow[]
  runAction: RunMailAction
}) {
  if (pendingDrafts.length === 0) {
    return (
      <div className="rounded-xl border border-border bg-card p-6 text-sm text-muted-foreground">
        No drafts waiting for approval.
      </div>
    )
  }
  return (
    <div className="flex flex-col gap-3">
      {pendingDrafts.map((draft, i) => (
        <div className="flex flex-col gap-2 rounded-xl border border-border bg-card p-4" key={draft.draftId ?? i}>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="text-sm font-semibold">{draft.subject || '(no subject)'}</div>
              <div className="text-xs text-muted-foreground">To: {(draft.to ?? []).join(', ')}</div>
            </div>
            <div className="flex gap-2">
              <Button
                disabled={busy || !draft.draftId || !draft.fingerprint || !inboxId}
                onClick={() =>
                  void runAction(
                    { draftId: draft.draftId, fingerprint: draft.fingerprint, inboxId, kind: 'approve' },
                    'Draft approved and sent'
                  )
                }
                size="sm"
              >
                Approve & send
              </Button>
              <Button
                disabled={busy || !draft.draftId || !inboxId}
                onClick={() => void runAction({ draftId: draft.draftId, inboxId, kind: 'discard' }, 'Draft discarded')}
                size="sm"
                variant="outline"
              >
                Discard
              </Button>
            </div>
          </div>
          {draft.preview ? <p className="text-xs text-muted-foreground">{draft.preview}</p> : null}
        </div>
      ))}
    </div>
  )
}

export function HeldTabPanel({
  busy,
  heldMessages,
  inboxId,
  onChangeReason,
  releaseReasons,
  runAction
}: {
  busy: boolean
  heldMessages: HeldMessageRow[]
  inboxId: string | undefined
  onChangeReason: (id: string, value: string) => void
  releaseReasons: Record<string, string>
  runAction: RunMailAction
}) {
  if (heldMessages.length === 0) {
    return (
      <div className="rounded-xl border border-border bg-card p-6 text-sm text-muted-foreground">
        No held messages right now.
      </div>
    )
  }
  return (
    <div className="flex flex-col gap-3">
      {heldMessages.map((msg, i) => {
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
                disabled={busy || !msg.eventId || !inboxId}
                onClick={() => void runAction({ eventId: msg.eventId, inboxId, kind: 'block' }, 'Sender blocked')}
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
                onChange={e => onChangeReason(id, e.target.value)}
                placeholder="Reason to release (e.g. Verified safe by owner)"
                value={releaseReasons[id] ?? ''}
              />
              <Button
                disabled={busy || !msg.eventId || !inboxId}
                onClick={() =>
                  void runAction(
                    {
                      eventId: msg.eventId,
                      inboxId,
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
      })}
    </div>
  )
}

export function SettingsTabPanel({
  busy,
  copyText,
  inbox,
  links,
  onChangeTrustCode,
  onChangeTrustEmail,
  onResetTrust,
  runAction,
  trustCode,
  trustCodeSentTo,
  trustEmail
}: {
  busy: boolean
  copyText: (text: string, label: string) => void
  inbox: MailInboxView
  links: MailCalendarLinks | null
  onChangeTrustCode: (value: string) => void
  onChangeTrustEmail: (value: string) => void
  onResetTrust: () => void
  runAction: RunMailAction
  trustCode: string
  trustCodeSentTo: null | string
  trustEmail: string
}) {
  const calendarRows: Array<[string, string | undefined, string]> = [
    ['Google', links?.googleCalendarUrl, 'Google Calendar URL'],
    ['Webcal', links?.webcalUrl, 'Webcal URL'],
    ['ICS', links?.icsUrl, 'ICS URL']
  ]
  return (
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

      <div className="flex flex-col gap-3 rounded-xl border border-border bg-card p-4">
        <div className="text-sm font-semibold">Trusted personal senders</div>
        <p className="text-xs text-muted-foreground">
          Current: {inbox.trustedSenders?.length ? inbox.trustedSenders.join(', ') : '(none)'}
        </p>
        <div className="flex flex-wrap gap-2">
          <input
            className="min-w-56 flex-1 rounded-lg border border-input bg-background px-3 py-1.5 text-sm outline-none focus:ring-2 focus:ring-ring"
            disabled={busy}
            onChange={e => onChangeTrustEmail(e.target.value)}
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
              )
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
              onChange={e => onChangeTrustCode(e.target.value)}
              placeholder="123456"
              value={trustCode}
            />
            <Button
              disabled={busy || !trustCode.trim() || !inbox.inboxId}
              onClick={() =>
                void runAction(
                  { code: trustCode.trim(), email: trustCodeSentTo, inboxId: inbox.inboxId, kind: 'verify_trust_code' },
                  `${trustCodeSentTo} is now trusted`
                ).then(res => {
                  if (res && !res.error_message) {
                    onResetTrust()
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
                void runAction({ inboxId: inbox.inboxId, kind: 'subscribe_link' }, 'Loaded calendar subscribe links')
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
            {calendarRows.map(([prefix, url, label]) =>
              url ? (
                <div className="flex items-center justify-between gap-2 rounded-lg bg-muted/40 px-3 py-2" key={prefix}>
                  <span className="truncate font-mono">
                    {prefix}: {url}
                  </span>
                  <Button onClick={() => copyText(url, label)} size="sm" variant="ghost">
                    Copy
                  </Button>
                </div>
              ) : null
            )}
          </div>
        ) : null}
      </div>
    </div>
  )
}
