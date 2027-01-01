import { Box, Text, useInput, useStdout } from '@hermes/ink'
import { stripAnsi } from '@hermes/shared/ansi'
import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useRef, useState } from 'react'

import {
  $mailComposeDrafts,
  clearComposeDraft,
  COMPOSE_FIELDS,
  composeDraftFor,
  type ComposeField,
  setComposeField,
  submitComposeDraft
} from '../app/mailComposeStore.js'
import { $overlayState, hasPromptOpen } from '../app/overlayStore.js'
import type { GatewayClient } from '../gatewayClient.js'
import { rpcErrorMessage } from '../lib/rpc.js'
import type { Theme } from '../theme.js'

import { OverlayHint, windowItems } from './overlayControls.js'
import { chipRowProps, clampOverlayWidth } from './overlayPrimitives.js'
import { TextInput } from './textInput.js'

const MIN_WIDTH = 52
const MAX_WIDTH = 96
const VISIBLE = 8
const TAB_KEYS: Record<string, Tab> = { '1': 'overview', '2': 'approvals', '3': 'held', '4': 'settings' }
const READ_KINDS = new Set(['status', 'subscribe_link'])
// Set on every process a Hermes turn starts (agent/turn_lineage.py). A shared gateway cannot see this
// client's environment, so a TUI the agent opened in a PTY has to refuse here.
const TURN_MARKERS = ['HERMES_TURN_LINEAGE', 'HERMES_DELEGATED_CHILD_CONTEXT', 'HERMES_KANBAN_TASK']
const AGENT_REFUSAL =
  'Only a person can do this in Hermes Mail, and this session was started by a Hermes agent. Open Mail in your own terminal or in Hermes Desktop.'

interface PendingDraftRow {
  draftId?: string
  fingerprint?: string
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

interface MailInboxView {
  address?: string
  drafts?: PendingDraftRow[]
  held?: HeldMessageRow[]
  inboxId?: string
  outboundMode?: 'direct_send' | 'draft_first'
  trustedSenders?: string[]
  wakePolicy?: 'autonomous' | 'trusted_only'
}

interface MailView {
  defaultDomain?: string
  inboxes?: MailInboxView[]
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
  view?: MailView | null
}

type Tab = 'approvals' | 'held' | 'overview' | 'settings'
type RunActionFn = (action: Record<string, unknown>, successMsg?: string) => Promise<MailRpcResult | null>

type SubModal =
  | { kind: 'none' }
  | { draft: string; kind: 'claim' }
  | { field: ComposeField; kind: 'compose' }
  | { draft: string; eventId: string; kind: 'release' }
  | { draft: string; email: string; kind: 'trustCode' }
  | { draft: string; kind: 'trustEmail' }

/** The exact draft version the user is being asked about; only this one may be sent by `y`. */
interface ApprovalConfirm {
  draftId: string
  fingerprint: string
  to: string
}

const COMPOSE_LABELS: Record<ComposeField, string> = {
  body: 'Body',
  sendAt: 'Schedule UTC ISO (optional)',
  subject: 'Subject',
  to: 'To (comma-sep)'
}

// Mail text is written by strangers and agents: an escape sequence in it must not restyle or hide the row.
const plain = (value: string | undefined, fallback: string) => stripAnsi(value ?? '').trim() || fallback
const recipients = (row: PendingDraftRow) => plain((row.to ?? []).join(', '), '(no recipients)')

function ComposeForm({
  active,
  focus,
  inboxId,
  inputCols,
  submitCompose,
  t
}: {
  active: ComposeField
  focus: boolean
  inboxId: string
  inputCols: number
  submitCompose: () => void
  t: Theme
}) {
  useStore($mailComposeDrafts)
  const draft = composeDraftFor(inboxId)

  return (
    <Box flexDirection="column">
      <Text bold color={t.color.text}>
        Compose / Schedule Email
      </Text>
      {COMPOSE_FIELDS.map(field => (
        <Box flexDirection="column" key={field} marginTop={1}>
          <Text color={active === field ? t.color.primary : t.color.muted}>{COMPOSE_LABELS[field]}:</Text>
          <Box borderColor={active === field ? t.color.primary : t.color.border} borderStyle="round" paddingX={1}>
            <TextInput
              color={t.color.text}
              columns={inputCols}
              focus={active === field && focus}
              onChange={value => setComposeField(inboxId, field, value)}
              onSubmit={value => {
                setComposeField(inboxId, field, value)
                submitCompose()
              }}
              placeholder={field === 'sendAt' ? '2026-12-31T18:00:00Z' : ''}
              value={draft[field]}
            />
          </Box>
        </Box>
      ))}
      <Box marginTop={1}>
        <OverlayHint t={t}>Tab next field · Enter send/schedule · Esc back (keeps draft) · Ctrl+X clear</OverlayHint>
      </Box>
    </Box>
  )
}

/** Everything known about the selected message, wrapped and never cut. */
const DETAIL_LINES = 6

function wrapDetailLines(text: string, width: number): string[] {
  const maxCols = Math.max(24, width)
  const out: string[] = []
  for (const para of text.split(/\r?\n/)) {
    if (!para) {
      out.push('')
      continue
    }
    let rest = para
    while (rest.length > maxCols) {
      const cut = rest.lastIndexOf(' ', maxCols)
      const splitAt = cut > 0 ? cut : maxCols
      out.push(rest.slice(0, splitAt).trimEnd())
      rest = rest.slice(splitAt).trimStart()
    }
    out.push(rest)
  }
  return out
}

function MessageDetail({
  cols,
  detailOffset,
  party,
  partyLabel,
  preview,
  subject,
  t
}: {
  cols: number
  detailOffset: number
  party: string
  partyLabel: string
  preview: string | undefined
  subject: string | undefined
  t: Theme
}) {
  const allLines = [
    ...wrapDetailLines(`${partyLabel}: ${party}`, cols),
    ...wrapDetailLines(`Subject: ${plain(subject, '(no subject)')}`, cols),
    ...wrapDetailLines(plain(preview, '(no preview)'), cols)
  ]
  const maxStart = Math.max(0, allLines.length - DETAIL_LINES)
  const start = Math.min(Math.max(0, detailOffset), maxStart)
  const visible = allLines.slice(start, start + DETAIL_LINES)
  return (
    <Box flexDirection="column" marginTop={1}>
      {visible.map((line, i) => (
        <Text color={t.color.text} key={start + i}>
          {line || ' '}
        </Text>
      ))}
      {allLines.length > DETAIL_LINES ? (
        <Text color={t.color.muted}>
          Lines {start + 1}–{start + visible.length} of {allLines.length} · [ / ] scroll
        </Text>
      ) : null}
    </Box>
  )
}

function MailModalBody({
  busy,
  domainSuffix,
  inboxId,
  inputCols,
  modal,
  promptOpen,
  runAction,
  setModal,
  submitClaim,
  submitCompose,
  t
}: {
  busy: boolean
  domainSuffix: string
  inboxId: string | undefined
  inputCols: number
  modal: Exclude<SubModal, { kind: 'none' }>
  promptOpen: boolean
  runAction: RunActionFn
  setModal: (next: SubModal) => void
  submitClaim: (handle: string) => void
  submitCompose: () => void
  t: Theme
}) {
  const activeFocus = !busy && !promptOpen

  if (modal.kind === 'claim') {
    return (
      <Box flexDirection="column">
        <Text color={t.color.text}>
          Choose a permanent email handle for Hermes. Once claimed it cannot be renamed or deleted.
        </Text>
        <Box borderColor={t.color.primary} borderStyle="round" marginTop={1} paddingX={1}>
          <TextInput
            color={t.color.text}
            columns={Math.max(16, inputCols - domainSuffix.length)}
            focus={activeFocus}
            onChange={draft => setModal({ draft, kind: 'claim' })}
            onSubmit={submitClaim}
            placeholder="alex-agent"
            value={modal.draft}
          />
          {domainSuffix ? <Text color={t.color.muted}>{domainSuffix}</Text> : null}
        </Box>
        <Box marginTop={1}>
          <OverlayHint t={t}>Enter claim permanent address · Esc cancel</OverlayHint>
        </Box>
      </Box>
    )
  }

  if (modal.kind === 'compose') {
    return inboxId ? (
      <ComposeForm
        active={modal.field}
        focus={activeFocus}
        inboxId={inboxId}
        inputCols={inputCols}
        submitCompose={submitCompose}
        t={t}
      />
    ) : null
  }

  if (modal.kind === 'release') {
    return (
      <Box flexDirection="column">
        <Text bold color={t.color.text}>
          Release held message — reason:
        </Text>
        <Box borderColor={t.color.primary} borderStyle="round" marginTop={1} paddingX={1}>
          <TextInput
            color={t.color.text}
            columns={inputCols}
            focus={activeFocus}
            onChange={draft => setModal({ ...modal, draft })}
            onSubmit={reason => {
              if (!inboxId) {
                return
              }
              void runAction(
                { eventId: modal.eventId, inboxId, kind: 'release', reason: reason.trim() || 'Verified safe' },
                'Message released.'
              ).then(res => {
                if (res && !res.error_message) {
                  setModal({ kind: 'none' })
                }
              })
            }}
            value={modal.draft}
          />
        </Box>
        <Box marginTop={1}>
          <OverlayHint t={t}>Enter release · Esc cancel</OverlayHint>
        </Box>
      </Box>
    )
  }

  if (modal.kind === 'trustEmail') {
    return (
      <Box flexDirection="column">
        <Text bold color={t.color.text}>
          Trust a personal email address (sends a 6-digit code):
        </Text>
        <Box borderColor={t.color.primary} borderStyle="round" marginTop={1} paddingX={1}>
          <TextInput
            color={t.color.text}
            columns={inputCols}
            focus={activeFocus}
            onChange={draft => setModal({ draft, kind: 'trustEmail' })}
            onSubmit={email => {
              const clean = email.trim()
              if (!clean || !inboxId) {
                return
              }
              void runAction({ email: clean, inboxId, kind: 'request_trust_code' }, `Code sent to ${clean}.`).then(
                res => {
                  if (res && !res.error_message) {
                    setModal({ draft: '', email: clean, kind: 'trustCode' })
                  }
                }
              )
            }}
            placeholder="you@example.com"
            value={modal.draft}
          />
        </Box>
        <Box marginTop={1}>
          <OverlayHint t={t}>Enter send verification code · Esc cancel</OverlayHint>
        </Box>
      </Box>
    )
  }

  return (
    <Box flexDirection="column">
      <Text bold color={t.color.text}>
        Enter the 6-digit code sent to {modal.email}:
      </Text>
      <Box borderColor={t.color.primary} borderStyle="round" marginTop={1} paddingX={1}>
        <TextInput
          color={t.color.text}
          columns={inputCols}
          focus={activeFocus}
          onChange={draft => setModal({ ...modal, draft })}
          onSubmit={code => {
            if (!code.trim() || !inboxId) {
              return
            }
            void runAction(
              { code: code.trim(), email: modal.email, inboxId, kind: 'verify_trust_code' },
              `${modal.email} is now trusted.`
            ).then(res => {
              if (res && !res.error_message) {
                setModal({ kind: 'none' })
              }
            })
          }}
          placeholder="123456"
          value={modal.draft}
        />
      </Box>
      <Box marginTop={1}>
        <OverlayHint t={t}>Enter verify · Esc cancel</OverlayHint>
      </Box>
    </Box>
  )
}

function detailScrollDelta(tab: Tab, input: string): number {
  if (tab !== 'approvals' && tab !== 'held') {
    return 0
  }
  return input === ']' ? DETAIL_LINES - 1 : input === '[' ? -(DETAIL_LINES - 1) : 0
}

function MailTabBody({
  address,
  cols,
  confirm,
  detailOffset,
  heldMessages,
  inbox,
  links,
  pendingDrafts,
  selectedIdx,
  t,
  tab
}: {
  address: string
  cols: number
  confirm: ApprovalConfirm | null
  detailOffset: number
  heldMessages: HeldMessageRow[]
  inbox: MailInboxView
  links: MailCalendarLinks | null
  pendingDrafts: PendingDraftRow[]
  selectedIdx: number
  t: Theme
  tab: Tab
}) {
  if (tab === 'overview') {
    const trusted = inbox.trustedSenders?.length ? inbox.trustedSenders.join(', ') : '(none)'
    return (
      <Box flexDirection="column">
        <Text color={t.color.text}>Address: {address}</Text>
        <Text color={t.color.text}>
          Outbound mode: {inbox.outboundMode === 'draft_first' ? 'Draft-first (human approval)' : 'Direct send'}
        </Text>
        <Text color={t.color.text}>Wake on inbound: {inbox.wakePolicy || 'trusted_only'}</Text>
        <Text color={t.color.text}>Trusted senders: {trusted}</Text>
        <Box marginTop={1}>
          <OverlayHint t={t}>c compose/schedule · m toggle send mode · 1-4 tabs · r refresh · Esc close</OverlayHint>
        </Box>
      </Box>
    )
  }

  if (tab === 'approvals') {
    const win = windowItems(pendingDrafts, selectedIdx, VISIBLE)
    const selected = pendingDrafts[selectedIdx]
    return (
      <Box flexDirection="column">
        {pendingDrafts.length === 0 ? (
          <Text color={t.color.muted}>No drafts awaiting approval.</Text>
        ) : (
          win.items.map((row, i) => {
            const active = win.offset + i === selectedIdx
            return (
              <Text color={t.color.text} {...chipRowProps(t, active)} key={row.draftId ?? i} wrap="truncate-end">
                {active ? '▸ ' : '  '}
                {recipients(row)} — {plain(row.subject, '(no subject)')}
              </Text>
            )
          })
        )}
        {selected ? (
          <MessageDetail
            cols={cols}
            detailOffset={detailOffset}
            party={recipients(selected)}
            partyLabel="To"
            preview={selected.preview}
            subject={selected.subject}
            t={t}
          />
        ) : null}
        <Box marginTop={1}>
          {confirm ? (
            <Text bold color={t.color.warn} wrap="wrap">
              Press [y] to confirm sending this draft to {confirm.to}, or any other key to cancel
            </Text>
          ) : (
            <OverlayHint t={t}>↑↓ select · a approve & send · d discard · 1-4 tabs · Esc close</OverlayHint>
          )}
        </Box>
      </Box>
    )
  }

  if (tab === 'held') {
    const win = windowItems(heldMessages, selectedIdx, VISIBLE)
    const selected = heldMessages[selectedIdx]
    return (
      <Box flexDirection="column">
        {heldMessages.length === 0 ? (
          <Text color={t.color.muted}>No held mail.</Text>
        ) : (
          win.items.map((row, i) => {
            const active = win.offset + i === selectedIdx
            return (
              <Text color={t.color.text} {...chipRowProps(t, active)} key={row.eventId ?? i} wrap="truncate-end">
                {active ? '▸ ' : '  '}
                {plain(row.from, '(unknown)')} — {plain(row.subject, '(no subject)')}
              </Text>
            )
          })
        )}
        {selected ? (
          <MessageDetail
            cols={cols}
            detailOffset={detailOffset}
            party={plain(selected.from, '(unknown)')}
            partyLabel="From"
            preview={selected.preview}
            subject={selected.subject}
            t={t}
          />
        ) : null}
        <Box marginTop={1}>
          <OverlayHint t={t}>↑↓ select · x release · b block · 1-4 tabs · Esc close</OverlayHint>
        </Box>
      </Box>
    )
  }

  const trusted = inbox.trustedSenders?.length ? inbox.trustedSenders.join(', ') : '(none)'
  return (
    <Box flexDirection="column">
      <Text color={t.color.text}>Outbound mode: {inbox.outboundMode || 'draft_first'} (press m to toggle)</Text>
      <Text color={t.color.text}>Trusted senders: {trusted} (press t to add)</Text>
      {links ? (
        <Box flexDirection="column" marginTop={1}>
          <Text color={t.color.primary}>Calendar subscribe links (keep private):</Text>
          <Text color={t.color.text}>Google: {links.googleCalendarUrl || '-'}</Text>
          <Text color={t.color.text}>Webcal: {links.webcalUrl || '-'}</Text>
          <Text color={t.color.text}>ICS: {links.icsUrl || '-'}</Text>
        </Box>
      ) : (
        <Text color={t.color.muted}>Press l to load calendar subscribe links (R to rotate).</Text>
      )}
      <Box marginTop={1}>
        <OverlayHint t={t}>
          m toggle mode · t trust email (OTP) · l calendar links · R rotate link · Esc close
        </OverlayHint>
      </Box>
    </Box>
  )
}

function stepIndex(current: number, length: number, delta: number): number {
  if (length <= 0) {
    return 0
  }
  const clamped = Math.min(current, length - 1)
  return (clamped + delta + length) % length
}

interface KeyContext {
  fail: (message: string) => void
  heldMessages: HeldMessageRow[]
  inbox: MailInboxView
  input: string
  key: { downArrow?: boolean; upArrow?: boolean }
  pendingDrafts: PendingDraftRow[]
  runAction: RunActionFn
  selectedIdx: number
  setConfirm: (next: ApprovalConfirm) => void
  setIdx: (fn: (i: number) => number) => void
  setModal: (next: SubModal) => void
  tab: Tab
  toggleOutboundMode: () => void
}

function handleOverviewKey(ctx: KeyContext): void {
  if (ctx.input === 'c') {
    ctx.setModal({ field: 'to', kind: 'compose' })
  } else if (ctx.input === 'm') {
    ctx.toggleOutboundMode()
  }
}

function handleApprovalsKey(ctx: KeyContext): void {
  const { inbox, input, key, pendingDrafts, runAction, selectedIdx, setIdx } = ctx
  if (key.downArrow || input === 'j') {
    setIdx(i => stepIndex(i, pendingDrafts.length, 1))
    return
  }
  if (key.upArrow || input === 'k') {
    setIdx(i => stepIndex(i, pendingDrafts.length, -1))
    return
  }
  const draft = pendingDrafts[selectedIdx]
  if (!draft?.draftId || !inbox.inboxId) {
    return
  }
  if (input === 'd') {
    void runAction({ draftId: draft.draftId, inboxId: inbox.inboxId, kind: 'discard' }, 'Draft discarded.')
  } else if (input === 'a' && draft.fingerprint) {
    ctx.setConfirm({ draftId: draft.draftId, fingerprint: draft.fingerprint, to: recipients(draft) })
  } else if (input === 'a') {
    ctx.fail('Press r to load the latest version of this draft before approving it.')
  }
}

function handleHeldKey(ctx: KeyContext): void {
  const { heldMessages, inbox, input, key, runAction, selectedIdx, setIdx, setModal } = ctx
  if (key.downArrow || input === 'j') {
    setIdx(i => stepIndex(i, heldMessages.length, 1))
    return
  }
  if (key.upArrow || input === 'k') {
    setIdx(i => stepIndex(i, heldMessages.length, -1))
    return
  }
  const eventId = heldMessages[selectedIdx]?.eventId
  if (input === 'x' && eventId) {
    setModal({ draft: 'Verified safe by owner', eventId, kind: 'release' })
  } else if (input === 'b' && eventId && inbox.inboxId) {
    void runAction({ eventId, inboxId: inbox.inboxId, kind: 'block' }, 'Sender blocked.')
  }
}

function handleSettingsKey(ctx: KeyContext): void {
  const { inbox, input, runAction, setModal, toggleOutboundMode } = ctx
  if (!inbox.inboxId) {
    return
  }
  if (input === 'm') {
    toggleOutboundMode()
  } else if (input === 't') {
    setModal({ draft: '', kind: 'trustEmail' })
  } else if (input === 'l' || input === 'R') {
    const kind = input === 'l' ? 'subscribe_link' : 'rotate_subscribe_link'
    void runAction(
      { inboxId: inbox.inboxId, kind },
      input === 'l' ? 'Loaded calendar subscribe links.' : 'Rotated calendar subscribe link.'
    )
  }
}

const TAB_KEY_HANDLERS: Record<Tab, (ctx: KeyContext) => void> = {
  approvals: handleApprovalsKey,
  held: handleHeldKey,
  overview: handleOverviewKey,
  settings: handleSettingsKey
}

function dispatchTabKey(ctx: KeyContext): void {
  TAB_KEY_HANDLERS[ctx.tab](ctx)
}

export function MailOverlay({
  gw,
  maxWidth,
  onClose,
  t
}: {
  gw: GatewayClient
  maxWidth?: number
  onClose: () => void
  t: Theme
}) {
  const promptOpen = hasPromptOpen(useStore($overlayState))
  const { stdout } = useStdout()
  const width = clampOverlayWidth(Math.max(MIN_WIDTH, Math.min(MAX_WIDTH, (stdout?.columns ?? 80) - 6)), maxWidth)
  const inputCols = Math.max(20, width - 8)

  const actionSeqRef = useRef(0)
  const [busy, setBusy] = useState(true)
  const [error, setError] = useState<null | string>(null)
  const [notice, setNotice] = useState<null | string>(null)
  const [view, setView] = useState<MailView | null>(null)
  const [links, setLinks] = useState<MailCalendarLinks | null>(null)
  const [tab, setTab] = useState<Tab>('overview')
  const [idx, setIdx] = useState(0)
  const [detailOffset, setDetailOffset] = useState(0)
  const [modal, setModal] = useState<SubModal>({ kind: 'none' })
  const [confirm, setConfirm] = useState<ApprovalConfirm | null>(null)

  const inbox = view?.inboxes?.[0] ?? null
  const pendingDrafts = inbox?.drafts ?? []
  const heldMessages = inbox?.held ?? []
  const activeCount = tab === 'approvals' ? pendingDrafts.length : tab === 'held' ? heldMessages.length : 0
  const selectedIdx = activeCount === 0 ? 0 : Math.min(idx, activeCount - 1)

  useEffect(() => {
    if (idx !== selectedIdx) {
      setIdx(selectedIdx)
    }
  }, [idx, selectedIdx])

  useEffect(() => {
    setDetailOffset(0)
  }, [selectedIdx, tab])

  // An old success line must never stand beside, or come back after, a newer action or failure.
  const fail = useCallback((message: string) => {
    setNotice(null)
    setError(message)
  }, [])

  const runAction = useCallback<RunActionFn>(
    async (action, successMsg) => {
      if (!READ_KINDS.has(String(action.kind)) && TURN_MARKERS.some(name => name in process.env)) {
        fail(AGENT_REFUSAL)
        return null
      }
      const capturedSeq = ++actionSeqRef.current
      setBusy(true)
      if (action.kind === 'rotate_subscribe_link') {
        setLinks(null)
      }
      setNotice(null)
      setError(null)
      try {
        const res = await gw.request<MailRpcResult>(
          action.kind === 'status' ? 'hermes_mail.status' : 'hermes_mail.control',
          action.kind === 'status' ? {} : { action }
        )
        if (actionSeqRef.current !== capturedSeq) {
          return null
        }
        if (res.error_message) {
          fail(res.error_message)
          if (res.error_code === 'timeout' && action.kind !== 'status') {
            try {
              const refreshed = await gw.request<MailRpcResult>('hermes_mail.status', {})
              if (actionSeqRef.current === capturedSeq && refreshed.view) {
                setView(refreshed.view)
              }
            } catch {
              // Ignore recovery failure — original timeout message is already shown.
            }
          }
          return res
        }
        if (res.view) {
          setView(res.view)
        }
        if (res.links) {
          setLinks(res.links)
        }
        if (successMsg) {
          setNotice(successMsg)
        }
        return res
      } catch (err: unknown) {
        if (actionSeqRef.current === capturedSeq) {
          fail(rpcErrorMessage(err))
        }
        return null
      } finally {
        if (actionSeqRef.current === capturedSeq) {
          setBusy(false)
        }
      }
    },
    [fail, gw]
  )

  useEffect(() => {
    void runAction({ kind: 'status' }).then(res => {
      if (res && !res.error_message && !res.view?.inboxes?.length) {
        setModal({ draft: '', kind: 'claim' })
      }
    })
  }, [runAction])

  const submitClaim = useCallback(
    (handleRaw: string) => {
      const handle = handleRaw.trim().toLowerCase()
      if (!handle) {
        return
      }
      const suffix = view?.defaultDomain ? `@${view.defaultDomain}` : ''
      void runAction({ kind: 'claim', username: handle }, `Claimed ${handle}${suffix}.`).then(res => {
        if (res && !res.error_message && res.view?.inboxes?.length) {
          setModal({ kind: 'none' })
          setTab('overview')
        }
      })
    },
    [runAction, view?.defaultDomain]
  )

  const submitCompose = useCallback(() => {
    const inboxId = inbox?.inboxId
    if (!inboxId) {
      return
    }
    // Read at submit time: a fast Enter can arrive before the last keystrokes have rendered.
    const to = composeDraftFor(inboxId)
      .to.split(',')
      .map(s => s.trim())
      .filter(Boolean)
    if (!to.length) {
      fail('Enter at least one recipient email address.')
      return
    }
    const submitted = submitComposeDraft(inboxId)
    const sendAt = submitted.sendAt.trim()
    const payload: Record<string, unknown> = {
      idempotencyKey: submitted.idempotencyKey,
      inboxId,
      kind: 'compose',
      mode: sendAt ? 'schedule' : 'send',
      subject: submitted.subject.trim(),
      text: submitted.body.trim(),
      to,
      ...(sendAt ? { sendAt } : {})
    }
    void runAction(payload, sendAt ? 'Scheduled draft created.' : 'Message sent.').then(res => {
      if (res && !res.error_message) {
        clearComposeDraft(inboxId, submitted)
        setModal({ kind: 'none' })
      }
    })
  }, [fail, inbox?.inboxId, runAction])

  const answerConfirm = (pending: ApprovalConfirm, input: string) => {
    setConfirm(null)
    const listed = pendingDrafts.some(d => d.draftId === pending.draftId && d.fingerprint === pending.fingerprint)
    if (input === 'y' && listed && inbox?.inboxId) {
      const { draftId, fingerprint } = pending
      void runAction({ draftId, fingerprint, inboxId: inbox.inboxId, kind: 'approve' }, 'Draft approved and sent.')
    }
  }

  const toggleOutboundMode = useCallback(() => {
    if (!inbox?.inboxId) {
      return
    }
    const nextMode = inbox.outboundMode === 'draft_first' ? 'direct_send' : 'draft_first'
    void runAction(
      {
        inboxId: inbox.inboxId,
        kind: 'settings',
        outboundMode: nextMode,
        wakePolicy: inbox.wakePolicy ?? 'trusted_only'
      },
      `Outbound mode set to ${nextMode}.`
    )
  }, [inbox?.inboxId, inbox?.outboundMode, inbox?.wakePolicy, runAction])

  useInput(
    (input, key) => {
      if (promptOpen) {
        return
      }
      if (confirm) {
        answerConfirm(confirm, input)
        return
      }
      if (key.escape) {
        if (modal.kind !== 'none' && inbox) {
          setModal({ kind: 'none' })
          setError(null)
          return
        }
        onClose()
        return
      }
      if (busy) {
        return
      }
      if (modal.kind === 'compose') {
        if (key.tab) {
          const next = COMPOSE_FIELDS[(COMPOSE_FIELDS.indexOf(modal.field) + 1) % COMPOSE_FIELDS.length]!
          setModal({ ...modal, field: next })
        } else if (key.ctrl && input === 'x' && inbox?.inboxId) {
          clearComposeDraft(inbox.inboxId)
        }
        return
      }
      if (modal.kind !== 'none') {
        return
      }
      if (input === 'q') {
        onClose()
        return
      }
      if (!inbox) {
        if (key.return || input === 'c') {
          setModal({ draft: '', kind: 'claim' })
        }
        return
      }
      const nextTab = TAB_KEYS[input]
      if (nextTab) {
        setTab(nextTab)
        setIdx(0)
        setDetailOffset(0)
        return
      }
      const scrollDelta = detailScrollDelta(tab, input)
      if (scrollDelta !== 0) {
        setDetailOffset(prev => Math.max(0, prev + scrollDelta))
        return
      }
      if (input === 'r') {
        void runAction({ kind: 'status' }, 'Refreshed.')
        return
      }
      dispatchTabKey({
        fail,
        heldMessages,
        inbox,
        input,
        key,
        pendingDrafts,
        runAction,
        selectedIdx,
        setConfirm,
        setIdx,
        setModal,
        tab,
        toggleOutboundMode
      })
    },
    { isActive: !promptOpen }
  )

  const domainSuffix = view?.defaultDomain ? `@${view.defaultDomain}` : ''
  const address = inbox?.address || inbox?.inboxId || ''

  return (
    <Box flexDirection="column" paddingX={1} paddingY={1} width={width}>
      <Box justifyContent="space-between" marginBottom={1}>
        <Text bold color={t.color.primary}>
          Hermes Mail {address ? `· ${address}` : '· Setup'}
        </Text>
        <Text color={t.color.muted}>{busy ? 'Loading…' : 'Esc close'}</Text>
      </Box>

      {error ? (
        <Box marginBottom={1}>
          <Text color={t.color.error}>✕ {error}</Text>
        </Box>
      ) : null}
      {notice && !error ? (
        <Box marginBottom={1}>
          <Text color={t.color.ok}>✓ {notice}</Text>
        </Box>
      ) : null}

      {modal.kind !== 'none' ? (
        <MailModalBody
          busy={busy}
          domainSuffix={domainSuffix}
          inboxId={inbox?.inboxId}
          inputCols={inputCols}
          modal={modal}
          promptOpen={promptOpen}
          runAction={runAction}
          setModal={setModal}
          submitClaim={submitClaim}
          submitCompose={submitCompose}
          t={t}
        />
      ) : !inbox ? (
        <Box flexDirection="column">
          <Text color={t.color.muted}>No Hermes Mail address claimed yet.</Text>
          <Box marginTop={1}>
            <OverlayHint t={t}>Enter/c claim permanent address · Esc close</OverlayHint>
          </Box>
        </Box>
      ) : (
        <Box flexDirection="column">
          <Box gap={2} marginBottom={1}>
            {(
              [
                ['1', 'overview', 'Overview'],
                ['2', 'approvals', `Approvals (${pendingDrafts.length})`],
                ['3', 'held', `Held (${heldMessages.length})`],
                ['4', 'settings', 'Settings & Calendar']
              ] as const
            ).map(([keyNum, id, label]) => (
              <Text bold={tab === id} color={tab === id ? t.color.primary : t.color.muted} key={id}>
                [{keyNum}] {label}
              </Text>
            ))}
          </Box>
          <MailTabBody
            address={address}
            cols={Math.max(24, width - 4)}
            confirm={confirm}
            detailOffset={detailOffset}
            heldMessages={heldMessages}
            inbox={inbox}
            links={links}
            pendingDrafts={pendingDrafts}
            selectedIdx={selectedIdx}
            t={t}
            tab={tab}
          />
        </Box>
      )}
    </Box>
  )
}
