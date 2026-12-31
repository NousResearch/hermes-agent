import { Box, Text, useInput, useStdout } from '@hermes/ink'
import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useRef, useState } from 'react'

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
const COMPOSE_FIELDS = ['to', 'subject', 'body', 'sendAt'] as const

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
type ComposeField = (typeof COMPOSE_FIELDS)[number]
type RunActionFn = (action: Record<string, unknown>, successMsg?: string) => Promise<MailRpcResult | null>

type SubModal =
  | { kind: 'none' }
  | { draft: string; kind: 'claim' }
  | { body: string; field: ComposeField; kind: 'compose'; sendAt: string; subject: string; to: string }
  | { draft: string; eventId: string; kind: 'release' }
  | { draft: string; email: string; kind: 'trustCode' }
  | { draft: string; kind: 'trustEmail' }

const COMPOSE_LABELS: Record<ComposeField, string> = {
  body: 'Body',
  sendAt: 'Schedule UTC ISO (optional)',
  subject: 'Subject',
  to: 'To (comma-sep)'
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
  submitCompose: (state: Extract<SubModal, { kind: 'compose' }>) => void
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
    return (
      <Box flexDirection="column">
        <Text bold color={t.color.text}>
          Compose / Schedule Email
        </Text>
        {COMPOSE_FIELDS.map(field => {
          const active = modal.field === field
          return (
            <Box flexDirection="column" key={field} marginTop={1}>
              <Text color={active ? t.color.primary : t.color.muted}>{COMPOSE_LABELS[field]}:</Text>
              <Box borderColor={active ? t.color.primary : t.color.border} borderStyle="round" paddingX={1}>
                <TextInput
                  color={t.color.text}
                  columns={inputCols}
                  focus={active && activeFocus}
                  onChange={val => setModal({ ...modal, [field]: val })}
                  onSubmit={() => submitCompose(modal)}
                  placeholder={field === 'sendAt' ? '2026-12-31T18:00:00Z' : ''}
                  value={modal[field]}
                />
              </Box>
            </Box>
          )
        })}
        <Box marginTop={1}>
          <OverlayHint t={t}>Tab next field · Enter send/schedule · Esc back</OverlayHint>
        </Box>
      </Box>
    )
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

function MailTabBody({
  address,
  heldMessages,
  inbox,
  links,
  pendingDrafts,
  selectedIdx,
  t,
  tab
}: {
  address: string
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
                {(row.to ?? []).join(', ')} — {row.subject || '(no subject)'}
              </Text>
            )
          })
        )}
        <Box marginTop={1}>
          <OverlayHint t={t}>↑↓ select · a approve & send · d discard · 1-4 tabs · Esc close</OverlayHint>
        </Box>
      </Box>
    )
  }

  if (tab === 'held') {
    const win = windowItems(heldMessages, selectedIdx, VISIBLE)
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
                {row.from || '(unknown)'} — {row.subject || '(no subject)'}
              </Text>
            )
          })
        )}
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
        <OverlayHint t={t}>m toggle mode · t trust email (OTP) · l calendar links · R rotate link · Esc close</OverlayHint>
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
  heldMessages: HeldMessageRow[]
  inbox: MailInboxView
  input: string
  key: { downArrow?: boolean; upArrow?: boolean }
  pendingDrafts: PendingDraftRow[]
  runAction: RunActionFn
  selectedIdx: number
  setIdx: (fn: (i: number) => number) => void
  setModal: (next: SubModal) => void
  tab: Tab
  toggleOutboundMode: () => void
}

function handleOverviewKey(ctx: KeyContext): void {
  if (ctx.input === 'c') {
    ctx.setModal({ body: '', field: 'to', kind: 'compose', sendAt: '', subject: '', to: '' })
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
  if ((input === 'a' || input === 'd') && draft?.draftId && inbox.inboxId) {
    const kind = input === 'a' ? 'approve' : 'discard'
    if (kind === 'approve' && !draft.fingerprint) {
      return
    }
    const payload: Record<string, unknown> = { draftId: draft.draftId, inboxId: inbox.inboxId, kind }
    if (kind === 'approve') {
      payload.fingerprint = draft.fingerprint
    }
    void runAction(payload, kind === 'approve' ? 'Draft approved and sent.' : 'Draft discarded.')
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
    void runAction({ inboxId: inbox.inboxId, kind }, input === 'l' ? 'Loaded calendar subscribe links.' : 'Rotated calendar subscribe link.')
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
  const [modal, setModal] = useState<SubModal>({ kind: 'none' })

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

  const runAction = useCallback<RunActionFn>(
    async (action, successMsg) => {
      const capturedSeq = ++actionSeqRef.current
      setBusy(true)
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
          setError(res.error_message)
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
          setError(rpcErrorMessage(err))
        }
        return null
      } finally {
        if (actionSeqRef.current === capturedSeq) {
          setBusy(false)
        }
      }
    },
    [gw]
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

  const submitCompose = useCallback(
    (state: Extract<SubModal, { kind: 'compose' }>) => {
      if (!inbox?.inboxId) {
        return
      }
      const to = state.to.split(',').map(s => s.trim()).filter(Boolean)
      if (!to.length) {
        setError('Enter at least one recipient email address.')
        return
      }
      const sendAt = state.sendAt.trim()
      const payload: Record<string, unknown> = {
        inboxId: inbox.inboxId,
        kind: 'compose',
        mode: sendAt ? 'schedule' : 'send',
        subject: state.subject.trim(),
        text: state.body.trim(),
        to,
        ...(sendAt ? { sendAt } : {})
      }
      void runAction(payload, sendAt ? 'Scheduled draft created.' : 'Message sent.').then(res => {
        if (res && !res.error_message) {
          setModal({ kind: 'none' })
        }
      })
    },
    [inbox?.inboxId, runAction]
  )

  const toggleOutboundMode = useCallback(() => {
    if (!inbox?.inboxId) {
      return
    }
    const nextMode = inbox.outboundMode === 'draft_first' ? 'direct_send' : 'draft_first'
    void runAction(
      { inboxId: inbox.inboxId, kind: 'settings', outboundMode: nextMode, wakePolicy: inbox.wakePolicy ?? 'trusted_only' },
      `Outbound mode set to ${nextMode}.`
    )
  }, [inbox?.inboxId, inbox?.outboundMode, inbox?.wakePolicy, runAction])

  useInput(
    (input, key) => {
      if (promptOpen) {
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
        return
      }
      if (input === 'r') {
        void runAction({ kind: 'status' }, 'Refreshed.')
        return
      }
      dispatchTabKey({ heldMessages, inbox, input, key, pendingDrafts, runAction, selectedIdx, setIdx, setModal, tab, toggleOutboundMode })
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
