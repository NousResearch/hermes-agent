import { Box, Text, useInput, useStdout } from '@hermes/ink'
import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useState } from 'react'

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

interface PendingDraftRow {
  draftId?: string
  preview?: string
  subject?: string
  to?: string[]
}

interface HeldMessageRow {
  from?: string
  kind?: string
  messageId?: string
  reason?: string
  subject?: string
}

interface MailInboxView {
  address?: string
  heldMessages?: HeldMessageRow[]
  inboxId?: string
  pendingDrafts?: PendingDraftRow[]
  sendMode?: string
  trustedSenders?: string[]
  wakeMode?: string
}

interface MailView {
  defaultDomain?: string
  inboxes?: MailInboxView[]
  sendingPaused?: boolean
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

type SubModal =
  | { kind: 'none' }
  | { draft: string; kind: 'claim' }
  | {
      body: string
      field: 'body' | 'sendAt' | 'subject' | 'to'
      kind: 'compose'
      sendAt: string
      subject: string
      to: string
    }
  | { draft: string; kind: 'release'; messageId: string }
  | { draft: string; email: string; kind: 'trustCode' }
  | { draft: string; kind: 'trustEmail' }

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

  const [busy, setBusy] = useState(true)
  const [error, setError] = useState<null | string>(null)
  const [notice, setNotice] = useState<null | string>(null)
  const [view, setView] = useState<MailView | null>(null)
  const [links, setLinks] = useState<MailCalendarLinks | null>(null)
  const [tab, setTab] = useState<Tab>('overview')
  const [idx, setIdx] = useState(0)
  const [modal, setModal] = useState<SubModal>({ kind: 'none' })

  const inbox = view?.inboxes?.[0] ?? null
  const pendingDrafts = inbox?.pendingDrafts ?? []
  const heldMessages = inbox?.heldMessages ?? []

  const runAction = useCallback(
    async (action: Record<string, unknown>, successMsg?: string): Promise<MailRpcResult | null> => {
      setBusy(true)
      setError(null)
      try {
        const res = await gw.request<MailRpcResult>(
          action.kind === 'status' ? 'hermes_mail.status' : 'hermes_mail.control',
          action.kind === 'status' ? {} : { action }
        )
        if (res.error_message) {
          setError(res.error_message)
        } else {
          if (res.view) {
            setView(res.view)
          }
          if (res.links) {
            setLinks(res.links)
          }
          if (successMsg) {
            setNotice(successMsg)
          }
        }
        return res
      } catch (err: unknown) {
        setError(rpcErrorMessage(err))
        return null
      } finally {
        setBusy(false)
      }
    },
    [gw]
  )

  useEffect(() => {
    void runAction({ kind: 'status' }).then(res => {
      if (res && !res.error_message && (!res.view?.inboxes || res.view.inboxes.length === 0)) {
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
      const to = state.to
        .split(',')
        .map(s => s.trim())
        .filter(Boolean)
      if (!to.length) {
        setError('Enter at least one recipient email address.')
        return
      }
      const payload: Record<string, unknown> = {
        inboxId: inbox.inboxId,
        kind: 'compose_send',
        subject: state.subject.trim(),
        text: state.body.trim(),
        to
      }
      if (state.sendAt.trim()) {
        payload.sendAt = state.sendAt.trim()
      }
      void runAction(payload, state.sendAt.trim() ? 'Scheduled draft created.' : 'Message sent.').then(res => {
        if (res && !res.error_message) {
          setModal({ kind: 'none' })
        }
      })
    },
    [inbox?.inboxId, runAction]
  )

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
          const order: Array<Extract<SubModal, { kind: 'compose' }>['field']> = ['to', 'subject', 'body', 'sendAt']
          const next = order[(order.indexOf(modal.field) + 1) % order.length]!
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

      if (input === '1') {
        setTab('overview')
        setIdx(0)
        return
      }
      if (input === '2') {
        setTab('approvals')
        setIdx(0)
        return
      }
      if (input === '3') {
        setTab('held')
        setIdx(0)
        return
      }
      if (input === '4') {
        setTab('settings')
        setIdx(0)
        return
      }
      if (input === 'r') {
        void runAction({ kind: 'status' }, 'Refreshed.')
        return
      }

      if (tab === 'overview') {
        if (input === 'c') {
          setModal({ body: '', field: 'to', kind: 'compose', sendAt: '', subject: '', to: '' })
        } else if (input === 'm' && inbox.inboxId) {
          const nextMode = inbox.sendMode === 'draft_first' ? 'auto' : 'draft_first'
          void runAction(
            { inboxId: inbox.inboxId, kind: 'settings', sendMode: nextMode },
            `Outbound mode set to ${nextMode}.`
          )
        }
        return
      }

      if (tab === 'approvals') {
        if ((key.downArrow || input === 'j') && pendingDrafts.length) {
          setIdx(i => (i + 1) % pendingDrafts.length)
        } else if ((key.upArrow || input === 'k') && pendingDrafts.length) {
          setIdx(i => (i - 1 + pendingDrafts.length) % pendingDrafts.length)
        } else if (input === 'a' && pendingDrafts[idx]?.draftId && inbox.inboxId) {
          void runAction(
            { draftId: pendingDrafts[idx]!.draftId, inboxId: inbox.inboxId, kind: 'approve' },
            'Draft approved and sent.'
          )
        } else if (input === 'd' && pendingDrafts[idx]?.draftId && inbox.inboxId) {
          void runAction(
            { draftId: pendingDrafts[idx]!.draftId, inboxId: inbox.inboxId, kind: 'discard' },
            'Draft discarded.'
          )
        }
        return
      }

      if (tab === 'held') {
        if ((key.downArrow || input === 'j') && heldMessages.length) {
          setIdx(i => (i + 1) % heldMessages.length)
        } else if ((key.upArrow || input === 'k') && heldMessages.length) {
          setIdx(i => (i - 1 + heldMessages.length) % heldMessages.length)
        } else if (input === 'x' && heldMessages[idx]?.messageId) {
          setModal({ draft: 'Verified safe by owner', kind: 'release', messageId: heldMessages[idx]!.messageId! })
        } else if (input === 'b' && heldMessages[idx]?.messageId && inbox.inboxId) {
          void runAction(
            { inboxId: inbox.inboxId, kind: 'block', messageId: heldMessages[idx]!.messageId },
            'Sender blocked.'
          )
        }
        return
      }

      if (tab === 'settings' && inbox.inboxId) {
        if (input === 'm') {
          const nextMode = inbox.sendMode === 'draft_first' ? 'auto' : 'draft_first'
          void runAction(
            { inboxId: inbox.inboxId, kind: 'settings', sendMode: nextMode },
            `Outbound mode set to ${nextMode}.`
          )
        } else if (input === 't') {
          setModal({ draft: '', kind: 'trustEmail' })
        } else if (input === 'l') {
          void runAction({ inboxId: inbox.inboxId, kind: 'subscribe_link' }, 'Loaded calendar subscribe links.')
        } else if (input === 'R') {
          void runAction({ inboxId: inbox.inboxId, kind: 'rotate_subscribe_link' }, 'Rotated calendar subscribe link.')
        }
      }
    },
    { isActive: !promptOpen }
  )

  const domainSuffix = view?.defaultDomain ? `@${view.defaultDomain}` : ''
  const address = inbox?.address || inbox?.inboxId || ''

  const approvalsWin = windowItems(pendingDrafts, idx, VISIBLE)
  const heldWin = windowItems(heldMessages, idx, VISIBLE)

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

      {modal.kind === 'claim' ? (
        <Box flexDirection="column">
          <Text color={t.color.text}>
            Choose a permanent email handle for Hermes. Once claimed it cannot be renamed or deleted.
          </Text>
          <Box borderColor={t.color.primary} borderStyle="round" marginTop={1} paddingX={1}>
            <TextInput
              color={t.color.text}
              columns={Math.max(16, inputCols - domainSuffix.length)}
              focus={!busy && !promptOpen}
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
      ) : modal.kind === 'compose' ? (
        <Box flexDirection="column">
          <Text bold color={t.color.text}>
            Compose / Schedule Email
          </Text>
          {(['to', 'subject', 'body', 'sendAt'] as const).map(field => {
            const label =
              field === 'to'
                ? 'To (comma-sep)'
                : field === 'subject'
                  ? 'Subject'
                  : field === 'body'
                    ? 'Body'
                    : 'Schedule UTC ISO (optional)'
            const active = modal.field === field
            return (
              <Box flexDirection="column" key={field} marginTop={1}>
                <Text color={active ? t.color.primary : t.color.muted}>{label}:</Text>
                <Box borderColor={active ? t.color.primary : t.color.border} borderStyle="round" paddingX={1}>
                  <TextInput
                    color={t.color.text}
                    columns={inputCols}
                    focus={active && !busy && !promptOpen}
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
      ) : modal.kind === 'release' ? (
        <Box flexDirection="column">
          <Text bold color={t.color.text}>
            Release held message — reason:
          </Text>
          <Box borderColor={t.color.primary} borderStyle="round" marginTop={1} paddingX={1}>
            <TextInput
              color={t.color.text}
              columns={inputCols}
              focus={!busy && !promptOpen}
              onChange={draft => setModal({ ...modal, draft })}
              onSubmit={reason => {
                if (!inbox?.inboxId) {
                  return
                }
                void runAction(
                  {
                    inboxId: inbox.inboxId,
                    kind: 'release',
                    messageId: modal.messageId,
                    reason: reason.trim() || 'Verified safe'
                  },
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
      ) : modal.kind === 'trustEmail' ? (
        <Box flexDirection="column">
          <Text bold color={t.color.text}>
            Trust a personal email address (sends a 6-digit code):
          </Text>
          <Box borderColor={t.color.primary} borderStyle="round" marginTop={1} paddingX={1}>
            <TextInput
              color={t.color.text}
              columns={inputCols}
              focus={!busy && !promptOpen}
              onChange={draft => setModal({ draft, kind: 'trustEmail' })}
              onSubmit={email => {
                const clean = email.trim()
                if (!clean || !inbox?.inboxId) {
                  return
                }
                void runAction({ email: clean, inboxId: inbox.inboxId, kind: 'request_trust_code' }, `Code sent to ${clean}.`).then(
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
      ) : modal.kind === 'trustCode' ? (
        <Box flexDirection="column">
          <Text bold color={t.color.text}>
            Enter the 6-digit code sent to {modal.email}:
          </Text>
          <Box borderColor={t.color.primary} borderStyle="round" marginTop={1} paddingX={1}>
            <TextInput
              color={t.color.text}
              columns={inputCols}
              focus={!busy && !promptOpen}
              onChange={draft => setModal({ ...modal, draft })}
              onSubmit={code => {
                if (!code.trim() || !inbox?.inboxId) {
                  return
                }
                void runAction(
                  { code: code.trim(), email: modal.email, inboxId: inbox.inboxId, kind: 'verify_trust_code' },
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

          {tab === 'overview' ? (
            <Box flexDirection="column">
              <Text color={t.color.text}>Address: {address}</Text>
              <Text color={t.color.text}>
                Outbound mode: {inbox.sendMode === 'draft_first' ? 'Draft-first (human approval)' : 'Auto-send'}
              </Text>
              <Text color={t.color.text}>Wake on inbound: {inbox.wakeMode || 'none'}</Text>
              <Text color={t.color.text}>
                Trusted senders: {inbox.trustedSenders?.length ? inbox.trustedSenders.join(', ') : '(none)'}
              </Text>
              {view?.sendingPaused ? <Text color={t.color.warn}>⚠ Sending is currently paused.</Text> : null}
              <Box marginTop={1}>
                <OverlayHint t={t}>c compose/schedule · m toggle send mode · 1-4 tabs · r refresh · Esc close</OverlayHint>
              </Box>
            </Box>
          ) : null}

          {tab === 'approvals' ? (
            <Box flexDirection="column">
              {pendingDrafts.length === 0 ? (
                <Text color={t.color.muted}>No drafts awaiting approval.</Text>
              ) : (
                approvalsWin.items.map((row, i) => {
                  const active = approvalsWin.offset + i === idx
                  return (
                    <Text
                      color={t.color.text}
                      {...chipRowProps(t, active)}
                      key={row.draftId ?? i}
                      wrap="truncate-end"
                    >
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
          ) : null}

          {tab === 'held' ? (
            <Box flexDirection="column">
              {heldMessages.length === 0 ? (
                <Text color={t.color.muted}>No held mail.</Text>
              ) : (
                heldWin.items.map((row, i) => {
                  const active = heldWin.offset + i === idx
                  return (
                    <Text
                      color={t.color.text}
                      {...chipRowProps(t, active)}
                      key={row.messageId ?? i}
                      wrap="truncate-end"
                    >
                      {active ? '▸ ' : '  '}
                      {row.from || '(unknown)'} — {row.subject || '(no subject)'} [{row.reason || row.kind || 'held'}]
                    </Text>
                  )
                })
              )}
              <Box marginTop={1}>
                <OverlayHint t={t}>↑↓ select · x release · b block · 1-4 tabs · Esc close</OverlayHint>
              </Box>
            </Box>
          ) : null}

          {tab === 'settings' ? (
            <Box flexDirection="column">
              <Text color={t.color.text}>
                Outbound mode: {inbox.sendMode === 'draft_first' ? 'draft_first' : 'auto'} (press m to toggle)
              </Text>
              <Text color={t.color.text}>
                Trusted senders: {inbox.trustedSenders?.length ? inbox.trustedSenders.join(', ') : '(none)'} (press t to
                add)
              </Text>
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
          ) : null}
        </Box>
      )}
    </Box>
  )
}
