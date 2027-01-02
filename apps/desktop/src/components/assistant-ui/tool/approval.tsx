'use client'

import { useAuiState } from '@assistant-ui/react'
import { useStore } from '@nanostores/react'
import { AnimatePresence, motion, useReducedMotion } from 'motion/react'
import {
  createContext,
  type FC,
  type FormEvent,
  useCallback,
  useContext,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState
} from 'react'

import { agentSettingsFullHref } from '@/app/agent-settings/settings-routes'
import { useSessionView } from '@/app/chat/session-view'
import { useChatIdentity } from '@/components/chat-identity'
import { FileDiffPanel } from '@/components/chat/diff-lines'
import { SCAFFOLD_LABEL_CLASS, ScaffoldRow } from '@/components/chat/scaffold-row'
import { usePaneVisible } from '@/components/pane-shell/pane-visibility'
import { Button } from '@/components/ui/button'
import { CardStack, type CardStackAction } from '@/components/ui/card-stack'
import { Checkbox } from '@/components/ui/checkbox'
import { Codicon } from '@/components/ui/codicon'
import { CopyButton } from '@/components/ui/copy-button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle
} from '@/components/ui/dialog'
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from '@/components/ui/dropdown-menu'
import { Input } from '@/components/ui/input'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { triggerHaptic } from '@/lib/haptics'
import { ChevronDown, Loader2 } from '@/lib/icons'
import { releaseApprovalKey, spendHeldApprovalKey } from '@/lib/keybinds/approval-keys'
import { cn } from '@/lib/utils'
import { $gateway } from '@/store/gateway'
import { reconnectAction } from '@/store/gateway-reconnect'
import { notifyError } from '@/store/notifications'
import {
  accessTarget,
  type ApprovalEffect,
  type ApprovalFileDiff,
  approvalFollowsUnanswered,
  type ApprovalJob,
  approvalKey,
  type ApprovalRequest,
  approvalSeen,
  clearApprovalRequest,
  isScheduleApproval,
  isSpendApproval,
  isTurnApproval,
  networkTarget,
  networkTargetName,
  replayPendingApproval,
  sendApprovalAnswer,
  sessionApprovalRequests,
  sessionApprovalStackSize
} from '@/store/prompts'
import { requestRoute } from '@/store/recovery-requests'
import {
  $scheduleSelections,
  clearScheduleSelection,
  scheduleSelection,
  toggleScheduleJob
} from '@/store/schedule-selection'
import { isSessionOwnerRoute } from '@/store/session-request-router'
import { knownOwnerForSession } from '@/store/session-states'
import { usePortalShell } from '@/store/shell-variant'
import { $showToolActivity } from '@/store/tool-activity'
import { setToolDisclosureOpen } from '@/store/tool-view'

import {
  ApprovalAnnouncerContext,
  type ApprovalChoice,
  approvalOutcome,
  handApprovalFocusOn,
  holdApprovalFocus,
  passHeldApprovalFocus,
  useApprovalAnnouncements
} from './approval-a11y'
import { isApprovalActivity } from './approval-activity'
import { ApprovalRunsOn } from './approval-runs-on'
import { DeviceConsentStack } from './device-consent'
import { toolEntryDisclosureId } from './fallback-model/targets'
import { isToolCallPart, summarizeToolRun } from './run-summary'

// A deny reason is one short line for the agent.
const DENY_REASON_MAX = 500
export const ApprovalPlacementContext = createContext<'inline' | 'floating'>('inline')

// One transcript-owned host for the session. Execution rows never mount,
// register or re-home this queue, including the first delayed tool.start.
export const PendingApprovalStack: FC = () => {
  const { t } = useI18n()
  const placement = useContext(ApprovalPlacementContext)
  const view = useSessionView()
  const sessionId = useStore(view.$runtimeId)
  const storedId = useStore(view.$storedId)
  const requester = useChatIdentity().agentName ?? 'Hermes'
  const requests = useStore(useMemo(() => sessionApprovalRequests(sessionId), [sessionId]))
  const total = useStore(useMemo(() => sessionApprovalStackSize(sessionId), [sessionId]))
  const reduced = useReducedMotion()
  const copy = t.assistant.approval

  const spokenCard = useCallback(
    (request: ApprovalRequest) =>
      copy.spoken.needed(
        approvalCardName(request, requester, total - requests.length + requests.indexOf(request) + 1, total, copy)
      ),
    [copy, requester, requests, total]
  )

  const { announce, lines } = useApprovalAnnouncements(sessionId, requests, usePaneVisible(), spokenCard)
  const announcer = useMemo(() => ({ announce, requester }), [announce, requester])

  return (
    <motion.section
      animate={{ paddingBlock: requests.length ? 8 : 0 }}
      aria-label={t.assistant.approval.jumpToApproval}
      className={cn(
        'min-w-0',
        placement === 'floating' ? 'sticky bottom-4 z-10 mt-auto w-full max-w-xl self-center' : 'w-full max-w-xl'
      )}
      data-approval-placement={placement}
      data-approval-stack=""
      data-session-id={sessionId ?? undefined}
      data-slot="tool-approval-stack"
      // The sidebar's live region leaves this chat's approvals to the one below.
      data-stored-session-id={storedId ?? undefined}
      initial={false}
      transition={reduced || requests.length ? { duration: 0 } : { duration: 0.22, ease: 'easeInOut' }}
    >
      {/* The run summary explains a command or new-job approval; a folder or site card is not about the turn's tools. */}
      <ApprovalActivity floating={placement === 'floating'} visible={requests.some(isTurnApproval)} />
      <ApprovalAnnouncerContext value={announcer}>
        {/* Per chat: opening another chat in this pane is not one card replacing another. */}
        <ApprovalQueue
          floating={placement === 'floating'}
          key={sessionId ?? ''}
          requests={requests}
          total={total}
        />
      </ApprovalAnnouncerContext>
      {/* Always mounted: a region that arrives with its text is often not read. */}
      <div aria-live="polite" className="sr-only" data-slot="tool-approval-announcer" role="log">
        {lines.map(line => (
          <p key={line.id}>{line.text}</p>
        ))}
      </div>
      {/* A remote agent reaching for this computer the first time waits in the same place. */}
      <DeviceConsentStack />
    </motion.section>
  )
}

function ApprovalActivity({ floating, visible }: { floating: boolean; visible: boolean }) {
  const { t } = useI18n()
  const reduced = useReducedMotion()
  const showToolActivity = useStore($showToolActivity)

  const summary = useAuiState(state => {
    if (!visible) {
      return ''
    }

    const start = state.thread.messages.findLastIndex(message => message.role === 'user')

    const tools = state.thread.messages
      .slice(start + 1)
      .filter(message => message.role === 'assistant')
      .flatMap(message => message.content.filter(isToolCallPart).filter(isApprovalActivity))

    return tools.length
      ? summarizeToolRun(
          tools,
          tools.some(tool => tool.result === undefined)
        )
      : ''
  })

  const disclosureIds = useAuiState(state => {
    if (!visible) {
      return ''
    }

    const start = state.thread.messages.findLastIndex(message => message.role === 'user')

    return state.thread.messages
      .slice(start + 1)
      .filter(message => message.role === 'assistant')
      .flatMap(message =>
        message.content
          .filter(isToolCallPart)
          .filter(isApprovalActivity)
          .map(tool => toolEntryDisclosureId(message.id, tool))
      )
      .join('\n')
  })

  // The pending approval stays. The run summary beside it is tool feed and
  // follows display.tool_progress alongside the other process rows.
  if (!showToolActivity) {
    return null
  }

  return (
    <AnimatePresence initial={false}>
      {visible && (
        <motion.div
          animate={{ height: 'auto', opacity: 1 }}
          className="overflow-hidden"
          exit={{ height: 0, opacity: 0 }}
          initial={{ height: 0, opacity: 0 }}
          key="activity"
          transition={{ duration: reduced ? 0 : 0.22, ease: 'easeInOut' }}
        >
          <div
            className={cn('mb-1 min-w-0', floating && 'rounded bg-(--ui-chat-surface-background)')}
            data-approval-activity=""
            data-glass-opaque={floating ? '' : undefined}
            data-tool-summary=""
          >
            <ScaffoldRow
              onToggle={
                disclosureIds
                  ? () => {
                      for (const id of disclosureIds.split('\n')) {
                        setToolDisclosureOpen(id, true)
                      }
                    }
                  : undefined
              }
              open={false}
            >
              <span className={cn(SCAFFOLD_LABEL_CLASS, 'truncate')}>
                {summary || t.assistant.approval.jumpToApproval}
              </span>
            </ScaffoldRow>
          </div>
        </motion.div>
      )}
    </AnimatePresence>
  )
}

/** Sends the answer. *onGiven* runs once it is known to count: not when the card was settled some other
 *  way first, nor when the gateway replies that the request had already ended. */
async function sendApproval(
  request: ApprovalRequest,
  choice: ApprovalChoice,
  onGiven: () => void,
  reason?: string,
  include?: number[]
) {
  const gateway = $gateway.get()

  if (!gateway) {
    throw new Error('Gateway disconnected')
  }

  if (
    !sessionApprovalRequests(request.sessionId)
      .get()
      .some(item => item.requestId === request.requestId)
  ) {
    return
  }

  const { given } = await sendApprovalAnswer(gateway, request, choice, false, reason, include)
  void given.then(counted => counted && onGiven())
  triggerHaptic(choice === 'deny' ? 'cancel' : 'submit')
  clearApprovalRequest(request.sessionId, request.requestId)
  clearScheduleSelection(request)
  void replayPendingApproval(gateway, request.sessionId).catch(() => undefined)
}

export function ApprovalQueue({
  requests,
  total,
  floating = false
}: {
  requests: ApprovalRequest[]
  total: number
  floating?: boolean
}) {
  const { t } = useI18n()
  const { announce } = useContext(ApprovalAnnouncerContext)

  const onReplaced = useCallback((_key: string | undefined, stack: HTMLElement | null) => {
    spendHeldApprovalKey(stack)
    holdApprovalFocus(stack)
  }, [])

  const onReplacedLive = useCallback((key: string | undefined, stack: HTMLElement | null) => {
    approvalSeen(key)
    passHeldApprovalFocus(stack)
  }, [])

  return (
    <CardStack
      getKey={approvalKey}
      items={requests}
      onReplaced={onReplaced}
      onReplacedLive={onReplacedLive}
      onSwipe={(request, _side, action) => {
        void action
          .depart(() => sendApproval(request, 'deny', () => announce(answerSpoken(request, 'deny', t.assistant.approval))))
          .catch(error => {
            releaseApprovalKey()
            notifyError(error, t.assistant.approval.sendFailed)
          })
      }}
      startsReplaced={approvalFollowsUnanswered}
      surfaceClassName={cn(
        'rounded-xl border bg-(--ui-chat-surface-background)',
        floating ? 'border-(--stroke-nous) shadow-nous' : 'border-(--ui-stroke-secondary)'
      )}
      swipeDirections={['left']}
    >
      {(request, action) => (
        <ApprovalCard
          position={total - requests.length + requests.indexOf(request) + 1}
          request={request}
          stack={action}
          total={total}
        />
      )}
    </CardStack>
  )
}

interface ApprovalCardProps {
  request: ApprovalRequest
  total: number
  position: number
  stack: CardStackAction
}

// A folder or a site is drawn with its spaces as they are: ordinary text joins a run of spaces
// into one, and two names that differ only in spacing would read the same.
const NAME_STYLE = { whiteSpace: 'pre-wrap' } as const

/** The folder or site a folder / site card names, plus its risk line. */
function ApprovalTargetLines({ id, request }: { id?: string; request: ApprovalRequest }) {
  const { t } = useI18n()
  const copy = t.assistant.approval
  const access = accessTarget(request)
  const network = networkTarget(request)

  return (
    <div className="grid gap-0.5 px-2.5 py-2 text-xs leading-relaxed" data-slot="tool-approval-target" id={id}>
      {access ? (
        <p className="m-0 min-w-0 [overflow-wrap:anywhere]">
          <span className="font-mono text-(--ui-text-primary)" style={NAME_STYLE}>
            {access.path}
          </span>
          {access.access && (
            <span className="text-(--ui-text-secondary)">
              {' · '}
              {access.access === 'read_write' ? copy.access.readWrite : copy.access.readOnly}
            </span>
          )}
        </p>
      ) : network ? (
        <p className="m-0 min-w-0 [overflow-wrap:anywhere]">
          <span className="font-mono text-(--ui-text-primary)" style={NAME_STYLE}>
            {networkTargetName(network)}
          </span>
        </p>
      ) : (
        request.description.trim() && <p className="m-0 min-w-0 break-words">{request.description.trim()}</p>
      )}
      {request.risk && (
        <p className="m-0 min-w-0 break-words text-(--ui-text-secondary)" data-slot="tool-approval-risk">
          {request.risk}
        </p>
      )}
    </div>
  )
}

/** What a connector call will do: who receives it, as whom, whether it can be undone and what
 *  Hermes did not read. Every value comes from the backend's reading of the call's arguments. */
function ApprovalEffectLines({ effect }: { effect?: ApprovalEffect }) {
  const { t } = useI18n()
  const copy = t.assistant.approval.effect

  if (!effect) {
    return null
  }

  const who = effect.recipients.length > 0 ? effect.recipients.join(', ') : copy.recipientsUnread

  const target =
    effect.action === 'draft' ? copy.draftFor : effect.action === 'delete' ? copy.deletesIn : copy.sendsTo

  const undo =
    effect.reversible === true ? copy.undoable : effect.reversible === false ? copy.notUndoable : copy.undoUnknown

  return (
    <dl
      className="m-0 grid grid-cols-[auto_minmax(0,1fr)] gap-x-2 gap-y-0.5 px-2.5 pb-2 text-xs leading-relaxed"
      data-effect-action={effect.action}
      data-slot="tool-approval-effect"
    >
      <dt className="text-(--ui-text-secondary)">{target}</dt>
      <dd className="m-0 min-w-0 [overflow-wrap:anywhere] text-(--ui-text-primary)" style={NAME_STYLE}>
        {who}
      </dd>
      <dt className="text-(--ui-text-secondary)">{copy.actsAs}</dt>
      <dd className="m-0 min-w-0 [overflow-wrap:anywhere] text-(--ui-text-primary)" style={NAME_STYLE}>
        {effect.account ?? copy.accountUnknown}
      </dd>
      {effect.unreadable.length > 0 && (
        <>
          <dt className="text-(--ui-text-secondary)">{copy.unread}</dt>
          <dd className="m-0 min-w-0 [overflow-wrap:anywhere] text-(--ui-text-primary)" style={NAME_STYLE}>
            {effect.unreadable.join(', ')}
          </dd>
        </>
      )}
      <dd className="col-span-2 m-0 text-(--ui-text-secondary)">
        {effect.action === 'draft' ? `${copy.draftNotSent} ${undo}` : undo}
      </dd>
    </dl>
  )
}

/** The guardian LLM's own words on why a command escalated ('' / absent = nothing to
 * show). Kept out of ApprovalCard so the card keeps its shape, and deliberately not
 * localised: the reason is the guardian's English output, not a UI string.
 * (#133398: the card used to show only the detector category, e.g. "script execution
 * via -c flag", which tells the user nothing about the actual risk.) */
function ApprovalReasonRow({ text }: { text?: string }) {
  const reason = text?.trim()

  if (!reason) {
    return null
  }

  return (
    <div
      className="flex items-start gap-1.5 px-2.5 pb-1 text-xs leading-relaxed text-(--ui-text-secondary)"
      data-slot="tool-approval-reason"
    >
      <Codicon className="mt-0.5 shrink-0" name="warning" size="0.875rem" />
      <span>{reason}</span>
    </div>
  )
}

const ApprovalCard: FC<ApprovalCardProps> = ({ request, total, position, stack }) => {
  if (!isTurnApproval(request)) {
    return <AccessApprovalCard position={position} request={request} stack={stack} total={total} />
  }

  return <TurnApprovalCard position={position} request={request} stack={stack} total={total} />
}

/** Focus, submit and gateway handling shared by every approval card. */
function useApprovalResponder(request: ApprovalRequest, stack: CardStackAction) {
  const { t } = useI18n()
  const copy = t.assistant.approval
  const { announce } = useContext(ApprovalAnnouncerContext)
  const gateway = useStore($gateway)
  const [submitting, setSubmitting] = useState<ApprovalChoice | null>(null)
  const submittingRef = useRef(false)
  // Answering with the pointer moves focus onto the card, and the card then
  // unmounts, which parks focus on <body> — where type-to-focus routes the next
  // keystrokes into the chat composer. For a computer_use flow the agent may
  // have just aimed its input at another pane (terminal, preview), so the
  // approval hands focus back to whatever held it before the press (#113839).
  const focusOrigin = useRef<HTMLElement | null>(null)
  const cardRef = useRef<HTMLElement | null>(null)
  // A pointer answer keeps the focus rule above; only a keyboard or screen reader press is handed on,
  // so a tap on a touch screen never opens the on-screen keyboard.
  const byPointer = useRef(false)

  const rememberFocusOrigin = useCallback(() => {
    const active = document.activeElement

    if (active instanceof HTMLElement && active !== document.body && !cardRef.current?.contains(active)) {
      focusOrigin.current = active
    }
  }, [])

  const cardInput = {
    onKeyDownCapture: () => void (byPointer.current = false),
    onPointerDownCapture: () => {
      byPointer.current = true
      rememberFocusOrigin()
    }
  }

  const restoreFocusOrigin = useCallback((): boolean => {
    const origin = focusOrigin.current
    const active = document.activeElement

    focusOrigin.current = null

    // Only when the answer itself is what stranded focus — never steal from a
    // surface the user moved to while the reply was in flight.
    if (origin?.isConnected && (!active || active === document.body || cardRef.current?.contains(active))) {
      origin.focus({ preventScroll: true })

      return true
    }

    return false
  }, [])

  const respond = useCallback(
    async (choice: ApprovalChoice, reason?: string, include?: number[]) => {
      const pending = sessionApprovalRequests(request.sessionId).get()

      if (submittingRef.current || !pending.some(item => item.requestId === request.requestId)) {
        return
      }

      if (!gateway) {
        notifyError(new Error(copy.gatewayDisconnected), copy.sendFailed, { action: reconnectAction() })

        return
      }

      submittingRef.current = true
      setSubmitting(choice)
      const stackHost = cardRef.current?.closest<HTMLElement>('[data-approval-stack]') ?? null

      try {
        await stack.depart(() =>
          sendApproval(request, choice, () => announce(answerSpoken(request, choice, copy)), reason, include)
        )

        if (!restoreFocusOrigin() && !byPointer.current) {
          handApprovalFocusOn(cardRef.current, stackHost)
        }
      } catch (error) {
        releaseApprovalKey()
        notifyError(error, copy.sendFailed)
        submittingRef.current = false
        setSubmitting(null)

        // The card dropped the keyboard while it was sending, and still waits for an answer.
        if (!byPointer.current) {
          handApprovalFocusOn(null, stackHost)
        }
      }
    },
    [announce, copy, gateway, request, restoreFocusOrigin, stack]
  )

  return { cardInput, cardRef, rememberFocusOrigin, respond, restoreFocusOrigin, submitting }
}

/** Who asks and for what, plus which card of how many: a card's spoken name and its arrival line. */
function approvalCardName(
  request: ApprovalRequest,
  requester: string,
  position: number,
  total: number,
  copy: ApprovalCopy
): string {
  const kind = isTurnApproval(request) ? turnCardKind(request) : request.kind

  const name =
    kind === 'command'
      ? copy.spoken.asksCommand(requester)
      : kind === 'access'
        ? copy.spoken.asksAccess(requester)
        : kind === 'network'
          ? copy.spoken.asksNetwork(requester)
          : `${requester}: ${TURN_CARD_VIEWS[turnCardKind(request)](request, copy).title}`

  return total > 1 ? `${name} · ${copy.spoken.position(position, total)}` : name
}

const answerSpoken = (request: ApprovalRequest, choice: ApprovalChoice, copy: ApprovalCopy): string =>
  approvalOutcome(request, choice, isTurnApproval(request) && turnCardKind(request) === 'command', copy.spoken)

/** What makes a card a named group a screen reader can land on when the card before it was answered. */
function useApprovalCardSpeech({ position, request, total }: ApprovalCardProps) {
  const { t } = useI18n()
  const { requester } = useContext(ApprovalAnnouncerContext)
  const detailsId = useId()
  const lastsId = useId()

  return {
    detailsId,
    group: {
      'aria-describedby': `${detailsId} ${lastsId}`,
      'aria-label': approvalCardName(request, requester, position, total, t.assistant.approval),
      className: 'min-w-0 rounded-xl outline-none focus-visible:ring-2 focus-visible:ring-ring/50',
      role: 'group',
      tabIndex: -1
    },
    lastsId
  }
}

/** The card's visible kind line; its spoken name already says this and "2 of 3" in words.
 *  With copyText the line also carries the command's copy affordance (the approver needs to
 *  weigh and paste the exact command), so the heading leaves the aria-hidden region for it. */
function ApprovalCardHeading({
  copyText,
  copyTitle,
  icon,
  position,
  title,
  total
}: {
  copyText?: string
  copyTitle?: string
  icon: string
  position: number
  title: string
  total: number
}) {
  if (!copyText) {
    return (
      <div aria-hidden="true" className="flex items-center gap-2 px-2.5 pt-2 text-xs text-(--ui-text-secondary)">
        <Codicon name={icon} size="0.875rem" />
        <span>{title}</span>
        {total > 1 && (
          <span className="ml-auto text-[0.6875rem] tabular-nums text-(--ui-text-tertiary)">
            {position} / {total}
          </span>
        )}
      </div>
    )
  }
  return (
    <div className="flex items-center gap-2 px-2.5 pt-2 text-xs text-(--ui-text-secondary)">
      <span aria-hidden="true" className="flex items-center gap-2">
        <Codicon name={icon} size="0.875rem" />
        <span>{title}</span>
      </span>
      <span className="ml-auto flex items-center gap-1">
        {total > 1 && (
          <span aria-hidden="true" className="text-[0.6875rem] tabular-nums text-(--ui-text-tertiary)">
            {position} / {total}
          </span>
        )}
        <CopyButton
          appearance="tool-row"
          className="opacity-100"
          stopPropagation
          text={copyText}
          title={copyTitle}
        />
      </span>
    </div>
  )
}

/** An answer's label: spoken while its spinner shows, and without the drawn Enter hint. */
function AnswerLabel({ busy, label, shortcut = false }: { busy: boolean; label: string; shortcut?: boolean }) {
  return (
    <>
      {busy && <Loader2 aria-hidden="true" className="size-3 animate-spin" />}
      <span className={busy ? 'sr-only' : undefined}>{label}</span>
      {shortcut && (
        <span aria-hidden="true" className="opacity-60">
          ↵
        </span>
      )}
    </>
  )
}

/** A sandbox asking for a folder (`access`) or a site (`network`). Allow lasts
 *  until the sandbox is switched off, Always allow saves the rule, and Deny can
 *  carry a reason for the agent. */
const AccessApprovalCard: FC<ApprovalCardProps> = props => {
  const { request, total, position, stack } = props
  const { t } = useI18n()
  const copy = t.assistant.approval
  const kindCopy = request.kind === 'network' ? copy.network : copy.access
  const { cardInput, cardRef, rememberFocusOrigin, respond, restoreFocusOrigin, submitting } = useApprovalResponder(
    request,
    stack
  )
  const speech = useApprovalCardSpeech(props)
  const [confirmAlways, setConfirmAlways] = useState(false)
  const [denying, setDenying] = useState(false)
  const denyButtonRef = useRef<HTMLButtonElement | null>(null)
  const present = stack.active
  const busy = submitting !== null || !present || stack.busy
  const allowAlways = request.choices ? request.choices.includes('always') : request.allowPermanent !== false

  // The reason field closes with focus in it: hand focus back to where the user
  // was before Deny, else to Deny itself.
  const cancelDeny = () => {
    setDenying(false)
    setTimeout(() => {
      if (!restoreFocusOrigin()) {
        denyButtonRef.current?.focus({ preventScroll: true })
      }
    }, 0)
  }

  return (
    <article
      aria-hidden={!present || undefined}
      data-approval-kind={request.kind}
      data-request-id={request.requestId}
      data-slot="tool-approval-card"
      inert={!present}
      ref={cardRef}
      {...cardInput}
      {...speech.group}
    >
      <ApprovalCardHeading
        icon={request.kind === 'network' ? 'globe' : 'folder'}
        position={position}
        title={kindCopy.title}
        total={total}
      />
      <ApprovalTargetLines id={speech.detailsId} request={request} />
      <p className="sr-only" id={speech.lastsId}>
        {copy.spoken.allowLasts(copy.allow, copy.allowHint)}
      </p>
      {denying ? (
        <DenyReasonForm
          busy={busy}
          onCancel={cancelDeny}
          onSubmit={reason => void respond('deny', reason)}
          submitting={submitting === 'deny'}
        />
      ) : (
        <div className="flex items-center justify-end gap-1.5 px-2 pb-2 pt-1" data-slot="tool-approval-actions">
          <Button
            data-approval-deny=""
            disabled={busy}
            onClick={() => {
              // Escape reaches this button from the keyboard too; keep where the
              // user was so the reason field can hand focus back.
              rememberFocusOrigin()
              setDenying(true)
            }}
            ref={denyButtonRef}
            size="sm"
            variant="text"
          >
            {copy.deny}
          </Button>
          {allowAlways && (
            <Button disabled={busy} onClick={() => setConfirmAlways(true)} size="sm" variant="secondary">
              {copy.alwaysAllowMenu}
            </Button>
          )}
          {/* No Enter shortcut here: this card can outlive its turn, and an Enter meant for something else must
              not allow a folder or a site. Enter on the focused button still presses it. */}
          <Tip label={copy.allowHint}>
            <Button disabled={busy} onClick={() => void respond('once')} size="sm">
              <AnswerLabel busy={submitting === 'once'} label={copy.allow} />
            </Button>
          </Tip>
        </div>
      )}

      <Dialog onOpenChange={setConfirmAlways} open={confirmAlways}>
        <DialogContent className="max-w-md">
          <DialogHeader>
            <DialogTitle>{kindCopy.alwaysTitle}</DialogTitle>
            <DialogDescription>{kindCopy.alwaysDescription}</DialogDescription>
          </DialogHeader>

          <div className="rounded-md border border-(--ui-stroke-tertiary)">
            <ApprovalTargetLines request={request} />
          </div>

          <DialogFooter>
            <Button onClick={() => setConfirmAlways(false)} size="sm" variant="ghost">
              {t.common.cancel}
            </Button>
            <Button
              onClick={() => {
                setConfirmAlways(false)
                void respond('always')
              }}
              size="sm"
              variant="destructive"
            >
              {copy.alwaysAllow}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </article>
  )
}

/** Deny's optional reason. Enter (or Deny) sends it, Escape (or Cancel) goes
 *  back to the card's answers. While it is open, the stack's Enter / Escape
 *  keys act on these two buttons. */
function DenyReasonForm({
  busy,
  onCancel,
  onSubmit,
  submitting
}: {
  busy: boolean
  onCancel: () => void
  onSubmit: (reason: string) => void
  submitting: boolean
}) {
  const { t } = useI18n()
  const copy = t.assistant.approval
  const [reason, setReason] = useState('')
  const inputRef = useRef<HTMLInputElement | null>(null)

  useEffect(() => {
    inputRef.current?.focus({ preventScroll: true })
  }, [])

  const submit = (event: FormEvent) => {
    event.preventDefault()

    if (!busy) {
      onSubmit(reason.trim())
    }
  }

  return (
    <form className="flex items-center gap-1.5 px-2 pb-2 pt-1" data-slot="tool-approval-actions" onSubmit={submit}>
      <Input
        aria-label={copy.denyReason}
        className="min-w-0 flex-1"
        disabled={busy}
        maxLength={DENY_REASON_MAX}
        onChange={event => setReason(event.target.value)}
        onKeyDown={event => {
          if (event.key === 'Escape' && !event.nativeEvent.isComposing) {
            event.preventDefault()
            event.stopPropagation()
            onCancel()
          }
        }}
        placeholder={copy.denyReasonPlaceholder}
        ref={inputRef}
        size="sm"
        value={reason}
      />
      <Button data-approval-deny="" disabled={busy} onClick={onCancel} size="sm" type="button" variant="text">
        {t.common.cancel}
      </Button>
      <Button data-approval-run="" disabled={busy} size="sm" type="submit">
        <AnswerLabel busy={submitting} label={copy.deny} shortcut />
      </Button>
    </form>
  )
}

// Which policy asked, with saved rules (`backtick` spans) shown as code and a link to Safety settings.
const ApprovalWhyLine: FC<{ label: string; request: ApprovalRequest }> = ({ label, request }) => {
  const { why } = request
  const portal = usePortalShell()
  const owner = knownOwnerForSession(request.sessionId)
  // Only the agent settings page honors an explicit machine and profile. Never
  // send a restored prompt to whichever settings editor happened to be open.
  const href =
    portal && isSessionOwnerRoute(owner)
      ? agentSettingsFullHref(
          { connectionId: owner.connectionId, profile: owner.targetProfile || owner.profile },
          'safety'
        )
      : null

  return why ? (
    <p className="m-0 px-2.5 pb-1 text-xs leading-relaxed text-(--ui-text-secondary)" data-slot="tool-approval-why">
      {why.split('`').map((part, index) =>
        index % 2 ? (
          <code className="font-mono text-[0.95em] text-(--ui-text-primary)" key={index}>
            {part}
          </code>
        ) : (
          part
        )
      )}{' '}
      {href && (
        <Button onClick={() => requestRoute(href)} size="inline" variant="link">
          {label}
        </Button>
      )}
    </p>
  ) : null
}

type ApprovalCopy = ReturnType<typeof useI18n>['t']['assistant']['approval']

// A plugin `approve` rule escalates through the same gate with a synthetic display target
// (`<tool> (plugin approval rule)`) while the real command / change lives in `description`.
const SYNTHETIC_COMMAND_RE = /^<[^>]+> \(/

interface TurnCardView {
  icon: string
  title: string
  body: string
  /** Monospace, scroll-capped: a command. A job reads as prose and is never cut. */
  code: boolean
  deny: string
  primary: string
  menuLabel?: string
  allowSession: string
  alwaysMenu: string
  alwaysTitle: string
  alwaysDescription: string
  alwaysPreview: string
  denyInMenu: boolean
}

// One card for the turn's own approvals; each kind supplies only its words and body.
const TURN_CARD_VIEWS: Record<'command' | 'fileEdit' | 'schedule' | 'spend', (request: ApprovalRequest, copy: ApprovalCopy) => TurnCardView> = {
  command: (request, copy) => {
    const command = request.command.trim()
    const showsDescription = !command || SYNTHETIC_COMMAND_RE.test(command)

    return {
      icon: 'terminal',
      title: showsDescription ? copy.commandDetails : copy.command,
      body: showsDescription ? request.description.trim() : command,
      code: true,
      deny: copy.reject,
      primary: copy.run,
      menuLabel: copy.alwaysAllowMenu,
      allowSession: copy.allowSession,
      alwaysMenu: copy.alwaysAllowMenu,
      alwaysTitle: copy.alwaysTitle,
      alwaysDescription: copy.alwaysDescription(request.description),
      alwaysPreview: command,
      denyInMenu: true
    }
  },
  // A write to a guarded file: `ApprovalFileChange` draws the change, so there is no text body.
  fileEdit: (request, copy) => ({
    ...TURN_CARD_VIEWS.command(request, copy),
    icon: 'edit',
    title: copy.fileEdit.title,
    body: '',
    deny: copy.deny,
    primary: copy.allow,
    alwaysPreview: request.fileDiff?.path ?? ''
  }),
  // A new scheduled job (or a change to one): its description says what runs and when; its command is a placeholder.
  schedule: (request, copy) => ({
    icon: 'watch',
    title:
      request.kind === 'schedule_edit'
        ? copy.schedule.editTitle
        : request.jobs
          ? copy.schedule.batchTitle
          : copy.schedule.title,
    body: request.description.trim(),
    code: false,
    deny: copy.deny,
    primary: copy.allow,
    allowSession: copy.schedule.allowSession,
    alwaysMenu: copy.schedule.alwaysAllowMenu,
    alwaysTitle: copy.schedule.alwaysTitle,
    alwaysDescription: copy.schedule.alwaysDescription,
    alwaysPreview: '',
    denyInMenu: false
  }),
  // One paid job: its description is the price and what it buys. Only once / deny are offered.
  spend: (request, copy) => ({
    ...TURN_CARD_VIEWS.schedule(request, copy),
    icon: 'credit-card',
    title: copy.spend.title
  })
}

const turnCardKind = (request: ApprovalRequest): keyof typeof TURN_CARD_VIEWS =>
  isScheduleApproval(request) ? 'schedule' : isSpendApproval(request) ? 'spend' : request.fileDiff ? 'fileEdit' : 'command'

/** The file a card asks to write and what changes in it. Lines wrap: they are read, not skimmed. */
function ApprovalFileChange({ change, id }: { change?: ApprovalFileDiff; id: string }) {
  const { t } = useI18n()

  return !change ? null : (
    <div className="min-w-0 pt-1.5" data-slot="tool-approval-diff">
      <p className="m-0 px-2.5 pb-1.5 font-mono text-xs text-(--ui-text-primary) [overflow-wrap:anywhere]" id={id}>
        {change.path}
      </p>
      <FileDiffPanel
        className="mx-0 mb-0 max-h-80 [&_span.block]:min-w-0 [&_span.block]:whitespace-pre-wrap! [&_span.block]:[overflow-wrap:anywhere]"
        diff={change.diff}
        path={change.path}
      />
      {change.partial && (
        <p className="m-0 px-2.5 pt-1.5 text-xs text-(--ui-text-secondary)">{t.assistant.approval.fileEdit.partial}</p>
      )}
    </div>
  )
}

/** Which extra answers the backend offers; `allowPermanent: false` hides "Always allow". */
function turnCardChoices(request: ApprovalRequest) {
  const choices = request.choices ?? (request.smartDenied ? ['once', 'deny'] : undefined)

  return {
    allowAlways: choices ? choices.includes('always') : request.allowPermanent !== false,
    allowSession: choices ? choices.includes('session') : true
  }
}

/** A batched schedule card's per-job checkboxes; the description above lists each job in full. */
function ScheduleJobChecklist({
  busy,
  jobs,
  kept,
  onToggle
}: {
  busy: boolean
  jobs: ApprovalJob[]
  kept: ReadonlySet<number>
  onToggle: (index: number) => void
}) {
  const { t } = useI18n()
  const copy = t.assistant.approval.schedule

  return (
    <div className="grid gap-1 px-2.5 pb-1.5 text-xs" data-slot="tool-approval-jobs">
      {jobs.map(job => (
        <label className="flex min-w-0 items-center gap-2 text-(--ui-text-primary)" key={job.index}>
          <Checkbox
            checked={kept.has(job.index)}
            data-job-index={job.index}
            disabled={busy}
            onCheckedChange={() => onToggle(job.index)}
          />
          <span className="min-w-0 truncate">
            {job.index}. {job.name || job.summary}
          </span>
        </label>
      ))}
      <p
        className={cn('m-0', kept.size ? 'text-(--ui-text-tertiary)' : 'text-(--ui-text-secondary)')}
        data-slot="tool-approval-jobs-count"
      >
        {kept.size ? copy.batchSelected(kept.size, jobs.length) : copy.batchNone}
      </p>
    </div>
  )
}

/** A batched card's ticks, read from the store under its request; `keptNow` reads the store at the
 *  moment Allow is pressed, so the answer carries the selection on screen. None for a card without jobs. */
function useScheduleTicks(request: ApprovalRequest, jobs: ApprovalRequest['jobs']) {
  const selections = useStore($scheduleSelections)
  const include = jobs ? scheduleSelection(request, selections) : undefined

  return {
    include,
    kept: new Set(include) as ReadonlySet<number>,
    keptNow: () => (jobs ? scheduleSelection(request) : undefined)
  }
}

const TurnApprovalCard: FC<ApprovalCardProps> = props => {
  const { request, total, position, stack } = props
  const { t } = useI18n()
  const copy = t.assistant.approval
  const kind = turnCardKind(request)
  const view = TURN_CARD_VIEWS[kind](request, copy)
  const { cardInput, cardRef, respond, submitting } = useApprovalResponder(request, stack)
  const speech = useApprovalCardSpeech(props)
  // "Always allow" persists to config.yaml permanently, so it goes through a confirm step rather
  // than firing straight from the menu.
  const [confirmAlways, setConfirmAlways] = useState(false)
  // A batched schedule card starts with every job kept. The ticks live in the store under this
  // request (store/schedule-selection.ts), so a remount keeps them, and Allow reads the store when
  // it is pressed: the selection sent is the one on screen.
  const jobs = kind === 'schedule' ? request.jobs : undefined
  const { include, kept, keptNow } = useScheduleTicks(request, jobs)
  const toggleJob = (index: number) => toggleScheduleJob(request, index)

  const allow = (choice: Exclude<ApprovalChoice, 'deny'>) => void respond(choice, undefined, keptNow())

  const present = stack.active
  const busy = submitting !== null || !present || stack.busy
  // Nothing checked: an allow would save nothing (and the backend reads an empty list as every job).
  const allowBusy = busy || include?.length === 0

  const { allowAlways, allowSession } = turnCardChoices(request)
  const hasMoreOptions = allowSession || allowAlways

  return (
    <article
      aria-hidden={!present || undefined}
      data-approval-kind={kind === 'schedule' || kind === 'spend' ? kind : undefined}
      data-request-id={request.requestId}
      data-slot="tool-approval-card"
      inert={!present}
      ref={cardRef}
      {...cardInput}
      {...speech.group}
    >
      <ApprovalCardHeading
        copyText={kind === 'command' ? request.command : undefined}
        copyTitle={t.common.copy}
        icon={view.icon}
        position={position}
        title={view.title}
        total={total}
      />
      <ApprovalRunsOn boundary={request.boundary} runsOn={request.runsOn} />
      <ApprovalReasonRow text={request.smartReason} />
      <ApprovalFileChange change={request.fileDiff} id={speech.detailsId} />
      {view.body.length > 0 &&
        (view.code ? (
          <pre
            className="m-0 max-h-64 overflow-auto whitespace-pre-wrap break-words px-2.5 py-2 font-mono text-xs leading-relaxed text-(--ui-text-primary)"
            data-selectable-text="true"
            id={speech.detailsId}
          >
            {view.body}
          </pre>
        ) : (
          <p
            className="m-0 min-w-0 whitespace-pre-wrap px-2.5 py-2 text-xs leading-relaxed text-(--ui-text-primary) [overflow-wrap:anywhere]"
            data-slot="tool-approval-target"
            id={speech.detailsId}
          >
            {view.body}
          </p>
        ))}
      {kind === 'command' && (
        <p className="sr-only" id={speech.lastsId}>
          {copy.spoken.runLasts(view.primary)}
        </p>
      )}
      {jobs && <ScheduleJobChecklist busy={busy} jobs={jobs} kept={kept} onToggle={toggleJob} />}
      <ApprovalWhyLine label={copy.openSafetySettings} request={request} />
      <ApprovalEffectLines effect={request.effect} />
      <div className="flex items-center justify-end gap-1.5 px-2 pb-2 pt-1" data-slot="tool-approval-actions">
        <Button data-approval-deny="" disabled={busy} onClick={() => void respond('deny')} size="sm" variant="text">
          <AnswerLabel busy={submitting === 'deny'} label={view.deny} />
        </Button>
        {hasMoreOptions && (
          <DropdownMenu>
            <DropdownMenuTrigger asChild>
              {/* The spoken name starts with the visible words, so voice control's "click Always allow" finds it. */}
              <Button
                aria-label={[view.menuLabel, copy.moreOptions].filter(Boolean).join(' ')}
                disabled={allowBusy}
                size="sm"
                variant="secondary"
              >
                {view.menuLabel}
                <ChevronDown aria-hidden="true" className="size-3" />
              </Button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="end" className="min-w-44">
              {allowSession && (
                <DropdownMenuItem onSelect={() => allow('session')}>{view.allowSession}</DropdownMenuItem>
              )}
              {allowAlways && (
                <DropdownMenuItem
                  onSelect={() => {
                    // Defer one tick so the menu fully unmounts before the dialog
                    // mounts — otherwise Radix's focus-return races the dialog and
                    // dismisses it via onInteractOutside.
                    setTimeout(() => setConfirmAlways(true), 0)
                  }}
                >
                  {view.alwaysMenu}
                </DropdownMenuItem>
              )}
              {view.denyInMenu && (
                <DropdownMenuItem onSelect={() => void respond('deny')} variant="destructive">
                  {view.deny}
                </DropdownMenuItem>
              )}
            </DropdownMenuContent>
          </DropdownMenu>
        )}
        <Button data-approval-run="" disabled={allowBusy} onClick={() => allow('once')} size="sm">
          <AnswerLabel busy={submitting === 'once'} label={view.primary} shortcut />
        </Button>
      </div>

      <Dialog onOpenChange={setConfirmAlways} open={confirmAlways}>
        <DialogContent className="max-w-md">
          <DialogHeader>
            <DialogTitle>{view.alwaysTitle}</DialogTitle>
            <DialogDescription>{view.alwaysDescription}</DialogDescription>
          </DialogHeader>

          {view.alwaysPreview && (
            <pre className="max-h-32 overflow-auto whitespace-pre-wrap break-words rounded-md border border-(--ui-stroke-tertiary) bg-(--ui-chat-surface-background) px-2.5 py-1.5 font-mono text-xs leading-snug text-foreground">
              {view.alwaysPreview}
            </pre>
          )}

          <DialogFooter>
            <Button onClick={() => setConfirmAlways(false)} size="sm" variant="ghost">
              {t.common.cancel}
            </Button>
            <Button
              onClick={() => {
                setConfirmAlways(false)
                allow('always')
              }}
              size="sm"
              variant="destructive"
            >
              {copy.alwaysAllow}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </article>
  )
}
