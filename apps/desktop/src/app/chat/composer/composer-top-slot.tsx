import { useAuiState } from '@assistant-ui/react'
import { useLayoutEffect, useMemo, useRef } from 'react'

import { ContribBoundary } from '@/contrib/react/boundary'
import { Slot as ContribSlot } from '@/contrib/react/slot'
import { useContributions } from '@/contrib/react/use-contributions'
import { isSlashCommandText } from '@/lib/chat-runtime'
import { useKeybindHint } from '@/lib/keybinds/use-keybind-hint'
import { useStoresSelector } from '@/lib/use-session-slice'
import { $sessionStates } from '@/store/session-states'

import type { ComposerBusyAction } from './busy-submit-state'
import { COMPOSER_AREAS, type ComposerFollowUpContribution, type ComposerFollowUpProps } from './contrib'
import { ComposerSessionProvider } from './scope'

/** The `composer.top` banner seam, told which session's composer it sits in: contributions read
 *  it through `useComposerSession` (the SDK door), the runtime id mapped to its stored id. */
export function ComposerTopSlot({ sessionId: id, ...props }: FollowUpInputs & { sessionId?: null | string }) {
  const items = useContributions(COMPOSER_AREAS.followUp)
  const sessionId = id ?? null

  const storedSessionId = useStoresSelector([$sessionStates], () =>
    sessionId ? ($sessionStates.get()[sessionId]?.storedSessionId ?? sessionId) : null
  )

  const value = useMemo(() => ({ sessionId, storedSessionId }), [sessionId, storedSessionId])

  return (
    <ComposerSessionProvider value={value}>
      {props.busy && !props.voiceConversationActive && items.length > 0 && <FollowUps {...props} items={items} />}
      <ContribSlot area={COMPOSER_AREAS.top} />
    </ComposerSessionProvider>
  )
}

interface FollowUpInputs {
  activeQueueSessionKey: string | null
  attachmentCount: number
  hasText: boolean
  pendingReply: boolean
  busyAction: ComposerBusyAction
  awaitingInput: boolean
  blockingPrompt: boolean
  busy: boolean
  busyInputMode: ComposerFollowUpProps['enter']
  canSteer: boolean
  cardWaiting: boolean
  closeTrigger: () => void
  completing: boolean
  composing: boolean
  disabled: boolean
  editing: boolean
  hasComposerPayload: boolean
  replyPaused: boolean
  sendFollowUp: ComposerFollowUpProps['send']
  voiceConversationActive: boolean
}

function followUpsBlocked(props: FollowUpInputs): boolean {
  const card = props.cardWaiting || (props.awaitingInput && !props.blockingPrompt)

  return props.disabled || props.composing || props.editing || card
}

/** What Enter does by default, before checking that this draft allows it. */
function enterMode(props: FollowUpInputs): ComposerFollowUpProps['enter'] {
  if (props.replyPaused || props.blockingPrompt) {
    return 'queue'
  }

  return !props.canSteer && props.busyAction !== 'stop' ? props.busyAction : props.busyInputMode
}

function followUpState(props: FollowUpInputs, slash: boolean) {
  const disabled = slash || followUpsBlocked(props)
  const payload = !disabled && props.hasComposerPayload
  const steer = payload && props.canSteer && !props.replyPaused
  const queue = payload && Boolean(props.activeQueueSessionKey)
  const interrupt = steer || (payload && !props.replyPaused && props.attachmentCount > 0 && props.busyAction === 'interrupt')
  const available = Object.freeze({ steer, interrupt, queue, aside: payload && props.hasText && !props.pendingReply })
  const mode = enterMode(props)
  const enter = disabled || props.completing || (mode && props.hasComposerPayload && !available[mode]) ? null : mode

  return { available, enter }
}

function FollowUps(props: FollowUpInputs & { items: ReturnType<typeof useContributions> }) {
  const sendKey = useKeybindHint('composer.send')
  const queueKey = useKeybindHint('composer.queue')
  const slash = useAuiState(s => isSlashCommandText(s.composer.text))
  const { available, enter } = followUpState(props, slash)
  const shortcuts = {
    steer: available.steer && enter === 'steer' ? sendKey : null,
    interrupt: available.interrupt && enter === 'interrupt' ? sendKey : null,
    queue: available.queue && !props.completing ? (enter === 'queue' ? sendKey : queueKey) : null,
    aside: null
  }

  // A contribution can retain a callback past a tile swap, unload or the end of the turn.
  const current = useRef<ComposerFollowUpProps['send'] | null>(null)
  const send: ComposerFollowUpProps['send'] = action => {
    if (current.current === send && available[action] === true) {
      props.closeTrigger()
      props.sendFollowUp(action)
    }
  }
  useLayoutEffect(() => {
    current.current = send
    return () => {
      current.current = null
    }
  })

  return props.items.map(({ id, source, data }) => {
    const Render = (data as ComposerFollowUpContribution)?.render
    return typeof Render === 'function' && (
      <ContribBoundary id={id} key={`${source}:${id}`} variant="chip">
        <Render available={available} enter={enter} send={send} shortcuts={shortcuts} />
      </ContribBoundary>
    )
  })
}
