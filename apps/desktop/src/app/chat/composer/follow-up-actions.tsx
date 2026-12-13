import { Button } from '@/components/ui/button'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { ArrowUpRight, CornerDownRight, Layers3, MessageQuestion } from '@/lib/icons'
import { useKeybindHint } from '@/lib/keybinds/use-keybind-hint'
import type { BusyInputMode } from '@/store/busy-input-mode'

const actions = [
  ['steer', CornerDownRight, 'text-(--ui-green)'],
  ['queue', Layers3, 'text-(--ui-blue)'],
  ['aside', MessageQuestion, 'text-(--ui-purple)'],
  ['interrupt', ArrowUpRight, 'text-(--ui-orange)']
] as const

interface FollowUpProps {
  busy: boolean
  hasComposerPayload: boolean
  canSteer: boolean
  canQueue: boolean
  canAsk: boolean
  disabled: boolean
  enter: BusyInputMode | null
  completing: boolean
  cardWaiting: boolean
  composing: boolean
  editing: boolean
  voiceConversationActive: boolean
  onAction: (action: BusyInputMode | 'aside') => void
}

export function FollowUpActions(props: FollowUpProps) {
  const { busy, canSteer, canQueue, canAsk, enter, completing, onAction } = props
  const { t } = useI18n()
  const copy = t.composer.followUp
  const sendKey = useKeybindHint('composer.send')
  const queueKey = useKeybindHint('composer.queue')

  if (!busy || props.voiceConversationActive) {
    return null
  }

  const disabled = props.disabled || props.composing || props.cardWaiting || props.editing
  const available = { steer: canSteer, queue: canQueue, aside: canAsk, interrupt: canSteer }
  const hints = {
    steer: t.composer.commandDescs['/steer'],
    queue: copy.queueHint,
    aside: t.composer.commandDescs['/btw'],
    interrupt: copy.interruptHint
  }

  return (
    <div aria-label={copy.group} className="flex flex-wrap items-center gap-1" role="group">
      {actions.map(([id, Icon, tone]) => {
        const enabled = !disabled && available[id]
        const current = !disabled && !completing && enter === id && (enabled || !props.hasComposerPayload)
        const shortcut = current && enabled ? sendKey : enabled && !completing && id === 'queue' ? queueKey : null

        return (
          <Tip key={id} label={hints[id]} placement="control">
            <Button
              aria-current={current || undefined}
              aria-description={hints[id]}
              aria-label={copy[id]}
              className={current ? 'disabled:opacity-80' : undefined}
              disabled={!enabled}
              onClick={() => onAction(id)}
              onMouseDown={event => event.preventDefault()}
              size="xs"
              type="button"
              variant={current ? 'chip' : 'ghost'}
            >
              <Icon aria-hidden className={tone} />
              {copy[id]}
              {shortcut && <kbd className="font-sans opacity-75" dir="ltr">{shortcut}</kbd>}
              {id === 'aside' && <span className="opacity-75" dir="ltr">/btw</span>}
            </Button>
          </Tip>
        )
      })}
    </div>
  )
}
