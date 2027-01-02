import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'
import { type KeyboardEvent, useId, useRef } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Textarea } from '@/components/ui/textarea'
import { useI18n } from '@/i18n'
import { askHermes, type AskOwner } from '@/store/ask-hermes'
import { useMachineState } from '@/store/machine-status'
import { $desktopOnboarding, startManualOnboarding } from '@/store/onboarding'
import { $signUpRequired } from '@/store/visitor-access'

import { agentMachine } from '../agent-settings/landing'
import { useAskDestination } from '../command-palette/ask-destination'
import { useActiveRouteConnectionId } from '../shell/approval-owner'

import { useRoutineAskCopy } from './routine-ask-copy'
import { useMachineLabel } from './routine-parts'

/** The words typed so far. Kept outside the page, so leaving Routines and coming back loses nothing. */
export const $routineAskText = atom('')

/** Why `owner` cannot be asked now, as far as the app already knows; null when it can. */
function useBlocked(owner: AskOwner): 'connecting' | 'model' | 'offline' | null {
  const state = useMachineState(owner.connectionId)
  const { configured } = useStore($desktopOnboarding)
  // The setup check speaks for the machine this window is on, not for another one's agents.
  const here = agentMachine(owner.connectionId) === agentMachine(useActiveRouteConnectionId())

  if (state === 'closed' || state === 'error') {
    return 'offline'
  }

  return state === 'connecting' ? 'connecting' : here && configured === false ? 'model' : null
}

/** First on the Routines page: say what should happen and when, and Enter sends it to the agent New chat starts
 *  (store/ask-hermes.ts), which saves the routine with its own tool. The form stays behind New routine. */
export function RoutineAskField({ showExamples }: { showExamples: boolean }) {
  const { t } = useI18n()
  const copy = useRoutineAskCopy()
  const destination = useAskDestination()
  const blocked = useBlocked(destination.owner)
  const machineLabel = useMachineLabel()
  const signUpRequired = useStore($signUpRequired)
  const text = useStore($routineAskText)
  const field = useRef<HTMLTextAreaElement>(null)
  const noteId = useId()

  if (signUpRequired) {
    return null
  }

  const ready = !blocked && Boolean(text.trim())
  const { connectionId } = destination.owner
  const machine = (agentMachine(connectionId) !== 'local' && machineLabel(connectionId)) || 'Hermes'

  const send = () => {
    if (ready) {
      $routineAskText.set('')
      askHermes(copy.request(text.trim()), destination.owner)
    }
  }

  const onKeyDown = (event: KeyboardEvent) => {
    // Enter also accepts a word in an input method (229: Safari reports it after the composition ends).
    if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing && event.keyCode !== 229) {
      event.preventDefault()
      send()
    }
  }

  // Connecting is over in a moment at every start: it is worth a line only to someone about to send.
  const note =
    blocked === 'model' ? copy.noModel : blocked === 'offline' || (blocked && text) ? copy.offline(machine) : ''

  return (
    <div className="routines-ask">
      <div className="routines-ask-box">
        <Textarea
          aria-describedby={note ? noteId : undefined}
          aria-label={copy.label}
          className="field-sizing-content"
          onChange={event => $routineAskText.set(event.target.value)}
          onKeyDown={onKeyDown}
          placeholder={copy.placeholder}
          ref={field}
          rows={1}
          size="lg"
          value={text}
        />
        {ready && (
          <Button aria-label={t.common.send} onClick={send} size="icon" type="button">
            <Codicon name="arrow-up" />
          </Button>
        )}
      </div>
      {note ? (
        <div className="routines-ask-note" id={noteId} role="status">
          <Codicon aria-hidden name="warning" />
          <p>{note}</p>
          {blocked === 'model' && (
            <Button onClick={() => startManualOnboarding()} size="sm" type="button" variant="secondary">
              {copy.connectModel}
            </Button>
          )}
        </div>
      ) : (
        destination.label && <p className="routines-field-note">{copy.goesTo(destination.label)}</p>
      )}
      {showExamples && !text && (
        <div className="routines-ask-examples">
          {copy.examples.map(example => (
            <button
              key={example}
              onClick={() => {
                $routineAskText.set(example)
                field.current?.focus()
              }}
              type="button"
            >
              {example}
            </button>
          ))}
        </div>
      )}
    </div>
  )
}
