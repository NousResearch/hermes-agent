import { useCallback, useEffect, useState } from 'react'

import { StatusRow } from '@/components/chat/status-row'
import { StatusSection } from '@/components/chat/status-section'
import { Codicon } from '@/components/ui/codicon'
import { Dialog, DialogContent, DialogDescription, DialogTitle } from '@/components/ui/dialog'
import { useI18n } from '@/i18n'
import { $gatewayState } from '@/store/session'

import { fetchGoalBriefings, type GoalBriefings, type OpenedBriefing, openGoalBriefing } from './goal-briefings'

/** Briefings per tracked goal of the chat on screen, re-read on chat change, window focus (reports
 *  are linked from `hermes goals link` in another process), gateway reconnect and after an open (the
 *  resume target moves). A stale answer for a chat the user already left never paints. */
export function useGoalBriefings(storedSessionId: null | string): { goals: GoalBriefings[]; reload: () => void } {
  const [state, setState] = useState<{ goals: GoalBriefings[]; id: null | string }>({ goals: [], id: null })
  const [generation, setGeneration] = useState(0)
  const reload = useCallback(() => setGeneration(value => value + 1), [])

  useEffect(() => {
    if (!storedSessionId) {
      return
    }

    let latest = 0
    let live = true

    const load = () => {
      const token = ++latest

      fetchGoalBriefings(storedSessionId).then(
        goals => {
          if (live && token === latest && goals) {
            setState({ goals, id: storedSessionId })
          }
        },
        () => {
          if (live && token === latest) {
            setState({ goals: [], id: storedSessionId })
          }
        }
      )
    }

    load()
    window.addEventListener('focus', load)

    const unlistenGateway = $gatewayState.listen((next, previous) => {
      if (next === 'open' && previous !== 'open') {
        load()
      }
    })

    return () => {
      live = false
      window.removeEventListener('focus', load)
      unlistenGateway()
    }
  }, [storedSessionId, generation])

  return { goals: state.id === storedSessionId ? state.goals : [], reload }
}

interface GoalBriefingsSectionProps {
  goal: GoalBriefings
  onOpened: () => void
  storedSessionId: string
}

export function GoalBriefingsSection({ goal, onOpened, storedSessionId }: GoalBriefingsSectionProps) {
  const { t } = useI18n()
  const copy = t.relatedChats.briefings
  const [opened, setOpened] = useState<null | OpenedBriefing>(null)
  const [failure, setFailure] = useState<null | string>(null)
  const [busy, setBusy] = useState(false)
  const resumeLabel = goal.briefings.find(briefing => briefing.ref === goal.resume)?.label

  const open = useCallback(
    (preferred: null | string) => {
      setBusy(true)
      setFailure(null)
      openGoalBriefing(storedSessionId, goal.id, preferred).then(
        result => {
          setBusy(false)
          setOpened(result)
          onOpened()
        },
        (error: unknown) => {
          setBusy(false)
          setFailure(error instanceof Error && error.message ? error.message : copy.openFailed)
          onOpened()
        }
      )
    },
    [copy.openFailed, goal.id, onOpened, storedSessionId]
  )

  return (
    <StatusSection
      defaultCollapsed={false}
      icon={<Codicon name="book" size="0.85rem" />}
      label={copy.label(goal.title, goal.briefings.length)}
    >
      <StatusRow
        leading={<Codicon name="debug-continue" size="0.8rem" />}
        onActivate={busy ? undefined : () => open(goal.resume ?? null)}
      >
        <span className="truncate" data-goal-briefing-resume={goal.id}>
          {resumeLabel ? copy.resume(resumeLabel) : copy.openNext}
        </span>
      </StatusRow>
      {goal.briefings.map(briefing => (
        <StatusRow
          key={briefing.ref}
          leading={<Codicon name={briefing.available ? 'file' : 'circle-slash'} size="0.8rem" />}
          onActivate={busy ? undefined : () => open(briefing.ref)}
        >
          <span
            aria-label={copy.open(briefing.label)}
            className={briefing.available ? 'truncate' : 'truncate text-muted-foreground/70'}
            data-goal-briefing={briefing.ref}
          >
            {briefing.label}
          </span>
          <span className="ml-1.5 shrink-0 text-muted-foreground/70">
            · {briefing.available ? (briefing.opened_at ? copy.read : copy.unread) : copy.unavailable}
          </span>
        </StatusRow>
      ))}
      {failure ? (
        <StatusRow leading={<Codicon name="warning" size="0.8rem" />}>
          <span className="min-w-0 truncate text-muted-foreground" data-goal-briefing-error={goal.id} title={failure}>
            {copy.notMarked(failure)}
          </span>
        </StatusRow>
      ) : null}
      <Dialog onOpenChange={next => !next && setOpened(null)} open={opened !== null}>
        <DialogContent className="max-h-[80vh] max-w-2xl overflow-hidden" data-goal-briefing-viewer={opened?.ref}>
          <DialogTitle>{opened?.label}</DialogTitle>
          <DialogDescription>
            {opened?.fell_through ? copy.fellThrough(goal.title) : copy.viewerHint(goal.title)}
          </DialogDescription>
          <pre className="max-h-[60vh] overflow-auto whitespace-pre-wrap text-sm">{opened?.text}</pre>
        </DialogContent>
      </Dialog>
    </StatusSection>
  )
}
