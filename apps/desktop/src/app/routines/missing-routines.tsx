import { useEffect, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'

import { useAgentLabel, useMachineLabel } from './routine-parts'
import type { MissingRoutines, RoutineSource } from './routine-source'
import { type RoutinesCopy, useRoutinesCopy } from './routines-copy'

/** A machine that answers at once is not worth a "loading" line. */
const LOADING_LINE_AFTER_MS = 1500

const MACHINE_WORDS = {
  failed: 'failed',
  loading: 'loading',
  'not-connected': 'notConnected',
  'signed-out': 'signedOut'
} as const satisfies Record<Exclude<MissingRoutines['reason'], 'agent'>, keyof RoutinesCopy['missing']>

interface MissingRoutinesNoticeProps {
  source: RoutineSource
  /** Ask this window's own machine again (its sign-in is the window's). */
  onRetryOwn: (signedOut: boolean) => Promise<void>
}

/** Whose routines the list is missing and why, one line each, over the routines that did load. */
export function MissingRoutinesNotice({ onRetryOwn, source }: MissingRoutinesNoticeProps) {
  if (!source.missing.length) {
    return null
  }

  return (
    <ul className="routines-missing" role="status">
      {source.missing.map(entry => (
        <MissingLine
          entry={entry}
          // Keyed by the reason too: a machine that starts loading gets its own grace period.
          key={[entry.connectionId, entry.agent, entry.reason].join('\u0000')}
          onRetry={() =>
            entry.connectionId === null
              ? onRetryOwn(entry.reason === 'signed-out')
              : source.retryMachine(entry.connectionId)
          }
        />
      ))}
    </ul>
  )
}

function MissingLine({ entry, onRetry }: { entry: MissingRoutines; onRetry: () => Promise<void> }) {
  const { t } = useI18n()
  const copy = useRoutinesCopy()
  const agentLabel = useAgentLabel()
  const machineLabel = useMachineLabel()
  const [asking, setAsking] = useState(false)
  const { agent, connectionId, outdated, reason } = entry
  const loading = reason === 'loading'
  const [shown, setShown] = useState(!loading)

  useEffect(() => {
    const timer = window.setTimeout(() => setShown(true), LOADING_LINE_AFTER_MS)

    return () => window.clearTimeout(timer)
  }, [])

  if (!shown) {
    return null
  }

  const machine = machineLabel(connectionId)

  const words =
    reason === 'agent'
      ? copy.missing.agent([agentLabel(agent ?? '', connectionId), machine].filter(Boolean).join(' · '))
      : copy.missing[outdated ? 'outdated' : MACHINE_WORDS[reason]](machine)

  const action =
    { 'not-connected': t.common.connect, 'signed-out': t.prompts.reconnect }[reason as string] ?? t.common.retry

  return (
    <li>
      <Codicon
        aria-hidden
        className="routines-missing-icon"
        name={loading ? 'loading' : 'warning'}
        spinning={loading}
      />
      <p>{words}</p>
      {!loading && (
        <Button
          loading={asking}
          onClick={() => {
            setAsking(true)
            void onRetry().finally(() => setAsking(false))
          }}
          size="sm"
          variant="secondary"
        >
          {action}
        </Button>
      )}
    </li>
  )
}
