import type { ApprovalsCompareResult } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import { $activeConnectionId } from '@/store/connections'
import { requestGatewayForAgent } from '@/store/gateway'
import { $settingsScopeProfile } from '@/store/settings-scope'

const MODES = ['manual', 'smart', 'off'] as const
const OUTCOMES = ['run', 'ask', 'block', 'unknown'] as const

/**
 * Read-only preview of each approval mode against the profile's recent approval decisions
 * (`approvals.compare`). It never changes the mode: picking one stays the radio's job above.
 */
export function ApprovalModeCompare({ currentMode }: { currentMode: string }) {
  const profile = useStore($settingsScopeProfile)
  const connectionId = useStore($activeConnectionId)

  // Drop the previous preview and any in-flight response when Settings changes scope.
  return (
    <ScopedPreview
      connectionId={connectionId}
      currentMode={currentMode}
      key={JSON.stringify([connectionId, profile])}
      profile={profile}
    />
  )
}

function ScopedPreview({
  connectionId,
  currentMode,
  profile
}: {
  connectionId: null | string
  currentMode: string
  profile: string
}) {
  const { t } = useI18n()
  const copy = t.shell.approvalMode
  const labels = copy.compare
  const [state, setState] = useState<'idle' | 'loading' | 'failed'>('idle')
  const [result, setResult] = useState<ApprovalsCompareResult | null>(null)

  const load = async () => {
    setResult(null)
    setState('loading')

    try {
      setResult(
        await requestGatewayForAgent<ApprovalsCompareResult>(
          connectionId,
          profile,
          'approvals.compare',
          { limit: 10 },
          undefined,
          undefined,
          { spawnPriority: 'foreground' }
        )
      )
      setState('idle')
    } catch {
      setState('failed')
    }
  }

  return (
    <div className="portal-safety-compare" data-testid="approval-mode-compare">
      <div className="portal-safety-compare-head">
        <div>
          <div className="portal-safety-mode-title">{labels.title}</div>
          <div className="portal-safety-mode-description">{labels.description}</div>
        </div>
        <Button disabled={state === 'loading'} onClick={() => void load()} variant="secondary">
          {state === 'loading' ? labels.loading : labels.action}
        </Button>
      </div>
      {state === 'failed' && <p role="alert">{labels.failed}</p>}
      {result && result.total === 0 && <p>{labels.empty}</p>}
      {result && result.total > 0 && (
        <table className="portal-safety-compare-table">
          <caption>{labels.summary(result.total)}</caption>
          <thead>
            <tr>
              <th scope="col">{copy.title}</th>
              {OUTCOMES.map(outcome => (
                <th key={outcome} scope="col">
                  {labels[outcome]}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {MODES.map(mode => (
              <tr aria-current={mode === currentMode ? 'true' : undefined} key={mode}>
                <th scope="row">{copy[mode]}</th>
                {OUTCOMES.map(outcome => (
                  <td key={outcome}>{result.modes[mode][outcome]}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {result && result.total > 0 && <p className="portal-safety-mode-description">{labels.unknownHint}</p>}
    </div>
  )
}
