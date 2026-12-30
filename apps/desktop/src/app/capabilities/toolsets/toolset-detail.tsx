import { compactNumber } from '@hermes/shared'
import { useState } from 'react'
import { useNavigate } from 'react-router'

import { Button } from '@/components/ui/button'
import { type ProfileScope, profileScopeKey } from '@/hermes'
import { useI18n } from '@/i18n'
import { usePortalShell } from '@/store/shell-variant'
import type { ToolsetInfo } from '@/types/hermes'

import { ToolChip } from '../../master-detail'
import { PanelPill } from '../../overlays/panel'
import { SETTINGS_ROUTE } from '../../routes'
import { BrowserRealProfilePanel } from '../../settings/browser-real-profile-panel'
import { ComputerUsePanel } from '../../settings/computer-use-panel'
import { asText, toolNames, toolsetDisplayLabel } from '../../settings/helpers'
import { TerminalBackendPanel } from '../../settings/terminal-backend-panel'
import { ToolsetConfigPanel } from '../../settings/toolset-config-panel'
import { DetailHeader } from '../primitives'

export function ToolsetDetail({
  toolset,
  toolCalls,
  onConfiguredChange,
  profile,
  configure = true,
  embedded = false
}: {
  toolset: ToolsetInfo
  toolCalls: Record<string, number>
  onConfiguredChange?: () => void
  profile?: ProfileScope
  configure?: boolean
  /** Inside a list row that already shows the name, description and tools: only the settings below them. */
  embedded?: boolean
}) {
  const { t } = useI18n()
  const navigate = useNavigate()
  const portal = usePortalShell()
  const tools = toolNames(toolset)
  const label = toolsetDisplayLabel(toolset)
  const [setupRevision, setSetupRevision] = useState(0)
  const [revision, setRevision] = useState(0)

  return (
    <>
      {/* "Configured" as a resting state is noise — only the warn state earns a pill. */}
      {!embedded && (
        <DetailHeader
          description={asText(toolset.description) || t.skills.noDescription}
          pills={!toolset.configured && <PanelPill tone="warn">{t.skills.needsKeys}</PanelPill>}
          title={label}
        />
      )}
      {!embedded && tools.length > 0 && (
        <div className="flex flex-wrap gap-1">
          {tools.map(name => (
            <ToolChip key={name}>
              {name}
              {(toolCalls[name] ?? 0) > 0 && (
                <span className="ml-1 text-(--ui-text-quaternary)">×{compactNumber(toolCalls[name])}</span>
              )}
            </ToolChip>
          ))}
        </div>
      )}
      {configure && toolset.name === 'vision' && (
        // Vision has no provider matrix — model resolution runs through the
        // auxiliary model config. Point at the actual home (Settings → Models,
        // aux "vision" row) via an internal deep link instead of leaving the
        // detail pane empty.
        <div className="grid gap-1.5">
          <p className="text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)">
            {t.skills.visionModelHint}
          </p>
          <div>
            <Button
              onClick={() => {
                const query = new URLSearchParams({ tab: 'config:model', aux: 'vision' })

                // Classic has no per-agent settings page: its link is main's, to the app's Settings.
                if (portal && profile) {
                  query.set('agentProfile', typeof profile === 'string' ? profile : (profile.profile ?? 'default'))
                  query.set('panel', 'settings')

                  if (typeof profile === 'object' && profile.connectionId) {
                    query.set('connection', profile.connectionId)
                  }
                }

                navigate(`${SETTINGS_ROUTE}?${query}`)
              }}
              size="xs"
              variant="textStrong"
            >
              {t.skills.visionModelLink}
            </Button>
          </div>
        </div>
      )}
      {configure && toolset.name === 'computer_use' && (
        <ComputerUsePanel
          key={profileScopeKey(profile)}
          onConfiguredChange={onConfiguredChange}
          onTargetChange={() => setRevision(value => value + 1)}
          profile={profile}
          setupRevision={setupRevision}
        />
      )}
      {/* Real-profile consent toggle ABOVE the backend/provider matrix — the
          config option users kept missing because its only GUI home was the
          generic Settings → Config editor. */}
      {configure && toolset.name === 'browser' && <BrowserRealProfilePanel profile={profile} />}
      {configure && toolset.name === 'terminal' && (
        <TerminalBackendPanel
          key={profileScopeKey(profile)}
          onConfiguredChange={onConfiguredChange}
          profile={profile}
        />
      )}
      {configure && (
        <ToolsetConfigPanel
          key={`${toolset.name}:${profileScopeKey(profile)}`}
          onConfiguredChange={onConfiguredChange}
          profile={profile}
          onSetupComplete={toolset.name === 'computer_use' ? () => setSetupRevision(value => value + 1) : undefined}
          refreshKey={toolset.name === 'computer_use' ? revision : undefined}
          toolset={toolset.name}
        />
      )}
    </>
  )
}
