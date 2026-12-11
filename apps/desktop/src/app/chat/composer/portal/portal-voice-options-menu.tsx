import { useStore } from '@nanostores/react'
import { useNavigate } from 'react-router'

import { agentSettingsFullHref } from '@/app/agent-settings/settings-routes'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  dropdownMenuRow,
  DropdownMenuSeparator,
  DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'
import { $activeConnectionId } from '@/store/connections'
import { DESKTOP_BUTTON_ACTIONS, recordAction, recordFeatureToggle, recordFeatureUse } from '@/store/desktop-metrics'
import { $activeGatewayProfile } from '@/store/profile'
import { $wakeWord, toggleWakeWord, wakeWordProblem } from '@/store/wake-word'

import { GHOST_ICON_BTN } from '../control-classes'

import { PORTAL_TIP_DELAY } from './tip'

/** The hint copy echoes the configured phrase: "hey hermes" reads as "Hey Hermes". */
function titleCasePhrase(phrase: string) {
  return phrase.replace(/\b\p{L}/gu, letter => letter.toUpperCase())
}

interface PortalVoiceOptionsMenuProps {
  autoSpeak: boolean
  disabled: boolean
  onToggleAutoSpeak: () => void
  profile?: null | string
}

/**
 * The split `▾` beside the mic: wake word and read-aloud toggles, then the way to the agent's
 * Voice settings. The engine picker and its missing-key banner live THERE now, not in this tray —
 * a quick toggle should not become a configuration surface.
 */
export function PortalVoiceOptionsMenu({ autoSpeak, disabled, onToggleAutoSpeak, profile }: PortalVoiceOptionsMenuProps) {
  const { t } = useI18n()
  const c = t.composer
  const navigate = useNavigate()
  const wake = useStore($wakeWord)
  const activeProfile = useStore($activeGatewayProfile)
  const connectionId = useStore($activeConnectionId)
  const phrase = wake.phrase || 'hey hermes'
  // On means the ear really listens. A wake word config has on but that could not arm (mic
  // refused, engine unavailable) reads off and says why, as the classic ear does.
  const wakeOn = wake.listening
  const wakeProblem = wakeWordProblem(wake)

  return (
    <DropdownMenu
      onOpenChange={open => {
        if (open) {
          recordAction(DESKTOP_BUTTON_ACTIONS.composerVoiceOptions, 'click')
        }
      }}
    >
      <Tip delayDuration={PORTAL_TIP_DELAY} hoverable label={c.voiceOptions} placement="control">
        <DropdownMenuTrigger asChild>
          <Button
            aria-label={c.voiceOptions}
            className={cn(GHOST_ICON_BTN, 'portal-composer-voice-toggle')}
            disabled={disabled}
            size="icon"
            type="button"
            variant="ghost"
          >
            <Codicon name="chevron-down" size="0.75rem" />
          </Button>
        </DropdownMenuTrigger>
      </Tip>
      <DropdownMenuContent align="end" className="min-w-56">
        <DropdownMenuItem
          aria-checked={wakeOn}
          className={cn(dropdownMenuRow, 'portal-composer-voice-row')}
          disabled={disabled || wake.pending}
          onSelect={event => {
            event.preventDefault()
            const next = !wakeOn

            void toggleWakeWord().then(() => {
              const landed = $wakeWord.get()

              // Record only a confirmed state change; a failed start or stop reports nothing.
              if (landed.listening !== next) {
                return
              }

              recordAction(
                next ? DESKTOP_BUTTON_ACTIONS.voiceWakeWordOn : DESKTOP_BUTTON_ACTIONS.voiceWakeWordOff,
                'menu'
              )
              if (next) {
                recordFeatureUse('voice_wake_word_on')
              }

              recordFeatureToggle('wake_word', wakeOn, next)
            })
          }}
          role="menuitemcheckbox"
        >
          <span aria-hidden className="sw portal-composer-switch" />
          <span className="min-w-0 flex-1">
            <span className="block">{c.wakeWordLabel}</span>
            <span className="portal-composer-voice-hint">{wakeProblem || c.wakeWordHint(titleCasePhrase(phrase))}</span>
          </span>
        </DropdownMenuItem>
        <DropdownMenuItem
          aria-checked={autoSpeak}
          className={cn(dropdownMenuRow, 'portal-composer-voice-row')}
          disabled={disabled}
          onSelect={event => {
            event.preventDefault()
            const next = !autoSpeak

            recordAction(
              next ? DESKTOP_BUTTON_ACTIONS.voiceReadAloudOn : DESKTOP_BUTTON_ACTIONS.voiceReadAloudOff,
              'menu'
            )
            if (next) {
              recordFeatureUse('voice_read_aloud_on')
            }

            recordFeatureToggle('read_aloud', autoSpeak, next)
            onToggleAutoSpeak()
          }}
          role="menuitemcheckbox"
        >
          <span aria-hidden className="sw portal-composer-switch" />
          <span className="min-w-0 flex-1">{c.speakReplies}</span>
        </DropdownMenuItem>
        <DropdownMenuSeparator />
        <DropdownMenuItem
          className={dropdownMenuRow}
          onSelect={() => {
            void navigate(
              agentSettingsFullHref({ connectionId, profile: (profile || activeProfile || 'default').trim() || 'default' }, 'voice')
            )
          }}
        >
          <span>{c.voiceSettings}</span>
          <span aria-hidden className="ms-auto text-(--ui-text-tertiary)">
            ›
          </span>
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  )
}
