import { useStore } from '@nanostores/react'
import { useState } from 'react'
import { useNavigate } from 'react-router'

import { agentSettingsFullHref } from '@/app/agent-settings/settings-routes'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import {
  DropdownMenu,
  DropdownMenuCheckboxItem,
  DropdownMenuContent,
  DropdownMenuItem,
  dropdownMenuRow,
  DropdownMenuSeparator,
  DropdownMenuSub,
  DropdownMenuSubContent,
  DropdownMenuSubTrigger,
  DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { Ear, EarOff, iconSize, Volume2, VolumeX } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { $activeConnectionId } from '@/store/connections'
import { DESKTOP_BUTTON_ACTIONS, recordAction, recordFeatureToggle, recordFeatureUse } from '@/store/desktop-metrics'
import { $activeGatewayProfile } from '@/store/profile'
import { setModelPickerOpen } from '@/store/session'
import { $wakeWord, toggleWakeWord, wakeWordProblem } from '@/store/wake-word'

import { GHOST_ICON_BTN } from '../control-classes'
import { MeetDialog } from '../meet-dialog'
import type { ChatBarState } from '../types'
import { useWakeUnheardNotice } from '../wake-unheard'

import { PORTAL_TIP_DELAY } from './tip'

interface PortalMoreMenuProps {
  autoSpeak: boolean
  disabled: boolean
  model: ChatBarState['model']
  onToggleAutoSpeak: () => void
  profile?: null | string
}

/** The narrow width's `…`: the effort pill and the voice options fold here, so the model name and
 *  its picker keep their room in the lane. */
export function PortalMoreMenu({
  autoSpeak,
  disabled,
  model,
  onToggleAutoSpeak,
  profile
}: PortalMoreMenuProps) {
  const { t } = useI18n()
  const c = t.composer
  const [meetOpen, setMeetOpen] = useState(false)
  const navigate = useNavigate()
  const activeProfile = useStore($activeGatewayProfile)
  const connectionId = useStore($activeConnectionId)
  const wake = useStore($wakeWord)
  // On only while the ear listens; a wake word that could not arm reads off and says why.
  const wakeOn = wake.listening
  const unheard = useWakeUnheardNotice()
  const wakeProblem = unheard || wakeWordProblem(wake)
  const phrase = wake.phrase || 'hey hermes'

  const menu = (
    <DropdownMenu>
      <Tip delayDuration={PORTAL_TIP_DELAY} hoverable label={c.moreOptions} placement="control">
        <DropdownMenuTrigger asChild>
          <Button
            aria-label={c.moreOptions}
            className={cn(GHOST_ICON_BTN, 'portal-composer-more')}
            disabled={disabled}
            size="icon"
            type="button"
            variant="ghost"
          >
            <Codicon name="ellipsis" size="1rem" />
          </Button>
        </DropdownMenuTrigger>
      </Tip>
      <DropdownMenuContent align="end" className="min-w-56">
        <DropdownMenuItem className={dropdownMenuRow} onSelect={() => setModelPickerOpen(true)}>
          <Codicon name="chip" size="0.875rem" />
          <span>{c.changeModel}</span>
        </DropdownMenuItem>
        <DropdownMenuSeparator />
        <DropdownMenuCheckboxItem
          checked={wakeOn}
          className={dropdownMenuRow}
          disabled={wake.pending}
          onSelect={event => {
            event.preventDefault()
            const next = !wakeOn

            void toggleWakeWord().then(() => {
              const landed = $wakeWord.get()

              // Metrics describe what actually happened: a failed start or stop changes nothing.
              if (landed.listening !== next) {
                return
              }

              recordAction(next ? DESKTOP_BUTTON_ACTIONS.voiceWakeWordOn : DESKTOP_BUTTON_ACTIONS.voiceWakeWordOff, 'menu')
              if (next) {
                recordFeatureUse('voice_wake_word_on')
              }

              recordFeatureToggle('wake_word', wakeOn, next)
            })
          }}
        >
          {wakeOn ? <Ear className={iconSize.sm} /> : <EarOff className={iconSize.sm} />}
          <span className="flex min-w-0 flex-col">
            <span>{c.wakeWord(phrase)}</span>
            {wakeProblem ? <span className="portal-composer-voice-hint truncate">{wakeProblem}</span> : null}
          </span>
        </DropdownMenuCheckboxItem>
        <DropdownMenuCheckboxItem
          checked={autoSpeak}
          className={dropdownMenuRow}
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
        >
          {autoSpeak ? <Volume2 className={iconSize.sm} /> : <VolumeX className={iconSize.sm} />}
          <span>{c.speakReplies}</span>
        </DropdownMenuCheckboxItem>
        {model.reasoningMenuContent && model.supportsReasoning !== false && (
          <>
            <DropdownMenuSeparator />
            <DropdownMenuSub>
              <DropdownMenuSubTrigger className={dropdownMenuRow}>
                <Codicon name="brain" size="0.875rem" />
                <span>{t.shell.modelOptions.effort}</span>
              </DropdownMenuSubTrigger>
              <DropdownMenuSubContent className="w-52 p-0" data-model-picker-surface="true">
                {model.reasoningMenuContent}
              </DropdownMenuSubContent>
            </DropdownMenuSub>
          </>
        )}
        <DropdownMenuItem className={dropdownMenuRow} onSelect={() => setMeetOpen(true)}>
          {t.meet.menuItem}
        </DropdownMenuItem>
        <DropdownMenuSeparator />
        <DropdownMenuItem
          className={dropdownMenuRow}
          onSelect={() => {
            void navigate(
              agentSettingsFullHref(
                { connectionId, profile: (profile || activeProfile || 'default').trim() || 'default' },
                'voice'
              )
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

  return (
    <>
      {menu}
      {meetOpen && <MeetDialog onOpenChange={setMeetOpen} open />}
    </>
  )
}
