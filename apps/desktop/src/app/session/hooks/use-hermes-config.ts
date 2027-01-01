import { type MutableRefObject, useCallback, useRef, useState } from 'react'

import { resolveOwnerNow } from '@/api/client'
import { setTerminalFontFamilyFromConfig } from '@/app/right-sidebar/terminal/terminal-font'
import { getHermesConfig, getHermesConfigDefaults } from '@/hermes'
import { BUILTIN_PERSONALITIES, normalizePersonalityValue, personalityNamesFromConfig } from '@/lib/chat-runtime'
import { composerServiceTier } from '@/lib/model-status-label'
import { normalize } from '@/lib/text'
import { noteLiveGrantConfig } from '@/lib/voice-live-grant'
import { $busyInputConfig, busyInputOwnerKey, normalizeBusyInputMode } from '@/store/busy-input-mode'
import { applyComposerPrefsFromConfig } from '@/store/composer-prefs'
import { setDisplayTimestampsFromConfig } from '@/store/display-timestamps'
import { $activeGatewayProfile } from '@/store/profile'
import { localShowReasoning, setShowReasoningFromConfig } from '@/store/reasoning-disclosure'
import {
  $connection,
  $defaultServiceTier
} from '@/store/session'
import {
  getComposerSelectionGeneration,
  getCurrentModelSource,
  setAvailablePersonalities,
  setCurrentFastMode,
  setCurrentPersonality,
  setCurrentReasoningEffort,
  setCurrentServiceTier,
  setDefaultReasoningEffort,
  setIntroPersonality
} from '@/store/session'
import { setShowToolActivityFromConfig } from '@/store/tool-activity'
import { refreshVoiceLiveStatuses } from '@/store/voice-live'
import {
  applyAutoSpeakFromConfig,
  applyBargeInEnabledFromConfig,
  applyBargeInThresholdFromConfig,
  applyThinkingSoundFromConfig,
  applyVoiceEndpointFromConfig,
  applyVoiceInputDeviceFromConfig,
  applyVoiceSilenceMsFromConfig,
  applyVoiceStopPhraseFromConfig,
  rememberVoiceMaxRecordingSeconds
} from '@/store/voice-prefs'
import { setChatFontFamilyFromConfig } from '@/themes/chat-font'

/** config.yaml hands back whatever the user wrote — `reasoning_effort: false`
 *  (or `off`/`no`, which YAML also parses to boolean false) means thinking
 *  disabled, and a bare boolean must not throw on `.trim()`. */
function normalizeConfigEffort(value: unknown): string {
  if (value === false) {
    return 'none'
  }

  if (typeof value !== 'string') {
    return ''
  }

  const effort = normalize(value)

  return effort === 'false' || effort === 'disabled' ? 'none' : effort
}

interface HermesConfigOptions {
  activeSessionIdRef: MutableRefObject<string | null>
}

export function useHermesConfig({ activeSessionIdRef }: HermesConfigOptions) {
  const [sttEnabled, setSttEnabled] = useState(true)
  const profileRefreshEpochRef = useRef(0)

  const refreshHermesConfig = useCallback(
    async (force = false, shouldPublish: () => boolean = () => true) => {
      if (force) {
        profileRefreshEpochRef.current += 1
      }

      const profileRefreshEpoch = profileRefreshEpochRef.current
      const selectionGeneration = getComposerSelectionGeneration()
      const connection = $connection.get()
      const profile = $activeGatewayProfile.get()

      // The ambient owner the unscoped config read below goes to.
      const owner = resolveOwnerNow()

      try {
        const [config, defaults] = await Promise.all([getHermesConfig(), getHermesConfigDefaults().catch(() => ({}))])

        const canPublish = () => profileRefreshEpochRef.current === profileRefreshEpoch && shouldPublish()

        if (!canPublish()) {
          return
        }

        // A take from this owner starts on the cap even if its own config read fails. Only
        // the publishing attempt writes it: a superseded one holds an older config.
        rememberVoiceMaxRecordingSeconds(owner, config)

        const personality = normalizePersonalityValue(
          typeof config.display?.personality === 'string' ? config.display.personality : ''
        )

        if (!canPublish()) {
          return
        }

        setIntroPersonality(personality)
        // Active sessions keep their per-session value; standalone falls back to config.
        setCurrentPersonality(prev => (activeSessionIdRef.current ? prev || personality : personality))
        setAvailablePersonalities([
          ...new Set([
            'none',
            ...BUILTIN_PERSONALITIES,
            ...personalityNamesFromConfig(defaults),
            ...personalityNamesFromConfig(config)
          ])
        ])

        const reasoning = normalizeConfigEffort(config.agent?.reasoning_effort)
        const tier = composerServiceTier(config.agent?.service_tier)

        // Publish the profile default regardless of whether the composer is
        // reseeded below: picker rows and preset application resolve "the
        // default" from here, so a manual model pick must not leave them
        // rendering/applying Hermes' built-in medium over the user's config.
        if (!canPublish()) {
          return
        }

        setDefaultReasoningEffort(reasoning)
        $defaultServiceTier.set(tier)

        const shouldSeedComposer =
          !activeSessionIdRef.current &&
          getComposerSelectionGeneration() === selectionGeneration &&
          (force || getCurrentModelSource() !== 'manual')

        if (shouldSeedComposer) {
          if (!canPublish()) {
            return
          }

          setCurrentReasoningEffort(reasoning)
          setCurrentFastMode(tier === 'priority' || tier === 'ultrafast')
          setCurrentServiceTier(tier)
        }

        if (!canPublish()) {
          return
        }

        if (!canPublish()) {
          return
        }

        setSttEnabled(config.stt?.enabled !== false)

        if (!canPublish()) {
          return
        }

        if ($connection.get() === connection && $activeGatewayProfile.get() === profile) {
          $busyInputConfig.set({
            owner: busyInputOwnerKey(connection?.connectionId, profile),
            connection,
            mode: normalizeBusyInputMode(config.display?.busy_input_mode)
          })
        }

        setDisplayTimestampsFromConfig(config.display?.timestamps)
        setShowReasoningFromConfig(localShowReasoning(config.display))
        setShowToolActivityFromConfig(config.display?.tool_progress)
        setTerminalFontFamilyFromConfig(config.terminal?.font_family)
        setChatFontFamilyFromConfig(config.desktop?.font_family)

        if (!canPublish()) {
          return
        }

        applyAutoSpeakFromConfig(config)
        applyComposerPrefsFromConfig(config)
        applyVoiceStopPhraseFromConfig(config, defaults)
        applyBargeInEnabledFromConfig(config)
        applyBargeInThresholdFromConfig(config)
        applyThinkingSoundFromConfig(config)
        applyVoiceSilenceMsFromConfig(config, defaults)
        applyVoiceEndpointFromConfig(config)
        applyVoiceInputDeviceFromConfig(config)
        noteLiveGrantConfig(JSON.stringify(config.voice ?? {}))
        // Resolved server-side (mode + whether a key resolves); non-critical.
        void refreshVoiceLiveStatuses().catch(() => undefined)
      } catch {
        // Config is nice-to-have; chat still works without it.
      }
    },
    [activeSessionIdRef]
  )

  return { refreshHermesConfig, sttEnabled }
}
