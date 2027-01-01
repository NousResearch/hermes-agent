import { useComposerRuntime } from '@assistant-ui/react'
import { useStore } from '@nanostores/react'
import { type ReactNode, useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react'

import { getCatalogProfiles } from '@/api/profiles'
import { useMarketCopy } from '@/app/capabilities/agents/market-copy'
import { type HeldExchangeProps, useHeldExchangeShown } from '@/app/discovery/held-exchange'
import { LandingGreeting } from '@/app/discovery/starter-ideas'
import { useVoiceCallSpoken } from '@/components/assistant-ui/thread/voice-spoken-lines'
import { $introHoldsThread } from '@/components/onboarding/first-run/intro'
import { AgentOrb } from '@/components/ui/agent-orb'
import { sanitizeComposerInput } from '@/lib/composer-input-sanitize'
import { useStoreSelector } from '@/lib/use-session-slice'
import { $botMeta, $lastRoster } from '@/plugins/hermes-bots/data'
import { hydrateRosterBot } from '@/plugins/hermes-bots/row-helpers'
import type { RosterRow } from '@/plugins/hermes-bots/types'
import { $agentStarters, agentStartersKey, ensureAgentStarters } from '@/store/agent-starters'
import { $backdrop } from '@/store/backdrop'
import { $checkInDue } from '@/store/check-in'
import { $fleetRoster } from '@/store/fleet-roster'
import { $launchRestore } from '@/store/launch-restore'
import { $introView } from '@/store/onboarding-intro'
import { machineOrderKey } from '@/store/portal-agent-order'
import { $profiles } from '@/store/profile'
import { $freshDraftKey, $freshDraftReady } from '@/store/session'
import { $setupGuideOnboarding } from '@/store/shell-policy'
import { usePortalShell } from '@/store/shell-variant'
import { $signUpRequired } from '@/store/visitor-access'
import { isMainWindow } from '@/store/windows'

import { type ComposerTarget, requestComposerReplaceDraft } from './composer/focus'
import { useDraftOwner } from './sidebar/provisional-chats'
import { agentLabel, useSimplifiedOwner } from './sidebar/use-simplified-agents'

/** Classic's first-run intro on the main window's primary chat; the redesign's setup guide
 *  replaces it, so none of it holds the thread or marks the guide as arrived there. */
export function useClassicIntro(isPrimary: boolean) {
  const setupGuide = useStore($setupGuideOnboarding)
  const classicPrimary = !setupGuide && isPrimary && isMainWindow()
  const introHoldsThread = useStore($introHoldsThread) && classicPrimary
  const guideStarted = useStoreSelector($introView, view => view === 'intro' || view === 'ended') && !setupGuide

  return { classicPrimary, guideStarted, introHoldsThread }
}

interface LaunchDraftInput {
  activeSessionId: null | string
  isPrimary: boolean
  messagesEmpty: boolean
  selectedSessionId: null | string
}

/**
 * What the launch shows before the gateway has opened. The store says a new chat's draft is ready
 * only from then on, so until a chat has been open the launch lays the new chat out itself: the
 * composer must not move under what is already being typed. A launch that reopens the last chat shows
 * that chat loading instead (`$launchRestore`).
 */
export function useLaunchDraft({ activeSessionId, isPrimary, messagesEmpty, selectedSessionId }: LaunchDraftInput) {
  const ready = useStore($freshDraftReady)
  const restore = useStore($launchRestore)
  const draftKey = useStore($freshDraftKey)
  const [launchKey] = useState(draftKey)
  const launchingRef = useRef(isPrimary)
  const chatOpen = Boolean(activeSessionId || selectedSessionId) || !messagesEmpty

  if (ready || chatOpen) {
    launchingRef.current = false
  }

  const held = isPrimary && restore !== 'settled' && !chatOpen && draftKey === launchKey

  return {
    freshDraftReady: (ready || launchingRef.current) && !held,
    reopening: held && restore === 'pending'
  }
}

export function useChatLanding(
  showIntro: boolean,
  onboarding: boolean,
  setup: boolean,
  personality?: string,
  seed?: number
) {
  const enabled = usePortalShell()
  const centered = enabled && showIntro && !onboarding && !setup

  return { centered, intro: showIntro && !centered ? { personality, seed } : undefined }
}

function useDraftAgent() {
  const draft = useDraftOwner()
  const owner = useSimplifiedOwner()
  const connectionId = draft.connectionId ?? owner
  const { profile } = draft
  const profiles = useStore($profiles)
  const fleet = useStore($fleetRoster)
  const checkIn = useStore($checkInDue)
  const signUp = useStore($signUpRequired)
  // The profile list can land before the richer roster after an agent is created.
  // It only describes this machine; never borrow a same-named profile from it.
  const sameMachine = machineOrderKey(connectionId) === machineOrderKey(owner)
  const local = sameMachine ? profiles.find(row => row.name === profile) : undefined
  const remoteAgent = fleet?.agents.find(row => row.connectionId === connectionId && row.profile === profile)
  const hiddenByState = profile === 'default' || checkIn || signUp

  return { connectionId, hiddenByState, local, profile, remoteAgent, sameMachine }
}

const STARTER_CLASS = [
  'min-h-9 max-w-full cursor-pointer rounded-(--portal-radius-surface) bg-(--portal-surface-control) px-3 py-1.5 text-start wrap-anywhere',
  '[font-family:var(--portal-font-body)] text-(length:--portal-type-compact-size) font-(--portal-weight-medium) text-(--portal-text-primary)',
  'hover:not-disabled:bg-(--portal-surface-control-hover) disabled:cursor-default disabled:opacity-(--portal-opacity-disabled)',
  'focus-visible:outline-(length:--portal-focus-ring-width) focus-visible:outline-offset-(--portal-focus-ring-outset) focus-visible:outline-(--portal-focus-ring-color)',
  '[@media(hover:none),(pointer:coarse)]:min-h-(--portal-touch-target)'
].join(' ')

/** Starters only fill an empty composer, even when typed text has not reached the runtime yet. */
const EMPTY_DRAFT_ONLY: ReadonlySet<string> = new Set()

/** A draft's pinned route can differ from both the socket and a focused split pane. */
function DraftGreeting({ target }: { target: ComposerTarget }) {
  const { connectionId, hiddenByState, local, profile, remoteAgent } = useDraftAgent()
  const roster = useStore($lastRoster)
  const meta = useStore($botMeta)

  if (hiddenByState) {
    return <LandingGreeting target={target} />
  }

  const remote = remoteAgent?.profileMetadata
  const bot = hydrateRosterBot({ name: profile, connectionId: connectionId ?? undefined }, roster)
  const details: Pick<RosterRow, 'description' | 'display_name'> | undefined = local ?? remote
  const description = (bot.description ?? details?.description)?.trim()

  if (!description) {
    return <LandingGreeting target={target} />
  }

  const label = agentLabel(meta, connectionId, profile, {
    displayName: details?.display_name || bot.display_name,
    title: local?.bot_title || remote?.title || bot.ui_meta?.['hermes-bots']?.title || bot.title || undefined
  })

  return (
    <div className="discovery-landing-greeting" data-moment="agent">
      <div className="discovery-landing-heading">
        <div className="chat-landing-agent">
          <AgentOrb connectionId={connectionId} profile={profile} size={48} />
          <h1 className="discovery-welcome-title">{label}</h1>
        </div>
        <p className="discovery-landing-subtitle">{description}</p>
      </div>
    </div>
  )
}

function AgentLandingStarters({ gatewayOpen, target }: { gatewayOpen: boolean; target: ComposerTarget }) {
  const { connectionId, hiddenByState, local, profile, remoteAgent, sameMachine } = useDraftAgent()
  const copy = useMarketCopy()
  const key = hiddenByState ? '' : agentStartersKey(connectionId, profile)
  const starters = useStoreSelector($agentStarters, map => (key ? map[key] : undefined))
  const isCatalogCandidate = Boolean(
    !hiddenByState && (local ? local.distribution_name || local.distribution_source : !sameMachine && remoteAgent)
  )

  useEffect(() => {
    if (!gatewayOpen || !isCatalogCandidate || starters !== undefined) {
      return
    }
    ensureAgentStarters(connectionId, profile, () =>
      getCatalogProfiles({ connectionId, profile }, { includeEntries: false })
    )
  }, [connectionId, gatewayOpen, isCatalogCandidate, profile, starters])

  const composerRuntime = useComposerRuntime()
  const subscribeDraft = useCallback(
    (onStoreChange: () => void) => composerRuntime.subscribe(onStoreChange),
    [composerRuntime]
  )
  const hasDraft = useSyncExternalStore(subscribeDraft, () =>
    Boolean(sanitizeComposerInput(composerRuntime.getState().text).trim())
  )

  if (hiddenByState || !starters?.length || hasDraft) {
    return null
  }

  return (
    <div
      aria-label={copy.starters}
      className="chat-landing-starters pb-4"
      data-slot="chat-landing-starters"
      role="group"
    >
      {starters.map((starter, index) => (
        <button
          className={STARTER_CLASS}
          disabled={!gatewayOpen}
          key={`${starter.label}:${index}`}
          onClick={() => {
            requestComposerReplaceDraft(sanitizeComposerInput(starter.prompt), {
              allowedCurrent: EMPTY_DRAFT_ONLY,
              target
            })
          }}
          type="button"
        >
          {starter.label}
        </button>
      ))}
    </div>
  )
}

interface ComposerLanding {
  /** What the landing lays above the composer: the draft's agent or newcomer greeting, then the
   *  agent's starter prompts. */
  around?: { above: ReactNode }
  /** The composer waits for a connection, except a visitor's who must sign up: what they send is
   *  held, never sent. */
  disabled: boolean
}

/** The composer's part in the primary chat's centred landing. */
export function useComposerLanding(
  centered: boolean,
  primary: boolean,
  target: ComposerTarget,
  gatewayOpen: boolean
): ComposerLanding {
  const signUpRequired = useStore($signUpRequired)
  const landing = centered && primary

  const around = useMemo(
    () =>
      landing
        ? {
            above: (
              <>
                <DraftGreeting target={target} />
                <AgentLandingStarters gatewayOpen={gatewayOpen} target={target} />
              </>
            )
          }
        : undefined,
    [gatewayOpen, landing, target]
  )

  return { around, disabled: !gatewayOpen && !signUpRequired }
}

/** What the page behind the composer looks like, for the composer's cover (stage.css): where the new
 *  chat's composer stands, whether nothing can scroll behind it, and whether the Backdrop image is on.
 *  A chat with no messages can still hold text: a message held until sign up, or a voice call's
 *  captions. */
export function useChatPageAttributes(centered: boolean, empty: boolean, where: HeldExchangeProps) {
  const backdrop = useStore($backdrop)
  const held = useHeldExchangeShown(where)
  const spoken = useVoiceCallSpoken()

  return {
    'data-chat-backdrop': backdrop ? '' : undefined,
    'data-chat-empty': empty && !held && !spoken ? '' : undefined,
    'data-chat-landing': centered
  }
}
