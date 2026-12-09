import { useStore } from '@nanostores/react'
import { useEffect, useRef, useState } from 'react'

import { useFirstTimeCopy } from '@/app/discovery/first-time-copy'
import { useI18n } from '@/i18n'
import { getRuntimeI18nLocale, isTurkishUiLocale } from '@/i18n/runtime'
import { $backendTransitions, backendTransitionLabel, transitionProfileKey } from '@/store/backend-transition'
import { isFreshDraftScope } from '@/store/composer'
import { resetBrowseState } from '@/store/composer-input-history'
import { $activeGatewayProfile } from '@/store/profile'
import { usePortalShell } from '@/store/shell-variant'
import { $landingMoment, $starterIdeas } from '@/store/starter-ideas'

import { pickPlaceholder } from '../composer-utils'

/** Placeholder rotations the text-only language pack cannot supply as arrays. */
const TR_NEW_SESSION_PLACEHOLDERS = [
  'Ne inşa ediyoruz?',
  'Hermes’e bir görev verin',
  'Aklınızda ne var?',
  'İhtiyacınızı anlatın',
  'Neyle başlayalım?',
  'Her şeyi sorun',
  'Bir hedefle başlayın'
]

const TR_FOLLOW_UP_PLACEHOLDERS = [
  'Takip mesajı gönder',
  'Ek bağlam ekleyin',
  'İsteği iyileştirin',
  'Sırada ne var?',
  'Devam edin',
  'Daha ileri götürün',
  'Düzenleyin veya devam edin'
]

interface UseComposerPlaceholderOptions {
  disabled: boolean
  /** The composer's profile; the active gateway profile when absent. */
  profile?: null | string
  reconnecting: boolean
  /** The composer's durable draft scope: a stored session key, or a fresh draft's. */
  scope: null | string | undefined
  /** Runtime session id; input-history browsing is keyed on it. */
  sessionId: null | string | undefined
}

const existingConversation = (scope: null | string | undefined) => Boolean(scope) && !isFreshDraftScope(scope)

type Identity = null | string | undefined

/** Whether the composer sits in an existing conversation (follow-up text) or a new one (starter). */
const inConversation = (identity: Identity, redesign: boolean) =>
  redesign ? existingConversation(identity) : Boolean(identity)

/** Whether moving from `prev` to `next` is a different conversation, which re-rolls the text.
 *  Classic keeps main's rule, keyed on the runtime id: a session opened paint-first keeps the
 *  starter it showed while its runtime was unbound, since null → id reads as "the new session we're
 *  in just got persisted". The redesign keys on the durable scope (below). */
function movedConversation(prev: Identity, next: Identity, created: null | string, redesign: boolean): boolean {
  if (prev === next) {
    return false
  }

  if (!redesign) {
    return !(prev == null && next)
  }

  // Fresh-draft keys come and go without the conversation changing, and the new chat we're already
  // in just got persisted when its own send reports the scope it created.
  return (existingConversation(prev) || existingConversation(next)) && next !== created
}

/**
 * The composer's placeholder text. A resting starter (new chat) / continuation
 * (existing chat) is picked once and only re-rolled when we genuinely move to a
 * *different* conversation.
 *
 * In the redesign, identity is the durable draft scope, not the runtime id (classic keeps main's
 * runtime-id rule, see movedConversation): a routed chat owns
 * its stored key the moment the route lands, while its runtime may bind much
 * later (paint-first resume), and compression rotates the runtime under the
 * same chat. A fresh draft becoming a stored chat is either this composer's
 * first send getting its session (keep the starter, so the text doesn't flip
 * mid-stream) or the user opening an existing chat from the landing (re-roll);
 * only the send's create handoff, reporting the scope it created through
 * `sessionCreated`, tells them apart. While the transport is down, it swaps to a reconnecting / starting
 * message instead. A newcomer's new chat in the redesign says one fixed thing instead of rotating: to
 * give Hermes a task before their first finished one, else to give the agent a task.
 */
export function useComposerPlaceholder({
  disabled,
  profile,
  reconnecting,
  scope,
  sessionId
}: UseComposerPlaceholderOptions): {
  placeholder: string
  sessionCreated: (scope: string) => void
} {
  const { locale, t } = useI18n()
  const redesign = usePortalShell()
  const activeProfile = useStore($activeGatewayProfile)
  const transition = useStore($backendTransitions)[transitionProfileKey(profile || activeProfile)] ?? null
  const newSessionPlaceholders =
    isTurkishUiLocale() ? TR_NEW_SESSION_PLACEHOLDERS : t.composer.newSessionPlaceholders
  const followUpPlaceholders =
    isTurkishUiLocale() ? TR_FOLLOW_UP_PLACEHOLDERS : t.composer.followUpPlaceholders
  const identity = redesign ? scope : sessionId
  const ideas = useStore($starterIdeas)
  const moment = useStore($landingMoment)
  const newcomerCopy = useFirstTimeCopy().landing

  const newcomerPlaceholder =
    redesign && ideas !== 'none' && !inConversation(identity, redesign)
      ? moment === 'first' && ideas === 'ideas'
        ? newcomerCopy.placeholderIdeas
        : newcomerCopy.placeholderRetired
      : null

  const [restingPlaceholder, setRestingPlaceholder] = useState(() =>
    pickPlaceholder(inConversation(identity, redesign) ? followUpPlaceholders : newSessionPlaceholders)
  )

  const prevIdentityRef = useRef(identity)
  const prevSessionIdRef = useRef(sessionId)
  const createdScopeRef = useRef<null | string>(null)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    const prev = prevSessionIdRef.current
    prevSessionIdRef.current = sessionId

    if (prev !== sessionId) {
      resetBrowseState(prev)
    }
  }, [sessionId])

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    const prev = prevIdentityRef.current
    prevIdentityRef.current = identity

    if (!movedConversation(prev, identity, createdScopeRef.current, redesign)) {
      return
    }

    createdScopeRef.current = null

    setRestingPlaceholder(
      pickPlaceholder(inConversation(identity, redesign) ? followUpPlaceholders : newSessionPlaceholders)
    )
  }, [followUpPlaceholders, newSessionPlaceholders, identity, redesign])

  // The resting line was picked on first mount, possibly before the language
  // pack promoted the locale; re-pick it once the locale settles.
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate local state refresh on locale change
  useEffect(() => {
    setRestingPlaceholder(
      pickPlaceholder(inConversation(identity, redesign) ? followUpPlaceholders : newSessionPlaceholders)
    )
    // eslint-disable-next-line react-hooks/exhaustive-deps -- locale-only re-pick; arrays/identity have their own effect above
  }, [locale])

  // When the transport is disabled it's because the gateway isn't open.
  // Distinguish a cold start ("Starting Hermes...") from a dropped connection
  // we're trying to restore. During reconnect, keep the textbox editable so a
  // flaky network doesn't block drafting; only submit/backend actions stay
  // disabled until the gateway is open again. A plugin-run profile's planned
  // start, restart or stop names itself instead, also while the connection is
  // still open (a start: this computer's backend serves the profile meanwhile).
  const placeholder = transition
    ? backendTransitionLabel(transition, t.sandbox)
    : disabled
      ? reconnecting
        ? t.composer.placeholderReconnecting
        : t.composer.placeholderStarting
      : (newcomerPlaceholder ?? restingPlaceholder)

  return { placeholder, sessionCreated: created => (createdScopeRef.current = created) }
}
