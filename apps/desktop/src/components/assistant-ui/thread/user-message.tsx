import { ActionBarPrimitive, BranchPickerPrimitive, MessagePrimitive, useAuiState } from '@assistant-ui/react'
import { useStore } from '@nanostores/react'
import { type FC, type ReactNode, useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { useComposerScope } from '@/app/chat/composer/scope'
import { $widthClass } from '@/app/redesign/breakpoints'
import { DirectiveContent, isMediaAttachmentRef } from '@/components/assistant-ui/directive-content'
import { isAttachmentRef } from '@/components/assistant-ui/reference-kinds'
import { useClampLineDirection } from '@/components/assistant-ui/thread/clamp-line-direction'
import { messageAttachmentRefs, messageContentText } from '@/components/assistant-ui/thread/content'
import { MessageHoverTime } from '@/components/assistant-ui/thread/message-hover-time'
import { ReactionBadge, ReactionPicker } from '@/components/assistant-ui/thread/message-reactions'
import { ScheduledReport } from '@/components/assistant-ui/thread/scheduled-report'
import { BackgroundResult } from '@/components/assistant-ui/thread/system-message'
import { threadUserOrdinal } from '@/components/assistant-ui/thread/thread-message-index'
import { MessageTimelineTimestamp } from '@/components/assistant-ui/thread/timeline-timestamp'
import { type RestoreMessageTarget } from '@/components/assistant-ui/thread/types'
import { useMessageReactions } from '@/components/assistant-ui/thread/use-message-reactions'
import { renderUserMessageText, UserMessageText } from '@/components/assistant-ui/thread/user-message-text'
import {
  replyGate, replyTargetAttrs, startReplyToMessage, USER_ACTION_ICON_BUTTON_CLASS,
  UserReplyActionButton, UserReplyHeader
} from '@/components/assistant-ui/thread/user-reply-header'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Tip } from '@/components/ui/tooltip'
import { useResizeObserver } from '@/hooks/use-resize-observer'
import { useI18n } from '@/i18n'
import { legacyCronReport } from '@/lib/chat-messages/scheduled-report'
import { triggerHaptic } from '@/lib/haptics'
import { StopFilled } from '@/lib/icons'
import { LruCache } from '@/lib/lru-cache'
import { $touchPointer, isTouchInteraction } from '@/lib/touch-interaction'
import { cn } from '@/lib/utils'
import { $gateway } from '@/store/gateway'
import { togglePromptPinned, usePromptPinActive } from '@/store/prompt-pin'
import type { ReplyTarget } from '@/store/reply-target'
import { usePortalShell } from '@/store/shell-variant'
import { notifyThreadEditOpen } from '@/store/thread-scroll'
import { isSecondaryWindow, isWatchWindow } from '@/store/windows'

/** True when the user has a live text highlight (drag-select / triple-click). */
export function hasTextSelection(): boolean {
  const selection = window.getSelection()

  return Boolean(selection && !selection.isCollapsed && selection.toString().length > 0)
}

export function StickyHumanMessageContainer({
  attachments,
  children,
  messageId,
  replyEnabled = true,
  replyRowId,
  sessionKey
}: {
  attachments?: ReactNode
  children: ReactNode
  messageId?: string
  /** False for a message with no quotable text (attachment-only, watch window): it is
   *  no quote source and offers no Reply. The row anchor still lands for a persisted quote. */
  replyEnabled?: boolean
  replyRowId?: number
  sessionKey?: null | string
}) {
  // Unpinned (store/prompt-pin.ts), the prompt stays in flow and scrolls away with its turn.
  const pinned = usePromptPinActive()

  return (
    // Fragment, not a wrapper: a wrapping element becomes the sticky's
    // containing block (it'd stick within its own height = never). The bubble
    // and attachments are flow siblings so the bubble pins against the scroller
    // while attachments below it scroll away.
    <>
      <div
        className={cn(
          pinned ? 'sticky' : 'relative',
          'group/user-message z-40 -mx-4 flex w-[calc(100%+2rem)] min-w-0 max-w-none flex-col items-stretch gap-0 self-end overflow-visible px-4 pb-(--conversation-turn-gap) pt-1'
        )}
        data-message-id={messageId}
        data-prompt-unpinned={pinned ? undefined : ''}
        {...replyTargetAttrs(replyEnabled, messageId, replyRowId, sessionKey)}
        data-role="user"
        data-slot="aui_user-message-root"
      >
        {children}
      </div>
      {attachments}
    </>
  )
}

// Shared "user bubble" base. Both the read-only message and the inline
// edit composer render the same bubble surface (rounded glass card);
// they only differ in border weight, cursor, and padding-right (the
// read-only view reserves room for the restore icon).
export const USER_BUBBLE_BASE_CLASS =
  'composer-human-message standalone-glass relative flex w-full min-w-0 max-w-full flex-col gap-1.5 overflow-y-auto rounded-xl border bg-(--dt-user-bubble) px-3 py-2 text-left'

/**
 * A secondary window floats its titlebar strip OVER the transcript
 * (`SecondaryTitlebarStrip`), so its bubbles must carve that strip's drag
 * region out or a stuck bubble moves the window instead of opening the editor.
 * The main shell's titlebar is in flow above the transcript: a `no-drag` rect
 * there only folds over that titlebar when the transcript scrolls and cancels
 * its drag region (Electron 44 inherits window-drag; electron#27528). Keep the
 * carve-out where it is real.
 */
export const userBubbleDragClass = (secondaryWindow: boolean): string =>
  secondaryWindow ? '[-webkit-app-region:no-drag]' : ''

export const StopGlyph = <StopFilled aria-hidden className="size-3.5 -translate-y-px" />

// Agent-to-agent deliveries ("Message from 🤖 <sender>: …", the Bot Mode /
// multi-profile convention; optional "(@<handle>)" carries the sender's
// profile name for avatar resolution — a relayed sender is re-stamped
// "(@<handle>@<connection>)" so a reply reaches the right machine (#103731);
// legacy "[Message from agent '<sender>'] …" too). They arrive on the user
// role because the recipient's turn runs on it, but they are NOT the human
// speaking — render them as a compact attributed timeline notice instead of
// a user bubble.
export const AGENT_MESSAGE_RE =
  /^(?:Message from (?:🤖\s*)?([^:\n(]{1,64}?)(?:\s*\(@([a-z0-9][a-z0-9_-]{0,63})(?:@[a-zA-Z0-9][a-zA-Z0-9_-]{0,63})?\))?:\s*|\[Message from agent '([^']{1,64})'\]\s*)([\s\S]*)$/u

// sender handle -> avatar data URL. Module-level so a chat full of notices
// from one bot resolves once. Bounded LRU: handles are parsed out of message
// text (unbounded distinct senders over a long session list) and hits hold
// base64 avatar data URLs, so an unbounded map pins image bytes for the
// window's lifetime. Eviction only costs a refetch.
// Misses expire after 30s — an avatar can appear at any moment (bot just
// created, art backfill still running), and a permanent negative cache
// froze the 🤖 glyph until an app restart.
const AGENT_AVATAR_CACHE_MAX = 128
export const agentAvatarCache = new LruCache<string, { at: number; url: null | string }>(AGENT_AVATAR_CACHE_MAX)
const AVATAR_MISS_TTL_MS = 30_000
const agentAvatarInflight = new Map<string, Promise<null | string>>()

export async function resolveAgentAvatar(handle: string): Promise<null | string> {
  const key = handle.trim().toLowerCase()

  if (!key) {
    return null
  }

  const hit = agentAvatarCache.get(key)

  if (hit) {
    if (hit.url !== null) {
      return hit.url
    }

    // Negative entry: honor it only within the TTL, then re-probe.
    if (Date.now() - hit.at < AVATAR_MISS_TTL_MS) {
      return null
    }
  }

  const inflight = agentAvatarInflight.get(key)

  if (inflight) {
    return inflight
  }

  const run = (async (): Promise<null | string> => {
    try {
      const gateway = $gateway.get()

      if (!gateway) {
        return null
      }

      const res = await gateway.request<{ profiles?: Array<{ has_avatar?: boolean; name: string }> }>('profiles.list', {
        include_sessions: false
      })

      const profiles = res?.profiles ?? []
      let profile = profiles.find(p => p.name.toLowerCase() === key)

      // 'hermes' is the conventional alias for the primary profile.
      if (!profile && key === 'hermes') {
        profile = profiles.find(p => p.name === 'default')
      }

      if (!profile?.has_avatar) {
        return null
      }

      const asset = await gateway.request<{ data?: string; found?: boolean }>('profiles.get_asset', {
        asset: 'avatar',
        name: profile.name
      })

      return asset?.found && asset.data ? asset.data : null
    } catch {
      // Older gateway (no profiles.* RPCs) or transient failure — the 🤖
      // glyph fallback is always correct.
      return null
    } finally {
      agentAvatarInflight.delete(key)
    }
  })()

  agentAvatarInflight.set(key, run)
  const out = await run
  agentAvatarCache.set(key, { at: Date.now(), url: out })

  return out
}

const AgentMessageNote: FC<{ text: string }> = ({ text }) => {
  const match = AGENT_MESSAGE_RE.exec(text)
  const sender = (match?.[1] || match?.[3] || 'agent').trim()
  const handle = (match?.[2] || match?.[3] || sender).trim()
  const body = (match?.[4] || '').trim()
  const [avatar, setAvatar] = useState<null | string>(() => agentAvatarCache.get(handle.toLowerCase())?.url ?? null)

  useEffect(() => {
    let live = true

    void resolveAgentAvatar(handle).then(url => {
      if (live && url) {
        setAvatar(url)
      }
    })

    return () => {
      live = false
    }
  }, [handle])

  // Grok-bots shape: an inter-agent delivery is a timeline EVENT, not a
  // conversation bubble — a subtle centered notice ("Message from 🤖 X"),
  // with the delivered text one click away instead of shouting in the
  // transcript. The recipient's reply below it stays a normal assistant
  // message, so the exchange still reads in order.
  return (
    <div
      className="flex max-w-[min(86%,44rem)] flex-col gap-0.5 self-center px-2 py-0.5 text-[0.6875rem] leading-5 text-muted-foreground/60"
      data-slot="aui_agent-message-note"
    >
      <span className="flex items-center justify-center gap-1.5">
        {avatar ? (
          <img alt="" aria-hidden className="size-4 shrink-0 rounded-full object-cover" src={avatar} />
        ) : (
          <span aria-hidden className="text-[0.8125rem] leading-none">
            🤖
          </span>
        )}
        <span className="wrap-anywhere">Message from {sender}</span>
      </span>
      {body && (
        <details className="self-center">
          <summary className="cursor-pointer select-none text-center text-muted-foreground/45 hover:text-muted-foreground/70">
            show message
          </summary>
          <div className="mt-1 max-w-[36rem] rounded-lg border border-(--ui-stroke-tertiary) px-3 py-2 text-left text-[0.75rem] leading-5 text-foreground/85">
            <UserMessageText text={body} />
          </div>
        </details>
      )}
    </div>
  )
}

const ProcessNotificationNote: FC<{ text: string }> = ({ text }) => {
  const body = text.replace(/^\[IMPORTANT:\s*/, '').replace(/\]$/, '')
  const newline = body.indexOf('\n')
  const headline = (newline === -1 ? body : body.slice(0, newline)).trim()
  const detail = newline === -1 ? '' : body.slice(newline + 1).trim()

  return <BackgroundResult process report={detail} text={headline} />
}

// Media in the prompt (photos, players) lives BELOW the sticky bubble, in the
// same row as the attachment refs. Inside the bubble it sits in the edit
// button, so clicking a thumbnail opened the editor instead of the image.
function UserMessageAttachments({ media, refs }: { media: readonly ReactNode[]; refs: readonly string[] }) {
  if (!refs.length && !media.length) {
    return null
  }

  return (
    <div className="mb-2 flex flex-wrap gap-1" data-slot="aui_user-message-attachments">
      {refs.length > 0 && <DirectiveContent text={refs.join(' ')} />}
      {media}
    </div>
  )
}

function isChipOnlyTurn(hasBody: boolean, attachmentRefs: readonly string[]): boolean {
  return (
    !hasBody &&
    attachmentRefs.length > 0 &&
    attachmentRefs.every(ref => isAttachmentRef(ref) && !isMediaAttachmentRef(ref))
  )
}

interface UserBubbleActionsProps {
  fullText: string
  messageId: string
  onCancel?: () => Promise<void> | void
  onReply?: () => void
  onRequestRestoreConfirm?: (messageId: string, target: RestoreMessageTarget) => void
  runtimeUserOrdinal: RestoreMessageTarget['userOrdinal']
  showRestore: boolean
  showStop: boolean
  touch: boolean
}

/** Bottom-right cluster: when it was sent, then Stop or Restore. Its fill
 *  masks the last line's tail while shown. Touch has no hover, so Stop/Restore
 *  stay visible there and a cluster with neither is not rendered. */
const UserBubbleActions: FC<UserBubbleActionsProps> = ({
  fullText,
  messageId,
  onCancel,
  onReply,
  onRequestRestoreConfirm,
  runtimeUserOrdinal,
  showRestore,
  showStop,
  touch
}) => {
  const copy = useI18n().t.assistant.thread

  if (touch && !showStop && !showRestore && !onReply) {
    return null
  }

  return (
    <div
      className={cn(
        'pointer-events-none absolute right-2 bottom-2 z-10 flex items-center gap-1 rounded-md bg-(--dt-user-bubble) pl-1 transition-opacity',
        touch
          ? 'opacity-100'
          : 'opacity-0 group-hover/user-message:opacity-100 group-hover/user-message:transition-none group-focus-within/user-message:opacity-100'
      )}
      data-slot="aui_user-bubble-tail"
    >
      {!touch && <MessageHoverTime className={cn(!showStop && !showRestore && !onReply && 'pr-0.5')} />}
      {onReply ? <UserReplyActionButton label={copy.reply} onReply={onReply} touch={touch} /> : null}
      {showStop ? (
        <button
          aria-label={copy.stop}
          className={cn('pointer-events-auto', touch ? 'size-11' : 'size-6', USER_ACTION_ICON_BUTTON_CLASS)}
          onClick={event => {
            event.preventDefault()
            event.stopPropagation()
            void onCancel?.()
          }}
          type="button"
        >
          {StopGlyph}
        </button>
      ) : showRestore ? (
        <Tip label={copy.restoreFromHere}>
          <button
            aria-label={copy.restoreCheckpoint}
            className={cn('pointer-events-auto', touch ? 'size-11' : 'size-6', USER_ACTION_ICON_BUTTON_CLASS)}
            onClick={event => {
              event.preventDefault()
              event.stopPropagation()
              triggerHaptic('selection')
              onRequestRestoreConfirm?.(messageId, {
                text: fullText,
                userOrdinal: runtimeUserOrdinal
              })
            }}
            onPointerDown={event => {
              event.preventDefault()
              event.stopPropagation()
            }}
            type="button"
          >
            {/* Not `discard`: beside Reply, its arrow reads as a second Reply. */}
            <Codicon name="debug-restart" size="0.875rem" />
          </button>
        </Tip>
      ) : null}
    </div>
  )
}

/** A tap is a press-and-release with no travel and no selection when the press
 *  landed. The bubble's edit opens on tap; a drag-select ends in the same
 *  click, so the selection guard must tell them apart. A tap on a touch host
 *  can itself leave a selection behind by click time (Firefox Android selects
 *  under the finger), so the click reads the pointerdown-time record instead
 *  of the live selection — otherwise a plain tap reads as a drag-select and
 *  the edit never opens. */
function useTapToEditGuard() {
  const startRef = useRef<{ hadSelection: boolean; x: number; y: number } | null>(null)
  const armedRef = useRef(false)

  const onPointerDown = (event: { button?: number; clientX: number; clientY: number }) => {
    // A new press invalidates any arm left by a previous press that never
    // produced a click (right-click, long-press). Otherwise the next
    // drag-select would read as a tap and discard its selection.
    armedRef.current = false

    // Only the primary button can be a tap-to-edit; right/middle presses
    // (context menu, reaction picker) never arm.
    if (event.button !== undefined && event.button !== 0) {
      startRef.current = null

      return
    }

    startRef.current = { hadSelection: hasTextSelection(), x: event.clientX, y: event.clientY }
  }

  const onPointerUp = (event: { button?: number; clientX: number; clientY: number }) => {
    const start = startRef.current

    startRef.current = null

    if (start && event.button !== 2 && !start.hadSelection && Math.hypot(event.clientX - start.x, event.clientY - start.y) <= 10) {
      armedRef.current = true
    }
  }

  // True when this click must not open the editor: a drag-select, or a click
  // with no preceding pointer (keyboard activation reads the live selection).
  const suppressClick = () => {
    if (armedRef.current) {
      armedRef.current = false

      return false
    }

    return hasTextSelection()
  }

  return { onPointerDown, onPointerUp, suppressClick }
}

interface TouchUserBubbleProps {
  children: ReactNode
  className: string
  editable: boolean
  expandable: boolean
  expanded: boolean
  onToggleExpanded: () => void
  pinnable: boolean
  showRestore: boolean
  showStop: boolean
}

/** Touch bubble: the prose stays plain selectable text, so a long press keeps
 *  the platform's selection handles and Copy. A short tap on the bubble edits,
 *  like the desktop bubble — the tap-to-edit guard keeps a drag-select from
 *  opening the editor. The explicit edit button below stays as a discoverable
 *  affordance. A clamped prompt gets an explicit expand toggle in the same row.
 *  The row leaves room for the Stop/Restore cluster pinned over its end. */
function TouchUserBubble({
  children,
  className,
  editable,
  expandable,
  expanded,
  onToggleExpanded,
  pinnable,
  showRestore,
  showStop
}: TouchUserBubbleProps) {
  const copy = useI18n().t.assistant.thread
  const tapToEdit = useTapToEditGuard()

  return (
    <>
      {editable ? (
        <ActionBarPrimitive.Edit asChild>
          <div
            className={cn(className, 'cursor-text')}
            data-selectable-text="true"
            onClick={event => {
              if (tapToEdit.suppressClick()) {
                event.preventDefault()
                event.stopPropagation()
              }
            }}
            onPointerDown={event => {
              tapToEdit.onPointerDown(event)

              if (!hasTextSelection()) {
                notifyThreadEditOpen()
              }
            }}
            onPointerUp={tapToEdit.onPointerUp}
          >
            {children}
          </div>
        </ActionBarPrimitive.Edit>
      ) : (
        <div className={cn(className, 'cursor-text')} data-selectable-text="true">
          {children}
        </div>
      )}
      <div className={cn('flex justify-end', (showStop || showRestore) && 'pr-11')}>
        {pinnable && <PromptPinButton touch />}
        {expandable && (
          <Button
            aria-expanded={expanded}
            aria-label={copy.expandMessage}
            data-slot="aui_user-touch-expand"
            onClick={() => {
              triggerHaptic('selection')
              onToggleExpanded()
            }}
            size="icon"
            variant="ghost"
          >
            <Codicon name={expanded ? 'chevron-up' : 'chevron-down'} />
          </Button>
        )}
        {editable && (
          <ActionBarPrimitive.Edit asChild>
            <Button
              aria-label={copy.editMessage}
              data-slot="aui_user-touch-edit"
              onClick={notifyThreadEditOpen}
              size="icon"
              variant="ghost"
            >
              <Codicon name="edit" />
            </Button>
          </ActionBarPrimitive.Edit>
        )}
      </div>
    </>
  )
}

/** Where the prompt's pin is offered: in the redesigned shell (the only one that
 *  reads the preference), at the compact width, where a pinned prompt takes the
 *  most of the reply's room, and anywhere once prompts are unpinned, so the way
 *  back is always on screen. */
function usePromptPinOffered(): boolean {
  const portal = usePortalShell()
  const compact = useStore($widthClass) === 'compact'
  const pinned = usePromptPinActive()

  return portal && (compact || !pinned)
}

/** Pins or unpins every prompt (store/prompt-pin.ts). The name stays put and
 *  `aria-pressed` carries the state. On a mouse the tooltip says what a click
 *  does, and the button shows on hover in the bubble's own end corner, which
 *  the bubble keeps clear of text (redesign.css): a narrow column has no room
 *  for the time/restore cluster's seat beside the bubble. */
function PromptPinButton({ touch = false }: { touch?: boolean }) {
  const copy = useI18n().t.assistant.thread
  const pinned = usePromptPinActive()
  const icon = <Codicon name={pinned ? 'pinned' : 'pin'} size={touch ? undefined : '0.875rem'} />

  const toggle = () => {
    triggerHaptic('selection')
    togglePromptPinned()
  }

  return touch ? (
    <Button
      aria-label={copy.pinPrompts}
      aria-pressed={pinned}
      data-slot="aui_user-touch-pin"
      onClick={toggle}
      size="icon"
      variant="ghost"
    >
      {icon}
    </Button>
  ) : (
    <Tip label={pinned ? copy.unpinPrompts : copy.pinPrompts}>
      <button
        aria-label={copy.pinPrompts}
        aria-pressed={pinned}
        className={cn(
          'pointer-events-auto absolute end-1 top-1.5 z-10 size-6 opacity-0 transition-opacity group-hover/user-message:opacity-100 group-hover/user-message:transition-none group-focus-within/user-message:opacity-100',
          USER_ACTION_ICON_BUTTON_CLASS
        )}
        data-slot="aui_user-prompt-pin"
        onClick={toggle}
        type="button"
      >
        {icon}
      </button>
    </Tip>
  )
}

/** A mouse's pin, in the bubble's own end corner; touch keeps its pin in the
 *  bubble's row (TouchUserBubble). */
function CornerPromptPin({ offered, touch }: { offered: boolean; touch: boolean }) {
  return offered && !touch ? <PromptPinButton /> : null
}

/** Sticky human bubbles clamp with a soft fade so a long prompt doesn't
 *  dominate the viewport while the response streams underneath. On a mouse the
 *  clamp lifts only in the edit composer (see styles.css), never on hover.
 *  Touch and watch windows open no editor on tap, so there an explicit
 *  `expanded` toggle lifts the clamp instead. We measure the *unclamped* inner
 *  wrapper so the ResizeObserver only fires on real content / width changes,
 *  not on every frame while the outer max-height animates open, and compare it
 *  with the clamp's own max-height so the fade and toggle only appear when
 *  text is actually hidden. */
function useUserBubbleClamp(readOnly: boolean, touch: boolean) {
  const clampInnerRef = useRef<HTMLDivElement | null>(null)
  const [bodyClamped, setBodyClamped] = useState(false)
  const lastClampHeightRef = useRef(-1)
  const clampHeightRef = useRef(0)
  const [expanded, setExpanded] = useState(false)
  // The clamp keeps a pinned prompt from covering the reply; an unpinned one
  // scrolls away with its turn, so it shows whole. syncClamp still learns the
  // limit while unpinned, so pinning again needs no new measurement.
  const pinned = usePromptPinActive()
  const clampActive = pinned && !(expanded && (readOnly || touch))

  const syncClamp = useCallback((measuredHeight?: number, force = false) => {
    const inner = clampInnerRef.current
    const outer = inner?.parentElement

    if (!inner || !outer) {
      return
    }

    // Read `scrollHeight` only when no observed size came in (see measureClamp).
    const fullHeight = Math.ceil(measuredHeight ?? (inner.scrollHeight || Math.max(0, lastClampHeightRef.current)))

    if (!force && fullHeight === lastClampHeightRef.current) {
      return
    }

    lastClampHeightRef.current = fullHeight

    // The clamp height is stable within a width class (font settings don't
    // change under it), so read it from the stylesheet once per width class.
    // An expanded bubble has the clamp class off; put it back for the read (no
    // paint in between) so a width-class change still learns the collapsed
    // limit. Without a resolved max-height (jsdom) fall back to two lines of
    // the wrapper's line-height.
    if (!clampHeightRef.current) {
      const clamped = outer.classList.contains('sticky-human-clamp')

      outer.classList.add('sticky-human-clamp')
      const max = parseFloat(getComputedStyle(outer).maxHeight)
      outer.classList.toggle('sticky-human-clamp', clamped)
      const lineHeight = parseFloat(getComputedStyle(inner).lineHeight) || 20

      clampHeightRef.current = Number.isFinite(max) ? max : lineHeight * 2
    }

    outer.style.setProperty('--human-msg-full', `${fullHeight}px`)
    setBodyClamped(fullHeight > clampHeightRef.current + 1)
  }, [])

  const measureClamp = useCallback(
    (entries: readonly ResizeObserverEntry[]) => {
      const inner = clampInnerRef.current
      // Prefer the size the ResizeObserver already computed — reading
      // `scrollHeight` outside RO timing forces a synchronous layout, and with
      // many user bubbles observed at once those reads interleave with the
      // style write below into a read-write-read reflow cascade.
      const entryHeight = inner
        ? entries.find(entry => entry.target === inner)?.borderBoxSize?.[0]?.blockSize
        : undefined

      syncClamp(entryHeight)
    },
    [syncClamp]
  )

  useResizeObserver(measureClamp, clampInnerRef)

  // Compact (< 640px) clamps to 1 line vs desktop's 4 lines; drop the cached
  // max-height on width-class transitions so 3–4 line prompts update their
  // fade and touch expand toggle across 639 <-> 640 resizes.
  useEffect(
    () =>
      $widthClass.listen(() => {
        clampHeightRef.current = 0
        syncClamp(undefined, true)
      }),
    [syncClamp]
  )

  return { bodyClamped: pinned && bodyClamped, clampActive, clampInnerRef, expanded, setExpanded }
}

/** Machine-authored user-role notices retain their stored role and raw edit source. */
function userDeliveryNotice(
  messageText: string,
  readOnly: boolean,
  attachmentRefs: readonly string[],
  legacyProcessNotice: boolean
) {
  // A background-process notice stored before producers declared their presentation (hydration
  // flags only such a row): rendered as it always was, after all hooks above have run.
  if (legacyProcessNotice) {
    return (
      <MessagePrimitive.Root
        className="flex w-full min-w-0 flex-col items-stretch"
        data-role="user"
        data-slot="aui_user-message-root"
      >
        <ProcessNotificationNote text={messageText.trim()} />
      </MessagePrimitive.Root>
    )
  }

  // Agent-to-agent delivery, not a human prompt — attributed inter-agent card.
  if (AGENT_MESSAGE_RE.test(messageText.trim())) {
    return (
      <MessagePrimitive.Root
        className="flex w-full min-w-0 flex-col items-stretch pb-(--conversation-turn-gap)"
        data-role="user"
        data-slot="aui_user-message-root"
      >
        <AgentMessageNote text={messageText.trim()} />
      </MessagePrimitive.Root>
    )
  }

  const report = legacyCronReport(messageText, attachmentRefs.length > 0)

  if (report) {
    return <ScheduledReport {...report} attachmentRefs={attachmentRefs} editable={!readOnly} />
  }

  return null
}

export const UserMessage: FC<{
  onCancel?: () => Promise<void> | void
  onRequestRestoreConfirm?: (messageId: string, target: RestoreMessageTarget) => void
}> = ({ onCancel, onRequestRestoreConfirm }) => {
  const { t } = useI18n()
  const copy = t.assistant.thread
  const touch = useStore($touchPointer)
  const messageId = useAuiState(s => s.message.id)
  const content = useAuiState(s => s.message.content)
  const messageText = messageContentText(content)
  const threadRunning = useAuiState(s => s.thread.isRunning)
  const scope = useComposerScope()
  const replyTo = useAuiState(s => s.message.metadata?.custom?.replyTo as undefined | ReplyTarget)
  const rootRowId = useAuiState(s => s.message.metadata?.custom?.rowId as number | undefined)

  const latestUserId = useAuiState(s => {
    for (let i = s.thread.messages.length - 1; i >= 0; i--) {
      const message = s.thread.messages[i] as { id?: string; role?: string }

      if (message.role === 'user') {
        return message.id ?? null
      }
    }

    return null
  })

  const runtimeUserOrdinal = useAuiState(s => threadUserOrdinal(s.thread.messages, s.message.id))

  const attachmentRefs = useAuiState(s => {
    const custom = (s.message.metadata?.custom ?? {}) as { attachmentRefs?: unknown }

    return messageAttachmentRefs(custom.attachmentRefs)
  })

  const [pickerOpen, setPickerOpen] = useState(false)
  const { enabled: reactionsEnabled, react, reactions: shownReactions } = useMessageReactions(messageId, 'user')

  const pickEmoji = useCallback(
    (emoji: null | string) => {
      setPickerOpen(false)
      react(emoji)
    },
    [react]
  )

  // Watch windows spectate a subagent run driven elsewhere — prompts can't be
  // edited, restored, or stopped from here. The bubble stays a button that
  // toggles the 2-line clamp so long prompts are still fully readable.
  const readOnly = isWatchWindow()
  const tapToEdit = useTapToEditGuard()
  const { bodyClamped, clampActive, clampInnerRef, expanded, setExpanded } = useUserBubbleClamp(readOnly, touch)
  useClampLineDirection(clampInnerRef)
  const pinnable = usePromptPinOffered()

  const startReply = useCallback(
    () => startReplyToMessage({ author: 'user', messageId, readOnly, rowId: rootRowId, scopeKey: scope.sessionKey, target: scope.target, text: messageText }),
    [messageId, messageText, readOnly, rootRowId, scope.sessionKey, scope.target]
  )
  const { canReply, contentAttrs, onReply } = replyGate(readOnly, scope.sessionKey, messageText, startReply)

  const { body, media } = useMemo(
    () => renderUserMessageText({ className: 'wrap-anywhere', separateMedia: true, text: messageText }),
    [messageText]
  )

  const legacyProcessNotice = useAuiState(s => s.message.metadata?.custom?.legacyProcessNotice === true)
  const notice = userDeliveryNotice(messageText, readOnly, attachmentRefs, legacyProcessNotice)

  if (notice) {
    return notice
  }

  const hasBody = messageText.trim().length > 0
  const chipOnlyTurn = isChipOnlyTurn(hasBody, attachmentRefs)
  const isLatestUser = messageId === latestUserId
  const showStop = !readOnly && isLatestUser && threadRunning && Boolean(onCancel)
  // Restore (re-run this exact prompt) is available everywhere the Stop button
  // isn't — including mid-stream on older prompts, since the action interrupts
  // the live turn before rewinding.
  const showRestore = !readOnly && !showStop && Boolean(onRequestRestoreConfirm) && hasBody

  const bubbleClassName = cn(
    USER_BUBBLE_BASE_CLASS,
    userBubbleDragClass(isSecondaryWindow()),
    'cursor-pointer pr-9 text-[length:var(--conversation-text-font-size)] leading-(--dt-line-height) text-foreground/95 transition-colors',
    'border-(--ui-stroke-tertiary) hover:border-(--ui-stroke-secondary)'
  )

  const bubbleContent = hasBody ? (
    // Render the user's text through a minimal markdown pipeline:
    // backtick `code` and ``` fenced ``` blocks, with directive chips
    // (`@file:` etc.) still resolved inside the plain-text spans.
    <div
      className={cn(clampActive && 'sticky-human-clamp')}
      data-clamped={clampActive && bodyClamped ? 'true' : undefined}
      {...contentAttrs}
    >
      {/* Match the edit composer's collapsed line box (min-h-[1.25rem]) so
          clicking to edit can't grow the bubble by a sub-pixel and reflow the
          turn 1px. */}
      <div className="min-h-[1.25rem]" ref={clampInnerRef}>
        {body}
      </div>
    </div>
  ) : (
    // A file-only turn (a bare large paste, a dropped file) has no prose, so
    // its chips ARE the prompt: they fill the bubble rather than leaving it
    // empty above a detached row. Images keep their thumbnail row below.
    chipOnlyTurn && (
      <div className="flex min-h-[1.25rem] flex-wrap gap-1">
        <DirectiveContent text={attachmentRefs.join(' ')} />
      </div>
    )
  )

  return (
    <MessagePrimitive.Root asChild>
      <StickyHumanMessageContainer
        attachments={
          // Attachments live BELOW the sticky bubble in normal flow, so they
          // scroll away behind the pinned bubble instead of riding along with
          // it. No negative margin: -mt-* pulls the row up into the sticky box,
          // where the sticky-prompt clip hides its top even at rest. Image refs
          // render as thumbnails, file refs as chips; no border.
          chipOnlyTurn ? null : <UserMessageAttachments media={media} refs={attachmentRefs} />
        }
        messageId={messageId}
        replyEnabled={canReply}
        replyRowId={rootRowId}
        sessionKey={scope.sessionKey}
      >
        <ActionBarPrimitive.Root className="relative w-full max-w-full" data-slot="aui_user-bubble-actions">
          <div className="human-message-with-todos-wrapper flex w-full flex-col gap-0">
            {/* Above the bubble, outside the pin's anchoring wrapper: CornerPromptPin is
                absolutely placed against the bubble's top-end corner, so a quote header
                inside that wrapper would push the pin down beside it. */}
            <UserReplyHeader copy={copy} reply={replyTo} />
            <ReactionPicker
              onOpenChange={setPickerOpen}
              onReply={onReply}
              onSelect={pickEmoji}
              open={pickerOpen}
              replyLabel={copy.reply}
              selected={shownReactions.find(reaction => reaction.author === 'user')?.emoji}
            >
              <div
                className="relative w-full"
                // The app context menu skips PLAIN right-clicks here (the
                // attr below) so this handler keeps the picker gesture; a
                // link/image/selection inside the bubble still gets the app
                // menu, and this handler's selection guard keeps ⌘C flows.
                data-context-menu-skip=""
                onContextMenu={
                  // Right-click is the desktop reaction gesture. A touch long-press
                  // in the browser-hosted Desktop stays the platform's, so selection
                  // handles and Copy are never replaced by the picker; a mouse
                  // right-click on the same device still opens it.
                  readOnly || !reactionsEnabled
                    ? undefined
                    : event => {
                        if (hasTextSelection() || isTouchInteraction(event.nativeEvent)) {
                          return
                        }

                        event.preventDefault()
                        setPickerOpen(true)
                      }
                }
              >
                {touch ? (
                  <TouchUserBubble
                    className={bubbleClassName}
                    editable={!readOnly}
                    expandable={bodyClamped}
                    expanded={expanded}
                    onToggleExpanded={() => setExpanded(value => !value)}
                    pinnable={pinnable}
                    showRestore={showRestore}
                    showStop={showStop}
                  >
                    {bubbleContent}
                  </TouchUserBubble>
                ) : readOnly ? (
                  // Spectator transcript: clicking only toggles the clamp so the
                  // full prompt is readable — never opens an edit composer.
                  <button
                    aria-expanded={bodyClamped ? expanded : undefined}
                    className={cn(bubbleClassName, !bodyClamped && 'cursor-default')}
                    onClick={() => {
                      // Drag-select ends on mouseup→click; don't collapse the
                      // clamp just because the highlight finished.
                      if (hasTextSelection() || !bodyClamped) {
                        return
                      }

                      triggerHaptic('selection')
                      setExpanded(value => !value)
                    }}
                    type="button"
                  >
                    {bubbleContent}
                  </button>
                ) : (
                  // Always editable — clicking opens the edit composer even while a
                  // turn streams; sending the edit reverts (interrupt + rewind).
                  // A live text highlight wins: finishing a drag-select must not
                  // open the editor and throw the selection away. A short tap
                  // arms the edit instead, so a selection the tap itself leaves
                  // behind does not read as a drag-select.
                  <ActionBarPrimitive.Edit asChild>
                    <button
                      aria-label={copy.editMessage}
                      className={bubbleClassName}
                      onClick={event => {
                        if (tapToEdit.suppressClick()) {
                          event.preventDefault()
                          event.stopPropagation()

                          return
                        }

                        // A keyboard activation (Enter/Space: a click with no pointer
                        // presses, detail 0) never had the pointerdown that takes the
                        // edit hold, so take it here before the editor mounts.
                        if (event.detail === 0) {
                          notifyThreadEditOpen()
                        }

                        triggerHaptic('selection')
                      }}
                      onPointerDown={event => {
                        tapToEdit.onPointerDown(event)

                        if (hasTextSelection()) {
                          return
                        }

                        notifyThreadEditOpen()
                      }}
                      onPointerUp={tapToEdit.onPointerUp}
                      type="button"
                    >
                      {bubbleContent}
                    </button>
                  </ActionBarPrimitive.Edit>
                )}
                <CornerPromptPin offered={pinnable} touch={touch} />
                <UserBubbleActions
                  fullText={messageText}
                  messageId={messageId}
                  onCancel={onCancel}
                  onReply={onReply}
                  onRequestRestoreConfirm={onRequestRestoreConfirm}
                  runtimeUserOrdinal={runtimeUserOrdinal}
                  showRestore={showRestore}
                  showStop={showStop}
                  touch={touch}
                />
              </div>
            </ReactionPicker>
            {/* Below the bubble, same register as the assistant action row:
                same emoji size, same vertical padding, right-aligned to the
                sent bubble. Overlaying the corner read badly in practice. */}
            <ReactionBadge
              className="justify-end gap-1.5 py-1.5 pr-1.5"
              onRetract={() => react(null)}
              reactions={shownReactions}
            />
            <MessageTimelineTimestamp className="self-end pr-1.5" />
            <BranchPickerPrimitive.Root
              className={cn(
                'checkpoint-container flex items-center gap-1 pb-0 pt-1 pl-1.5 text-[0.75rem] leading-none text-(--ui-text-tertiary)',
                readOnly && 'hidden'
              )}
              hideWhenSingleBranch
            >
              <span aria-hidden className="checkpoint-icon size-1.5 rounded-full border border-current" />
              <BranchPickerPrimitive.Previous
                className="checkpoint-restore-text rounded-sm bg-transparent px-1 opacity-65 hover:opacity-100 disabled:hidden disabled:cursor-default"
                title={copy.restorePrevious}
              >
                {copy.restoreCheckpoint}
              </BranchPickerPrimitive.Previous>
              <span className="checkpoint-divider opacity-55">
                <BranchPickerPrimitive.Number />/<BranchPickerPrimitive.Count />
              </span>
              <BranchPickerPrimitive.Next
                className="checkpoint-restore-text rounded-sm bg-transparent px-1 opacity-65 hover:opacity-100 disabled:hidden disabled:cursor-default"
                title={copy.restoreNext}
              >
                {copy.goForward}
              </BranchPickerPrimitive.Next>
            </BranchPickerPrimitive.Root>
          </div>
        </ActionBarPrimitive.Root>
      </StickyHumanMessageContainer>
    </MessagePrimitive.Root>
  )
}
