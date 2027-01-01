import './pet-pixel-ui.css'

import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'

import { AlertCircle, Clock, type IconComponent } from '@/lib/icons'
import { $petActivity, $petState, type PetState } from '@/store/pet'
import { $petPluginMessage, type PetMessageTone } from '@/store/pet-plugin-messages'

import { type PetClickExpression, PixelDizzyIcon, PixelQuestionIcon } from './pet-click-effects'
import {
  type BubbleSide,
  type PetChatStyle,
  PixelChatCueIcon,
  PixelDots,
  PixelExclaimIcon,
  PixelSpeechTail,
  PixelThoughtPuffs
} from './pet-pixel-chrome'

/**
 * Speech bubble + status glyph for the pet — the "notification" half of the
 * mascot. It externalizes what the agent is doing (Codex-style) so a glance at
 * the desktop pet replaces switching back to the window. The core status lines
 * show only in the popped-out overlay (`showStatus`); in-window the app itself
 * is the surface, so the in-window pet renders the bubble for plugin lines only.
 *
 * Plugin lines (`ctx.pet.say`, see store/pet-plugin-messages) share the bubble:
 * the newest live line shows with its plugin's name as a small label, unless
 * the agent is in an error or waiting-on-you state — those keep the bubble.
 *
 * Text is derived purely from the same `$petState` / `$petActivity` the sprite
 * already reacts to, so it never drifts from the animation. The bubble is shown
 * only when there's something worth saying (working / reviewing / a transient
 * done/error beat / waiting on the user) and is hidden at plain idle.
 */

type Tone = PetMessageTone

interface Spec {
  lines: string[]
  glyph?: IconComponent
  tone?: Tone
}

// Phrasings per mood, picked at random (no immediate repeat) for a bit of life.
// Keep them short — the bubble is tiny and never wraps.
const SPECS: Partial<Record<PetState, Spec>> = {
  run: {
    lines: [
      'working…',
      'on it…',
      'crunching…',
      'tinkering…',
      'cooking…',
      'in the weeds…',
      'wiring it up…',
      'making moves…',
      'heads down…',
      'hammering away…'
    ]
  },
  review: {
    lines: [
      'thinking…',
      'reading…',
      'reviewing…',
      'pondering…',
      'connecting dots…',
      'sizing it up…',
      'tracing it…',
      'mulling…',
      'scheming…',
      'hmm…'
    ]
  },
  failed: {
    glyph: AlertCircle,
    lines: ['hit a snag', 'welp', 'that broke', 'oof', 'snagged'],
    tone: 'error'
  },
  waiting: {
    glyph: Clock,
    lines: ['your turn', 'all yours', 'over to you', 'ball’s in your court', 'awaiting orders'],
    tone: 'wait'
  }
}

const TONE_COLOR: Record<Tone, string> = {
  error: 'var(--ui-red)',
  info: 'currentColor',
  wait: 'var(--ui-yellow)'
}

const TONE_GLYPH: Partial<Record<Tone, IconComponent>> = { error: AlertCircle, wait: Clock }

// Core states that outrank a plugin line: the pet is flagging trouble or the
// turn is paused on the user, and a plugin must not talk over that.
const PRIORITY_TONES: ReadonlySet<Tone | undefined> = new Set(['error', 'wait'])

// Random pick that avoids repeating the line we're already showing.
function pick(lines: string[], prev: string): string {
  if (lines.length <= 1) {
    return lines[0] ?? ''
  }

  let next = prev

  while (next === prev) {
    next = lines[Math.floor(Math.random() * lines.length)]
  }

  return next
}

export interface PetBubbleProps {
  /** Render the core status lines (working…, your turn). The overlay passes
   *  true; the in-window pet leaves them to the app and shows plugin lines only. */
  showStatus?: boolean
  /** Placement side relative to the pet; drives the 4-way tail orientation. */
  side?: BubbleSide
  /** Optional pixel offset along the bubble edge so the tail points directly at the pet. */
  tailPx?: number
  /** Visual style preset: saved 'pixel' theme or native 'hermes' design theme. */
  petStyle?: PetChatStyle
  /** Pet is waiting for an answer: show the clickable thought bubble ("..."). */
  thinking?: boolean
  onThinkingClick?: () => void
  /** An answer arrived while closed: show clickable "!" bubble until clicked. */
  exclaim?: boolean
  onExclaimClick?: () => void
  /** User clicked the pet: show temporary clickable chat-icon entry point inside the bubble. */
  chatCue?: boolean
  /** Click expression mode paired with the message icon ('surprise' -> + ?, 'attention' -> icon only, 'dizzy' -> + dizzy). */
  chatCueMode?: PetClickExpression | null
  onChatCueClick?: () => void
  onChatCueHoverChange?: (hovered: boolean) => void
}

export function PetBubble({
  showStatus = true,
  side = 'above',
  tailPx,
  petStyle = 'pixel',
  thinking = false,
  onThinkingClick,
  exclaim = false,
  onExclaimClick,
  chatCue = false,
  chatCueMode = null,
  onChatCueClick,
  onChatCueHoverChange
}: PetBubbleProps = {}) {
  const tailStyle = tailPx !== undefined ? ({ '--tail-pos': `${tailPx}px` } as React.CSSProperties) : undefined
  const state = useStore($petState)
  const activity = useStore($petActivity)
  const pluginLine = useStore($petPluginMessage)
  const [line, setLine] = useState('')

  // Finish beats are carried by the sprite/mail icon; idle only speaks up when
  // it's actually the user's turn. Everything else maps to a mood spec.
  const specKey: null | PetState =
    state in SPECS ? state : state === 'idle' && activity.awaitingInput ? 'waiting' : null

  const rotating = specKey === 'run' || specKey === 'review'

  // Pick a fresh line on every mood change, then keep rotating (random, no
  // repeat) only while the agent is actively working/thinking.
  useEffect(() => {
    const spec = specKey ? SPECS[specKey] : null

    if (!spec) {
      setLine('')

      return
    }

    setLine(prev => pick(spec.lines, prev))

    if (!rotating || spec.lines.length <= 1) {
      return
    }

    const id = window.setInterval(() => setLine(prev => pick(spec.lines, prev)), 2600)

    return () => window.clearInterval(id)
  }, [specKey, rotating])

  const spec = specKey ? SPECS[specKey] : null
  const highPriority = PRIORITY_TONES.has(spec?.tone)

  if (thinking && !highPriority) {
    return (
      <div className="pet-px-root" data-pet-style={petStyle}>
        <button
          aria-label="Pet is thinking (click to open chat)"
          className="pet-px-thought pet-anim-thought-in"
          data-side={side}
          data-slot="pet-thought-bubble"
          onClick={e => {
            e.stopPropagation()
            onThinkingClick?.()
          }}
          onPointerDown={e => e.stopPropagation()}
          onPointerUp={e => e.stopPropagation()}
          style={{ ...tailStyle, border: 'none', cursor: 'pointer' }}
          title="Thinking… click to reopen chat"
          type="button"
        >
          <PixelDots />
          <PixelThoughtPuffs petStyle={petStyle} side={side} />
        </button>
      </div>
    )
  }

  if (exclaim && !highPriority) {
    return (
      <div className="pet-px-root" data-pet-style={petStyle}>
        <button
          aria-label="Open pet answer"
          className="pet-px-frame pet-px-exclaim pet-anim-exclaim-idle-limited"
          data-side={side}
          data-slot="pet-exclaim-bubble"
          onClick={e => {
            e.stopPropagation()
            onExclaimClick?.()
          }}
          onPointerDown={e => e.stopPropagation()}
          onPointerUp={e => e.stopPropagation()}
          style={tailStyle}
          title="Answer ready — click to open chat"
          type="button"
        >
          <PixelExclaimIcon />
          <PixelSpeechTail petStyle={petStyle} side={side} />
        </button>
      </div>
    )
  }

  if (chatCue && !highPriority) {
    return (
      <div className="pet-px-root" data-pet-style={petStyle}>
        <button
          aria-label="Open pet chat"
          className="pet-px-frame pet-px-chat-cue pet-anim-bubble-pop"
          data-cue-mode={chatCueMode ?? 'attention'}
          data-side={side}
          data-slot="pet-chat-cue"
          onClick={e => {
            e.stopPropagation()
            onChatCueClick?.()
          }}
          onMouseEnter={() => onChatCueHoverChange?.(true)}
          onMouseLeave={() => onChatCueHoverChange?.(false)}
          onPointerDown={e => e.stopPropagation()}
          onPointerUp={e => e.stopPropagation()}
          style={tailStyle}
          title="Open pet chat"
          type="button"
        >
          <span className="pet-px-chat-cue-glyphs">
            <PixelChatCueIcon />
            {chatCueMode === 'surprise' && (
              <span aria-label="Question mark" className="pet-px-chat-cue-extra" data-slot="pet-cue-question">
                <PixelQuestionIcon />
              </span>
            )}
            {chatCueMode === 'dizzy' && (
              <span aria-label="Dizzy symbol" className="pet-px-chat-cue-extra" data-slot="pet-cue-dizzy">
                <PixelDizzyIcon />
              </span>
            )}
          </span>
          <PixelSpeechTail petStyle={petStyle} side={side} />
        </button>
      </div>
    )
  }

  if (pluginLine && !highPriority) {
    const isResting = pluginLine.pluginId === 'pet' && /^resting\b/i.test(pluginLine.text)

    if (isResting) {
      return (
        <div className="pet-px-root" data-pet-style={petStyle} style={{ pointerEvents: 'none' }}>
          <div
            className="pet-px-frame pet-px-resting pet-anim-bubble-pop"
            data-pet-plugin={pluginLine.pluginId}
            data-side={side}
            data-slot="pet-plugin-bubble"
            style={tailStyle}
          >
            <span aria-hidden="true" className="pet-px-resting-zzz">
              <span>z</span>
              <span>z</span>
              <span>Z</span>
            </span>
            <span>{pluginLine.text}</span>
            <PixelSpeechTail petStyle={petStyle} side={side} />
          </div>
        </div>
      )
    }

    const Glyph = TONE_GLYPH[pluginLine.tone]

    return (
      <div className="pet-px-root" data-pet-style={petStyle} style={{ pointerEvents: 'auto' }}>
        <div
          className="pet-px-frame pet-px-speech pet-anim-bubble-pop"
          data-pet-plugin={pluginLine.pluginId}
          data-side={side}
          data-slot="pet-plugin-bubble"
          style={tailStyle}
        >
          <span
            style={{
              color: 'var(--ui-text-secondary, var(--muted-foreground))',
              fontSize: 9,
              fontWeight: 600,
              letterSpacing: 0.2,
              lineHeight: 1,
              overflow: 'hidden',
              textOverflow: 'ellipsis',
              whiteSpace: 'nowrap'
            }}
          >
            {pluginLine.pluginName}
          </span>
          <span
            className="pet-px-speech-body pet-px-scroll"
            data-selectable-text="true"
            style={{ alignItems: 'flex-start', display: 'inline-flex', gap: 5 }}
          >
            {Glyph && (
              <span style={{ display: 'inline-flex', flex: 'none', paddingTop: 2 }}>
                <Glyph style={{ color: TONE_COLOR[pluginLine.tone], height: 12, width: 12 }} />
              </span>
            )}
            <span>{pluginLine.text}</span>
          </span>
          <PixelSpeechTail petStyle={petStyle} side={side} />
        </div>
      </div>
    )
  }

  if (!spec || !showStatus) {
    return null
  }

  const Glyph = spec.glyph
  const text = line || spec.lines[0]
  const hasText = Boolean(text)

  return (
    <div className="pet-px-root" data-pet-style={petStyle} style={{ pointerEvents: 'none' }}>
      <div
        className="pet-px-frame pet-px-speech"
        data-side={side}
        style={{
          ...tailStyle,
          alignItems: 'center',
          flexDirection: 'row',
          gap: hasText ? 5 : 0,
          lineHeight: 1.15,
          minWidth: hasText ? 54 : 0,
          padding: hasText ? '5px 8px' : 5,
          whiteSpace: 'nowrap'
        }}
      >
        {Glyph && (
          <span style={{ display: 'inline-flex' }}>
            <Glyph style={{ color: spec.tone ? TONE_COLOR[spec.tone] : 'currentColor', height: 13, width: 13 }} />
          </span>
        )}
        {text}
        <PixelSpeechTail petStyle={petStyle} side={side} />
      </div>
    </div>
  )
}
