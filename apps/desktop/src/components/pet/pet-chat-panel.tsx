import './pet-pixel-ui.css'

import { type CSSProperties, type RefObject } from 'react'

import { isSubmitEnter } from '@/lib/ime'
import type { PetChatMessage } from '@/store/pet-chat'

import {
  type BubbleSide,
  type PetChatStyle,
  PixelCloseIcon,
  PixelDots,
  PixelExpandIcon,
  PixelShrinkIcon,
  PixelSpeechTail
} from './pet-pixel-chrome'

// Compact (default) and expanded (phone-size) companion chatbox dimensions.
export const COMPACT_PANEL_W = 316
export const COMPACT_PANEL_H = 300
export const EXPANDED_PANEL_W = 380
export const EXPANDED_PANEL_H = 500
export const PANEL_GAP = 14

/** One companion chatbox line: pet lines carry the pet's name label; user lines sit right. */
function ChatLine({
  animate,
  name,
  role,
  text
}: {
  animate?: boolean
  name: string
  role: 'pet' | 'user'
  text: string
}) {
  const pet = role === 'pet'

  return (
    <div className={`pet-px-chat-row ${pet ? 'pet' : 'user'} ${animate ? 'pet-anim-greeting-in' : ''}`}>
      {pet && <div className="pet-px-chat-sender">{name}</div>}
      <div className="pet-px-chat-msg" data-selectable-text="true">
        {text}
      </div>
    </div>
  )
}

export interface PetChatPanelProps {
  chatDraft: string
  chatExpanded: boolean
  chatMessages: PetChatMessage[]
  greeting: string | null
  inlineError: string | null
  inputRef: RefObject<HTMLInputElement | null>
  onChatDraftChange: (value: string) => void
  onClose: () => void
  onMinimize: () => void
  onSend: () => void
  onToggleExpand: () => void
  optimisticUserText: string | null
  panelAnim: 'open' | 'expand'
  petName: string
  petPending: boolean
  petStyle: PetChatStyle
  side: BubbleSide
  style: CSSProperties
  tailPx?: number
  threadRef: RefObject<HTMLDivElement | null>
}

/**
 * Shared companion chatbox rendered identically inside the Hermes window
 * (`FloatingPet`) and in the popped-out desktop overlay (`PetOverlayApp`).
 *
 * Pure presentation over the shared Hermes theme variables (`petStyle` toggles
 * Pixel Art vs Default Hermes layout without duplicating chat state or transport).
 */
export function PetChatPanel({
  chatDraft,
  chatExpanded,
  chatMessages,
  greeting,
  inlineError,
  inputRef,
  onChatDraftChange,
  onClose,
  onMinimize,
  onSend,
  onToggleExpand,
  optimisticUserText,
  panelAnim,
  petName,
  petPending,
  petStyle,
  side,
  style,
  tailPx,
  threadRef
}: PetChatPanelProps) {
  return (
    <div
      aria-label="Pet companion chat"
      className={`pet-px-frame-lg pet-px-chat ${chatExpanded ? 'expanded' : ''} ${
        panelAnim === 'expand' ? 'pet-anim-panel-expand' : 'pet-anim-panel-open'
      }`}
      data-expanded={chatExpanded ? 'true' : 'false'}
      data-side={side}
      data-slot="pet-chat"
      onPointerDown={e => e.stopPropagation()}
      onPointerUp={e => e.stopPropagation()}
      style={{
        ...style,
        ...(tailPx !== undefined ? ({ '--tail-pos': `${tailPx}px` } as CSSProperties) : {})
      }}
    >
      <div className="pet-px-chat-header">
        <span className="pet-px-chat-title">
          <span className={`pet-px-status-pip ${petPending ? 'thinking' : ''}`} />
          <span className="pet-px-chat-title-text">{petName}</span>
        </span>
        <span className="pet-px-chat-actions">
          <button
            aria-label={chatExpanded ? 'Restore compact pet chat' : 'Expand pet chat'}
            className="pet-px-icon-btn"
            onClick={onToggleExpand}
            title={chatExpanded ? 'Compact size' : 'Expand to phone size'}
            type="button"
          >
            {chatExpanded ? <PixelShrinkIcon /> : <PixelExpandIcon />}
          </button>
          <button
            aria-label="Close pet chat (the pet rests)"
            className="pet-px-icon-btn close"
            onClick={onClose}
            title="Close (pet rests)"
            type="button"
          >
            <PixelCloseIcon />
          </button>
        </span>
      </div>

      <div className="pet-px-chat-thread pet-px-scroll" ref={threadRef}>
        {greeting !== null && <ChatLine animate name={petName} role="pet" text={greeting} />}
        {chatMessages.map(m => (
          <ChatLine key={m.id} name={petName} role={m.role} text={m.text} />
        ))}
        {optimisticUserText !== null && <ChatLine name={petName} role="user" text={optimisticUserText} />}
        {inlineError !== null && <ChatLine name={petName} role="pet" text={inlineError} />}
        {petPending && (
          <div className="pet-px-chat-row pet">
            <div className="pet-px-chat-sender">{petName}</div>
            <div
              aria-label="Pet is thinking"
              className="pet-px-chat-msg pet-anim-thought-in"
              style={{ alignItems: 'center', display: 'inline-flex', padding: '8px 12px' }}
            >
              <PixelDots />
            </div>
          </div>
        )}
      </div>

      <div className="pet-px-chat-footer">
        <div className="pet-px-input-well">
          <input
            aria-label="Ask the pet about this session"
            className="pet-px-input"
            onChange={e => onChatDraftChange(e.target.value)}
            onKeyDown={e => {
              if (isSubmitEnter(e) && !e.shiftKey) {
                e.preventDefault()
                onSend()
              } else if (e.key === 'Escape') {
                onMinimize()
              }
            }}
            placeholder="Ask a question…"
            ref={inputRef}
            value={chatDraft}
          />
        </div>
        <button className="pet-px-send-btn" onClick={onSend} type="button">
          Ask
        </button>
      </div>
      <PixelSpeechTail petStyle={petStyle} side={side} />
    </div>
  )
}
