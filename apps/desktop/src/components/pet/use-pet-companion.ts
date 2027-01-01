import { useCallback, useEffect, useRef, useState } from 'react'

import { dispatchNativeNotification } from '@/store/native-notifications'
import { PET_ASK_BUBBLE_MAX_CHARS } from '@/store/pet-ask'
import { $petInfo } from '@/store/pet'
import type { PetChatMessage } from '@/store/pet-chat'
import { hasGreetedToday, markGreetedToday, pickPetGreeting } from '@/store/pet-greetings'
import type { PetPluginMessage } from '@/store/pet-plugin-messages'

import type { PetClickExpression } from './pet-click-effects'

// The chat-icon indicator auto-dismisses so it never lingers permanently.
export const CHAT_CUE_TTL_MS = 4500
// Click classification windows (single vs double vs rapid 3+ clicks).
export const DOUBLE_CLICK_WINDOW_MS = 260
export const RAPID_CLICK_WINDOW_MS = 650
export const EXPRESSION_TTL_MS = 2400

export interface UsePetCompanionOptions {
  busy: boolean
  chatFocus: string
  chatMessages: PetChatMessage[]
  chatOpen: boolean
  onAsk: (text: string) => void
  onOpenChat: () => void
  pluginMessage: PetPluginMessage | null
}

/**
 * Shared interaction + companion chatbox state machine used by BOTH the
 * in-window Hermes pet (`FloatingPet`) and the popped-out desktop pet
 * (`PetOverlayApp`).
 *
 * Guarantees identical click/double-click/rapid-click expressions, chat-icon
 * entry point (clicking the pet NEVER auto-opens chat), greetings, optimistic
 * user lines, thinking dots, arrival "!" indicator, and inline send errors in
 * every roaming mode.
 */
export function usePetCompanion({
  busy,
  chatFocus,
  chatMessages,
  chatOpen,
  onAsk,
  onOpenChat,
  pluginMessage
}: UsePetCompanionOptions) {
  const [chatDraft, setChatDraft] = useState('')
  const [greeting, setGreeting] = useState<string | null>(null)
  const [chatExpanded, setChatExpanded] = useState(false)
  const [panelAnim, setPanelAnim] = useState<'open' | 'expand'>('open')
  const [chatCue, setChatCue] = useState(false)
  const [chatCueSeq, setChatCueSeq] = useState(0)
  const [chatCueHovered, setChatCueHovered] = useState(false)
  const [clickExpression, setClickExpression] = useState<PetClickExpression | null>(null)
  const [expressionSeq, setExpressionSeq] = useState(0)
  const [petPending, setPetPending] = useState(false)
  const [optimisticUserText, setOptimisticUserText] = useState<string | null>(null)
  const [inlineError, setInlineError] = useState<string | null>(null)
  const [unreadAnswerSession, setUnreadAnswerSession] = useState<string | null>(null)
  const [petHopSeq, setPetHopSeq] = useState(0)

  const chatOpenRef = useRef(chatOpen)
  chatOpenRef.current = chatOpen
  const chatInputRef = useRef<HTMLInputElement | null>(null)
  const threadRef = useRef<HTMLDivElement | null>(null)
  const lastPetMsgBySessionRef = useRef<Record<string, string>>({})
  const clickTimesRef = useRef<number[]>([])
  const singleClickTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)

  const triggerHop = useCallback(() => setPetHopSeq(n => n + 1), [])

  const cancelPendingClick = useCallback(() => {
    setClickExpression(null)

    if (singleClickTimerRef.current) {
      clearTimeout(singleClickTimerRef.current)
      singleClickTimerRef.current = null
    }
  }, [])

  // Handle focus/reset when the panel opens.
  useEffect(() => {
    if (chatOpen) {
      setChatCue(false)
      setClickExpression(null)
      setUnreadAnswerSession(prev => (prev === chatFocus ? null : prev))
      setPanelAnim('open')
      requestAnimationFrame(() => chatInputRef.current?.focus())
    }
  }, [chatOpen, chatFocus])

  // Curated greeting on fresh open (empty thread).
  useEffect(() => {
    if (!chatOpen) {
      setGreeting(null)
      setChatExpanded(false)

      return
    }

    if (chatMessages.length === 0) {
      setGreeting(
        pickPetGreeting({
          firstOpenOfDay: !hasGreetedToday(),
          hour: new Date().getHours(),
          sessionBusy: busy
        })
      )
      markGreetedToday()
    } else {
      setGreeting(null)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [chatOpen])

  // Detect newly arrived pet answers + clear optimistic echoes when persisted.
  useEffect(() => {
    const lastPetMsg = [...chatMessages].reverse().find(m => m.role === 'pet')
    const lastUserMsg = [...chatMessages].reverse().find(m => m.role === 'user')

    if (lastUserMsg) {
      setOptimisticUserText(prev => (prev && lastUserMsg.text === prev ? null : prev))
    }

    if (chatFocus && lastPetMsg) {
      const prevId = lastPetMsgBySessionRef.current[chatFocus]
      lastPetMsgBySessionRef.current[chatFocus] = lastPetMsg.id

      if (prevId !== undefined && prevId !== lastPetMsg.id) {
        setPetPending(false)
        setOptimisticUserText(null)
        setInlineError(null)
        setPetHopSeq(n => n + 1)

        if (!chatOpenRef.current) {
          setUnreadAnswerSession(chatFocus)
          setChatCue(false)
          // The "!" only reaches eyes already on the pet, so a backgrounded
          // user gets the same news as an OS toast. backgroundDone is the
          // honest kind (the side question IS a background task); the
          // coalesce key collapses the in-window and overlay copies of this
          // effect into one toast, and the native guards (prefs, active
          // session, backgrounded) still apply.
          dispatchNativeNotification({
            body: lastPetMsg.text.slice(0, PET_ASK_BUBBLE_MAX_CHARS),
            coalesceKey: `pet-answer:${lastPetMsg.id}`,
            kind: 'backgroundDone',
            sessionId: chatFocus,
            title: $petInfo.get().displayName?.trim() || 'Pet'
          })
        }
      }
    } else if (chatFocus && !(chatFocus in lastPetMsgBySessionRef.current)) {
      lastPetMsgBySessionRef.current[chatFocus] = ''
    }
  }, [chatFocus, chatMessages])

  // Surface a `couldn't ask:` error plugin message inline and stop the thinking dots.
  useEffect(() => {
    if (pluginMessage && pluginMessage.pluginId === 'pet' && pluginMessage.tone === 'error') {
      setPetPending(false)
      setInlineError(pluginMessage.text)
    }
  }, [pluginMessage])

  // Auto-dismiss the click-to-chat icon so it never stays stuck above the pet.
  // Re-clicking resets the timer; hovering the icon pauses dismissal.
  useEffect(() => {
    if (!chatCue || chatCueHovered) {
      return
    }

    const id = window.setTimeout(() => {
      setChatCue(false)
    }, CHAT_CUE_TTL_MS)

    return () => window.clearTimeout(id)
  }, [chatCue, chatCueSeq, chatCueHovered])

  // Return temporary click expressions naturally to idle.
  useEffect(() => {
    if (!clickExpression) {
      return
    }

    const id = window.setTimeout(() => {
      setClickExpression(null)
    }, EXPRESSION_TTL_MS)

    return () => window.clearTimeout(id)
  }, [clickExpression, expressionSeq])

  // Clean up any pending click timer on unmount.
  useEffect(
    () => () => {
      if (singleClickTimerRef.current) {
        clearTimeout(singleClickTimerRef.current)
      }
    },
    []
  )

  // Clear transient optimistic/error rows and the unsent draft when switching
  // sessions — a draft typed against one chat must never send into another.
  useEffect(() => {
    setChatDraft('')
    setOptimisticUserText(null)
    setInlineError(null)
    setPetPending(false)
  }, [chatFocus])

  // Auto-scroll the chat thread when new messages or thinking dots appear.
  useEffect(() => {
    if (threadRef.current) {
      threadRef.current.scrollTop = threadRef.current.scrollHeight
    }
  }, [chatMessages.length, greeting, petPending, optimisticUserText, inlineError, chatExpanded])

  const openChatFromBubble = useCallback(() => {
    if (singleClickTimerRef.current) {
      clearTimeout(singleClickTimerRef.current)
      singleClickTimerRef.current = null
    }

    setChatCue(false)
    setClickExpression(null)
    setUnreadAnswerSession(null)
    triggerHop()

    if (!chatOpenRef.current) {
      onOpenChat()
    }
  }, [onOpenChat, triggerHop])

  /**
   * Single click → surprise (floating ! + Message Icon + ?)
   * Double click → attention (Message Icon only, no ?)
   * Rapid click (3+ clicks) → dizzy (orbiting stars + Message Icon + Dizzy)
   * None of these ever auto-open the full chat panel.
   */
  const recordPetClick = useCallback(() => {
    triggerHop()

    if (chatOpenRef.current) {
      return
    }

    const now = Date.now()
    const recent = [...clickTimesRef.current.filter(t => now - t <= RAPID_CLICK_WINDOW_MS), now]
    clickTimesRef.current = recent

    if (singleClickTimerRef.current) {
      clearTimeout(singleClickTimerRef.current)
      singleClickTimerRef.current = null
    }

    if (recent.length >= 3) {
      setClickExpression('dizzy')
      setExpressionSeq(n => n + 1)
      setChatCue(true)
      setChatCueSeq(n => n + 1)

      return
    }

    if (recent.length === 2 && now - (recent[0] ?? 0) <= DOUBLE_CLICK_WINDOW_MS) {
      setClickExpression('attention')
      setExpressionSeq(n => n + 1)
      setChatCue(true)
      setChatCueSeq(n => n + 1)

      return
    }

    singleClickTimerRef.current = setTimeout(() => {
      singleClickTimerRef.current = null
      if (!chatOpenRef.current) {
        setClickExpression('surprise')
        setExpressionSeq(n => n + 1)
        setChatCue(true)
        setChatCueSeq(n => n + 1)
      }
    }, DOUBLE_CLICK_WINDOW_MS)
  }, [triggerHop])

  const sendChat = useCallback(() => {
    const text = chatDraft.trim()

    if (!text) {
      return
    }

    setChatDraft('')
    setInlineError(null)
    setOptimisticUserText(text)
    setPetPending(true)
    onAsk(text)
  }, [chatDraft, onAsk])

  const toggleExpand = useCallback(() => {
    setPanelAnim('expand')
    setChatExpanded(prev => !prev)
  }, [])

  const hasUnreadAnswer = Boolean(unreadAnswerSession && unreadAnswerSession === chatFocus && !chatOpen)

  // Compact box footprint for lightweight bubbles (chat icon, "!", "...") so clicking
  // the pet barely expands the overlay and never moves the pet on screen.
  const bubbleSize =
    chatCue || hasUnreadAnswer
      ? { w: 60, h: 40 }
      : petPending
        ? { w: 84, h: 42 }
        : { w: 230, h: 96 }

  return {
    bubbleSize,
    cancelPendingClick,
    chatCue,
    chatCueHovered,
    chatDraft,
    chatExpanded,
    chatInputRef,
    chatOpenRef,
    clickExpression,
    greeting,
    hasUnreadAnswer,
    inlineError,
    openChatFromBubble,
    optimisticUserText,
    panelAnim,
    petHopSeq,
    petPending,
    recordPetClick,
    sendChat,
    setChatCue,
    setChatCueHovered,
    setChatDraft,
    threadRef,
    toggleExpand,
    triggerHop
  }
}
