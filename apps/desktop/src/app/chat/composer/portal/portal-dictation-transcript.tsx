import { useLayoutEffect, useRef } from 'react'

import { useForcedTextDirection } from '@/store/text-direction'
interface PortalDictationTranscriptProps {
  /** True while the engine still streams (`recording`): only live words run the reveal. */
  live: boolean
  /** Live STT text so far; `''` whenever the host streams nothing (see VoiceActivityState.partial). */
  partial?: string
}

/**
 * The live STT hypothesis (HADESK-621), drawn directly above the dictation strip. The card grows
 * upward as the words arrive, in the editor's own type and at the editor's own 240px cap, so the
 * draft the editor keeps above it reads as one paragraph of crisp ink followed by muted speech.
 *
 * One span per word, not one text node: a node whose text merely changes never restarts a CSS
 * animation, so only the words that just arrived (new nodes, `key` = index) can reveal.
 */
export function PortalDictationTranscript({ live, partial }: PortalDictationTranscriptProps) {
  const scroller = useRef<HTMLDivElement | null>(null)
  const textDirection = useForcedTextDirection()
  const text = partial?.trim() ?? ''
  // One span per word, each carrying its own trailing space (`pre-wrap`), so the transcript
  // reflows exactly like the draft it follows.
  const words = text ? text.split(' ') : []

  // Stick to the newest words before the browser paints them: past the cap, the pane must show
  // what was just said, never a frame of the words the user has already read — including when the
  // window shrinks while `transcribing` and no further partial arrives.
  useLayoutEffect(() => {
    const node = scroller.current

    if (!node) {
      return
    }

    const pinToBottom = () => {
      node.scrollTop = node.scrollHeight
    }

    pinToBottom()

    if (typeof ResizeObserver === 'undefined') {
      return
    }

    const observer = new ResizeObserver(pinToBottom)
    observer.observe(node)

    return () => observer.disconnect()
  }, [text])

  if (!words.length) {
    return null
  }

  return (
    <div
      aria-live="polite"
      className="portal-dictation-transcript"
      data-live={live ? '' : undefined}
      data-slot="portal-dictation-transcript"
      dir={textDirection}
      ref={scroller}
    >
      {words.map((word, index) => (
        <span className="portal-dictation-transcript-word" key={index}>
          {word}
          {index < words.length - 1 ? ' ' : ''}
        </span>
      ))}
    </div>
  )
}
