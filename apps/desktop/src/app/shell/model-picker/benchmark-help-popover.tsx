import { ExternalLink, Info } from 'lucide-react'
import { type KeyboardEvent, type PointerEvent, useId, useLayoutEffect, useRef, useState } from 'react'

import { cn } from '@/lib/utils'

import type { ModelPickerCopy } from './copy'
import { trackModelPickerControlActivated, trackModelPickerHelpShown } from './telemetry'
import type { PickerInputMethod } from './telemetry'

type HelpPlacement = 'left-above' | 'left-below' | 'right-above' | 'right-below'

interface BenchmarkHelpPopoverProps {
  copy: ModelPickerCopy
  pickerOpenId: string
}

/**
 * The `Best for` rankings explainer (Figma 3136:11298). Non-modal: hover or
 * focus shows it without moving focus, an explicit click/Enter/Space/touch
 * pins it, and Escape closes ONLY this surface. It renders inline (not in a
 * portal) so interacting with it can never dismiss the model picker.
 */
export function BenchmarkHelpPopover({ copy, pickerOpenId }: BenchmarkHelpPopoverProps) {
  const panelId = useId()
  const titleId = useId()
  const instanceId = useId()
  const triggerRef = useRef<HTMLButtonElement>(null)
  const panelRef = useRef<HTMLDivElement>(null)
  const wrapperRef = useRef<HTMLSpanElement>(null)
  const pointerType = useRef<PickerInputMethod>('unknown')
  const helpOpenId = useRef('')
  const [hovered, setHovered] = useState(false)
  const [focused, setFocused] = useState(false)
  const [pinned, setPinned] = useState(false)
  const [suppressed, setSuppressed] = useState(false)
  const [placement, setPlacement] = useState<HelpPlacement>('right-below')
  const open = pinned || (!suppressed && (hovered || focused))

  const announce = (trigger: 'click' | 'focus' | 'hover' | 'touch', input: PickerInputMethod) => {
    helpOpenId.current ||= `${pickerOpenId}:help:${instanceId}`
    trackModelPickerHelpShown({ helpOpenId: helpOpenId.current, inputMethod: input, pickerOpenId, trigger })
  }

  const closeHelp = () => {
    setHovered(false)
    setFocused(false)
    setPinned(false)
    // A fresh open gets a fresh help_open_id; hover -> focus -> click within
    // one open keeps the same id so promotions dedupe.
    helpOpenId.current = ''
  }

  useLayoutEffect(() => {
    if (!open) {
      return
    }

    const measure = () => {
      const trigger = triggerRef.current?.getBoundingClientRect()
      const panel = panelRef.current?.getBoundingClientRect()

      if (!trigger || !panel) {
        return
      }

      const horizontal = trigger.right + 8 + panel.width > window.innerWidth - 8 ? 'left' : 'right'
      const vertical = trigger.bottom + 8 + panel.height > window.innerHeight - 8 ? 'above' : 'below'

      setPlacement(`${horizontal}-${vertical}` as HelpPlacement)
    }

    measure()
    window.addEventListener('resize', measure)

    return () => window.removeEventListener('resize', measure)
  }, [open])

  useLayoutEffect(() => {
    if (!open) {
      return
    }

    const onPointerDown = (event: globalThis.PointerEvent) => {
      if (wrapperRef.current?.contains(event.target as Node)) {
        return
      }

      closeHelp()
    }

    document.addEventListener('pointerdown', onPointerDown, true)

    return () => document.removeEventListener('pointerdown', onPointerDown, true)
  }, [open])

  const onWrapperKeyDown = (event: KeyboardEvent<HTMLSpanElement>) => {
    if (event.key !== 'Escape' || !open) {
      return
    }

    event.preventDefault()
    event.stopPropagation()
    closeHelp()
    // The focus restore itself must not reopen help. It stays suppressed until
    // the pointer re-enters or the user activates the trigger again.
    setSuppressed(true)
    triggerRef.current?.focus()
  }

  const onTriggerPointerDown = (event: PointerEvent<HTMLButtonElement>) => {
    pointerType.current = event.pointerType === 'touch' ? 'touch' : 'pointer'
  }

  const onTriggerClick = () => {
    const input = pointerType.current === 'touch' ? 'touch' : pointerType.current === 'pointer' ? 'pointer' : 'keyboard'

    setSuppressed(false)
    setPinned(true)
    setFocused(true)
    announce(input === 'touch' ? 'touch' : 'click', input)
  }

  return (
    <span
      className="mp-help-anchor"
      data-slot="benchmark-help"
      onBlurCapture={event => {
        if (wrapperRef.current?.contains(event.relatedTarget as Node | null)) {
          return
        }

        setFocused(false)
        setSuppressed(false)

        if (!hovered && !pinned) {
          helpOpenId.current = ''
        }
      }}
      onFocusCapture={() => {
        if (suppressed) {
          return
        }

        setFocused(true)
        announce('focus', 'keyboard')
      }}
      onKeyDownCapture={onWrapperKeyDown}
      onPointerEnter={() => {
        setSuppressed(false)
        setHovered(true)
        announce('hover', 'pointer')
      }}
      onPointerLeave={() => {
        setHovered(false)

        if (!focused && !pinned) {
          helpOpenId.current = ''
        }
      }}
      ref={wrapperRef}
    >
      <button
        aria-controls={panelId}
        aria-expanded={open}
        aria-label={copy.aboutTaskRankings}
        className="mp-help-trigger"
        onClick={onTriggerClick}
        onKeyDown={event => {
          if (event.key !== 'Enter' && event.key !== ' ') {
            return
          }

          // The native button would also emit a click; claim the key so one
          // activation pins help exactly once.
          event.preventDefault()
          pointerType.current = 'keyboard'
          setSuppressed(false)
          setPinned(true)
          setFocused(true)
          announce('click', 'keyboard')
        }}
        onPointerDown={onTriggerPointerDown}
        ref={triggerRef}
        type="button"
      >
        <Info aria-hidden size={16} />
      </button>

      {open ? (
        <div
          aria-labelledby={titleId}
          aria-modal="false"
          className={cn('mp-help-panel', open && 'mp-help-panel--open')}
          data-placement={placement}
          data-slot="benchmark-help-popover"
          id={panelId}
          ref={panelRef}
          role="dialog"
        >
          <span aria-hidden className="mp-help-bridge" />
          <p className="mp-help-title" id={titleId}>
            {copy.aboutTaskRankings}
          </p>
          <p className="mp-help-body">{copy.taskRankingsBody}</p>
          <a
            aria-label={`${copy.viewBench}${copy.opensInNewTab}`}
            className="mp-help-link"
            href="https://portal.nousresearch.com/bench"
            onClick={() => {
              trackModelPickerControlActivated({
                control: 'bench_link',
                helpOpenId: helpOpenId.current,
                inputMethod: pointerType.current === 'touch' ? 'touch' : pointerType.current,
                pickerOpenId
              })
            }}
            onKeyDown={() => {
              pointerType.current = 'keyboard'
            }}
            rel="noopener noreferrer"
            target="_blank"
          >
            <span>{copy.viewBench}</span>
            <ExternalLink aria-hidden size={14} />
          </a>
        </div>
      ) : null}
    </span>
  )
}
