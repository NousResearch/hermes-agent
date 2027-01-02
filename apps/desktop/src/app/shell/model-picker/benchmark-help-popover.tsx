import { randomUuid } from '@hermes/shared'
import { ExternalLink, Info } from 'lucide-react'
import { type KeyboardEvent, type PointerEvent, useEffect, useId, useRef, useState } from 'react'

import { handleExternalAnchorAuxClick, handleExternalAnchorClick } from '@/lib/external-open'
import { cn } from '@/lib/utils'

import type { ModelPickerCopy } from './copy'
import { ModelPickerPortal } from './portal-layer'
import { trackModelPickerControlActivated, trackModelPickerHelpShown } from './telemetry'
import type { PickerInputMethod } from './telemetry'

interface BenchmarkHelpPopoverProps {
  copy: ModelPickerCopy
  onOpenChange?: (open: boolean) => void
  pickerOpenId: string
}

/**
 * The `Best for` rankings explainer (Figma 3136:11298). Non-modal: hover or
 * focus shows it without moving focus, an explicit click/Enter/Space/touch
 * pins it, and Escape closes ONLY this surface. The panel is portalled to the
 * body so the parent menu's overflow and Dismissable Layer cannot clip or
 * dismiss it.
 */
export function BenchmarkHelpPopover({ copy, onOpenChange, pickerOpenId }: BenchmarkHelpPopoverProps) {
  const panelId = useId()
  const titleId = useId()
  const triggerRef = useRef<HTMLButtonElement>(null)
  const panelRef = useRef<HTMLDivElement>(null)
  const wrapperRef = useRef<HTMLSpanElement>(null)
  const lastPointerType = useRef<PickerInputMethod>('unknown')
  const helpOpenId = useRef('')
  const suppressedRef = useRef(false)
  const [hovered, setHovered] = useState(false)
  const [focused, setFocused] = useState(false)
  const [pinned, setPinned] = useState(false)
  const [suppressed, setSuppressed] = useState(false)
  const open = pinned || (!suppressed && (hovered || focused))

  const withinHelp = (target: EventTarget | null) =>
    (target instanceof Node && wrapperRef.current?.contains(target)) ||
    (target instanceof Node && panelRef.current?.contains(target))

  const announce = (trigger: 'click' | 'focus' | 'hover' | 'touch', input: PickerInputMethod) => {
    helpOpenId.current ||= `${pickerOpenId}:help:${randomUuid()}`
    trackModelPickerHelpShown({ helpOpenId: helpOpenId.current, inputMethod: input, pickerOpenId, trigger })
  }

  const suppress = (value: boolean) => {
    suppressedRef.current = value
    setSuppressed(value)
  }

  const closeHelp = () => {
    setHovered(false)
    setFocused(false)
    setPinned(false)
    helpOpenId.current = ''
  }

  useEffect(() => {
    onOpenChange?.(open)
  }, [onOpenChange, open])

  useEffect(() => () => onOpenChange?.(false), [onOpenChange])

  // Radix's DismissableLayer binds `document` keydown in the capture phase,
  // before React. Window capture is earlier still, so an open help panel owns
  // its Escape and stops the picker from closing.
  useEffect(() => {
    if (!open) {
      return
    }

    const onKeyDown = (event: globalThis.KeyboardEvent) => {
      if (event.key !== 'Escape' || event.defaultPrevented) {
        return
      }

      event.preventDefault()
      event.stopImmediatePropagation()
      event.stopPropagation()
      closeHelp()
      suppress(true)
      triggerRef.current?.focus()
    }

    window.addEventListener('keydown', onKeyDown, true)

    return () => window.removeEventListener('keydown', onKeyDown, true)
  }, [open])

  useEffect(() => {
    if (!open) {
      return
    }

    const onPointerDown = (event: globalThis.PointerEvent) => {
      if (withinHelp(event.target)) {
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
    suppress(true)
    triggerRef.current?.focus()
  }

  const onTriggerPointerDown = (event: PointerEvent<HTMLButtonElement>) => {
    lastPointerType.current = event.pointerType === 'touch' ? 'touch' : 'pointer'
  }

  const onTriggerClick = () => {
    const input =
      lastPointerType.current === 'touch'
        ? 'touch'
        : lastPointerType.current === 'pointer'
          ? 'pointer'
          : 'keyboard'

    suppress(false)
    setPinned(true)
    setFocused(true)
    announce(input === 'touch' ? 'touch' : 'click', input)
  }

  return (
    <span
      className="mp-help-anchor"
      data-slot="benchmark-help"
      onBlurCapture={event => {
        if (withinHelp(event.relatedTarget)) {
          return
        }

        setFocused(false)
        suppress(false)

        if (!hovered && !pinned) {
          helpOpenId.current = ''
        }
      }}
      onFocusCapture={event => {
        if (suppressedRef.current || !withinHelp(event.target)) {
          return
        }

        setFocused(true)
        announce('focus', 'keyboard')
      }}
      onKeyDownCapture={onWrapperKeyDown}
      onPointerEnter={event => {
        if (event.pointerType === 'touch') {
          return
        }

        suppress(false)
        setHovered(true)
        announce('hover', 'pointer')
      }}
      onPointerLeave={event => {
        if (event.pointerType === 'touch' || withinHelp(event.relatedTarget)) {
          return
        }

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
          lastPointerType.current = 'keyboard'
          suppress(false)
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

      <ModelPickerPortal
        anchorRef={triggerRef}
        aria-labelledby={titleId}
        aria-modal="false"
        className={cn('mp-help-panel', open && 'mp-help-panel--open')}
        data-slot="benchmark-help-popover"
        id={panelId}
        layer="help"
        onFocusCapture={() => {
          if (suppressedRef.current) {
            return
          }

          setFocused(true)
        }}
        onPointerEnter={event => {
          if (event.pointerType === 'touch') {
            return
          }

          setHovered(true)
        }}
        onPointerLeave={event => {
          if (event.pointerType === 'touch' || withinHelp(event.relatedTarget)) {
            return
          }

          setHovered(false)

          if (!focused && !pinned) {
            helpOpenId.current = ''
          }
        }}
        open={open}
        panelRef={panelRef}
        role="dialog"
        variant="help"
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
          onAuxClick={event => handleExternalAnchorAuxClick(event, 'https://portal.nousresearch.com/bench')}
          onClick={event => {
            const input =
              event.detail === 0
                ? 'keyboard'
                : lastPointerType.current === 'touch'
                  ? 'touch'
                  : lastPointerType.current === 'pointer'
                    ? 'pointer'
                    : 'unknown'

            trackModelPickerControlActivated({
              control: 'bench_link',
              helpOpenId: helpOpenId.current,
              inputMethod: input,
              pickerOpenId
            })
            handleExternalAnchorClick(event, 'https://portal.nousresearch.com/bench')
          }}
          onPointerDown={event => {
            lastPointerType.current = event.pointerType === 'touch' ? 'touch' : 'pointer'
          }}
          rel="noopener noreferrer"
          target="_blank"
        >
          <span>{copy.viewBench}</span>
          <ExternalLink aria-hidden size={14} />
        </a>
      </ModelPickerPortal>
    </span>
  )
}
