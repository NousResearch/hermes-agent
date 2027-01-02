'use client'

import './sheet.css'

import { Dialog as SheetPrimitive } from 'radix-ui'
import * as React from 'react'

import { Codicon } from '@/components/ui/codicon'
import { DialogPortalContainerContext } from '@/components/ui/dialog-portal-context'
import { FieldLabelProvider } from '@/components/ui/field-label'
import { useOpenSheet } from '@/components/ui/open-sheets'
import {
  canAnimateSheet,
  type CloseIconElements,
  queryCloseIcon,
  readCloseIconState,
  readSheetMotionState,
  type SheetMotionSession,
  type SheetReveal,
  startSheetEnter,
  startSheetExit,
  startSheetReveal
} from '@/components/ui/sheet-motion'
import { keepOpenForToast } from '@/components/ui/toast-outside'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'
import { useOpenAfterAppQuestion } from '@/store/app-question'

interface SheetOpenContextValue {
  open: boolean
}

const SheetOpenContext = React.createContext<SheetOpenContextValue>({ open: false })

interface SheetMotionContextValue {
  markCloseByButton: () => void
  registerCloseIcon: (elements: CloseIconElements | null) => void
}

const noopMotionContext: SheetMotionContextValue = {
  markCloseByButton: () => {},
  registerCloseIcon: () => {}
}

const SheetMotionContext = React.createContext<SheetMotionContextValue>(noopMotionContext)

function Sheet({
  defaultOpen = false,
  onOpenChange,
  open: openProp,
  ...props
}: React.ComponentProps<typeof SheetPrimitive.Root>) {
  const [uncontrolledOpen, setUncontrolledOpen] = React.useState(defaultOpen)
  const isControlled = openProp !== undefined
  const open = useOpenAfterAppQuestion(isControlled ? openProp : uncontrolledOpen)

  const handleOpenChange = React.useCallback(
    (next: boolean) => {
      if (!isControlled) {
        setUncontrolledOpen(next)
      }

      onOpenChange?.(next)
    },
    [isControlled, onOpenChange]
  )

  const openContext = React.useMemo(() => ({ open }), [open])

  return (
    <SheetOpenContext.Provider value={openContext}>
      <FieldLabelProvider value={undefined}>
        <SheetPrimitive.Root data-slot="sheet" onOpenChange={handleOpenChange} open={open} {...props} />
      </FieldLabelProvider>
    </SheetOpenContext.Provider>
  )
}

function SheetTrigger({ ...props }: React.ComponentProps<typeof SheetPrimitive.Trigger>) {
  return <SheetPrimitive.Trigger data-slot="sheet-trigger" {...props} />
}

function SheetClose({ ...props }: React.ComponentProps<typeof SheetPrimitive.Close>) {
  return <SheetPrimitive.Close data-slot="sheet-close" {...props} />
}

function SheetPortal({ ...props }: React.ComponentProps<typeof SheetPrimitive.Portal>) {
  return <SheetPrimitive.Portal data-slot="sheet-portal" {...props} />
}

function SheetOverlay({
  animated = false,
  className,
  ...props
}: React.ComponentProps<typeof SheetPrimitive.Overlay> & { animated?: boolean }) {
  return (
    <SheetPrimitive.Overlay
      className={cn(
        'fixed inset-0 z-50 bg-black/22',
        !animated &&
          'data-[state=closed]:animate-out data-[state=closed]:fade-out-0 data-[state=open]:animate-in data-[state=open]:fade-in-0',
        className
      )}
      data-slot="sheet-overlay"
      {...props}
    />
  )
}

interface SheetCloseButtonProps extends Omit<React.ComponentProps<'button'>, 'children'> {
  asDialogClose?: boolean
  srLabel?: string
}

function SheetCloseButton({ asDialogClose = false, className, onClick, srLabel, ...props }: SheetCloseButtonProps) {
  const motion = React.useContext(SheetMotionContext)
  const svgRef = React.useRef<SVGSVGElement | null>(null)
  const line0Ref = React.useRef<SVGLineElement | null>(null)
  const line1Ref = React.useRef<SVGLineElement | null>(null)

  React.useLayoutEffect(() => {
    motion.registerCloseIcon({
      strokes: [line0Ref.current, line1Ref.current],
      svg: svgRef.current
    })

    return () => motion.registerCloseIcon(null)
  }, [motion])

  const handleClick: React.MouseEventHandler<HTMLButtonElement> = event => {
    motion.markCloseByButton()
    onClick?.(event)
  }

  const icon = (
    <svg aria-hidden="true" className="sheet-close-icon" data-slot="sheet-close-icon" ref={svgRef} viewBox="0 0 16 16">
      <line data-sheet-close-stroke="0" ref={line0Ref} x1="3" x2="13" y1="3" y2="13" />
      <line data-sheet-close-stroke="1" ref={line1Ref} x1="13" x2="3" y1="3" y2="13" />
    </svg>
  )

  if (asDialogClose) {
    return (
      <SheetPrimitive.Close
        className={cn('sheet-close-button', className)}
        data-slot="sheet-close-button"
        onClick={handleClick}
        {...props}
      >
        {icon}
        {srLabel ? <span className="sr-only">{srLabel}</span> : null}
      </SheetPrimitive.Close>
    )
  }

  return (
    <button
      className={cn('sheet-close-button', className)}
      data-slot="sheet-close-button"
      onClick={handleClick}
      type="button"
      {...props}
    >
      {icon}
      {srLabel ? <span className="sr-only">{srLabel}</span> : null}
    </button>
  )
}

type SheetContentProps = React.ComponentProps<typeof SheetPrimitive.Content> & {
  onExitComplete?: () => void
  showCloseButton?: boolean
  /** `extraWide` (right side only): 640px docked, the whole window at 640px and below. It has no gap or
   *  padding of its own; lay its header, body and footer out with `SHEET_INSET`. */
  size?: 'default' | 'extraWide'
  side?: 'top' | 'right' | 'bottom' | 'left'
}

/** An extra wide sheet's content insets, safe areas included, for its header (`top` + `x`), body (`x`) and
 *  footer (`x` + `bottom`). `bleed` takes a child of an `x` region back out to the sheet's edges. */
const SHEET_INSET = {
  bleed: '-mr-(--sheet-inset-right) -ml-(--sheet-inset-left)',
  bottom: 'pb-(--sheet-inset-bottom)',
  top: 'pt-(--sheet-inset-top)',
  x: 'pr-(--sheet-inset-right) pl-(--sheet-inset-left)'
} as const

function useComposedContentRef(externalRef: SheetContentProps['ref'], onNode: (node: HTMLDivElement | null) => void) {
  return React.useCallback(
    (node: HTMLDivElement | null) => {
      onNode(node)

      if (typeof externalRef === 'function') {
        externalRef(node)
      } else if (externalRef) {
        externalRef.current = node
      }
    },
    [externalRef, onNode]
  )
}

function useRightSheetMotion(open: boolean, contentNode: HTMLDivElement | null, onExitComplete?: () => void) {
  const [retained, setRetained] = React.useState(false)
  const overlayRef = React.useRef<HTMLDivElement | null>(null)
  const closeIconRef = React.useRef<CloseIconElements | null>(null)
  const closeByButtonRef = React.useRef(false)
  const sessionRef = React.useRef<SheetMotionSession | null>(null)
  const revealRef = React.useRef<SheetReveal | null>(null)
  const prevOpenRef = React.useRef(false)
  const generationRef = React.useRef(0)
  const onExitCompleteRef = React.useRef(onExitComplete)

  React.useLayoutEffect(() => {
    onExitCompleteRef.current = onExitComplete
  })

  const stopMotion = React.useCallback(() => {
    sessionRef.current?.cancel()
    sessionRef.current = null
    revealRef.current?.cancel()
    revealRef.current = null
  }, [])

  const beginEnter = React.useCallback((content: HTMLDivElement) => {
    // Reopened mid-exit: the panel and × turn around from where they are and the frozen reveal plays on.
    const interrupting = sessionRef.current?.isActive() === true
    const closeIcon = closeIconRef.current ?? queryCloseIcon(content)
    const from = interrupting ? readSheetMotionState(content, overlayRef.current) : null
    const fromClose = interrupting ? readCloseIconState(closeIcon) : null
    sessionRef.current?.cancel()
    sessionRef.current = startSheetEnter({ closeIcon, content, from, fromClose, overlay: overlayRef.current })

    if (interrupting && revealRef.current) {
      revealRef.current.resume()
    } else {
      revealRef.current?.cancel()
      revealRef.current = startSheetReveal(content)
    }

    setRetained(true)

    if (interrupting && !content.contains(document.activeElement)) {
      content.focus({ preventScroll: true })
    }
  }, [])

  const beginExit = React.useCallback((content: HTMLDivElement, viaCloseButton: boolean) => {
    // Clearing focus synchronously avoids waiting for the browser's next-frame `inert` focus fixup.
    if (document.activeElement instanceof HTMLElement && content.contains(document.activeElement)) {
      document.activeElement.blur()
    }

    const generation = generationRef.current
    const from = readSheetMotionState(content, overlayRef.current)
    const closeIcon = closeIconRef.current ?? queryCloseIcon(content)
    const fromClose = readCloseIconState(closeIcon)
    sessionRef.current?.cancel()
    // Lines still revealing stay as they look while the panel leaves, rather than snapping fully shown.
    revealRef.current?.hold()
    sessionRef.current = startSheetExit({
      closeIcon,
      content,
      from,
      fromClose,
      onFinish: () => {
        if (generationRef.current !== generation) {
          return
        }

        sessionRef.current = null
        revealRef.current?.cancel()
        revealRef.current = null
        setRetained(false)
        onExitCompleteRef.current?.()
      },
      overlay: overlayRef.current,
      viaCloseButton
    })
  }, [])

  React.useLayoutEffect(() => {
    if (open && !prevOpenRef.current) {
      if (!contentNode) {
        return
      }

      prevOpenRef.current = true
      closeByButtonRef.current = false
      generationRef.current += 1

      if (!canAnimateSheet(contentNode)) {
        stopMotion()
        setRetained(false)

        return
      }

      beginEnter(contentNode)

      return
    }

    if (!open && prevOpenRef.current) {
      prevOpenRef.current = false
      const viaCloseButton = closeByButtonRef.current
      closeByButtonRef.current = false
      generationRef.current += 1

      if (!contentNode || !canAnimateSheet(contentNode)) {
        stopMotion()
        setRetained(false)
        onExitCompleteRef.current?.()

        return
      }

      beginExit(contentNode, viaCloseButton)
    }
  }, [beginEnter, beginExit, contentNode, open, stopMotion])

  React.useEffect(
    () => () => {
      generationRef.current += 1
      stopMotion()
      prevOpenRef.current = false
    },
    [stopMotion]
  )

  const motionContext = React.useMemo<SheetMotionContextValue>(
    () => ({
      markCloseByButton: () => {
        closeByButtonRef.current = true
      },
      registerCloseIcon: elements => {
        closeIconRef.current = elements
      }
    }),
    []
  )

  return {
    exiting: !open && retained,
    motionContext,
    overlayRef,
    present: open || retained
  }
}

function RightSheetContent({
  children,
  className,
  onExitComplete,
  ref,
  showCloseButton = true,
  size = 'default',
  style,
  ...props
}: Omit<SheetContentProps, 'side'>) {
  const { t } = useI18n()
  const extraWide = size === 'extraWide'
  // Opened from inside a dialog, both layers join that dialog's rung and paint over it by coming later.
  const nested = React.useContext(DialogPortalContainerContext) !== null
  const { open } = React.useContext(SheetOpenContext)
  const [contentNode, setContentNode] = React.useState<HTMLDivElement | null>(null)
  const { exiting, motionContext, overlayRef, present } = useRightSheetMotion(open, contentNode, onExitComplete)
  const attachRef = useComposedContentRef(ref, setContentNode)
  useOpenSheet(open, contentNode)

  if (!present) {
    return null
  }

  return (
    <SheetPortal forceMount>
      <SheetOverlay
        animated
        className={extraWide ? (nested ? 'z-(--z-modal)' : 'z-(--z-modal-backdrop)') : undefined}
        ref={overlayRef}
        style={exiting ? { pointerEvents: 'none' } : undefined}
      />
      <SheetPrimitive.Content
        className={cn(
          // contain: layout makes the sheet the containing block for poppers
          // portaled into it, so Floating UI scales them by the Webapp's root zoom.
          'fixed inset-y-0 right-0 z-50 flex h-full w-3/4 flex-col gap-3 border-l border-(--ui-stroke-secondary) bg-(--ui-sidebar-surface-background) text-[length:var(--conversation-text-font-size)] shadow-md [contain:layout] sm:max-w-sm',
          // The box itself (width, height, edge) is sheet.css's [data-sheet-size='extraWide'].
          extraWide && 'z-(--z-modal) w-full gap-0 sm:max-w-none',
          className
        )}
        data-sheet-motion="right"
        data-sheet-side="right"
        data-sheet-size={extraWide ? size : undefined}
        data-slot="sheet-content"
        forceMount
        // The body stays mounted through the exit; inert keeps a dismissed form from taking Enter or typing.
        inert={exiting || undefined}
        ref={attachRef}
        style={exiting ? { ...style, pointerEvents: 'none' } : style}
        {...props}
      >
        <SheetMotionContext.Provider value={motionContext}>
          <DialogPortalContainerContext.Provider value={contentNode}>
            {children}
            {showCloseButton && (
              <SheetCloseButton
                aria-label={t.common.close}
                asDialogClose
                className="absolute top-3.5 right-3.5 grid size-8 place-items-center rounded-lg text-(--ui-text-tertiary) ring-offset-background hover:bg-(--chrome-action-hover) hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:outline-hidden disabled:pointer-events-none"
                srLabel={t.common.close}
              />
            )}
          </DialogPortalContainerContext.Provider>
        </SheetMotionContext.Provider>
      </SheetPrimitive.Content>
    </SheetPortal>
  )
}

function StaticSheetContent({
  children,
  className,
  ref,
  showCloseButton = true,
  side = 'right',
  ...props
}: Omit<SheetContentProps, 'onExitComplete' | 'size'>) {
  const { t } = useI18n()
  const [contentNode, setContentNode] = React.useState<HTMLElement | null>(null)
  const attachRef = useComposedContentRef(ref, setContentNode)

  return (
    <SheetPortal>
      <SheetOverlay />
      <SheetPrimitive.Content
        className={cn(
          // contain: layout makes the sheet the containing block for poppers
          // portaled into it, so Floating UI scales them by the Webapp's root zoom.
          'fixed z-50 flex flex-col gap-3 border-(--ui-stroke-secondary) bg-(--ui-sidebar-surface-background) text-[length:var(--conversation-text-font-size)] shadow-md transition ease-in-out [contain:layout] data-[state=closed]:animate-out data-[state=closed]:duration-300 data-[state=open]:animate-in data-[state=open]:duration-500',
          side === 'right' &&
            'inset-y-0 right-0 h-full w-3/4 border-l data-[state=closed]:slide-out-to-right data-[state=open]:slide-in-from-right sm:max-w-sm',
          side === 'left' &&
            'inset-y-0 left-0 h-full w-3/4 border-r data-[state=closed]:slide-out-to-left data-[state=open]:slide-in-from-left sm:max-w-sm',
          side === 'top' &&
            'inset-x-0 top-0 h-auto border-b data-[state=closed]:slide-out-to-top data-[state=open]:slide-in-from-top',
          side === 'bottom' &&
            'inset-x-0 bottom-0 h-auto border-t data-[state=closed]:slide-out-to-bottom data-[state=open]:slide-in-from-bottom',
          className
        )}
        data-sheet-side={side}
        data-slot="sheet-content"
        ref={attachRef}
        {...props}
      >
        <DialogPortalContainerContext.Provider value={contentNode}>
          {children}
          {showCloseButton && (
            <SheetPrimitive.Close
              aria-label={t.common.close}
              className="absolute top-3 right-3 rounded-md p-1 text-(--ui-text-tertiary) opacity-70 ring-offset-background transition-opacity hover:bg-(--chrome-action-hover) hover:text-foreground hover:opacity-100 focus:ring-2 focus:ring-ring focus:ring-offset-2 focus:outline-hidden disabled:pointer-events-none data-[state=open]:bg-secondary"
              data-slot="sheet-close"
            >
              <Codicon name="close" size="1rem" />
              <span className="sr-only">{t.common.close}</span>
            </SheetPrimitive.Close>
          )}
        </DialogPortalContainerContext.Provider>
      </SheetPrimitive.Content>
    </SheetPortal>
  )
}

function sameFields<T extends object>(a: T, b: T): boolean {
  const keys = Object.keys(a) as (keyof T)[]

  return keys.length === Object.keys(b).length && keys.every(key => Object.is(a[key], b[key]))
}

/** What a right-side sheet's body shows: the live payload while open, then the last one until the exit
 *  animation ends, so the body stays filled while the panel slides away. Pass the live payload (null when
 *  closed) and give `release` to `SheetContent`'s `onExitComplete`. */
function useSheetExitPayload<T extends object>(live: T | null): { payload: T | null; release: () => void } {
  const [retained, setRetained] = React.useState<T | null>(null)

  if (live !== null && (retained === null || !sameFields(retained, live))) {
    setRetained(live)
  }

  const release = React.useCallback(() => setRetained(null), [])

  return { payload: live ?? retained, release }
}

function SheetContent({ onExitComplete, onInteractOutside, side = 'right', size, ...rest }: SheetContentProps) {
  const props = { ...rest, onInteractOutside: keepOpenForToast(onInteractOutside) }
  const attrs = props as Record<string, unknown>
  const isSidebar = attrs['data-sidebar'] !== undefined || attrs['data-slot'] === 'sidebar'

  if (side === 'right' && !isSidebar) {
    return <RightSheetContent onExitComplete={onExitComplete} size={size} {...props} />
  }

  return <StaticSheetContent side={side} {...props} />
}

function SheetHeader({ className, ...props }: React.ComponentProps<'div'>) {
  return <div className={cn('flex flex-col gap-1 p-3', className)} data-slot="sheet-header" {...props} />
}

function SheetFooter({ className, ...props }: React.ComponentProps<'div'>) {
  return <div className={cn('mt-auto flex flex-col gap-2 p-3', className)} data-slot="sheet-footer" {...props} />
}

function SheetTitle({ className, ...props }: React.ComponentProps<typeof SheetPrimitive.Title>) {
  return (
    <SheetPrimitive.Title
      className={cn('text-[0.9375rem] font-semibold text-foreground', className)}
      data-slot="sheet-title"
      {...props}
    />
  )
}

function SheetDescription({ className, ...props }: React.ComponentProps<typeof SheetPrimitive.Description>) {
  return (
    <SheetPrimitive.Description
      className={cn(
        'text-[length:var(--conversation-caption-font-size)] leading-(--conversation-caption-line-height) text-(--ui-text-tertiary)',
        className
      )}
      data-slot="sheet-description"
      {...props}
    />
  )
}

export {
  Sheet,
  SHEET_INSET,
  SheetClose,
  SheetCloseButton,
  SheetContent,
  SheetDescription,
  SheetFooter,
  SheetHeader,
  SheetTitle,
  SheetTrigger,
  useSheetExitPayload
}
