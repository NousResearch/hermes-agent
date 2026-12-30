import { type ComponentProps, type ReactNode, useId, useRef, useState } from 'react'

import { Tip } from '@/components/ui/tooltip'
import { ChevronDown, Info } from '@/lib/icons'

import { useRoutinesCopy } from '../../routines/routines-copy'

interface HintButtonProps extends ComponentProps<'button'> {
  hint?: string
}

/** A button whose only job is its tooltip: on hover, on keyboard focus and, unlike a plain `Tip`, on a tap. */
export function HintButton({ hint, children, ...props }: HintButtonProps) {
  const [open, setOpen] = useState(false)
  const wasOpen = useRef(false)
  return (
    <Tip label={hint} onOpenChange={setOpen} open={open} side="top">
      <button
        onClick={event => {
          // Radix closes a tooltip on click. A second tap still does.
          event.preventDefault()
          setOpen(!wasOpen.current)
        }}
        onPointerDown={event => {
          wasOpen.current = event.pointerType === 'touch' && open
        }}
        type="button"
        {...props}
      >
        {children}
      </button>
    </Tip>
  )
}

interface SectionCardProps {
  title: string
  /** What the closed card says on its right side. */
  value?: ReactNode
  /** Explains the title, from an icon beside it. */
  info?: string
  /** Followed until the user opens or closes the card. */
  defaultOpen?: boolean
  children: ReactNode
}

/** One collapsible card of the agent sheet. Its content stays mounted, so a half-typed key survives closing it. */
export function SectionCard({ title, value, info, defaultOpen = false, children }: SectionCardProps) {
  const [choice, setChoice] = useState<boolean>()
  const id = useId()
  const routines = useRoutinesCopy()
  const open = choice ?? defaultOpen
  return (
    <section className="market-card" data-open={open || undefined}>
      <div className="market-card-head">
        <h3>
          {/* Its ::after covers the row. The info button sits above it, so it never opens the card. */}
          <button
            aria-controls={`${id}-body`}
            aria-describedby={value === undefined ? undefined : `${id}-value`}
            aria-expanded={open}
            onClick={() => setChoice(!open)}
            type="button"
          >
            {title}
          </button>
        </h3>
        {info && (
          <HintButton aria-label={routines.aboutField(title)} className="market-info" hint={info}>
            <Info aria-hidden />
          </HintButton>
        )}
        <span className="market-card-value" id={`${id}-value`}>
          {value}
        </span>
        <ChevronDown aria-hidden className="market-caret" />
      </div>
      <div className="market-card-body" hidden={!open} id={`${id}-body`}>
        {children}
      </div>
    </section>
  )
}

interface ChipListProps {
  items: readonly { key: string; label: string; hint?: string }[]
}

export function ChipList({ items }: ChipListProps) {
  return (
    <ul className="market-chips">
      {items.map(({ key, label, hint }) => (
        <li key={key}>
          {hint ? (
            <HintButton className="market-chip" hint={hint}>
              {label}
            </HintButton>
          ) : (
            <span className="market-chip">{label}</span>
          )}
        </li>
      ))}
    </ul>
  )
}
