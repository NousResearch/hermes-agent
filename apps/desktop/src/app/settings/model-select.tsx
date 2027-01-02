import type { ModelOptionProvider } from '@hermes/shared'
import { useEffect, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Input } from '@/components/ui/input'
import { Select, SelectContent, SelectItem, SelectSeparator, SelectTrigger, SelectValue } from '@/components/ui/select'
import { useI18n } from '@/i18n'
import { Plus, X } from '@/lib/icons'
import { isSubmitEnter } from '@/lib/ime'
import { cn } from '@/lib/utils'
import { addCustomModel, customModelSlug } from '@/store/custom-models'

import { CONTROL_TEXT } from './constants'

// Radix <Select> renders a blank trigger when `value` matches no <SelectItem>.
// A custom model (e.g. one added via config that isn't in the provider's
// curated list) would vanish — surface the active value so it stays selectable.
export const withActive = (models: readonly string[], active: string): readonly string[] =>
  active && !models.includes(active) ? [active, ...models] : models

// Radix <Select> items cannot be typed into; an action row swaps the control
// for a text field. Model ids live under their own prefix so no slug — this
// feature admits any whitespace-free string — can alias the action's value.
const CUSTOM_ITEM = 'custom'
const REFRESH_ITEM = 'refresh'
const MODEL_PREFIX = 'model:'

export const toItemValue = (model: string): string => (model ? MODEL_PREFIX + model : '')

/** The model id behind a Radix item value; `null` for an action row. */
export const fromItemValue = (item: string): string | null =>
  item.startsWith(MODEL_PREFIX) ? item.slice(MODEL_PREFIX.length) : null

interface ModelSelectProps {
  'aria-label'?: string
  'aria-invalid'?: boolean
  className?: string
  provider?: ModelOptionProvider
  /** Screens that validate on Apply remember the confirmed route themselves. */
  rememberCustomOnCommit?: boolean
  /** Provider slug the id belongs to. Empty while none is picked. */
  providerSlug: string
  /** Catalog ID established by a picker that disambiguates saved aliases. */
  resolvedSlug?: string
  models: readonly string[]
  onValueChange: (model: string) => void
  /** Ask the providers for their models again (`useRefreshModels`); offered in the list when given. */
  onRefresh?: () => Promise<void>
  value: string
}

/**
 * A model <Select> with a "Custom model…" row that turns into an Input, so a
 * slug the provider's catalog lacks can be typed in place. Every keystroke
 * reaches `onValueChange` (the parent's Apply/autosave reads live state); the
 * submitter owns persistence of the typed ID (by default remembered as a
 * custom model when the field commits via Enter/blur).
 * "Refresh models" keeps the list open, so the models it brings appear in place.
 */
export function ModelSelect({
  'aria-label': ariaLabel,
  'aria-invalid': ariaInvalid,
  className,
  models,
  onRefresh,
  onValueChange,
  provider,
  providerSlug,
  rememberCustomOnCommit = true,
  resolvedSlug,
  value
}: ModelSelectProps) {
  const { t } = useI18n()
  const m = t.settings.model
  const [typing, setTyping] = useState(false)
  const [open, setOpen] = useState(false)
  const [refreshing, setRefreshing] = useState(false)
  // Radix closes the list after every pick; the refresh row is the one that leaves it open.
  const keepOpen = useRef(false)
  const inputRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    if (typing) {
      inputRef.current?.focus()
      inputRef.current?.select()
    }
  }, [typing])

  // A provider change swaps the catalog; drop back to the list for it.
  useEffect(() => {
    setTyping(false)
  }, [providerSlug])

  const finishTyping = () => {
    const slug = customModelSlug(value)

    if (!slug || !providerSlug) {
      return
    }

    if (slug !== value) {
      onValueChange(slug)
    }

    if (rememberCustomOnCommit && !models.includes(slug)) {
      addCustomModel(resolvedSlug ?? providerSlug, slug, provider)
    }
  }

  if (typing) {
    return (
      <Input
        aria-invalid={ariaInvalid}
        aria-label={ariaLabel}
        className={cn(CONTROL_TEXT, 'font-mono')}
        containerClassName={className}
        data-custom-model-input=""
        onBlur={finishTyping}
        onChange={event => onValueChange(event.target.value)}
        onKeyDown={event => {
          if (isSubmitEnter(event)) {
            finishTyping()
            setTyping(false)
          } else if (event.key === 'Escape') {
            setTyping(false)
          }
        }}
        onKeyPress={event => {
          // The Enter that chose "Custom model…" finishes in this input; it must not submit a surrounding form.
          if (event.key === 'Enter') {
            event.preventDefault()
          }
        }}
        placeholder={m.customModelPlaceholder}
        ref={inputRef}
        suffix={
          <Button
            aria-label={m.chooseFromList}
            className="pointer-events-auto -my-1.5 -mr-1.5 text-muted-foreground"
            onClick={() => setTyping(false)}
            size="icon-xs"
            type="button"
            variant="ghost"
          >
            <X />
          </Button>
        }
        value={value}
      />
    )
  }

  const refresh = async () => {
    keepOpen.current = true
    setRefreshing(true)
    await onRefresh?.()
    setRefreshing(false)
  }

  return (
    <Select
      onOpenChange={next => {
        if (keepOpen.current) {
          keepOpen.current = false
        } else {
          setOpen(next)
        }
      }}
      onValueChange={next => {
        const model = fromItemValue(next)

        if (next === REFRESH_ITEM) {
          void refresh()
        } else if (model === null) {
          setTyping(true)
        } else {
          onValueChange(model)
        }
      }}
      open={open}
      value={toItemValue(value)}
    >
      <SelectTrigger aria-invalid={ariaInvalid} aria-label={ariaLabel} className={cn(className, CONTROL_TEXT)}>
        <SelectValue placeholder={m.model} />
      </SelectTrigger>
      <SelectContent>
        {withActive(models, value).map(model => (
          <SelectItem className="scroll-mb-18" key={model} value={toItemValue(model)}>
            {model}
          </SelectItem>
        ))}
        {/* Pinned under the scrolling models: at the end of a long list nobody finds them. */}
        <div className="sticky bottom-0 bg-[var(--popover-surface,var(--ui-bg-elevated))]">
          <SelectSeparator className="mt-0" />
          <SelectItem className="text-muted-foreground" value={CUSTOM_ITEM}>
            <span className="inline-flex items-center gap-1.5">
              <Plus className="size-3" />
              {m.customModel}
            </span>
          </SelectItem>
          {onRefresh && (
            <SelectItem className="text-muted-foreground" disabled={refreshing} value={REFRESH_ITEM}>
              <span className="inline-flex items-center gap-1.5">
                <Codicon name="sync" size="0.75rem" spinning={refreshing} />
                {t.shell.modelMenu.refreshModels}
              </span>
            </SelectItem>
          )}
        </div>
      </SelectContent>
    </Select>
  )
}
