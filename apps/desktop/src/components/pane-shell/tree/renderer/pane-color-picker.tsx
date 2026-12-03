/**
 * Per-pane surface colour swatch button + popover picker rendered inside `EditVeil`
 * while layout edit mode is active.
 */

import { useStore } from '@nanostores/react'
import { type CSSProperties, useEffect, useMemo, useState } from 'react'

import { precisionStudioCopy } from '@/app/settings/precision-studio-copy'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { useI18n } from '@/i18n'
import { Check, Palette } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { $portalAccent } from '@/store/portal-accent'
import { $accentOverride } from '@/themes/accent-override'
import { normalizeHex } from '@/themes/color'
import { useTheme } from '@/themes/context'
import { derivePaneSurfaceVars, paneColorPreviewSwatch, resolvePaneColorHex } from '@/themes/pane-surface-color'
import {
  BASE_COLOR_SWATCHES,
  CUSTOM_BASE_COLOR_PREFIX,
  DEFAULT_BASE_COLOR_HEX,
  PORTAL_ACCENT_HEX
} from '@/themes/precision-studio'

import { $paneSurfaceColors, setPaneSurfaceColor } from '../pane-colors'

import { paneColorPickerCopy } from './pane-color-picker-copy'

/** Scoped CSS custom property bag for a zone whose active pane has a custom surface colour. */
export function usePaneSurfaceStyle(paneId: string): CSSProperties | undefined {
  const paneColors = useStore($paneSurfaceColors)
  const portalAccent = useStore($portalAccent)
  const accentOverride = useStore($accentOverride)
  const { resolvedMode, darkVariant } = useTheme()
  const pick = paneId ? (paneColors[paneId] ?? null) : null
  const accentHex = (accentOverride && normalizeHex(accentOverride)) || PORTAL_ACCENT_HEX[portalAccent]

  return useMemo(() => {
    if (!pick) {
      return undefined
    }

    const vars = derivePaneSurfaceVars(pick, {
      accentHex,
      isSidebarPane: paneId === 'sessions',
      mode: resolvedMode,
      variant: darkVariant
    })

    return vars ? (vars as CSSProperties) : undefined
  }, [accentHex, darkVariant, paneId, pick, resolvedMode])
}

/** Spread-ready container props (`style` + `data-pane-surface-tinted`) for `[data-tree-group]`. */
export function usePaneSurfaceContainerProps(
  paneId: string,
  isEmpty: boolean,
  frameStyle: CSSProperties | undefined
): { 'data-pane-surface-tinted'?: 'true'; style?: CSSProperties } {
  const paneSurfaceStyle = usePaneSurfaceStyle(isEmpty ? '' : paneId)

  if (!paneSurfaceStyle) {
    return { style: frameStyle }
  }

  return {
    'data-pane-surface-tinted': 'true',
    style: { ...frameStyle, ...paneSurfaceStyle }
  }
}

export interface PaneColorPickerProps {
  paneId: string
  paneLabel: string
}

export function PaneColorPicker({ paneId, paneLabel }: PaneColorPickerProps) {
  const { locale } = useI18n()
  const copy = paneColorPickerCopy(locale)
  const studioCopy = precisionStudioCopy(locale)
  const { resolvedMode, darkVariant } = useTheme()
  const paneColors = useStore($paneSurfaceColors)
  const [open, setOpen] = useState(false)

  const currentPick = paneColors[paneId] ?? null
  const currentHex = resolvePaneColorHex(currentPick)
  const preview = paneColorPreviewSwatch(currentPick, resolvedMode, darkVariant)
  const isCustom = Boolean(currentPick?.startsWith(CUSTOM_BASE_COLOR_PREFIX))
  const [hexDraft, setHexDraft] = useState(currentHex ?? '')

  useEffect(() => {
    setHexDraft(currentHex ?? '')
  }, [currentHex])

  const swatchLabel = (id: string): string =>
    (studioCopy.swatches as Record<string, string>)[id] ?? id

  const handleHexInput = (raw: string) => {
    setHexDraft(raw)
    const normalized = normalizeHex(raw.trim())

    if (normalized) {
      setPaneSurfaceColor(paneId, normalized)
    }
  }

  return (
    <Popover onOpenChange={setOpen} open={open}>
      <PopoverTrigger asChild>
        <button
          aria-expanded={open}
          aria-haspopup="dialog"
          aria-label={copy.triggerLabel(paneLabel)}
          className="inline-flex h-6 items-center gap-1 rounded-md border border-(--ui-stroke-secondary) bg-popover px-1.5 text-[0.64rem] font-medium text-(--ui-text-secondary) transition-colors hover:border-(--ui-stroke-primary) hover:text-foreground focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-(--portal-focus-ring-color)"
          data-pane-color-trigger={paneId}
          onClick={e => e.stopPropagation()}
          onPointerDown={e => e.stopPropagation()}
          title={copy.triggerLabel(paneLabel)}
          type="button"
        >
          {preview ? (
            <span
              aria-hidden="true"
              className="size-3 shrink-0 rounded-full border border-(--ui-stroke-primary)"
              style={{ backgroundColor: preview }}
            />
          ) : (
            <Palette className="size-3 shrink-0" />
          )}
        </button>
      </PopoverTrigger>
      <PopoverContent
        align="center"
        aria-label={copy.triggerLabel(paneLabel)}
        className="w-60 p-3"
        data-pane-color-popover={paneId}
        onClick={e => e.stopPropagation()}
        onPointerDown={e => e.stopPropagation()}
        role="dialog"
      >
        <div className="flex flex-col gap-2.5">
          <div className="flex items-center justify-between gap-2">
            <span className="truncate text-xs font-semibold text-foreground">{paneLabel}</span>
            <span className="text-[0.625rem] uppercase tracking-[0.12em] text-(--ui-text-tertiary)">
              {copy.heading}
            </span>
          </div>

          <button
            aria-pressed={currentPick === null}
            className={cn(
              'flex w-full items-center justify-between rounded-md border px-2.5 py-1.5 text-left text-xs transition-colors focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-(--portal-focus-ring-color)',
              currentPick === null
                ? 'border-(--portal-focus-ring-color) bg-(--ui-control-hover-background) font-medium text-foreground'
                : 'border-(--ui-stroke-secondary) text-(--ui-text-secondary) hover:border-(--ui-stroke-primary) hover:text-foreground'
            )}
            data-pane-color-follow="true"
            onClick={() => setPaneSurfaceColor(paneId, null)}
            type="button"
          >
            <span>{copy.followTheme}</span>
            {currentPick === null && <Check className="size-3.5 shrink-0" />}
          </button>

          <div className="grid grid-cols-2 gap-1.5" role="group">
            {BASE_COLOR_SWATCHES.map(swatch => {
              const active = currentPick === swatch.id
              const dot = resolvedMode === 'dark' ? swatch.previewDark : swatch.previewLight

              return (
                <button
                  aria-pressed={active}
                  className={cn(
                    'flex items-center gap-2 rounded-md border px-2 py-1.5 text-left text-xs transition-colors focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-(--portal-focus-ring-color)',
                    active
                      ? 'border-(--portal-focus-ring-color) bg-(--ui-control-hover-background) font-medium text-foreground'
                      : 'border-(--ui-stroke-secondary) text-(--ui-text-secondary) hover:border-(--ui-stroke-primary) hover:text-foreground'
                  )}
                  data-pane-color-swatch={swatch.id}
                  key={swatch.id}
                  onClick={() => setPaneSurfaceColor(paneId, swatch.id)}
                  type="button"
                >
                  <span
                    aria-hidden="true"
                    className="size-3.5 shrink-0 rounded-full border border-(--ui-stroke-primary)"
                    style={{ backgroundColor: dot }}
                  />
                  <span className="min-w-0 truncate">{swatchLabel(swatch.id)}</span>
                </button>
              )
            })}
          </div>

          <div className="flex items-center gap-2 border-t border-(--ui-stroke-secondary) pt-2">
            <input
              aria-label={copy.customPickerLabel}
              className="size-7 shrink-0 cursor-pointer rounded border border-(--ui-stroke-secondary) bg-transparent p-0.5"
              onChange={e => setPaneSurfaceColor(paneId, e.target.value)}
              type="color"
              value={currentHex ?? DEFAULT_BASE_COLOR_HEX}
            />
            <input
              aria-label={copy.customHexLabel}
              className={cn(
                'h-7 min-w-0 flex-1 rounded-md border bg-background px-2 font-mono text-xs text-foreground placeholder:text-(--ui-text-quaternary) focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-(--portal-focus-ring-color)',
                isCustom ? 'border-(--portal-focus-ring-color)' : 'border-(--ui-stroke-secondary)'
              )}
              data-pane-color-hex-input="true"
              onChange={e => handleHexInput(e.target.value)}
              placeholder="#131b17"
              spellCheck={false}
              type="text"
              value={hexDraft}
            />
          </div>
        </div>
      </PopoverContent>
    </Popover>
  )
}
