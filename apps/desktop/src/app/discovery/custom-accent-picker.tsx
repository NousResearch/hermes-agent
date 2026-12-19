import { parseColor, toHex } from '@hermes/shared/color'
import { useEffect, useRef, useState, type PointerEvent } from 'react'

import { Button } from '@/components/ui/button'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { useI18n } from '@/i18n'
import { normalizePortalAccentHex, pickPortalAccent, previewPortalAccent } from '@/store/portal-accent'

const spectrum = 'conic-gradient(red, yellow, lime, cyan, blue, magenta, red)'

type Color = { hue: number; saturation: number; lightness: number }

type EyeDropper = new () => { open(options: { signal: AbortSignal }): Promise<{ sRGBHex: string }> }

const fallback = '#003bff'

function fromHex(hex: string): Color {
  const [r, g, b] = (parseColor(hex) ?? [0, 59, 255]).map(channel => channel / 255)
  const high = Math.max(r, g, b)
  const low = Math.min(r, g, b)
  const delta = high - low
  const lightness = (high + low) / 2
  if (!delta) {
    return { hue: 0, saturation: 0, lightness: lightness * 100 }
  }
  const sector = high === r ? (g - b) / delta : high === g ? 2 + (b - r) / delta : 4 + (r - g) / delta
  const saturation = delta / (1 - Math.abs(2 * lightness - 1))
  return { hue: (sector * 60 + 360) % 360, saturation: saturation * 100, lightness: lightness * 100 }
}

function hslHex({ hue, lightness, saturation }: Color): string {
  const light = lightness / 100
  const amplitude = (saturation / 100) * Math.min(light, 1 - light)
  const channel = (offset: number) => {
    const k = (offset + hue / 30) % 12
    return 255 * (light - amplitude * Math.max(-1, Math.min(k - 3, 9 - k, 1)))
  }
  return toHex([channel(0), channel(8), channel(4)])
}

export function CustomAccentPicker({ active }: { active: string | null }) {
  const { t } = useI18n()
  const { customColor: label, accentControls: controls } = t.assistant.themePicker
  const [open, setOpen] = useState(false)
  const [draft, setDraft] = useState(fallback)
  const [color, setColor] = useState(() => fromHex(fallback))
  const capture = useRef<AbortController | null>(null)
  const valid = normalizePortalAccentHex(draft.trim())
  const eyeDropper = (window as Window & { EyeDropper?: EyeDropper }).EyeDropper

  useEffect(() => {
    if (!open) {
      return
    }
    return () => {
      capture.current?.abort()
      previewPortalAccent(null)
    }
  }, [open])

  function editHex(value: string, preview = true) {
    setDraft(value)
    const hex = normalizePortalAccentHex(value.trim())
    if (hex) {
      setColor(fromHex(hex))
      if (preview) {
        previewPortalAccent(hex)
      }
    }
  }

  function changeOpen(next: boolean) {
    if (next) {
      const fill = getComputedStyle(document.documentElement).getPropertyValue('--portal-surface-brand').trim()
      editHex(active ?? normalizePortalAccentHex(fill) ?? fallback, false)
    } else {
      capture.current?.abort()
      previewPortalAccent(null)
    }
    setOpen(next)
  }

  function editColor(next: Color) {
    const hex = hslHex(next)
    setColor(next)
    setDraft(hex)
    previewPortalAccent(normalizePortalAccentHex(hex))
  }

  function pickHue(event: PointerEvent<HTMLDivElement>) {
    const box = event.currentTarget.getBoundingClientRect()
    const x = event.clientX - box.left - box.width / 2
    const y = event.clientY - box.top - box.height / 2
    editColor({ ...color, hue: (Math.atan2(x, -y) * (180 / Math.PI) + 360) % 360 })
  }

  async function sample() {
    if (!eyeDropper || capture.current) {
      return
    }
    const controller = new AbortController()
    capture.current = controller
    try {
      const { sRGBHex } = await new eyeDropper().open({ signal: controller.signal })
      if (!controller.signal.aborted) {
        editHex(sRGBHex)
      }
    } catch {
      // A cancelled or unavailable screen pick leaves the draft unchanged.
    } finally {
      capture.current = null
    }
  }

  return (
    <Popover onOpenChange={changeOpen} open={open}>
      <PopoverTrigger asChild>
        <button
          aria-label={label}
          aria-pressed={active !== null}
          className="discovery-theme-color discovery-theme-custom"
          data-selected={active !== null}
          style={{ background: active ?? spectrum }}
          title={label}
          type="button"
        >
          <span aria-hidden>+</span>
        </button>
      </PopoverTrigger>
      <PopoverContent align="start" aria-label={label} className="max-w-[calc(100vw-1rem)] p-3">
        <form
          className="grid gap-3"
          onSubmit={event => {
            event.preventDefault()
            if (valid) {
              pickPortalAccent(valid)
              changeOpen(false)
            }
          }}
        >
          <div className="text-sm font-medium">{label}</div>
          <div
            aria-hidden
            className="relative mx-auto grid size-32 touch-none cursor-crosshair place-items-center rounded-full"
            onPointerDown={event => {
              event.currentTarget.setPointerCapture(event.pointerId)
              pickHue(event)
            }}
            onPointerMove={event => {
              if (event.currentTarget.hasPointerCapture(event.pointerId)) {
                pickHue(event)
              }
            }}
            style={{ background: spectrum }}
          >
            <span
              className="pointer-events-none size-22 rounded-full ring-1 ring-black/25"
              style={{ background: valid ?? hslHex(color) }}
            />
            <span
              aria-hidden
              className="pointer-events-none absolute inset-1.5"
              style={{ transform: `rotate(${color.hue}deg)` }}
            >
              <span className="absolute top-0 left-1/2 size-3 -translate-x-1/2 rounded-full border-2 border-white shadow-sm shadow-black" />
            </span>
          </div>
          {(['hue', 'saturation', 'lightness'] as const).map(key => (
            <label className="grid grid-cols-[5.5rem_1fr] items-center gap-2 text-xs" key={key}>
              {controls[key]}
              <input
                className="w-full"
                max={key === 'hue' ? 359 : 100}
                min={0}
                onChange={event => editColor({ ...color, [key]: event.currentTarget.valueAsNumber })}
                type="range"
                value={Math.round(color[key])}
              />
            </label>
          ))}
          <label className="grid grid-cols-[5.5rem_1fr] items-center gap-2 text-xs">
            Hex
            <input
              aria-invalid={valid === null}
              className="min-w-0 rounded border border-border bg-background px-2 py-1 font-mono"
              maxLength={7}
              onChange={event => editHex(event.currentTarget.value)}
              spellCheck={false}
              value={draft}
            />
          </label>
          <div className="flex justify-end gap-2">
            {eyeDropper && (
              <Button onClick={() => void sample()} size="sm" type="button" variant="outline">
                {controls.eyedropper}
              </Button>
            )}
            <Button disabled={!valid} size="sm" type="submit">
              {t.common.apply}
            </Button>
          </div>
        </form>
      </PopoverContent>
    </Popover>
  )
}
