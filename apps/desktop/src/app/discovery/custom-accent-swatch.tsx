import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'
import { HexColorPicker } from 'react-colorful'

import { Input } from '@/components/ui/input'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { isSubmitEnter } from '@/lib/ime'
import { $accentPreview, $visibleAccent, isCustomAccent, pickPortalAccent } from '@/store/portal-accent'

export function CustomAccentSwatch() {
  const { t } = useI18n()
  const label = t.assistant.themePicker.customColor
  const accent = useStore($visibleAccent)
  const [open, setOpen] = useState(false)
  const [color, setColor] = useState('')
  const [text, setText] = useState('')

  useEffect(() => {
    if (open) {
      return () => $accentPreview.set(null)
    }
  }, [open])

  function preview(value: string) {
    setText(value)
    const hex = value.startsWith('#') ? value : `#${value}`
    if (isCustomAccent(hex)) {
      setColor(hex)
      $accentPreview.set(hex)
    } else {
      $accentPreview.set(null)
    }
  }

  function onOpenChange(open: boolean) {
    setOpen(open)
    if (open) {
      const initial = getComputedStyle(document.documentElement).getPropertyValue('--portal-raw-accent').trim()
      setColor(initial)
      setText(initial)
      return
    }

    const chosen = $accentPreview.get()
    if (chosen) {
      pickPortalAccent(chosen)
      $accentPreview.set(null)
    }
  }

  return (
    <Popover onOpenChange={onOpenChange} open={open}>
      <Tip label={label}>
        <PopoverTrigger asChild>
          <button
            aria-label={label}
            aria-pressed={isCustomAccent(accent)}
            className="discovery-theme-color"
            data-accent="custom"
            type="button"
          >
            <span aria-hidden className="discovery-theme-swatch" />
          </button>
        </PopoverTrigger>
      </Tip>
      <PopoverContent
        aria-label={label}
        className="discovery-color-picker flex w-60 flex-col gap-3 p-3"
        onEscapeKeyDown={() => $accentPreview.set(null)}
        sideOffset={8}
      >
        <HexColorPicker color={color} onChange={preview} />
        <Input
          aria-label={`${label} (HEX)`}
          className="font-mono uppercase"
          onChange={event => preview(event.target.value)}
          onKeyDown={event => {
            if (isSubmitEnter(event)) {
              event.preventDefault()
              onOpenChange(false)
            }
          }}
          prefix="HEX"
          value={text}
        />
      </PopoverContent>
    </Popover>
  )
}
