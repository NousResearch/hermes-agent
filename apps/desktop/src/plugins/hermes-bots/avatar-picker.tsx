/**
 * Overhauled avatar editor shared by Edit Profile and New Agent (HADESK-231):
 * clean Style (icon + color swatches), Upload, and Generate tabs with >=14px typography.
 */

import {
  Button,
  cn,
  Codicon,
  ColorSwatches,
  GlyphSpinner,
  host,
  PROFILE_SWATCHES,
  RowButton,
  SegmentedControl,
  Textarea,
  Tip,
  useValue
} from '@hermes/plugin-sdk'
import { useState } from 'react'

import { AVATAR_PICKER_SHAPES, avatarColor, BotFace } from './avatar'
import {
  $imagenAvailable,
  generateAvatarImage,
  type GeneratedImage,
  normalizeAvatarImage,
  pickImageFromDevice,
  probeImagen
} from './avatar-image'
import { useBots } from './i18n'

interface AvatarPickerProps {
  /** `null` = no explicit pick, i.e. the name's deterministic hue. */
  color: null | string
  /** Feeds the Generate tab when the user leaves the description blank. */
  generateSeed?: { description?: string; name?: string; title?: string } | null
  image: null | string
  onColor: (color: null | string) => void
  onImage: (image: null | string) => void
  onShape: (shape: string) => void
  shape: string
}

/** Streamlined Style / Upload / Generate avatar picker with legible 14px typography. */
export function AvatarPicker({ shape, color, image, onShape, onColor, onImage, generateSeed }: AvatarPickerProps) {
  const b = useBots()
  const pickerName = generateSeed?.name || 'agent'
  const imagen = useValue($imagenAvailable)
  const [tab, setTab] = useState('bot')
  const [describe, setDescribe] = useState('')
  const [genBusy, setGenBusy] = useState(false)

  if (imagen === null) {
    void probeImagen()
  }

  const goTab = (id: string) => {
    setTab(id)

    if (id === 'generate' && $imagenAvailable.get() === false) {
      $imagenAvailable.set(null)
      void probeImagen()
    }
  }

  const upload = async () => {
    const raw = await pickImageFromDevice()

    if (raw) {
      onImage(await normalizeAvatarImage(raw))
    }
  }

  const generate = async () => {
    if (genBusy) {
      return
    }

    setGenBusy(true)

    try {
      const custom = describe.trim()

      const img = custom
        ? await (async () => {
            const res = await host.request<GeneratedImage>('image.generate', {
              prompt: `${custom}. Avatar for an AI agent: centered, bold flat vector style, solid color background, no text.`,
              aspect_ratio: 'square'
            })

            if (!res?.success) {
              throw new Error(res?.error || 'generation failed')
            }

            return res.image_data || res.image
          })()
        : await generateAvatarImage(generateSeed?.name || 'agent', generateSeed?.title, generateSeed?.description)

      if (img) {
        onImage(await normalizeAvatarImage(img))
      }
    } catch (err) {
      host.notifyError(err, b.avatar.generationFailed)
    } finally {
      setGenBusy(false)
    }
  }

  return (
    <div className="grid w-full justify-items-center gap-3.5 rounded-lg border border-(--ui-stroke-secondary) p-3.5">
      <SegmentedControl
        className="[&_button]:text-sm"
        onChange={goTab}
        options={[
          { id: 'bot', label: b.avatar.tabBot },
          { id: 'upload', label: b.avatar.upload },
          { id: 'generate', label: b.avatar.tabGenerate }
        ]}
        value={tab}
      />
      {image && tab !== 'generate' ? (
        <Button className="text-sm" onClick={() => onImage(null)} size="sm" type="button" variant="ghost">
          {b.avatar.removeImage}
        </Button>
      ) : null}
      {tab === 'bot' ? (
        <div className="grid w-full justify-items-center gap-3">
          <div className="grid grid-cols-4 justify-items-center gap-2">
            {AVATAR_PICKER_SHAPES.map(s => (
              <Tip key={s} label={s}>
                <RowButton
                  aria-label={s}
                  className={cn(
                    'flex size-10 items-center justify-center rounded-md border border-transparent transition-colors hover:bg-(--chrome-action-hover)',
                    s === shape && !image && 'border-(--ui-accent) bg-(--chrome-action-hover)'
                  )}
                  onClick={() => {
                    onImage(null)
                    onShape(s)
                  }}
                >
                  <BotFace color={avatarColor(color, pickerName)} name={pickerName} shape={s} size={28} />
                </RowButton>
              </Tip>
            ))}
          </div>
          <ColorSwatches
            clearLabel={b.avatar.matchTheName}
            onChange={onColor}
            swatches={PROFILE_SWATCHES}
            value={color}
          />
        </div>
      ) : null}
      {tab === 'generate' ? (
        imagen ? (
          <div className="grid w-full gap-2.5">
            <Textarea
              className="min-h-16 text-sm"
              onChange={event => setDescribe(event.target.value)}
              placeholder={b.avatar.describePlaceholder}
              value={describe}
            />
            <Button
              className="w-full justify-center text-sm"
              disabled={genBusy}
              onClick={generate}
              type="button"
              variant="secondary"
            >
              {genBusy ? (
                <GlyphSpinner className="mr-1.5 text-sm" spinner="breathe" />
              ) : (
                <Codicon className="mr-1.5 text-sm" name="sparkle" />
              )}
              {genBusy ? b.avatar.generating : b.avatar.generate}
            </Button>
            {describe.trim() ? null : (
              <div className="text-center text-sm text-(--ui-text-tertiary)">{b.bot.descriptionHint}</div>
            )}
          </div>
        ) : (
          <div className="px-2 py-3 text-center text-sm leading-5 text-(--ui-text-tertiary)">
            {imagen === false ? b.editor.noImageModel : b.editor.checkingImage}
          </div>
        )
      ) : null}
      {tab === 'upload' ? (
        <Button className="w-full justify-center text-sm" onClick={upload} type="button" variant="secondary">
          <Codicon className="mr-1.5 text-sm" name="device-camera" />
          {b.editor.chooseImage}
        </Button>
      ) : null}
    </div>
  )
}
