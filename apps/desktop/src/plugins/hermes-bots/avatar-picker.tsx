/**
 * Overhauled avatar editor shared by Edit Profile and New Agent (HADESK-231):
 * clean Style (icon + color swatches), Upload, and Generate tabs with >=14px typography.
 */

import * as sdk from '@hermes/plugin-sdk'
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
  IMAGE_GENERATE_TIMEOUT_MS,
  normalizeAvatarImage,
  pickImageFromDevice,
  probeImagen
} from './avatar-image'
import { useBots } from './i18n'

const AgentOrb = typeof sdk !== 'undefined' && 'AgentOrb' in sdk ? sdk.AgentOrb : undefined
const AgentOrbPicker = typeof sdk !== 'undefined' && 'AgentOrbPicker' in sdk ? sdk.AgentOrbPicker : undefined
const defaultAvatarIndexFor =
  typeof sdk !== 'undefined' && 'defaultAvatarIndexFor' in sdk ? sdk.defaultAvatarIndexFor : undefined
const formatOrbShape = typeof sdk !== 'undefined' && 'formatOrbShape' in sdk ? sdk.formatOrbShape : undefined
const parseOrbShape = typeof sdk !== 'undefined' && 'parseOrbShape' in sdk ? sdk.parseOrbShape : undefined
const usePortalShell = typeof sdk !== 'undefined' && 'usePortalShell' in sdk ? sdk.usePortalShell : undefined

/** The 256-artwork grid is a sprite sheet, not a fluid wall: its 8 columns fill
 *  the picker's width, so the picker is capped at the narrow dialog's width
 *  (~32px cells). A wider dialog (Advanced open) adds space around it instead
 *  of blowing each orb up. */
const ORB_PICKER_MAX_WIDTH = '19rem'

export interface AvatarEditorPreviewProps {
  color: null | string
  image: null | string
  name: string
  shape: string
  size: number
}

/** Live preview above AvatarPicker: circular artwork orb in Redesign, BotFace in Classic. */
export function AvatarEditorPreview({ color, image, name, shape, size }: AvatarEditorPreviewProps) {
  const portal = usePortalShell?.() ?? false

  if (portal && AgentOrb) {
    return <AgentOrb color={color ?? avatarColor(null, name)} image={image} profile={name} shape={shape} size={size} />
  }

  return <BotFace color={avatarColor(color, name)} image={image} name={name} shape={shape} size={size} />
}

function AvatarStyleTab({
  clearLabel,
  color,
  image,
  onColor,
  onImage,
  onShape,
  pickerName,
  shape
}: {
  clearLabel: string
  color: null | string
  image: null | string
  onColor: (color: null | string) => void
  onImage: (image: null | string) => void
  onShape: (shape: string) => void
  pickerName: string
  shape: string
}) {
  const portal = usePortalShell?.() ?? false

  if (portal && AgentOrbPicker && formatOrbShape) {
    const parsedOrb = parseOrbShape?.(shape) ?? null
    const orbIndex = parsedOrb?.index ?? defaultAvatarIndexFor?.(pickerName) ?? 30
    const orbInverted = parsedOrb?.inverted ?? false

    return (
      <div className="w-full" data-slot="bot-orb-picker-frame" style={{ maxWidth: ORB_PICKER_MAX_WIDTH }}>
        <AgentOrbPicker
          color={color ?? avatarColor(null, pickerName)}
          index={orbIndex}
          inverted={orbInverted}
          onColor={nextColor => onColor(nextColor)}
          onIndex={nextIndex => {
            onImage(null)
            onShape(formatOrbShape(nextIndex, orbInverted))
          }}
          onInverted={nextInverted => {
            onImage(null)
            onShape(formatOrbShape(orbIndex, nextInverted))
          }}
          profile={pickerName}
        />
      </div>
    )
  }

  return (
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
      <ColorSwatches clearLabel={clearLabel} onChange={onColor} swatches={PROFILE_SWATCHES} value={color} />
    </div>
  )
}

interface AvatarPickerProps {
  /** `null` = no explicit pick, i.e. the name's deterministic hue. */
  color: null | string
  /** Feeds the Generate tab when the user leaves the description blank. */
  generateSeed?: { description?: string; name?: string; title?: string } | null
  image: null | string
  /** What the automatic orb and colour are drawn from; defaults to the
   *  Generate seed's name. New agent passes a seed fixed for the dialog, so
   *  typing the name does not re-roll the look. */
  lookName?: string
  onColor: (color: null | string) => void
  onImage: (image: null | string) => void
  onShape: (shape: string) => void
  shape: string
}

/** Streamlined Style / Upload / Generate avatar picker with legible 14px typography. */
export function AvatarPicker({
  shape,
  color,
  image,
  lookName,
  onShape,
  onColor,
  onImage,
  generateSeed
}: AvatarPickerProps) {
  const b = useBots()
  const pickerName = lookName || generateSeed?.name || 'agent'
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
            const res = await host.request<GeneratedImage>(
              'image.generate',
              {
                prompt: `${custom}. Avatar for an AI agent: centered, bold flat vector style, solid color background, no text.`,
                aspect_ratio: 'square'
              },
              IMAGE_GENERATE_TIMEOUT_MS
            )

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
        <AvatarStyleTab
          clearLabel={b.avatar.matchTheName}
          color={color}
          image={image}
          onColor={onColor}
          onImage={onImage}
          onShape={onShape}
          pickerName={pickerName}
          shape={shape}
        />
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
