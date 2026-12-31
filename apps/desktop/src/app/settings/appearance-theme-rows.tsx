import './appearance-thumbnails.css'

import { useStore } from '@nanostores/react'
import { type ReactNode, useId, useState } from 'react'

import { useI18n } from '@/i18n'
import { triggerHaptic } from '@/lib/haptics'
import { recordIaAction } from '@/store/ia-metrics'
import { themeModePick } from '@/store/ia-metrics-contract'
import {
  $portalSidebarStyle,
  PORTAL_SIDEBAR_STYLES,
  type PortalSidebarStyle,
  setPortalSidebarStyle
} from '@/store/portal-sidebar-style'
import { useTheme } from '@/themes/context'

import { AccentSwatches } from '../discovery/make-it-yours'

import { appearanceThemeCopy } from './appearance-theme-copy'
import { ListRow } from './primitives'
import { SETTING_IDS, settingElementId } from './settings-manifest'

const MODES = ['system', 'light', 'dark'] as const

type ColorMode = (typeof MODES)[number]

/** How many agent rows each sidebar view's schematic draws: fewer, taller rows for the roomier views. */
const SIDEBAR_VIEW_ROWS: Record<PortalSidebarStyle, number> = { cards: 2, slim: 4, rows: 6 }

interface ThumbnailOption<T extends string> {
  id: T
  label: string
  art: ReactNode
}

interface ThumbnailPickerProps<T extends string> {
  legend: string
  options: readonly ThumbnailOption<T>[]
  value: T
  onChange: (id: T) => void
  /** The option under the pointer or keyboard focus, or null when neither rests on one. */
  onPreview?: (id: T | null) => void
}

/** Right-aligned 92×60 picture choices (HADESK-644): one radio group, a short label under each picture. */
export function ThumbnailPicker<T extends string>({
  legend,
  options,
  value,
  onChange,
  onPreview
}: ThumbnailPickerProps<T>) {
  const group = useId()

  return (
    <fieldset
      className="appearance-thumbs"
      onBlur={event => {
        if (!event.currentTarget.contains(event.relatedTarget as Node | null)) {
          onPreview?.(null)
        }
      }}
      onPointerLeave={() => onPreview?.(null)}
    >
      <legend className="sr-only">{legend}</legend>
      {options.map(option => (
        <label
          className="appearance-thumb"
          data-selected={option.id === value || undefined}
          key={option.id}
          onPointerEnter={() => onPreview?.(option.id)}
        >
          <input
            checked={option.id === value}
            className="sr-only"
            name={group}
            onChange={() => {
              triggerHaptic('selection')
              onChange(option.id)
            }}
            onFocus={() => onPreview?.(option.id)}
            type="radio"
            value={option.id}
          />
          <span aria-hidden className="appearance-thumb-art">
            {option.art}
          </span>
          <span className="appearance-thumb-label">{option.label}</span>
        </label>
      ))}
    </fieldset>
  )
}

function SidebarViewArt({ view }: { view: PortalSidebarStyle }) {
  return (
    <span className="appearance-thumb-sidebar" data-view={view}>
      <span className="appearance-thumb-head" />
      {Array.from({ length: SIDEBAR_VIEW_ROWS[view] }, (_, index) => (
        <span className="appearance-thumb-row" data-active={index === 0 || undefined} key={index}>
          <span className="appearance-thumb-dot" />
          <span className="appearance-thumb-bar" />
        </span>
      ))}
    </span>
  )
}

function ModePreview({ mode }: { mode: 'light' | 'dark' }) {
  return (
    <span className="appearance-thumb-mode" data-mode={mode}>
      <span className="appearance-thumb-mode-rail">
        <span className="appearance-thumb-dot" />
        <span className="appearance-thumb-bar" />
        <span className="appearance-thumb-bar" />
      </span>
      <span className="appearance-thumb-mode-stage">
        <span className="appearance-thumb-bar" />
        <span className="appearance-thumb-mode-message" />
      </span>
    </span>
  )
}

function ColorModeArt({ mode }: { mode: ColorMode }) {
  if (mode !== 'system') {
    return <ModePreview mode={mode} />
  }

  return (
    <span className="appearance-thumb-split">
      <ModePreview mode="light" />
      <ModePreview mode="dark" />
    </span>
  )
}

export function ColorModeRow() {
  const { locale, t } = useI18n()
  const [title, description] = appearanceThemeCopy(locale).colorMode
  const { mode, setMode } = useTheme()

  return (
    <ListRow
      action={
        <ThumbnailPicker
          legend={title}
          onChange={option => {
            setMode(option)
            const pick = themeModePick(option)

            if (pick) {
              recordIaAction(pick)
            }
          }}
          options={MODES.map(id => ({ id, label: t.settings.modeOptions[id].label, art: <ColorModeArt mode={id} /> }))}
          value={mode}
        />
      }
      className="appearance-thumb-row-setting"
      description={description}
      title={title}
    />
  )
}

export function AccentRow() {
  const { locale } = useI18n()
  const [title, description] = appearanceThemeCopy(locale).accent

  return (
    <ListRow
      action={<AccentSwatches legend={title} />}
      className="appearance-accent-row"
      description={description}
      title={title}
    />
  )
}

/** Sidebar view (store/portal-sidebar-style.ts): the one-liner follows the view pointed at, else the chosen one. */
export function SidebarViewRow() {
  const { locale } = useI18n()
  const copy = appearanceThemeCopy(locale)
  const style = useStore($portalSidebarStyle)
  const [preview, setPreview] = useState<PortalSidebarStyle | null>(null)

  return (
    <ListRow
      action={
        <ThumbnailPicker
          legend={copy.sidebarView}
          onChange={setPortalSidebarStyle}
          onPreview={setPreview}
          options={PORTAL_SIDEBAR_STYLES.map(id => ({
            id,
            label: copy.sidebarViews[id][0],
            art: <SidebarViewArt view={id} />
          }))}
          value={style}
        />
      }
      className="appearance-thumb-row-setting"
      description={copy.sidebarViews[preview ?? style][1]}
      id={settingElementId(SETTING_IDS.appearance.sidebarStyle)}
      title={copy.sidebarView}
    />
  )
}
