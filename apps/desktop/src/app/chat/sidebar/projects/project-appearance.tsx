import { Codicon } from '@/components/ui/codicon'
import { ColorSwatches } from '@/components/ui/color-swatches'
import { Tip } from '@/components/ui/tooltip'
import { PROFILE_SWATCHES } from '@/lib/profile-color'
import { cn } from '@/lib/utils'

// Curated codicons for a project glyph (tinted by the chosen color). Shared by
// the kebab's Appearance popover and the right-click menu's Appearance submenu
// so both offer the same picker.
export const PROJECT_ICONS = [
  'folder-library',
  'repo',
  'rocket',
  'beaker',
  'flame',
  'star-full',
  'heart',
  'zap',
  'target',
  'lightbulb',
  'tools',
  'device-desktop',
  'device-mobile',
  'terminal',
  'dashboard',
  'globe',
  'broadcast',
  'cloud',
  'database',
  'package',
  'book',
  'organization',
  'bug',
  'shield',
  'key',
  'gift',
  'telescope',
  'home'
]

const CODICON_NAME = /^[a-z0-9]+(?:-[a-z0-9]+)*$/

/** The stored icon when it names a codicon, else null. Projects made outside the picker (CLI,
 *  an agent) can hold any text, such as an emoji, which a codicon slot draws as nothing; null lets
 *  the caller fall back to its default glyph (HADESK-811). */
export function drawableProjectIcon(icon: null | string | undefined): null | string {
  return icon && CODICON_NAME.test(icon) ? icon : null
}

interface ProjectAppearancePickerProps {
  color: null | string
  icon: null | string
  noColorLabel: string
  onColor: (color: null | string) => void
  onIcon: (icon: null | string) => void
  /** A leading cell showing the caller's default glyph; picking it clears the stored icon. */
  defaultIcon?: { label: string; name: string }
}

function IconCell({
  color,
  label,
  name,
  onClick,
  selected
}: {
  color: null | string
  label: string
  name: string
  onClick: () => void
  selected: boolean
}) {
  return (
    <Tip label={label}>
      <button
        aria-label={label}
        className={cn(
          'grid aspect-square place-items-center rounded-md text-(--ui-text-tertiary) transition hover:bg-(--ui-control-hover-background)',
          selected && 'bg-(--ui-control-active-background) text-foreground'
        )}
        onClick={onClick}
        style={selected && color ? { color } : undefined}
        type="button"
      >
        <Codicon name={name} size="0.8125rem" />
      </button>
    </Tip>
  )
}

/** Color swatches + icon grid for a project's appearance — one component so the
 *  kebab popover and the right-click submenu render an identical picker. */
export function ProjectAppearancePicker({
  color,
  defaultIcon,
  icon,
  noColorLabel,
  onColor,
  onIcon
}: ProjectAppearancePickerProps) {
  return (
    <>
      <ColorSwatches
        clearIcon="circle-slash"
        clearLabel={noColorLabel}
        onChange={onColor}
        swatches={PROFILE_SWATCHES}
        value={color ?? null}
      />
      {/* Same 6 columns + gap as the swatch grid so the picker keeps the
          profile picker's width (icons flex to fill, not fixed-width). */}
      <div className="mt-2 grid grid-cols-6 gap-1.5">
        {defaultIcon && (
          <IconCell
            color={color}
            label={defaultIcon.label}
            name={defaultIcon.name}
            onClick={() => onIcon(null)}
            selected={!drawableProjectIcon(icon)}
          />
        )}
        {PROJECT_ICONS.map(name => (
          <IconCell
            color={color}
            key={name}
            label={name}
            name={name}
            onClick={() => onIcon(icon === name ? null : name)}
            selected={icon === name}
          />
        ))}
      </div>
    </>
  )
}
