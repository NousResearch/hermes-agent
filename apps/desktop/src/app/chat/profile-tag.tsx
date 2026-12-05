import { useStore } from '@nanostores/react'

import { ProfileGlyph } from '@/components/ui/profile-glyph'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { resolveProfileColor } from '@/lib/profile-color'
import { profileTagLabel } from '@/lib/profile-short-label'
import { $profileColors, defaultAgentDisplayName, normalizeProfileKey } from '@/store/profile'

/** Owning-profile chip: the shared {@link ProfileGlyph}, resolved against the
 *  live profile colors and labelled with the full name. Identity, not status —
 *  session state dots keep their own semantics (#66003). */
export function ProfileTag({ className, profile }: { className?: string; profile: null | string | undefined }) {
  const { t } = useI18n()
  const colors = useStore($profileColors)
  const key = normalizeProfileKey(profile)
  const label = t.sidebar.row.ownedByProfile(defaultAgentDisplayName(key))

  return (
    <Tip label={label}>
      <ProfileGlyph
        aria-label={label}
        className={className}
        color={resolveProfileColor(key, colors)}
        isDefault={key === 'default'}
        name={key}
        role="img"
      />
    </Tip>
  )
}

/** Owning-profile identity mark for a session row's leading edge: a colour
 *  rail pinned to the row's true left edge (the row shell is the positioned
 *  ancestor) plus a fixed-width tag column (see {@link profileTagLabel}), so
 *  every tagged row reads in the same two columns. Same rules as the chip —
 *  resolved against live profile colors, labelled with the full name;
 *  identity, not status (#66003). Default profile stays neutral: the row
 *  gates on it, so a bare call renders the neutral rail only. */
export function ProfileIdentity({ profile }: { profile: null | string | undefined }) {
  const { t } = useI18n()
  const colors = useStore($profileColors)
  const key = normalizeProfileKey(profile)
  const label = t.sidebar.row.ownedByProfile(defaultAgentDisplayName(key))
  const color = resolveProfileColor(key, colors)

  return (
    <Tip label={label}>
      <span
        aria-label={label}
        className="pointer-events-auto flex shrink-0 items-center self-stretch"
        data-profile-identity=""
        role="img"
      >
        <span
          aria-hidden
          className="absolute inset-y-0 left-0 w-[3px] rounded-r-full"
          style={{ background: color ?? 'var(--ui-text-quaternary)' }}
        />
        <span
          className="w-7 text-center font-mono text-[0.5625rem] font-medium uppercase leading-none tracking-[0.08em]"
          style={{ color: color ?? 'var(--ui-text-tertiary)' }}
        >
          {profileTagLabel(defaultAgentDisplayName(key))}
        </span>
      </span>
    </Tip>
  )
}
