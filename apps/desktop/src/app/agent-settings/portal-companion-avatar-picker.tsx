import { useQuery } from '@tanstack/react-query'
import { useCallback, useEffect, useRef, useState } from 'react'

import { CompanionThumb } from '@/components/companion/companion-thumb'
import { SearchField } from '@/components/ui/search-field'
import { Skeleton } from '@/components/ui/skeleton'
import { useI18n } from '@/i18n'
import { selectableCardClass } from '@/lib/selectable-card'
import { cn } from '@/lib/utils'
import { requestGatewayForAgent } from '@/store/gateway'
import { notifyError } from '@/store/notifications'
import { type CompanionGallery, rankedGalleryCompanions } from '@/store/companion-gallery'

import type { AgentSettingsOwner } from './data'

/** The companiondex catalog is thousands of entries: rank, then render this many until a search narrows it. */
const RENDER_CAP = 60

interface CompanionThumbResult {
  dataUri?: string
  ok: boolean
}

interface PortalCompanionAvatarPickerProps {
  disabled?: boolean
  /** Gets the companion's idle frame as a PNG data URL, ready to save as the agent's photo. */
  onPick: (image: string) => void
  owner: AgentSettingsOwner
}

/**
 * A companion as the agent's profile picture, as classic Bot Mode's Companion tab offered (HADESK-273): the
 * gateway's `companion.thumb` crops the companion's first frame, and that PNG is saved like an uploaded photo,
 * so every surface that draws the agent's photo draws the companion. Picking one here never adopts it as
 * the floating mascot; Settings → Appearance → Companion does that.
 *
 * Every call goes to the agent's own backend: a remote agent's local companions live on its machine.
 */
export function PortalCompanionAvatarPicker({ disabled = false, onPick, owner }: PortalCompanionAvatarPickerProps) {
  const { t } = useI18n()
  const copy = t.settings.appearance.companion
  const connectionId = owner.connectionId ?? null
  const { profile } = owner
  const [query, setQuery] = useState('')
  const [picking, setPicking] = useState<null | string>(null)
  const thumbs = useRef(new Map<string, Promise<null | string>>())

  const request = useCallback(
    <T,>(method: string, params: Record<string, unknown>) =>
      requestGatewayForAgent<T>(connectionId, profile, method, { ...params, profile }, undefined, undefined, {
        spawnPriority: 'foreground'
      }),
    [connectionId, profile]
  )

  const gallery = useQuery({
    queryFn: async (): Promise<CompanionGallery> => {
      const result = await request<Partial<CompanionGallery> | null>('companion.gallery', {})

      return { active: result?.active ?? '', enabled: Boolean(result?.enabled), companions: result?.companions ?? [] }
    },
    queryKey: ['agent-avatar-companions', connectionId, profile],
    staleTime: 300_000
  })

  const loadThumb = useCallback(
    (slug: string, url?: string) => {
      let pending = thumbs.current.get(slug)

      if (!pending) {
        pending = request<CompanionThumbResult>('companion.thumb', { slug, url: url ?? '' })
          .then(result => (result?.ok && result.dataUri ? result.dataUri : null))
          .catch(() => null)
          .then(icon => {
            // A failure is never cached: the next look retries it.
            if (!icon) {
              thumbs.current.delete(slug)
            }

            return icon
          })
        thumbs.current.set(slug, pending)
      }

      return pending
    },
    [request]
  )

  // Only the latest pick of a picker still on screen lands. A thumbnail that arrives after the
  // user picked another companion, or closed this gallery for artwork, never overwrites that newer choice.
  const pickSeq = useRef(0)

  useEffect(
    () => () => {
      pickSeq.current += 1
    },
    []
  )

  const pick = async (slug: string, url?: string) => {
    const seq = ++pickSeq.current
    setPicking(slug)

    try {
      const icon = await loadThumb(slug, url)

      if (seq !== pickSeq.current) {
        return
      }

      if (icon) {
        onPick(icon)
      } else {
        notifyError(null, t.errors.genericFailure)
      }
    } finally {
      if (seq === pickSeq.current) {
        setPicking(null)
      }
    }
  }

  const ranked = rankedGalleryCompanions(gallery.data ?? null, query)
  const shown = ranked.slice(0, RENDER_CAP)

  return (
    <div className="grid gap-2" data-slot="agent-companion-avatar-picker">
      <SearchField
        containerClassName="w-full"
        inputClassName="flex-1"
        onChange={setQuery}
        placeholder={copy.searchPlaceholder}
        value={query}
      />
      <div className="h-64 overflow-y-auto pr-1">
        {gallery.isPending ? (
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
            {Array.from({ length: 6 }, (_, i) => (
              <Skeleton className="h-14" key={i} />
            ))}
          </div>
        ) : !gallery.data?.companions.length ? (
          <p className="text-(--ui-text-tertiary)">{copy.unreachable}</p>
        ) : shown.length === 0 ? (
          <p className="wrap-anywhere text-(--ui-text-tertiary)">{copy.noMatch(query)}</p>
        ) : (
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
            {shown.map(companion => (
              <button
                aria-busy={picking === companion.slug || undefined}
                className={cn(
                  'flex w-full items-center gap-2.5 px-2.5 py-2 text-left disabled:opacity-50',
                  selectableCardClass({ active: picking === companion.slug, prominent: companion.installed })
                )}
                disabled={disabled || picking !== null}
                key={companion.slug}
                onClick={() => void pick(companion.slug, companion.spritesheetUrl)}
                type="button"
              >
                <CompanionThumb alt="" load={loadThumb} slug={companion.slug} url={companion.spritesheetUrl} />
                <span className="min-w-0 flex-1 truncate font-medium">{companion.displayName}</span>
              </button>
            ))}
          </div>
        )}
      </div>
      <p className="min-h-4 text-(--ui-text-tertiary)">
        {ranked.length > RENDER_CAP ? copy.countCapped(RENDER_CAP, ranked.length) : copy.count(ranked.length)}
      </p>
    </div>
  )
}
