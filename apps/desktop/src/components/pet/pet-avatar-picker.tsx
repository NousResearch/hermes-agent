import { useQuery } from '@tanstack/react-query'
import { useCallback, useEffect, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { GlyphSpinner } from '@/components/ui/glyph-spinner'
import { Input } from '@/components/ui/input'
import { RowButton } from '@/components/ui/row-button'
import { useI18n } from '@/i18n'
import { LruCache } from '@/lib/lru-cache'
import { cn } from '@/lib/utils'
import type { GatewayRequest } from '@/store/pet-gallery'

// A petdex "spritesheet" is the FULL animation sheet (1536×1872 webp, ~2MB;
// 8×9 grid of 192×208 frames). Cropping frame 0 client-side meant downloading
// megabytes per tile, a UA-less CDN fetch the petdex CDN rejects with 403
// (#90465), and it could never serve pets hatched locally — those are absent
// from the petdex manifest, so `pet.gallery` reports an EMPTY spritesheetUrl.
// The gateway's `pet.thumb` crops + downsamples frame 0 server-side (installed
// sheet off disk, else the host-validated CDN URL) and returns a small PNG data
// URI: one path for every pet, same-origin through the authenticated gateway.
//
// The gallery is 4500+ pets browsed 24 at a time, and each entry is a decoded
// PNG data URL — an unbounded cache holds every pet the user ever scrolled
// past for the life of the window. Five pages' worth keeps scrolling back up
// instant; past that a revisit pays the RPC again.
const PET_THUMB_CACHE_MAX = 120
// A hung gateway call must not park a pending promise in the cache forever.
const PET_THUMB_TIMEOUT_MS = 15000
const petThumbCache = new LruCache<string, Promise<null | string>>(PET_THUMB_CACHE_MAX)

interface PetThumbResult {
  dataUri?: string
  ok: boolean
}

type PetThumbLoader = (slug: string, url?: null | string) => Promise<null | string>

function petThumbIcon(request: GatewayRequest, scope: readonly string[], slug: string, url?: null | string): Promise<null | string> {
  const key = JSON.stringify([...scope, slug, url ?? ''])
  const cached = petThumbCache.get(key)

  if (cached) {
    return cached
  }

  const pending = request<PetThumbResult>('pet.thumb', { profile: scope[1], slug, url: url ?? '' }, PET_THUMB_TIMEOUT_MS)
    .then(result => (result?.ok && result.dataUri ? result.dataUri : null))
    .catch(() => null)
    .then(icon => {
      if (!icon && petThumbCache.get(key) === pending) {
        petThumbCache.delete(key)
      }

      return icon
    })

  petThumbCache.set(key, pending)

  return pending
}

interface PetThumbProps {
  load: PetThumbLoader
  size?: number
  slug: string
  spriteUrl?: null | string
}

/** One pet tile image: server-cropped frame 0, resolved lazily through the cache. */
function PetThumb({ load, slug, spriteUrl, size = 40 }: PetThumbProps) {
  const [icon, setIcon] = useState<null | string>(null)
  useEffect(() => {
    let alive = true
    load(slug, spriteUrl).then(url => {
      if (alive) {
        setIcon(url)
      }
    })

    return () => {
      alive = false
    }
  }, [load, slug, spriteUrl])

  if (!icon) {
    return (
      <div
        style={{
          width: size,
          height: size,
          borderRadius: 6,
          background: 'var(--chrome-action-hover, rgba(255,255,255,0.06))'
        }}
      />
    )
  }

  return (
    <img
      alt=""
      src={icon}
      style={{
        width: size,
        height: size,
        objectFit: 'contain',
        imageRendering: 'pixelated',
        borderRadius: 6
      }}
    />
  )
}

/** One petdex companion as `pet.gallery` reports it. */
interface PetGalleryEntry {
  curated?: boolean
  displayName?: string
  installed?: boolean
  slug: string
  /** Full animation sheet (1536×1872 webp); empty for locally hatched pets. */
  spritesheetUrl?: null | string
}

interface PetAvatarPickerProps {
  image: null | string
  intro?: string
  onImage: (image: null | string) => void
  onLoadError: () => void
  removeLabel?: string
  request: GatewayRequest
  scope: readonly [connectionId: string, profile: string]
}

export function PetAvatarPicker({ image, intro, onImage, onLoadError, removeLabel, request, scope }: PetAvatarPickerProps) {
  const { t } = useI18n()
  const copy = t.settings.appearance.pet
  const [connectionId, profile] = scope

  const load = useCallback<PetThumbLoader>(
    (slug, url) => petThumbIcon(request, [connectionId, profile], slug, url),
    [connectionId, profile, request]
  )

  const [selectedSlug, setSelectedSlug] = useState<null | string>(null)
  const selection = useRef(0)

  useEffect(() => () => {
    selection.current += 1
  }, [])

  const { data, isError, isLoading } = useQuery({
    queryKey: ['pet-avatar-gallery', connectionId, profile],
    queryFn: () => request<{ pets?: PetGalleryEntry[] }>('pet.gallery', { profile }),
    staleTime: 300000
  })

  const [query, setQuery] = useState('')
  // Windowed rendering: the gallery is 4500+ pets — mounting an <img> per pet
  // froze the dialog. Render `limit` at a time and grow on scroll-to-bottom.
  const [limit, setLimit] = useState(24)
  const pets = data?.pets ?? []

  if (isLoading) {
    return (
      <div className="flex justify-center py-4">
        <GlyphSpinner className="text-(--ui-text-tertiary)" spinner="breathe" />
      </div>
    )
  }

  if (!pets.length) {
    return (
      <div className="px-2 py-3 text-center text-xs text-(--ui-text-tertiary)">
        {isError ? copy.unreachable : copy.count(0)}
      </div>
    )
  }

  const q = query.trim().toLowerCase()

  const filtered = q
    ? pets.filter(pet => (pet.displayName || '').toLowerCase().includes(q) || (pet.slug || '').includes(q))
    : pets

  // Installed and curated pets surface first — they're the likeliest picks.
  const ranked = filtered.slice().sort((a, b) => {
    const rank = (pet: PetGalleryEntry) => (pet.installed ? 0 : pet.curated ? 1 : 2)

    return rank(a) - rank(b)
  })

  const visible = ranked.slice(0, limit)

  const onScroll = (event: { currentTarget: HTMLDivElement }) => {
    const el = event.currentTarget

    if (el.scrollTop + el.clientHeight >= el.scrollHeight - 120 && limit < ranked.length) {
      setLimit(prev => Math.min(prev + 24, ranked.length))
    }
  }

  return (
    <div className="grid w-full gap-2">
      {intro && <div className="text-center text-xs text-(--ui-text-tertiary)">{intro}</div>}
      <Input
        aria-label={copy.searchPlaceholder}
        className="h-7 text-xs"
        onChange={event => {
          setQuery(event.target.value)
          setLimit(24)
        }}
        placeholder={copy.searchPlaceholder}
        value={query}
      />
      {image && selectedSlug && removeLabel ? (
        <Button
          className="justify-center"
          onClick={() => {
            selection.current += 1
            setSelectedSlug(null)
            onImage(null)
          }}
          size="sm"
          type="button"
          variant="ghost"
        >
          {removeLabel}
        </Button>
      ) : null}
      {filtered.length === 0 ? (
        <div className="py-3 text-center text-xs text-(--ui-text-quaternary)">{copy.noMatch(query)}</div>
      ) : (
        <div
          className="overflow-y-auto"
          onScroll={onScroll}
          style={{
            // Leave room for the selection ring outside boundary tiles.
            maxHeight: 220,
            padding: 2
          }}
        >
          <div className="grid grid-cols-3 gap-1.5">
            {visible.map(pet => (
              <RowButton
                aria-pressed={selectedSlug === pet.slug}
                className={cn(
                  'grid justify-items-center gap-1 rounded-md p-1.5 transition-colors hover:bg-(--chrome-action-hover)',
                  selectedSlug === pet.slug && 'ring-1 ring-(--ui-accent)'
                )}
                key={pet.slug}
                onClick={() => {
                  // A locally hatched pet may have no spritesheet URL in the gallery.
                  const pick = ++selection.current
                  setSelectedSlug(pet.slug)
                  void load(pet.slug, pet.spritesheetUrl).then(icon => {
                    if (pick !== selection.current) {
                      return
                    }

                    if (icon) {
                      onImage(icon)
                    } else {
                      setSelectedSlug(null)
                      onLoadError()
                    }
                  })
                }}
              >
                <PetThumb load={load} size={40} slug={pet.slug} spriteUrl={pet.spritesheetUrl} />
                <span className="w-full truncate text-center text-[0.6rem] text-(--ui-text-tertiary)">
                  {pet.displayName}
                </span>
              </RowButton>
            ))}
          </div>
          {limit < ranked.length ? (
            <div className="py-2 text-center text-[0.65rem] text-(--ui-text-quaternary)">{copy.countCapped(limit, ranked.length)}</div>
          ) : null}
        </div>
      )}
    </div>
  )
}
