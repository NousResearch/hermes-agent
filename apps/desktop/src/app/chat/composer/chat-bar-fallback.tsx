import { composerInputBacking, composerSurfaceRing } from '@/components/chat/composer-dock'
import { cn } from '@/lib/utils'

/** Holds the composer's place while the chat's runtime is still coming up. */
export function ChatBarFallback() {
  return (
    <div
      className={cn(
        'group/composer absolute bottom-0 left-1/2 z-30 w-[min(var(--composer-width),calc(100%-2rem))] max-w-full -translate-x-1/2 rounded-2xl pt-2 pb-[var(--composer-shell-pad-block-end)]',
        'bg-linear-to-b from-transparent to-background/55'
      )}
      data-slot="composer-root"
    >
      <div
        className={cn(
          'composer-fallback-surface relative isolate h-(--composer-fallback-height) w-full rounded-[inherit]',
          composerSurfaceRing
        )}
      >
        <div aria-hidden className={composerInputBacking} />
      </div>
    </div>
  )
}
