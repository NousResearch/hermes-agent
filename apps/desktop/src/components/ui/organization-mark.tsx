import { cn } from '@/lib/utils'

interface OrganizationMarkProps {
  className?: string
  imageUrl?: null | string
  name?: null | string
}

/** The active Clerk organization's face: its uploaded logo, or the same initials chip the account
 *  menu shows when it has none. */
export function OrganizationMark({ className, imageUrl, name }: OrganizationMarkProps) {
  if (imageUrl) {
    return <img alt="" className={cn('size-7 shrink-0 object-contain', className)} src={imageUrl} />
  }

  const words = String(name || '?')
    .trim()
    .split(/\s+/)
    .filter(Boolean)

  const initials = ((words[0]?.[0] || '?') + (words[1]?.[0] || '')).toUpperCase()

  return (
    <span
      aria-hidden
      className={cn(
        'grid size-7 shrink-0 place-items-center rounded-full bg-(--ui-bg-quaternary) text-[0.6875rem] font-semibold text-(--ui-text-secondary)',
        className
      )}
    >
      {initials}
    </span>
  )
}
