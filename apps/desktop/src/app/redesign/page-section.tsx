import './page-section.css'

import type { ComponentProps, ReactNode } from 'react'

import { cn } from '@/lib/utils'

interface PageSectionHeaderProps extends Omit<ComponentProps<'div'>, 'title'> {
  title: ReactNode
  heading?: 'h2' | 'h3'
  headingId?: string
  description?: ReactNode
  /** Quiet trailing count or note aligned to the right text edge. */
  meta?: ReactNode
  /** Trailing action control aligned to the right text edge. */
  action?: ReactNode
  className?: string
}

/** Shared section heading row (HADESK-379): title sits flush on the left text edge, counts and
 *  actions end flush on the right text edge, optional description sits full width underneath. */
export function PageSectionHeader({
  action,
  className,
  description,
  heading = 'h2',
  headingId,
  meta,
  title,
  ...props
}: PageSectionHeaderProps) {
  const Heading = heading
  const hasTrailing = meta !== undefined || action !== undefined

  return (
    <div className={cn('portal-section-head', className)} data-slot="portal-section-head" {...props}>
      <Heading id={headingId}>{title}</Heading>
      {hasTrailing && (
        <div className="portal-section-trailing">
          {meta !== undefined && <span className="portal-section-meta">{meta}</span>}
          {action}
        </div>
      )}
      {description && <p className="portal-section-description">{description}</p>}
    </div>
  )
}

interface PageSectionProps extends Omit<ComponentProps<'section'>, 'title'> {
  title?: ReactNode
  heading?: 'h2' | 'h3'
  headingId?: string
  description?: ReactNode
  meta?: ReactNode
  action?: ReactNode
  headerClassName?: string
}

/** Shared page section (HADESK-379): pairs a flush section header with its card or grid content. */
export function PageSection({
  action,
  children,
  className,
  description,
  headerClassName,
  heading = 'h2',
  headingId,
  meta,
  title,
  ...props
}: PageSectionProps) {
  return (
    <section className={cn('portal-section', className)} data-slot="portal-section" {...props}>
      {title !== undefined && (
        <PageSectionHeader
          action={action}
          className={headerClassName}
          description={description}
          heading={heading}
          headingId={headingId}
          meta={meta}
          title={title}
        />
      )}
      {children}
    </section>
  )
}

type PageCardProps =
  | ({ as?: 'div'; bleed?: boolean } & ComponentProps<'div'>)
  | ({ as: 'section'; bleed?: boolean } & ComponentProps<'section'>)
  | ({ as: 'fieldset'; bleed?: boolean } & ComponentProps<'fieldset'>)

/** Shared Portal card container (HADESK-379): borderless `--ui-bg-card` fill that bleeds 24px
 *  (16px under 640px) past the page text edge and pads content back onto the exact text edge. */
export function PageCard(props: PageCardProps) {
  const bleedAttr = props.bleed === false ? 'false' : undefined

  if (props.as === 'section') {
    const { as: _as, bleed: _bleed, className, ...rest } = props

    return <section className={cn('portal-card', className)} data-bleed={bleedAttr} data-slot="portal-card" {...rest} />
  }

  if (props.as === 'fieldset') {
    const { as: _as, bleed: _bleed, className, ...rest } = props

    return (
      <fieldset className={cn('portal-card', className)} data-bleed={bleedAttr} data-slot="portal-card" {...rest} />
    )
  }

  const { as: _as, bleed: _bleed, className, ...rest } = props

  return <div className={cn('portal-card', className)} data-bleed={bleedAttr} data-slot="portal-card" {...rest} />
}
