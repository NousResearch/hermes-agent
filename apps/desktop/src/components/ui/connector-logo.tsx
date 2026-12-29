import { type ReactNode, useState } from 'react'

import { BrandMark } from '@/components/brand-mark'
import { curatedBrandFor, inferredBrandFor } from '@/lib/mcp-brands'
import { cn } from '@/lib/utils'

import { AvatarChip, monogramFor } from './avatar-chip'
import { Favicon } from './favicon'

/** The least a mark needs: something to name it, and somewhere a logo might
 *  live. Structural on purpose — a caller's richer connector type satisfies
 *  this without the visual layer knowing that type exists. */
export interface ConnectorLogoSubject {
  docs?: string
  /** True for Hermes-native platform/session tools that wear the Hermes wing mark. */
  hermes?: boolean
  homepage?: string
  /** The vendor's own mark, served as a public SVG; connector rows always carry one. */
  iconUrl?: string
  /** Optional dark-theme variant (e.g., MCP `serverInfo.icons` with `theme: "dark"`). */
  iconUrlDark?: string
  name: string
  title?: string
  url?: null | string
}

/** Hosts whose favicon would name the wrong thing: a bridge published on
 *  GitHub is not GitHub, and a package page is not the product. */
const NOT_A_LOGO =
  /(^|\.)(github\.com|githubusercontent\.com|gitlab\.com|bitbucket\.org|npmjs\.com|pypi\.org|readthedocs\.io)$/

const isLoopback = (host: string) =>
  host === 'localhost' || host === '::1' || /^127\./.test(host) || /^(10|192\.168)\./.test(host)

/**
 * Where to read this subject's mark from.
 *
 * The product's own site first (the only source that is certainly the right
 * logo), then the endpoint it talks to — `mcp.linear.app` is Linear — then
 * vendor docs, which for most entries is `docs.stripe.com` and friends.
 * Nothing for a private or loopback host: there is no logo out there to find,
 * and asking would announce an internal hostname.
 */
export function connectorLogoSource(subject: ConnectorLogoSubject): string {
  for (const candidate of [subject.homepage, subject.url, subject.docs]) {
    if (!candidate) {
      continue
    }

    try {
      const { hostname, origin } = new URL(candidate)

      if (!NOT_A_LOGO.test(hostname) && !isLoopback(hostname)) {
        // The origin, never the path: the icon lives on the site, and this
        // way a not-yet-connected endpoint is never fetched just to draw a
        // logo.
        return origin
      }
    } catch {
      // Not a URL (a bare repo path, a note) — nothing to read a mark from.
    }
  }

  return ''
}

/**
 * A connector's mark, resolved as far as it goes.
 *
 * Curated brand glyph → the vendor's icon → the product's own favicon → the
 * monogram every other unknown name in the app falls back to. The middle rungs
 * are what keep the long tail from all looking alike: a curated icon set is a
 * couple dozen names and a public registry is thousands, so something we ship
 * no icon for still arrives wearing its own logo.
 *
 * The vendor icon is a plain image: its host sends no CORS header, so nothing
 * here may read it, and an unknown slug answers a grey placeholder with a 200,
 * so a load event never tells us whether a logo exists.
 */
export function ConnectorLogo({ className, connector }: { className?: string; connector: ConnectorLogoSubject }) {
  const label = connector.title || connector.name
  const curated = curatedBrandFor(connector.name)
  const icon = curated ? '' : (connector.iconUrl ?? '')
  const brand = curated ?? (icon ? null : inferredBrandFor(connector.name, connector.url))
  const site = brand || icon ? '' : connectorLogoSource(connector)

  return (
    <AvatarChip
      brand={brand}
      className={cn((icon || site) && 'overflow-hidden', className)}
      name={label}
      title={connector.title}
    >
      {icon ? (
        <img alt="" aria-hidden className="size-full object-contain" src={icon} />
      ) : site ? (
        <Favicon fallback={monogramFor(label)} url={site} />
      ) : undefined}
    </AvatarChip>
  )
}

/**
 * Compact inline service mark for chat tool rows (14px, matching `ToolIcon`
 * and `FileTypeIcon`). Walks the same single-owner ladder as `ConnectorLogo`,
 * but falls back to the row's normal tool glyph instead of a letter monogram
 * when a custom local MCP server has no brand, advertised icon, or public site.
 */
function ServiceIconImage({
  className,
  darkSrc,
  dimension,
  lightSrc,
  name,
  onDarkError,
  onLightError,
  title
}: {
  className?: string
  darkSrc?: string
  dimension: { height: number | string; width: number | string }
  lightSrc?: string
  name: string
  onDarkError: (url: string) => void
  onLightError: (url: string) => void
  title: string
}) {
  const hasPair = Boolean(lightSrc && darkSrc && darkSrc !== lightSrc)

  return (
    <span
      className={cn('inline-grid shrink-0 place-items-center overflow-hidden rounded-[0.1875rem]', className)}
      data-service-logo={name}
      data-slot="tool-service-logo"
      style={dimension}
      title={title}
    >
      {lightSrc ? (
        <img
          alt=""
          aria-hidden
          className={cn('size-full object-contain', hasPair && 'dark:hidden')}
          onError={() => onLightError(lightSrc)}
          src={lightSrc}
        />
      ) : null}
      {darkSrc && (hasPair || !lightSrc) ? (
        <img
          alt=""
          aria-hidden
          className={cn('size-full object-contain', hasPair && 'hidden dark:block')}
          onError={() => onDarkError(darkSrc)}
          src={darkSrc}
        />
      ) : null}
    </span>
  )
}

export function ToolServiceLogo({
  className,
  fallback,
  size = '0.875rem',
  subject
}: {
  className?: string
  fallback: ReactNode
  size?: number | string
  subject: ConnectorLogoSubject
}) {
  const curated = curatedBrandFor(subject.name)
  const [failedLightUrl, setFailedLightUrl] = useState<string | undefined>(undefined)
  const [failedDarkUrl, setFailedDarkUrl] = useState<string | undefined>(undefined)
  const dimension = { height: size, width: size }

  if (subject.hermes) {
    return (
      <span
        className={cn('inline-grid shrink-0 place-items-center overflow-hidden rounded-[0.1875rem]', className)}
        data-service-logo="hermes"
        data-slot="tool-service-logo"
        style={dimension}
        title={subject.title || 'Hermes'}
      >
        <BrandMark className="size-full" />
      </span>
    )
  }

  const renderBrand = (brand: NonNullable<ReturnType<typeof curatedBrandFor>>) => {
    const Glyph = brand.Icon

    return (
      <span
        className={cn('inline-grid shrink-0 place-items-center', className)}
        data-service-logo={subject.name}
        data-slot="tool-service-logo"
        style={dimension}
        title={subject.title || subject.name}
      >
        <Glyph
          aria-hidden
          className={cn('size-full', brand.monochrome && 'text-(--ui-text-secondary)')}
          style={brand.monochrome ? undefined : { color: brand.color }}
        />
      </span>
    )
  }

  if (curated) {
    return renderBrand(curated)
  }

  const lightSrc = subject.iconUrl && failedLightUrl !== subject.iconUrl ? subject.iconUrl : undefined
  const darkSrc = subject.iconUrlDark && failedDarkUrl !== subject.iconUrlDark ? subject.iconUrlDark : undefined

  if (lightSrc || darkSrc) {
    return (
      <ServiceIconImage
        className={className}
        darkSrc={darkSrc}
        dimension={dimension}
        lightSrc={lightSrc}
        name={subject.name}
        onDarkError={setFailedDarkUrl}
        onLightError={setFailedLightUrl}
        title={subject.title || subject.name}
      />
    )
  }

  const inferred = inferredBrandFor(subject.name, subject.url)

  if (inferred) {
    return renderBrand(inferred)
  }

  const site = connectorLogoSource(subject)

  if (site) {
    return (
      <span
        className={cn('inline-grid shrink-0 place-items-center overflow-hidden rounded-[0.1875rem]', className)}
        data-service-logo={subject.name}
        data-slot="tool-service-logo"
        style={dimension}
        title={subject.title || subject.name}
      >
        <Favicon fallback={fallback} showSpinner={false} url={site} />
      </span>
    )
  }

  return <>{fallback}</>
}
