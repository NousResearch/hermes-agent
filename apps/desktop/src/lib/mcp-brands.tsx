/**
 * Curated brand glyphs for MCP server names — extracted from the mcp-tab's
 * avatar (its `MCP_BRAND_ICONS`) the moment a second surface (the composer
 * suggestion pills / inline setup card) needed the same identity ladder.
 *
 * This is the first rung only. Everything below it — the endpoint's own
 * favicon, then the initial — lives in `components/ui/connector-logo`, which
 * is what a surface should render when it wants a mark rather than a glyph.
 * Either way we never ask a third-party favicon service: an MCP URL can be a
 * private host, and that lookup would leak the hostname off-box.
 */
import {
  SiAirtable,
  SiAsana,
  SiAtlassian,
  SiDatadog,
  SiDiscord,
  SiFigma,
  SiGithub,
  SiGitlab,
  SiGmail,
  SiGooglecalendar,
  SiGoogledrive,
  SiGooglesheets,
  SiHuggingface,
  SiIntercom,
  SiJira,
  SiLinear,
  SiN8n,
  SiNetlify,
  SiNotion,
  SiPaypal,
  SiPostgresql,
  SiSentry,
  SiSpotify,
  SiSquare,
  SiStripe,
  SiSupabase,
  SiTelegram,
  SiTodoist,
  SiUnrealengine,
  SiVercel,
  SiWebflow,
  SiYoutube,
  SiZapier
} from '@icons-pack/react-simple-icons'
import type { ComponentType, SVGProps } from 'react'

import { resolveBrandIcon, resolveBrandIconByName } from '@/lib/brand-icon'

/** Full-color 4-arm Slack pinwheel so it stays crisp and recognizable in both light and dark modes. */
function SlackPinwheelIcon(props: SVGProps<SVGSVGElement>) {
  return (
    <svg aria-hidden="true" viewBox="0 0 24 24" {...props}>
      <path
        d="M5.042 15.165a2.528 2.528 0 0 1-2.52 2.523A2.528 2.528 0 0 1 0 15.165a2.527 2.527 0 0 1 2.522-2.52h2.52v2.52zm1.271 0a2.527 2.527 0 0 1 2.521-2.52 2.527 2.527 0 0 1 2.521 2.52v6.313A2.528 2.528 0 0 1 8.834 24a2.528 2.528 0 0 1-2.521-2.522v-6.313z"
        fill="#E01E5A"
      />
      <path
        d="M8.834 5.042a2.528 2.528 0 0 1-2.521-2.52A2.528 2.528 0 0 1 8.834 0a2.528 2.528 0 0 1 2.521 2.522v2.52H8.834zm0 1.271a2.528 2.528 0 0 1 2.521 2.521 2.528 2.528 0 0 1-2.521 2.521H2.522A2.528 2.528 0 0 1 0 8.834a2.528 2.528 0 0 1 2.522-2.521h6.312z"
        fill="#36C5F0"
      />
      <path
        d="M18.956 8.834a2.528 2.528 0 0 1 2.522-2.521A2.528 2.528 0 0 1 24 8.834a2.528 2.528 0 0 1-2.522 2.521h-2.522V8.834zm-1.268 0a2.528 2.528 0 0 1-2.523 2.521 2.527 2.527 0 0 1-2.52-2.521V2.522A2.527 2.527 0 0 1 15.165 0a2.528 2.528 0 0 1 2.523 2.522v6.312z"
        fill="#2EB67D"
      />
      <path
        d="M15.165 18.956a2.528 2.528 0 0 1 2.523 2.522A2.528 2.528 0 0 1 15.165 24a2.527 2.527 0 0 1-2.52-2.522v-2.522h2.52zm0-1.268a2.527 2.527 0 0 1-2.52-2.523 2.526 2.526 0 0 1 2.52-2.52h6.313A2.527 2.527 0 0 1 24 15.165a2.528 2.528 0 0 1-2.522 2.523h-6.313z"
        fill="#ECB22E"
      />
    </svg>
  )
}

export interface McpBrand {
  Icon: ComponentType<SVGProps<SVGSVGElement>>
  color: string
  /** The official mark is black/white (GitHub, Vercel, Notion): render it in
   *  `currentColor` so it follows the theme instead of vanishing on dark. The
   *  `color` stays for tint backgrounds (the avatar chip), never the glyph. */
  monochrome?: boolean
}

export const MCP_BRAND_ICONS: Record<string, McpBrand> = {
  airtable: { Icon: SiAirtable, color: '#18BFFF' },
  asana: { Icon: SiAsana, color: '#F06A6A' },
  atlassian: { Icon: SiAtlassian, color: '#0052CC' },
  datadog: { Icon: SiDatadog, color: '#632CA6' },
  discord: { Icon: SiDiscord, color: '#5865F2' },
  figma: { Icon: SiFigma, color: '#F24E1E' },
  github: { Icon: SiGithub, color: '#181717', monochrome: true },
  gitlab: { Icon: SiGitlab, color: '#FC6D26' },
  gmail: { Icon: SiGmail, color: '#EA4335' },
  // Gateway spelling (connector slugs), plus the hyphenated form MCP server
  // names tend to use.
  googlecalendar: { Icon: SiGooglecalendar, color: '#4285F4' },
  'google-calendar': { Icon: SiGooglecalendar, color: '#4285F4' },
  googledrive: { Icon: SiGoogledrive, color: '#4285F4' },
  'google-drive': { Icon: SiGoogledrive, color: '#4285F4' },
  googlesheets: { Icon: SiGooglesheets, color: '#34A853' },
  hugging_face: { Icon: SiHuggingface, color: '#FFD21E' },
  huggingface: { Icon: SiHuggingface, color: '#FFD21E' },
  intercom: { Icon: SiIntercom, color: '#6AFDEF' },
  jira: { Icon: SiJira, color: '#0052CC' },
  linear: { Icon: SiLinear, color: '#5E6AD2' },
  n8n: { Icon: SiN8n, color: '#EA4B71' },
  netlify: { Icon: SiNetlify, color: '#00C7B7' },
  notion: { Icon: SiNotion, color: '#000000', monochrome: true },
  paypal: { Icon: SiPaypal, color: '#003087' },
  postgres: { Icon: SiPostgresql, color: '#4169E1' },
  postgresql: { Icon: SiPostgresql, color: '#4169E1' },
  sentry: { Icon: SiSentry, color: '#362D59' },
  // Full-color 4-arm pinwheel stays recognizable on both light and dark surfaces.
  slack: { Icon: SlackPinwheelIcon, color: '#4A154B' },
  spotify: { Icon: SiSpotify, color: '#1DB954' },
  square: { Icon: SiSquare, color: '#3E4348', monochrome: true },
  stripe: { Icon: SiStripe, color: '#635BFF' },
  supabase: { Icon: SiSupabase, color: '#3FCF8E' },
  telegram: { Icon: SiTelegram, color: '#26A5E4' },
  todoist: { Icon: SiTodoist, color: '#E44332' },
  'unreal-engine': { Icon: SiUnrealengine, color: '#0E1128', monochrome: true },
  vercel: { Icon: SiVercel, color: '#000000', monochrome: true },
  webflow: { Icon: SiWebflow, color: '#146EF5' },
  youtube: { Icon: SiYoutube, color: '#FF0000' },
  zapier: { Icon: SiZapier, color: '#FF4A00' }
}

/** The same brand under every spelling a connector arrives with: catalog slug
 *  (`unreal-engine`), registry id (`unreal_engine`), display name (`Unreal
 *  Engine`). Compare on letters and digits alone so none of them miss. */
const squash = (value: string): string => value.toLowerCase().replace(/[^a-z0-9]/g, '')

/** Multi-tenant hosting suffixes: an MCP server deployed on one of these hosts
 *  belongs to the tenant, never to the hosting provider. */
const SHARED_HOSTING_SUFFIXES = [
  'workers.dev',
  'pages.dev',
  'vercel.app',
  'netlify.app',
  'github.io',
  'gitlab.io',
  'railway.app',
  'fly.dev',
  'onrender.com',
  'herokuapp.com',
  'appspot.com',
  'azurewebsites.net',
  'cloudfunctions.net',
  'run.app',
  'web.app',
  'firebaseapp.com',
  'deno.dev',
  'replit.app',
  'glitch.me',
  'surge.sh',
  'amplifyapp.com',
  'cloudfront.net',
  'amazonaws.com'
] as const

function isSharedHostingHost(hostname: string): boolean {
  const host = hostname.trim().toLowerCase()

  return SHARED_HOSTING_SUFFIXES.some(suffix => host === suffix || host.endsWith(`.${suffix}`))
}

function brandFromUrl(url: null | string | undefined): McpBrand | null {
  if (!url) {
    return null
  }

  try {
    const hostname = new URL(url).hostname

    if (isSharedHostingHost(hostname)) {
      return null
    }

    const Icon = resolveBrandIcon(hostname)

    return Icon ? { Icon, color: 'currentColor', monochrome: true } : null
  } catch {
    return null
  }
}

/** Curated service marks only (`MCP_BRAND_ICONS`) — high-confidence matches that
 *  intentionally take precedence over generic vendor icon URLs. */
export function curatedBrandFor(name: string): McpBrand | null {
  const target = squash(name)

  if (!target) {
    return null
  }

  const entries = Object.entries(MCP_BRAND_ICONS)

  return (
    entries.find(([key]) => squash(key) === target)?.[1] ??
    entries.find(([key]) => target.includes(squash(key)))?.[1] ??
    null
  )
}

/** Inferred service marks from an endpoint URL (excluding shared hosting) or an
 *  unambiguous domain stem. Evaluated after explicit vendor/advertised icons. */
export function inferredBrandFor(name: string, url?: null | string): McpBrand | null {
  const fromUrl = brandFromUrl(url)

  if (fromUrl) {
    return fromUrl
  }

  const target = squash(name)

  if (target) {
    const fromDomain = resolveBrandIconByName(name)

    if (fromDomain) {
      return { Icon: fromDomain, color: 'currentColor', monochrome: true }
    }
  }

  return null
}

export const brandFor = (name: string, url?: null | string): McpBrand | null =>
  curatedBrandFor(name) ?? inferredBrandFor(name, url)
