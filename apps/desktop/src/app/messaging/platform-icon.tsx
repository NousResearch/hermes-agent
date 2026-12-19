import {
  SiApple,
  SiBilibili,
  SiDiscord,
  SiGmail,
  SiGooglechat,
  SiHomeassistant,
  SiMatrix,
  SiMattermost,
  SiQq,
  SiSignal,
  SiTelegram,
  SiWechat,
  SiWhatsapp
} from '@icons-pack/react-simple-icons'
import type { ComponentPropsWithoutRef, ComponentType, SVGProps } from 'react'
import { forwardRef, memo } from 'react'

import { AvatarChip } from '@/components/ui/avatar-chip'
import { Globe, Hash, Link as LinkIcon, MessageSquareText } from '@/lib/icons'

// ---------------------------------------------------------------------------
// Photon brand icon — three diagonal rounded bars (the Photon logo mark).
// Rendered at ~14 px inside the PlatformAvatar so the bars are kept thick
// enough to stay legible. At small sizes the bars blend into a distinctive
// silhouette; the wide triangular spacing preserves the logo's identity.
// ---------------------------------------------------------------------------
function PhotonIcon(props: React.SVGProps<SVGSVGElement>) {
  return (
    <svg fill="currentColor" viewBox="0 0 24 24" {...props}>
      <rect height="10" rx="1.25" transform="rotate(15 14 7.5)" width="2.5" x="12.75" y="2.5" />
      <rect height="10" rx="1.25" transform="rotate(15 8 13)" width="2.5" x="6.75" y="8" />
      <rect height="10" rx="1.25" transform="rotate(15 16 18)" width="2.5" x="14.75" y="13" />
    </svg>
  )
}

// We render simpleicons.org brand glyphs for platforms whose owners publish a
// usable mark (telegram, discord, matrix, ...). A few brands — Slack, Dingtalk,
// Feishu, WeCom — have been removed from Simple Icons at the brand owner's
// request, so we fall back to a colored letter monogram for those.
//
// `iconColor` is the brand's hex from simpleicons.org so we can paint each
// glyph in its native color on top of a soft tint. The fallback monogram uses
// the same hex to keep visual consistency.
//
// A mark whose ink is black or near-black (Matrix, Slack's aubergine, Teams and
// Mattermost's dark blues) cannot read against its own 16% tint on the dark
// theme's tile: `monochrome` makes the glyph follow the surrounding ink there,
// while the tint still carries the brand color. Same treatment as the MCP brands.
type IconKind = 'brand' | 'generic'

interface PlatformIconSpec {
  Icon?: ComponentType<SVGProps<SVGSVGElement> & { title?: string }>
  color: string
  kind: IconKind
  monochrome?: boolean
  monogram?: string
}

const PLATFORM_ICONS: Record<string, PlatformIconSpec> = {
  telegram: { Icon: SiTelegram, color: '#26A5E4', kind: 'brand' },
  discord: { Icon: SiDiscord, color: '#5865F2', kind: 'brand' },
  // Slack removed from Simple Icons by Salesforce request — letter monogram.
  slack: { color: '#4A154B', kind: 'brand', monochrome: true, monogram: 'S' },
  teams: { color: '#6264A7', kind: 'brand', monochrome: true, monogram: 'T' },
  mattermost: { Icon: SiMattermost, color: '#0058CC', kind: 'brand', monochrome: true },
  matrix: { Icon: SiMatrix, color: '#000000', kind: 'brand', monochrome: true },
  signal: { Icon: SiSignal, color: '#3A76F0', kind: 'brand' },
  whatsapp: { Icon: SiWhatsapp, color: '#25D366', kind: 'brand' },
  whatsapp_cloud: { Icon: SiWhatsapp, color: '#25D366', kind: 'brand' },
  bluebubbles: { Icon: SiApple, color: '#0BD318', kind: 'brand' },
  photon: { Icon: PhotonIcon, color: '#6366F1', kind: 'brand' },
  // The hermes-petasos plugin (Car Thing and Mac voice remote); no brand glyph.
  petasos: { color: '#D97A3A', kind: 'generic', monogram: 'P' },
  homeassistant: { Icon: SiHomeassistant, color: '#18BCF2', kind: 'brand' },
  email: { Icon: SiGmail, color: '#EA4335', kind: 'brand' },
  sms: { Icon: MessageSquareText, color: '#F43F5E', kind: 'generic' },
  irc: { Icon: Hash, color: '#64748B', kind: 'generic' },
  line: { color: '#06C755', kind: 'brand', monogram: 'L' },
  simplex: { color: '#0EA5E9', kind: 'brand', monogram: 'S' },
  buzz: { color: '#F59E0B', kind: 'brand', monogram: 'B' },
  ntfy: { Icon: MessageSquareText, color: '#317F6F', kind: 'generic' },
  webhook: { Icon: LinkIcon, color: '#71717A', kind: 'generic' },
  api_server: { Icon: Globe, color: '#64748B', kind: 'generic' },
  googlechat: { Icon: SiGooglechat, color: '#00AC47', kind: 'brand' },
  google_chat: { Icon: SiGooglechat, color: '#00AC47', kind: 'brand' },
  weixin: { Icon: SiWechat, color: '#07C160', kind: 'brand' },
  wecom: { color: '#07C160', kind: 'brand', monogram: 'W' },
  qqbot: { Icon: SiQq, color: '#EB1923', kind: 'brand' },
  yuanbao: { Icon: SiBilibili, color: '#FB7299', kind: 'brand' },
  dingtalk: { color: '#0089FF', kind: 'brand', monogram: 'D' },
  feishu: { color: '#3370FF', kind: 'brand', monogram: 'F' }
}

interface PlatformAvatarProps extends Omit<ComponentPropsWithoutRef<'span'>, 'children'> {
  platformId: string
  platformName: string
}

// forwardRef + spreading ...rest is required so a wrapping <Tip> (Radix
// Tooltip's `asChild`) can actually attach its trigger: asChild clones this
// component and injects a ref plus pointer/focus/aria handlers onto it. A
// plain function component with no ref/rest forwarding drops all of that
// silently — the tooltip renders but never opens (#67500).
export const PlatformAvatar = memo(
  forwardRef<HTMLSpanElement, PlatformAvatarProps>(function PlatformAvatar(
    { className, platformId, platformName, ...rest },
    ref
  ) {
    return (
      <AvatarChip
        aria-hidden="true"
        brand={PLATFORM_ICONS[platformId]}
        className={className}
        name={platformName}
        ref={ref}
        {...rest}
      />
    )
  })
)

/** Monochrome inline platform glyph for dense sidebar rows (HADESK-611).
 *  Renders the platform's brand SVG or compact monogram badge in currentColor,
 *  falling back to a generic messaging icon for unknown/future platforms. */
export const PlatformSourceGlyph = memo(
  forwardRef<HTMLSpanElement, PlatformAvatarProps>(function PlatformSourceGlyph(
    { className, platformId, platformName: _platformName, ...rest },
    ref
  ) {
    const spec = PLATFORM_ICONS[platformId]
    const Icon = spec?.Icon

    return (
      <span className={className} ref={ref} {...rest}>
        {Icon ? (
          <Icon aria-hidden="true" className="portal-session-source-svg" title="" />
        ) : spec?.monogram ? (
          <span aria-hidden="true" className="portal-session-source-monogram">
            {spec.monogram}
          </span>
        ) : (
          <MessageSquareText aria-hidden="true" className="portal-session-source-svg" />
        )}
      </span>
    )
  })
)
