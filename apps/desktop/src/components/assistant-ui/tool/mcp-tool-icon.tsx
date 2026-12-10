import { useStore } from '@nanostores/react'
import { type FormEvent, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { ConnectorLogo } from '@/components/ui/connector-logo'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { connectorIconUrl, connectorTitle } from '@/lib/connector-tools'
import { brandFor } from '@/lib/mcp-brands'
import { cn } from '@/lib/utils'
import {
  $customMcpIcons,
  clearCustomMcpIcon,
  type CustomMcpIcon,
  type CustomMcpIconKind,
  isSafeCustomIconUrl,
  normalizeMcpServerKey,
  setCustomMcpIcon
} from '@/store/custom-mcp-icons'

import type { McpToolIdentity } from './activity-stages'

const PRESET_EMOJIS = ['🔌', '⚡', '🗄️', '🤖', '🌐', '📦', '🔐', '🧠', '🛠️', '📊']

/**
 * Renders the icon for a connector or MCP server next to its tool name:
 * 1. User-configured custom MCP icon (`$customMcpIcons`)
 * 2. Curated brand SVG (`brandFor`)
 * 3. `ConnectorLogo` (Composio SVG for connectors, or clean tinted monogram)
 */
export function McpServerIcon({
  className,
  identity,
  size = 14
}: {
  className?: string
  identity: Pick<McpToolIdentity, 'displayName' | 'kind' | 'server'>
  size?: number
}) {
  const customIcons = useStore($customMcpIcons)
  const key = normalizeMcpServerKey(identity.server)
  const custom: CustomMcpIcon | undefined = customIcons[key]

  if (custom) {
    if (custom.kind === 'emoji') {
      return (
        <span
          aria-hidden
          className={cn('inline-flex shrink-0 items-center justify-center leading-none', className)}
          data-mcp-icon="custom-emoji"
          style={{ fontSize: `${Math.max(11, size - 1)}px`, height: size, width: size }}
        >
          {custom.value}
        </span>
      )
    }

    if (custom.kind === 'codicon') {
      return (
        <Codicon
          aria-hidden
          className={cn('shrink-0 text-(--ui-text-secondary)', className)}
          data-mcp-icon="custom-codicon"
          name={custom.value}
          size={`${size}px`}
        />
      )
    }

    if (custom.kind === 'url' && isSafeCustomIconUrl(custom.value)) {
      return (
        <img
          alt=""
          aria-hidden
          className={cn('shrink-0 rounded-[3px] object-contain', className)}
          data-mcp-icon="custom-url"
          height={size}
          referrerPolicy="no-referrer"
          src={custom.value}
          width={size}
        />
      )
    }
  }

  const brand = brandFor(identity.server)

  if (brand) {
    const BrandIcon = brand.Icon

    return (
      <span
        aria-hidden
        className={cn('inline-flex shrink-0 items-center justify-center', className)}
        data-mcp-icon="brand"
        style={{
          color: brand.monochrome ? 'currentColor' : brand.color,
          height: size,
          width: size
        }}
      >
        <BrandIcon className="size-full" />
      </span>
    )
  }

  return (
    <ConnectorLogo
      className={cn('size-3.5 shrink-0 rounded-[3px] text-[9px]', className)}
      connector={{
        iconUrl: identity.kind === 'connector' ? connectorIconUrl(identity.server) : undefined,
        name: identity.server,
        title: identity.displayName || connectorTitle(identity.server)
      }}
    />
  )
}

/**
 * Compact popover button allowing users to assign or clear a custom icon
 * (emoji, image URL, or codicon) for any MCP server right from an activity row.
 */
export function CustomMcpIconPicker({
  identity
}: {
  identity: Pick<McpToolIdentity, 'displayName' | 'kind' | 'server'>
}) {
  const customIcons = useStore($customMcpIcons)
  const key = normalizeMcpServerKey(identity.server)
  const existing = customIcons[key]
  const [open, setOpen] = useState(false)
  const [kind, setKind] = useState<CustomMcpIconKind>(existing?.kind ?? 'emoji')
  const [value, setValue] = useState(existing?.value ?? '')
  const [error, setError] = useState('')

  const handleSave = (event: FormEvent) => {
    event.preventDefault()

    if (!setCustomMcpIcon(identity.server, { kind, value })) {
      setError(kind === 'url' ? 'Enter a valid http(s) or data:image URL' : 'Enter an icon value')

      return
    }

    setError('')
    setOpen(false)
  }

  return (
    <Popover
      onOpenChange={next => {
        setOpen(next)

        if (next) {
          setKind(existing?.kind ?? 'emoji')
          setValue(existing?.value ?? '')
          setError('')
        }
      }}
      open={open}
    >
      <PopoverTrigger asChild>
        <button
          aria-label={`Customize icon for ${identity.displayName}`}
          className="activity-mcp-badge"
          data-slot="mcp-server-badge"
          onClick={event => event.stopPropagation()}
          type="button"
        >
          <span>{identity.displayName}</span>
        </button>
      </PopoverTrigger>
      <PopoverContent
        align="start"
        className="w-64 p-3"
        onClick={event => event.stopPropagation()}
        sideOffset={6}
      >
        <form className="grid gap-2.5" onSubmit={handleSave}>
          <div className="flex items-center justify-between gap-2">
            <span className="truncate text-xs font-medium text-(--ui-text-primary)">
              {identity.displayName} icon
            </span>
            {existing && (
              <button
                className="text-[11px] text-(--ui-text-tertiary) hover:text-(--ui-text-primary)"
                onClick={() => {
                  clearCustomMcpIcon(identity.server)
                  setOpen(false)
                }}
                type="button"
              >
                Reset
              </button>
            )}
          </div>
          <div className="flex gap-1">
            {(['emoji', 'url', 'codicon'] as const).map(option => (
              <button
                className={cn(
                  'rounded px-2 py-0.5 text-[11px] transition-colors',
                  kind === option
                    ? 'bg-(--ui-bg-tertiary) font-medium text-(--ui-text-primary)'
                    : 'text-(--ui-text-tertiary) hover:text-(--ui-text-secondary)'
                )}
                key={option}
                onClick={() => {
                  setKind(option)
                  setError('')
                }}
                type="button"
              >
                {option === 'url' ? 'Image URL' : option === 'emoji' ? 'Emoji' : 'Codicon'}
              </button>
            ))}
          </div>
          {kind === 'emoji' && (
            <div className="flex flex-wrap gap-1">
              {PRESET_EMOJIS.map(emoji => (
                <button
                  className={cn(
                    'flex size-6 items-center justify-center rounded text-sm hover:bg-(--ui-bg-tertiary)',
                    value === emoji && 'bg-(--ui-bg-tertiary)'
                  )}
                  key={emoji}
                  onClick={() => {
                    setCustomMcpIcon(identity.server, { kind: 'emoji', value: emoji })
                    setOpen(false)
                  }}
                  type="button"
                >
                  {emoji}
                </button>
              ))}
            </div>
          )}
          <input
            aria-label={kind === 'url' ? 'Icon image URL' : kind === 'emoji' ? 'Icon emoji' : 'Codicon name'}
            className="h-7 w-full rounded border border-(--ui-stroke-tertiary) bg-(--ui-bg-primary) px-2 text-xs text-(--ui-text-primary) outline-none focus:border-(--ui-stroke-secondary)"
            onChange={event => {
              setValue(event.target.value)
              setError('')
            }}
            placeholder={
              kind === 'url' ? 'https://example.com/icon.svg' : kind === 'emoji' ? '🔌' : 'plug'
            }
            type="text"
            value={value}
          />
          {error && <p className="m-0 text-[11px] text-destructive">{error}</p>}
          <div className="flex justify-end gap-1.5">
            <Button onClick={() => setOpen(false)} size="xs" type="button" variant="ghost">
              Cancel
            </Button>
            <Button size="xs" type="submit" variant="secondary">
              Save
            </Button>
          </div>
        </form>
      </PopoverContent>
    </Popover>
  )
}
