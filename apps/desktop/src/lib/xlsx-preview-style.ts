import type { Border, Color, Style } from 'exceljs'

const INDEXED_COLORS = [
  '000000', 'FFFFFF', 'FF0000', '00FF00', '0000FF', 'FFFF00', 'FF00FF', '00FFFF',
  '000000', 'FFFFFF', 'FF0000', '00FF00', '0000FF', 'FFFF00', 'FF00FF', '00FFFF',
  '800000', '008000', '000080', '808000', '800080', '008080', 'C0C0C0', '808080',
  '9999FF', '993366', 'FFFFCC', 'CCFFFF', '660066', 'FF8080', '0066CC', 'CCCCFF',
  '000080', 'FF00FF', 'FFFF00', '00FFFF', '800080', '800000', '008080', '0000FF',
  '00CCFF', 'CCFFFF', 'CCFFCC', 'FFFF99', '99CCFF', 'FF99CC', 'CC99FF', 'FFCC99',
  '3366FF', '33CCCC', '99CC00', 'FFCC00', 'FF9900', 'FF6600', '666699', '969696',
  '003366', '339966', '003300', '333300', '993300', '993366', '333399', '333333'
]

// System foreground/background use the preview's black-on-white worksheet defaults.
const SYSTEM_COLORS: Record<number, string> = { 64: '000000', 65: 'FFFFFF' }

const BORDER_STYLES: Record<string, string> = {
  hair: '1px solid',
  thin: '1px solid',
  medium: '2px solid',
  thick: '3px solid',
  dotted: '1px dotted',
  dashed: '1px dashed',
  dashDot: '1px dashed',
  dashDotDot: '1px dashed',
  mediumDashed: '2px dashed',
  mediumDashDot: '2px dashed',
  mediumDashDotDot: '2px dashed',
  slantDashDot: '2px dashed',
  double: '3px double'
}

export function themeColors(xml: string): string[] {
  const scheme = /<(?:\w+:)?clrScheme\b[^>]*>([\s\S]*?)<\/(?:\w+:)?clrScheme>/.exec(xml)?.[1] ?? ''

  return [
    'lt1',
    'dk1',
    'lt2',
    'dk2',
    'accent1',
    'accent2',
    'accent3',
    'accent4',
    'accent5',
    'accent6',
    'hlink',
    'folHlink'
  ].map(key => {
    const block = new RegExp(`<(?:\\w+:)?${key}\\b[^>]*>([\\s\\S]*?)<\\/(?:\\w+:)?${key}>`).exec(scheme)?.[1] ?? ''

    const color =
      /<(?:\w+:)?srgbClr\b[^>]*\bval="([\da-f]{6})"/i.exec(block)?.[1] ??
      /<(?:\w+:)?sysClr\b[^>]*\blastClr="([\da-f]{6})"/i.exec(block)?.[1]

    return color ?? ''
  })
}

export function cssColor(
  color: (Partial<Color> & { tint?: number; indexed?: number }) | undefined,
  theme: string[] = []
): string | undefined {
  const hex =
    color?.argb ??
    (color?.theme === undefined ? undefined : theme[color.theme]) ??
    (color?.indexed === undefined ? undefined : INDEXED_COLORS[color.indexed] ?? SYSTEM_COLORS[color.indexed])

  if (!hex || !/^(?:[\da-f]{6}|[\da-f]{8})$/i.test(hex)) {
    return undefined
  }

  const rgb = hex.slice(-6)
  const tint = (color as (Partial<Color> & { tint?: number }) | undefined)?.tint ?? 0

  if (!Number.isFinite(tint) || tint < -1 || tint > 1) {
    return `#${rgb.toLowerCase()}`
  }

  const channels = [0, 2, 4].map(offset => {
    const channel = Number.parseInt(rgb.slice(offset, offset + 2), 16)

    return Math.round(tint < 0 ? channel * (1 + tint) : channel * (1 - tint) + 255 * tint)
      .toString(16)
      .padStart(2, '0')
  })

  return `#${channels.join('')}`
}

export function cssBorder(border: Partial<Border> | undefined, theme: string[] = []): string | undefined {
  const style = border?.style && BORDER_STYLES[border.style]

  return style ? `${style} ${cssColor(border?.color, theme) ?? '#000000'}` : undefined
}

export function cellCss(style: Partial<Style>, theme: string[] = []): Record<string, string | number> {
  const result: Record<string, string | number> = {}
  const font = style.font

  if (font) {
    if (font.name && /^[\p{L}\p{N} _-]{1,80}$/u.test(font.name)) {
      result.fontFamily = font.name
    }

    if (Number.isFinite(font.size) && font.size! > 0) {
      result.fontSize = (Math.min(font.size!, 144) * 4) / 3
    }

    if (font.bold) {
      result.fontWeight = 700
    }

    if (font.italic) {
      result.fontStyle = 'italic'
    }

    const decorations = [font.underline ? 'underline' : '', font.strike ? 'line-through' : ''].filter(Boolean)

    if (decorations.length) {
      result.textDecoration = decorations.join(' ')
    }

    const color = cssColor(font.color, theme)

    if (color) {
      result.color = color
    }
  }

  if (style.fill?.type === 'pattern' && style.fill.pattern === 'solid') {
    const color = cssColor(style.fill.fgColor, theme)

    if (color) {
      result.backgroundColor = color
    }
  }

  const alignment = style.alignment

  if (alignment) {
    const horizontal: Record<string, string> = {
      left: 'left',
      center: 'center',
      right: 'right',
      justify: 'justify',
      distributed: 'justify',
      centerContinuous: 'center'
    }

    const vertical: Record<string, string> = {
      top: 'top',
      middle: 'middle',
      bottom: 'bottom',
      justify: 'middle',
      distributed: 'middle'
    }

    if (alignment.horizontal && horizontal[alignment.horizontal]) {
      result.textAlign = horizontal[alignment.horizontal]
    }

    if (alignment.vertical && vertical[alignment.vertical]) {
      result.verticalAlign = vertical[alignment.vertical]
    }

    if (alignment.wrapText) {
      result.whiteSpace = 'pre-wrap'
      result.overflowWrap = 'anywhere'
    }

    if (alignment.readingOrder === 'rtl') {
      result.direction = 'rtl'
    }

    if (Number.isFinite(alignment.indent) && alignment.indent! > 0) {
      result.paddingLeft = Math.min(alignment.indent!, 15) * 8
    }
  }

  for (const edge of ['top', 'left', 'bottom', 'right'] as const) {
    const border = cssBorder(style.border?.[edge], theme)

    if (border) {
      result[`border${edge[0].toUpperCase()}${edge.slice(1)}`] = border
    }
  }

  return result
}
