'use client'

import { type ReactNode, useMemo, useState } from 'react'

import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'

import {
  CATEGORY_MARKS,
  categoryGeometry,
  CategoryGuide,
  CategoryHits,
  CategoryXAxis,
  HEIGHT,
  PLOT,
  pointGeometry,
  PointHits,
  PointRing,
  ScatterMarks,
  ValueXAxis,
  WIDTH,
  YAxis
} from './chart-plot'
import { type CategoryChartSpec, type ChartSpec, parseChartSpec, type PointChartSpec } from './chart-spec'
import { ChartTable } from './chart-table'
import { ChartTooltip, SeriesSwatch, TooltipRow, valueFormat } from './chart-tooltip'
import { EMBED_MAX_H } from './embed-size'
import { SourcePreview } from './source-preview'
import type { RichFenceProps } from './types'

interface ChartHeaderProps {
  onToggle: () => void
  spec: ChartSpec
  toggleLabel: string
}

function ChartHeader({ onToggle, spec, toggleLabel }: ChartHeaderProps) {
  const named = spec.series.some(entry => entry.name)

  return (
    <figcaption className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs">
      {spec.title && <span className="font-medium text-foreground">{spec.title}</span>}
      {named &&
        spec.series.map((entry, s) => (
          <span className="flex items-center gap-1 text-muted-foreground" key={s}>
            <SeriesSwatch series={s} />
            <span>{entry.name}</span>
          </span>
        ))}
      <Button className="ms-auto" onClick={onToggle} size="micro" type="button" variant="text">
        {toggleLabel}
      </Button>
    </figcaption>
  )
}

interface ChartFrameProps {
  children: ReactNode
  label: string
  onLeave: () => void
  tooltip: ReactNode
}

// Width is capped so the height stays within the shared embed cap while the
// SVG keeps its aspect ratio (which the tooltip's percent placement relies on).
function ChartFrame({ children, label, onLeave, tooltip }: ChartFrameProps) {
  return (
    <div className="relative w-full" style={{ maxWidth: `calc(${EMBED_MAX_H} * ${WIDTH / HEIGHT})` }}>
      <svg
        aria-label={label}
        className="block h-auto w-full text-[11px] text-muted-foreground"
        onPointerLeave={onLeave}
        role="img"
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
      >
        {children}
      </svg>
      {tooltip}
    </div>
  )
}

function CategoryChart({ label, spec }: { label: string; spec: CategoryChartSpec }) {
  const geometry = useMemo(() => categoryGeometry(spec), [spec])
  const [active, setActive] = useState<number | null>(null)
  const Marks = CATEGORY_MARKS[spec.type]

  const tooltip = active !== null && (
    <ChartTooltip above={false} anchor={{ x: geometry.center(active), y: PLOT.top }}>
      <span className="font-medium">{spec.x[active]}</span>
      {spec.series.map((entry, s) => {
        const value = entry.values[active]

        return (
          <TooltipRow
            key={s}
            label={entry.name}
            series={s}
            value={value === null || value === undefined ? '—' : valueFormat.format(value)}
          />
        )
      })}
    </ChartTooltip>
  )

  return (
    <ChartFrame label={label} onLeave={() => setActive(null)} tooltip={tooltip}>
      <YAxis scale={geometry.y} />
      <CategoryXAxis geometry={geometry} labels={spec.x} />
      {active !== null && <CategoryGuide geometry={geometry} index={active} />}
      <Marks geometry={geometry} spec={spec} />
      <CategoryHits geometry={geometry} length={spec.x.length} onHover={setActive} />
    </ChartFrame>
  )
}

function PointChart({ label, spec }: { label: string; spec: PointChartSpec }) {
  const geometry = useMemo(() => pointGeometry(spec), [spec])
  const [active, setActive] = useState<{ index: number; series: number } | null>(null)
  const point = active && spec.series[active.series]?.points[active.index]
  const anchor = point && { x: geometry.x.at(point[0]), y: geometry.y.at(point[1]) }

  const tooltip = active && point && anchor && (
    <ChartTooltip above anchor={anchor}>
      <TooltipRow
        label={spec.series[active.series]?.name ?? ''}
        series={active.series}
        value={`x ${valueFormat.format(point[0])} · y ${valueFormat.format(point[1])}`}
      />
    </ChartTooltip>
  )

  return (
    <ChartFrame label={label} onLeave={() => setActive(null)} tooltip={tooltip}>
      <YAxis scale={geometry.y} />
      <ValueXAxis scale={geometry.x} />
      <ScatterMarks geometry={geometry} spec={spec} />
      {active && anchor && <PointRing anchor={anchor} series={active.series} />}
      <PointHits geometry={geometry} onHover={(series, index) => setActive({ index, series })} spec={spec} />
    </ChartFrame>
  )
}

// Lazy chunk. Draws a ```chart fence as inline SVG built only from React
// elements: labels are text nodes, so model output never becomes markup.
// The source shows while streaming: a fence can parse before its message ends.
export default function ChartRenderer({ code, streaming }: RichFenceProps) {
  const { t } = useI18n()
  const spec = useMemo(() => (streaming ? null : parseChartSpec(code)), [code, streaming])
  const [showData, setShowData] = useState(false)

  if (streaming) {
    return <SourcePreview code={code} muted />
  }

  if (!spec) {
    return <SourcePreview code={code} />
  }

  const label = spec.title || t.desktop.chartLabel

  const body = showData ? (
    <ChartTable spec={spec} />
  ) : spec.kind === 'points' ? (
    <PointChart label={label} spec={spec} />
  ) : (
    <CategoryChart label={label} spec={spec} />
  )

  return (
    <figure className="my-2 flex flex-col gap-2">
      <ChartHeader
        onToggle={() => setShowData(shown => !shown)}
        spec={spec}
        toggleLabel={showData ? t.desktop.chartShowChart : t.desktop.chartShowData}
      />
      {body}
    </figure>
  )
}
