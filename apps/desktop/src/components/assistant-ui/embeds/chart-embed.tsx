'use client'

import { type ReactNode, useCallback, useMemo, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { useResizeObserver } from '@/hooks/use-resize-observer'
import { useI18n } from '@/i18n'

import {
  CATEGORY_MARKS,
  categoryGeometry,
  CategoryGuide,
  CategoryHits,
  CategoryXAxis,
  DEFAULT_WIDTH,
  HEIGHT,
  pointGeometry,
  PointHits,
  PointRing,
  ScatterMarks,
  ValueXAxis,
  YAxis
} from './chart-plot'
import { type CategoryChartSpec, type ChartSpec, parseChartSpec, type PointChartSpec } from './chart-spec'
import { ChartTable } from './chart-table'
import { ChartTooltip, SeriesSwatch, TooltipRow, valueFormat } from './chart-tooltip'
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
  width: number
}

function ChartFrame({ children, label, onLeave, tooltip, width }: ChartFrameProps) {
  return (
    <div className="relative">
      <svg
        aria-label={label}
        className="block text-[11px] text-muted-foreground"
        height={HEIGHT}
        onPointerLeave={onLeave}
        role="img"
        viewBox={`0 0 ${width} ${HEIGHT}`}
        width={width}
      >
        {children}
      </svg>
      {tooltip}
    </div>
  )
}

interface ChartProps<Spec> {
  label: string
  spec: Spec
  width: number
}

function CategoryChart({ label, spec, width }: ChartProps<CategoryChartSpec>) {
  const geometry = useMemo(() => categoryGeometry(spec, width), [spec, width])
  const [active, setActive] = useState<number | null>(null)
  const Marks = CATEGORY_MARKS[spec.type]

  const tooltip = active !== null && (
    <ChartTooltip
      anchor={{ x: geometry.center(active), y: geometry.plot.top }}
      beside={geometry.band / 2}
      width={width}
    >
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
    <ChartFrame label={label} onLeave={() => setActive(null)} tooltip={tooltip} width={width}>
      <YAxis plot={geometry.plot} scale={geometry.y} />
      <CategoryXAxis geometry={geometry} labels={spec.x} />
      {active !== null && <CategoryGuide geometry={geometry} index={active} />}
      <Marks geometry={geometry} spec={spec} />
      <CategoryHits geometry={geometry} length={spec.x.length} onHover={setActive} />
    </ChartFrame>
  )
}

function PointChart({ label, spec, width }: ChartProps<PointChartSpec>) {
  const geometry = useMemo(() => pointGeometry(spec, width), [spec, width])
  const [active, setActive] = useState<{ index: number; series: number } | null>(null)
  const point = active && spec.series[active.series]?.points[active.index]
  const anchor = point && { x: geometry.x.at(point[0]), y: geometry.y.at(point[1]) }

  const tooltip = active && point && anchor && (
    <ChartTooltip anchor={anchor} width={width}>
      <TooltipRow
        label={spec.series[active.series]?.name ?? ''}
        series={active.series}
        value={`x ${valueFormat.format(point[0])} · y ${valueFormat.format(point[1])}`}
      />
    </ChartTooltip>
  )

  return (
    <ChartFrame label={label} onLeave={() => setActive(null)} tooltip={tooltip} width={width}>
      <YAxis plot={geometry.plot} scale={geometry.y} />
      <ValueXAxis plot={geometry.plot} scale={geometry.x} />
      <ScatterMarks geometry={geometry} spec={spec} />
      {active && anchor && <PointRing anchor={anchor} series={active.series} />}
      <PointHits geometry={geometry} onHover={(series, index) => setActive({ index, series })} spec={spec} />
    </ChartFrame>
  )
}

// Mounted only for a valid spec, so the figure it measures exists on its
// first layout. The width arrives from the shared resize observer, never
// from a layout read during render.
function ChartView({ spec }: { spec: ChartSpec }) {
  const { t } = useI18n()
  const figure = useRef<HTMLElement>(null)
  const [width, setWidth] = useState(DEFAULT_WIDTH)
  const [showData, setShowData] = useState(false)

  const onResize = useCallback((entries: readonly ResizeObserverEntry[]) => {
    const measured = Math.round(entries[0]?.contentRect.width ?? 0)

    if (measured > 0) {
      setWidth(measured)
    }
  }, [])

  useResizeObserver(onResize, figure)

  const label = spec.title || t.desktop.chartLabel

  const body = showData ? (
    <ChartTable spec={spec} />
  ) : spec.kind === 'points' ? (
    <PointChart label={label} spec={spec} width={width} />
  ) : (
    <CategoryChart label={label} spec={spec} width={width} />
  )

  return (
    <figure className="my-2 flex flex-col gap-2" ref={figure}>
      <ChartHeader
        onToggle={() => setShowData(shown => !shown)}
        spec={spec}
        toggleLabel={showData ? t.desktop.chartShowChart : t.desktop.chartShowData}
      />
      {body}
    </figure>
  )
}

// Lazy chunk. Draws a ```chart fence as inline SVG built only from React
// elements: labels are text nodes, so model output never becomes markup.
// The source shows while streaming: a fence can parse before its message ends.
export default function ChartRenderer({ code, streaming }: RichFenceProps) {
  const spec = useMemo(() => (streaming ? null : parseChartSpec(code)), [code, streaming])

  if (streaming) {
    return <SourcePreview code={code} muted />
  }

  return spec ? <ChartView spec={spec} /> : <SourcePreview code={code} />
}
