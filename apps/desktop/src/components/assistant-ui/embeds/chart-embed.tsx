'use client'

import { type ReactNode, useCallback, useMemo, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { useResizeObserver } from '@/hooks/use-resize-observer'
import { useI18n } from '@/i18n'
import { downloadTextFile } from '@/lib/download-text'

import { chartCsv, chartFileName, visibleSpec } from './chart-data'
import { formatValue } from './chart-format'
import { ChartNotes } from './chart-notes'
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
import { ChartTooltip, SeriesSwatch, TooltipRow } from './chart-tooltip'
import { SourcePreview } from './source-preview'
import type { RichFenceProps } from './types'

interface ChartHeaderProps {
  hidden: ReadonlySet<number>
  onExport: () => void
  onToggle: () => void
  onToggleSeries: (color: number) => void
  spec: ChartSpec
  toggleLabel: string
}

// The legend doubles as the series filter when there is more than one series:
// the chart, the table and the export all follow it.
function ChartHeader({ hidden, onExport, onToggle, onToggleSeries, spec, toggleLabel }: ChartHeaderProps) {
  const { t } = useI18n()
  const named = spec.series.some(entry => entry.name)
  const filterable = spec.series.length > 1

  return (
    <figcaption className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs">
      {spec.title && <span className="font-medium text-foreground">{spec.title}</span>}
      {named &&
        spec.series.map(entry =>
          filterable ? (
            <button
              aria-pressed={!hidden.has(entry.color)}
              className="flex items-center gap-1 text-muted-foreground aria-[pressed=false]:line-through aria-[pressed=false]:opacity-50"
              data-slot="chart-series-toggle"
              key={entry.color}
              onClick={() => onToggleSeries(entry.color)}
              type="button"
            >
              <SeriesSwatch series={entry.color} />
              <span>{entry.unit ? `${entry.name} (${entry.unit})` : entry.name}</span>
            </button>
          ) : (
            <span className="flex items-center gap-1 text-muted-foreground" key={entry.color}>
              <SeriesSwatch series={entry.color} />
              <span>{entry.unit ? `${entry.name} (${entry.unit})` : entry.name}</span>
            </span>
          )
        )}
      <span className="ms-auto flex items-center gap-1">
        <Button onClick={onToggle} size="micro" type="button" variant="text">
          {toggleLabel}
        </Button>
        <Button onClick={onExport} size="micro" type="button" variant="text">
          {t.desktop.chartExportCsv}
        </Button>
      </span>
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
        direction="ltr"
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
        return <TooltipRow key={s} label={entry.name} series={entry.color} value={formatValue(entry.values[active])} />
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
  const activeSeries = active && spec.series[active.series]
  const point = active && activeSeries?.points[active.index]
  const anchor = point && { x: geometry.x.at(point[0]), y: geometry.y.at(point[1]) }

  const tooltip = active && point && anchor && (
    <ChartTooltip anchor={anchor} width={width}>
      <TooltipRow
        label={activeSeries?.name ?? ''}
        series={activeSeries?.color ?? 0}
        value={`x ${formatValue(point[0])} · y ${formatValue(point[1])}`}
      />
    </ChartTooltip>
  )

  return (
    <ChartFrame label={label} onLeave={() => setActive(null)} tooltip={tooltip} width={width}>
      <YAxis plot={geometry.plot} scale={geometry.y} />
      <ValueXAxis plot={geometry.plot} scale={geometry.x} />
      <ScatterMarks geometry={geometry} spec={spec} />
      {activeSeries && anchor && <PointRing anchor={anchor} series={activeSeries.color} />}
      <PointHits geometry={geometry} onHover={(series, index) => setActive({ index, series })} spec={spec} />
    </ChartFrame>
  )
}

// Mounted only for a valid spec, so the figure it measures exists on its
// first layout. The width arrives from the shared resize observer, never
// from a layout read during render.
interface ChartViewProps {
  spec: ChartSpec
}

function ChartView({ spec }: ChartViewProps) {
  const { t } = useI18n()
  const figure = useRef<HTMLElement>(null)
  const [width, setWidth] = useState(DEFAULT_WIDTH)
  const [showData, setShowData] = useState(false)
  const [hidden, setHidden] = useState<ReadonlySet<number>>(() => new Set())
  const shown = useMemo(() => visibleSpec(spec, hidden), [spec, hidden])

  // At least one series stays visible: an empty chart answers nothing.
  const toggleSeries = useCallback(
    (color: number) =>
      setHidden(current => {
        const next = new Set(current)

        if (!next.delete(color) && next.size + 1 < spec.series.length) {
          next.add(color)
        }

        return next
      }),
    [spec.series.length]
  )

  const onResize = useCallback((entries: readonly ResizeObserverEntry[]) => {
    const measured = Math.round(entries[0]?.contentRect.width ?? 0)

    if (measured > 0) {
      setWidth(measured)
    }
  }, [])

  useResizeObserver(onResize, figure)

  const label = spec.title || t.desktop.chartLabel

  const body = showData ? (
    <ChartTable spec={shown} />
  ) : shown.kind === 'points' ? (
    <PointChart label={label} spec={shown} width={width} />
  ) : (
    <CategoryChart label={label} spec={shown} width={width} />
  )

  return (
    <figure className="my-2 flex flex-col gap-2" ref={figure}>
      <ChartHeader
        hidden={hidden}
        onExport={() => downloadTextFile(chartFileName(shown), chartCsv(shown), 'text/csv')}
        onToggle={() => setShowData(current => !current)}
        onToggleSeries={toggleSeries}
        spec={spec}
        toggleLabel={showData ? t.desktop.chartShowChart : t.desktop.chartShowData}
      />
      {body}
      <ChartNotes spec={shown} />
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

  return spec ? <ChartView key={code} spec={spec} /> : <SourcePreview code={code} />
}
