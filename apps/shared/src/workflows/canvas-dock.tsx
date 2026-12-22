import { type ComponentProps, type DragEvent, useContext, useEffect, useLayoutEffect, useRef, useState } from 'react'

import type { HistoryCommands } from './draft-history'
import { useWorkflowHost } from './host'
import { KIND_LABEL, type StepKind } from './model'
import { type PluginBlock, PluginBlocks } from './plugin-blocks'

export const STEP_DRAG_TYPE = 'application/x-hermes-workflow-step'
const TRIGGERS = ['schedule', 'webhook'] as const
const NODES = ['script', 'if', 'switch', 'agent', 'channel', 'approval', 'wait', 'loop'] as const
const STEP_TYPES = [...TRIGGERS, ...NODES] as const satisfies readonly StepKind[]
export type AddableStep = (typeof STEP_TYPES)[number]
type Item = AddableStep | PluginBlock

const STEP_ICON: Record<AddableStep, string> = {
  schedule: 'calendar',
  webhook: 'broadcast',
  script: 'code',
  if: 'git-branch',
  switch: 'type-hierarchy-sub',
  agent: 'hubot',
  channel: 'send',
  approval: 'pass',
  wait: 'watch',
  loop: 'sync'
}
// Only names with a glyph in both Desktop and Dashboard can reach the icon renderer.
const PLUGIN_ICONS = new Set([
  ...Object.values(STEP_ICON),
  'mail',
  'bell',
  'package',
  'database',
  'file',
  'filter',
  'git-pull-request',
  'globe',
  'link',
  'tools',
  'zap',
  'play'
])
const FALLBACK = { plugin_trigger: 'zap', plugin_action: 'play', plugin_condition: 'filter' }

function dragKey(item: Item) {
  return typeof item === 'string' ? item : JSON.stringify([item.block, item.version, item.kind])
}

/** Resolve the identity in this profile. A drag never supplies a step definition. */
export function draggedStep(data: DataTransfer, blocks: PluginBlock[]): Item | undefined {
  const key = data.getData(STEP_DRAG_TYPE)
  return STEP_TYPES.find(kind => kind === key) ?? blocks.find(block => dragKey(block) === key)
}

interface CanvasIconProps extends ComponentProps<'button'> {
  icon: string
  label: string
  tip?: string
  flip?: boolean
}

function Glyph({ icon, flip }: Pick<CanvasIconProps, 'icon' | 'flip'>) {
  const { Icon } = useWorkflowHost()
  return <Icon className={flip ? 'workflows-flip-icon' : undefined} name={icon} size="1.05rem" />
}

function CanvasIcon({ icon, label, tip = label, flip, ...button }: CanvasIconProps) {
  const { Button, Tip } = useWorkflowHost()
  return (
    <Tip label={tip}>
      <Button {...button} aria-label={label} icon type="button">
        <Glyph flip={flip} icon={icon} />
      </Button>
    </Tip>
  )
}

interface CanvasDockProps {
  add: (kind: Item) => void
  format: () => void
  full: boolean
  history: HistoryCommands
}

function stepTool(item: Item, { add, full }: CanvasDockProps): CanvasIconProps & { idKey: string } {
  const builtIn = typeof item === 'string'
  const tip = builtIn ? KIND_LABEL[item] : `${item.title} · ${item.block.split(':')[0]}`
  const icon = builtIn ? STEP_ICON[item] : item.icon && PLUGIN_ICONS.has(item.icon) ? item.icon : FALLBACK[item.kind]
  return {
    idKey: dragKey(item),
    icon,
    tip,
    label: `Add ${tip} step`,
    disabled: full,
    draggable: !full,
    onClick: () => add(item),
    onDragStart(event: DragEvent<HTMLButtonElement>) {
      event.dataTransfer.setData(STEP_DRAG_TYPE, dragKey(item))
      event.dataTransfer.effectAllowed = 'copy'
    }
  }
}

/** Leave at least one slot per group, including the group's own overflow button. */
function slots(capacity: number, triggers: number, nodes: number) {
  const edit = capacity >= 8 ? 3 : 1
  const available = capacity - edit
  const preferred = available >= 5 ? Math.max(3, Math.ceil(available / 3)) : Math.ceil(available / 3)
  const left = Math.min(triggers, Math.max(available - nodes, preferred))
  return [left, Math.min(nodes, available - left), edit]
}

function useDockSize() {
  const space = useRef<HTMLDivElement>(null)
  const [capacity, setCapacity] = useState(Infinity)
  useLayoutEffect(() => {
    const element = space.current
    if (!element || typeof ResizeObserver === 'undefined') {
      return
    }
    const observer = new ResizeObserver(([entry]) => {
      const unit = element.querySelector<HTMLElement>('.workflows-dock-group button')?.getBoundingClientRect().width
      // Reserve padding, borders and the two rules, independent of the number of tools.
      if (unit) {
        setCapacity(Math.max(3, Math.floor((entry.contentRect.width - 40) / unit)))
      }
    })
    observer.observe(element)
    return () => observer.disconnect()
  }, [])
  return { space, capacity }
}

interface ToolGroupProps {
  name: string
  tools: (CanvasIconProps & { idKey?: string })[]
  limit: number
}

/** Use a disclosure so overflow actions keep native focus, keyboard and drag behaviour. */
function ToolGroup({ name, tools, limit }: ToolGroupProps) {
  const { Button } = useWorkflowHost()
  const [open, setOpen] = useState(false)
  const group = useRef<HTMLDivElement>(null)
  const more = tools.length > limit
  const visible = more ? limit - 1 : tools.length
  const close = () => {
    group.current?.querySelector<HTMLButtonElement>('button[aria-expanded]')?.focus()
    setOpen(false)
  }
  useEffect(() => {
    if (!open) {
      return
    }
    if (!more) {
      setOpen(false)
      return
    }
    const dismiss = (event: PointerEvent) => {
      if (!group.current?.contains(event.target as Node)) {
        setOpen(false)
      }
    }
    document.addEventListener('pointerdown', dismiss)
    return () => document.removeEventListener('pointerdown', dismiss)
  }, [open, more])
  return (
    <div
      aria-label={name}
      className="workflows-dock-group"
      onBlur={event => {
        if (!event.currentTarget.contains(event.relatedTarget)) {
          setOpen(false)
        }
      }}
      onKeyDown={event => {
        if (open && event.key === 'Escape') {
          event.stopPropagation()
          close()
        }
      }}
      ref={group}
      role="group"
    >
      {tools.slice(0, visible).map(({ idKey, ...tool }) => (
        <CanvasIcon
          key={idKey ?? tool.label}
          {...tool}
          onClick={event => {
            setOpen(false)
            tool.onClick?.(event)
          }}
        />
      ))}
      {more && (
        <CanvasIcon
          aria-expanded={open}
          icon="ellipsis"
          label={`More ${name.toLowerCase()}`}
          onClick={() => setOpen(!open)}
        />
      )}
      {open && more && (
        <div className="workflows-dock-more">
          {tools.slice(visible).map(({ idKey, tip, label, icon, flip, onClick, ...button }) => (
            <Button
              key={idKey ?? label}
              {...button}
              aria-label={label}
              onClick={event => {
                close()
                onClick?.(event)
              }}
              onDragEnd={close}
              type="button"
            >
              <Glyph flip={flip} icon={icon} />
              <span>{tip ?? label}</span>
            </Button>
          ))}
        </div>
      )}
    </div>
  )
}

export function CanvasDock(props: CanvasDockProps) {
  const blocks = useContext(PluginBlocks)
  const { space, capacity } = useDockSize()
  const triggers = [...TRIGGERS, ...blocks.filter(b => b.kind === 'plugin_trigger')]
  const nodes = [...NODES, ...blocks.filter(b => b.kind === 'plugin_action' || b.kind === 'plugin_condition')]
  const [left, center, right] = slots(capacity, triggers.length, nodes.length)
  const { history, format } = props
  const edit = [
    { icon: 'layout', label: 'Format', tip: 'Format workflow', onClick: format },
    {
      icon: 'redo',
      flip: true,
      label: 'Undo',
      tip: 'Undo (Ctrl/Cmd+Z)',
      'aria-keyshortcuts': 'Control+Z Meta+Z',
      disabled: !history.canUndo,
      onClick: history.undo
    },
    {
      icon: 'redo',
      label: 'Redo',
      tip: 'Redo (Ctrl/Cmd+Shift+Z)',
      'aria-keyshortcuts': 'Control+Shift+Z Meta+Shift+Z Control+Y',
      disabled: !history.canRedo,
      onClick: history.redo
    }
  ]
  return (
    <div className="workflows-dock-space" ref={space}>
      <div aria-label="Canvas tools" className="workflows-dock" role="toolbar">
        <ToolGroup limit={left} name="Triggers" tools={triggers.map(item => stepTool(item, props))} />
        <span aria-hidden="true" className="workflows-dock-rule" />
        <ToolGroup limit={center} name="Nodes" tools={nodes.map(item => stepTool(item, props))} />
        <span aria-hidden="true" className="workflows-dock-rule" />
        <ToolGroup limit={right} name="Editor tools" tools={edit} />
      </div>
    </div>
  )
}

interface CanvasNavigationProps {
  zoom: number
  min: number
  max: number
  magnify: (direction: 1 | -1) => void
  fit: () => void
}

/** Keep the current zoom and framing commands visible without obstructing the editor. */
export function CanvasNavigation({ zoom, min, max, magnify, fit }: CanvasNavigationProps) {
  return (
    <div aria-label="Canvas navigation" className="workflows-navigation" role="toolbar">
      <CanvasIcon
        disabled={zoom <= min}
        icon="zoom-out"
        label="Zoom out"
        onClick={() => magnify(-1)}
        tip="Zoom out (−)"
      />
      <output aria-label="Canvas zoom">{Math.round(zoom * 100)}%</output>
      <CanvasIcon disabled={zoom >= max} icon="zoom-in" label="Zoom in" onClick={() => magnify(1)} tip="Zoom in (+)" />
      <CanvasIcon icon="screen-full" label="Fit to view" onClick={fit} tip="Fit to view (0)" />
    </div>
  )
}
