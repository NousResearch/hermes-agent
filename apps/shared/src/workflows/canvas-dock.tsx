import type { ComponentProps } from 'react'

import { useWorkflowHost } from './host'

import type { HistoryCommands } from './draft-history'
import { KIND_LABEL, type StepKind } from './model'
import { type PluginBlock, PluginPicker } from './plugin-blocks'

export const STEP_DRAG_TYPE = 'application/x-hermes-workflow-step'
const STEP_TYPES = ['schedule', 'webhook', 'script', 'if', 'switch', 'agent', 'approval', 'wait', 'loop'] as const satisfies readonly StepKind[]
export type AddableStep = typeof STEP_TYPES[number]

const STEP_ICON: Record<AddableStep, string> = {
  schedule: 'calendar', webhook: 'broadcast', script: 'code', if: 'git-branch', switch: 'type-hierarchy-sub', agent: 'hubot', approval: 'pass', wait: 'watch', loop: 'sync'
}

/** Decode a step from a drag that began in the workflow dock. */
export function draggedStep(data: DataTransfer): AddableStep | undefined {
  return STEP_TYPES.find(kind => kind === data.getData(STEP_DRAG_TYPE))
}

interface CanvasIconProps extends ComponentProps<'button'> {
  icon: string
  label: string
  tip?: string
  flip?: boolean
}

/** Use the app tooltip while keeping the native button's focus, drag, and accessible name. */
function CanvasIcon({ icon, label, tip = label, flip, ...button }: CanvasIconProps) {
  const { Button, Icon, Tip } = useWorkflowHost()
  return <Tip label={tip}>
    <Button {...button} type="button" aria-label={label} icon>
      <Icon name={icon} size="1.05rem" className={flip ? 'workflows-flip-icon' : undefined} />
    </Button>
  </Tip>
}

interface CanvasDockProps {
  add: (kind: AddableStep | PluginBlock) => void
  format: () => void
  full: boolean
  history: HistoryCommands
}

/** Offer step creation by click, keyboard, or drag, followed by graph-editing actions. */
export function CanvasDock({ add, format, full, history }: CanvasDockProps) {
  return <div className="workflows-dock" role="toolbar" aria-label="Canvas tools">
    {STEP_TYPES.map(kind => <CanvasIcon key={kind} icon={STEP_ICON[kind]} label={`Add ${KIND_LABEL[kind]} step`}
      tip={KIND_LABEL[kind]} disabled={full} draggable={!full} onClick={() => add(kind)}
      onDragStart={event => {
        event.dataTransfer.setData(STEP_DRAG_TYPE, kind)
        event.dataTransfer.effectAllowed = 'copy'
      }} />)}
    <PluginPicker add={add} disabled={full} />
    <span className="workflows-dock-rule" aria-hidden="true" />
    <CanvasIcon icon="layout" label="Format" tip="Format workflow" onClick={format} />
    <CanvasIcon icon="redo" flip label="Undo" tip="Undo (Ctrl/Cmd+Z)" aria-keyshortcuts="Control+Z Meta+Z"
      disabled={!history.canUndo} onClick={history.undo} />
    <CanvasIcon icon="redo" label="Redo" tip="Redo (Ctrl/Cmd+Shift+Z)" aria-keyshortcuts="Control+Shift+Z Meta+Shift+Z Control+Y"
      disabled={!history.canRedo} onClick={history.redo} />
  </div>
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
  return <div className="workflows-navigation" role="toolbar" aria-label="Canvas navigation">
    <CanvasIcon icon="zoom-out" label="Zoom out" tip="Zoom out (−)" disabled={zoom <= min} onClick={() => magnify(-1)} />
    <output aria-label="Canvas zoom">{Math.round(zoom * 100)}%</output>
    <CanvasIcon icon="zoom-in" label="Zoom in" tip="Zoom in (+)" disabled={zoom >= max} onClick={() => magnify(1)} />
    <CanvasIcon icon="screen-full" label="Fit to view" tip="Fit to view (0)" onClick={fit} />
  </div>
}
