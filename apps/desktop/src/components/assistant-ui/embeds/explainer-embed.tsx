'use client'

import { useMemo, useState } from 'react'

import { PreviewAttachment } from '@/components/chat/preview-attachment'
import { WIDGET_SHELL_CLASS } from '@/components/chat/widget-shell'
import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'
import {
  explainerOutline,
  type ExplainerSpec,
  failureIndex,
  isSupportedExplainerRenderer,
  parseExplainer,
  sourceRef,
  traceLastIndex,
  traceStates,
  type TraceStepState
} from '@/lib/code-explainer'
import { cn } from '@/lib/utils'

import type { RichFenceProps } from './types'

const TEXT_CLASS = 'text-[length:var(--conversation-text-font-size)]'
const META_CLASS = 'text-[length:var(--conversation-tool-font-size)]'

const STEP_ICON: Record<TraceStepState, string> = {
  current: 'debug-stackframe',
  done: 'pass',
  failed: 'error',
  pending: 'circle-large-outline',
  skipped: 'circle-slash'
}

const STEP_TONE: Record<TraceStepState, string> = {
  current: 'text-foreground',
  done: 'text-muted-foreground',
  failed: 'text-ds-danger',
  pending: 'text-muted-foreground/70',
  skipped: 'text-muted-foreground/50 line-through'
}

const CONTROL =
  'inline-flex items-center gap-1 rounded-md px-2 py-1 text-muted-foreground transition-colors hover:bg-(--chrome-action-hover) hover:text-foreground disabled:cursor-default disabled:opacity-40 disabled:hover:bg-transparent'

/**
 * ```explainer — inline interactive code explainer (request trace).
 *
 * Every interaction (stepping, the failure-path toggle) is local React state:
 * no iframe, no script from the model, no network call. A renderer name this
 * build does not ship shows the readable outline instead, with a note that
 * nothing was installed.
 */
export default function ExplainerEmbed({ code, streaming }: RichFenceProps) {
  // Mid-stream the JSON is a prefix; the boundary's plain code block is the
  // honest render until the turn settles.
  const spec = streaming ? null : parseExplainer(code)

  if (!spec) {
    throw new Error('explainer: no renderable spec')
  }

  return (
    <span className="my-(--paragraph-gap) block w-full max-w-160" data-slot="aui_explainer">
      <CodeExplainer spec={spec} />
    </span>
  )
}

export function CodeExplainer({ spec, className }: { className?: string; spec: ExplainerSpec }) {
  const { t } = useI18n()
  const copy = t.artifactCard.explainer

  return (
    <span className={cn(WIDGET_SHELL_CLASS, 'not-prose block px-3.5 py-3', className)} data-slot="aui_explainer-card">
      {spec.title && <span className={cn(TEXT_CLASS, 'block font-medium text-foreground')}>{spec.title}</span>}

      {isSupportedExplainerRenderer(spec) && spec.renderer !== 'outline' ? (
        <TraceView spec={spec} />
      ) : (
        <OutlineView spec={spec} unsupported={!isSupportedExplainerRenderer(spec)} />
      )}

      {spec.sources.length > 0 && (
        <span className="mt-3 block" data-slot="aui_explainer-sources">
          <span className={cn(META_CLASS, 'block font-medium text-muted-foreground')}>{copy.sources}</span>
          {spec.sources.map(source => (
            // Wrap attachment actions below the filename in a narrow preview rail.
            <span
              className="mt-1 grid min-w-0 gap-1 [&>div]:flex-wrap [&>div>span:nth-child(2)]:basis-40"
              data-slot="aui_explainer-source"
              key={sourceRef(source)}
            >
              <PreviewAttachment target={source.path} />
              <span className={cn(META_CLASS, 'text-muted-foreground')}>
                {source.label === source.path ? sourceRef(source) : `${source.label} · ${sourceRef(source)}`}
              </span>
            </span>
          ))}
        </span>
      )}
    </span>
  )
}

function Samples({ spec }: { spec: ExplainerSpec }) {
  const { t } = useI18n()
  const copy = t.artifactCard.explainer

  if (spec.samples.length === 0) {
    return null
  }

  return (
    <span className="mt-2 block" data-slot="aui_explainer-samples">
      {spec.samples.map((sample, index) => (
        <span className="mt-1 block" key={`${sample.label}-${index}`}>
          <span className={cn(META_CLASS, 'block text-muted-foreground')}>
            {sample.label ? `${copy.sampleInput} · ${sample.label}` : copy.sampleInput}
          </span>
          <code className="block whitespace-pre-wrap break-words rounded-md bg-muted/55 px-2 py-1 font-mono text-[0.8em]">
            {sample.value}
          </code>
        </span>
      ))}
    </span>
  )
}

function TraceView({ spec }: { spec: ExplainerSpec }) {
  const { t } = useI18n()
  const copy = t.artifactCard.explainer
  const [at, setAt] = useState(0)
  const [failing, setFailing] = useState(false)
  const canFail = failureIndex(spec) !== -1
  const last = traceLastIndex(spec, failing)
  const cursor = Math.min(at, last)
  const states = useMemo(() => traceStates(spec, cursor, failing), [cursor, failing, spec])

  return (
    <>
      <Samples spec={spec} />

      <span className={cn(META_CLASS, 'mt-2 flex flex-wrap items-center gap-1')} data-slot="aui_explainer-controls">
        <button
          aria-label={copy.previous}
          className={CONTROL}
          disabled={cursor === 0}
          onClick={() => setAt(cursor - 1)}
          type="button"
        >
          <Codicon name="arrow-left" size="0.75rem" />
        </button>
        <span className="tabular-nums text-muted-foreground" data-slot="aui_explainer-position">
          {copy.step(cursor + 1, spec.steps.length)}
        </span>
        <button
          aria-label={copy.next}
          className={CONTROL}
          disabled={cursor >= last}
          onClick={() => setAt(cursor + 1)}
          type="button"
        >
          <Codicon name="arrow-right" size="0.75rem" />
        </button>
        <button
          className={CONTROL}
          onClick={() => {
            setAt(0)
            setFailing(false)
          }}
          type="button"
        >
          <Codicon name="debug-restart" size="0.75rem" />
          {copy.restart}
        </button>
        {canFail && (
          <button
            aria-pressed={failing}
            className={cn(CONTROL, failing && 'bg-(--chrome-action-hover) text-ds-danger')}
            onClick={() => setFailing(value => !value)}
            type="button"
          >
            <Codicon name={failing ? 'error' : 'debug-alt'} size="0.75rem" />
            {copy.failurePath}
          </button>
        )}
      </span>

      <ol className="mt-1.5 grid gap-1" data-slot="aui_explainer-steps">
        {spec.steps.map((step, index) => {
          const state = states[index]!
          const showFailure = state === 'failed' && step.failure

          return (
            <li
              className={cn('flex gap-2 rounded-md px-1.5 py-1', state === 'current' && 'bg-muted/55')}
              data-state={state}
              key={`${index}-${step.label}`}
            >
              <Codicon className={cn('mt-0.5 shrink-0', STEP_TONE[state])} name={STEP_ICON[state]} size="0.8rem" />
              <span className="min-w-0">
                <span className={cn(TEXT_CLASS, 'block', STEP_TONE[state])}>
                  {(step.from || step.to) && (
                    <span className="font-mono text-[0.85em] text-muted-foreground">
                      {step.from || '?'} → {step.to || '?'}{' '}
                    </span>
                  )}
                  {step.label}
                </span>
                {state === 'current' && step.detail && (
                  <span className={cn(META_CLASS, 'block text-muted-foreground')}>{step.detail}</span>
                )}
                {showFailure && (
                  <span className={cn(META_CLASS, 'block text-ds-danger')} data-slot="aui_explainer-failure">
                    {copy.onFailure}: {step.failure!.label}
                    {step.failure!.detail ? ` — ${step.failure!.detail}` : ''}
                  </span>
                )}
                {state === 'current' && step.source !== undefined && (
                  <span className={cn(META_CLASS, 'block font-mono text-muted-foreground')}>
                    {sourceRef(spec.sources[step.source]!)}
                  </span>
                )}
              </span>
            </li>
          )
        })}
      </ol>
    </>
  )
}

function OutlineView({ spec, unsupported }: { spec: ExplainerSpec; unsupported: boolean }) {
  const { t } = useI18n()
  const copy = t.artifactCard.explainer

  // Title and source chips are drawn by the card around this; the outline
  // carries the steps, failure branches and labelled sample inputs.
  const outline = explainerOutline(
    { ...spec, title: '' },
    { failure: copy.onFailure, sample: copy.sampleInput, sources: copy.sources },
    false
  )

  return (
    <>
      {unsupported && (
        <span className={cn(META_CLASS, 'mt-1.5 flex gap-1.5 text-muted-foreground')} data-slot="aui_explainer-unsupported">
          <Codicon className="mt-px shrink-0" name="info" size="0.75rem" />
          <span className="min-w-0">{copy.unsupported(spec.renderer)}</span>
        </span>
      )}
      <pre
        className={cn(META_CLASS, 'mt-2 whitespace-pre-wrap break-words font-sans text-foreground/85')}
        data-slot="aui_explainer-outline"
      >
        {outline}
      </pre>
    </>
  )
}
