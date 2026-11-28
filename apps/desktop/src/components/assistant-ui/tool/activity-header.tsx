import { createElement, useMemo } from 'react'

import { ErrorBoundary } from '@/components/error-boundary'
import { useContributions } from '@/contrib/react/use-contributions'
import type { Contribution } from '@/contrib/types'
import {
  TOOL_ACTIVITY_HEADER_API_VERSION,
  TOOL_ACTIVITY_HEADER_AREA,
  type ToolActivityHeaderContext,
  type ToolActivityHeaderContribution
} from '@/lib/tool-activity-header'

import type { ToolPart, ToolView } from './fallback-model/types'

interface HeaderProps {
  context: ToolActivityHeaderContext
}

function HeaderContent({ context, contribution }: HeaderProps & { contribution: Contribution }) {
  // Read untyped disk-plugin payloads INSIDE the boundary, including accessors.
  const data = contribution.data as ToolActivityHeaderContribution | undefined

  if (data?.apiVersion !== TOOL_ACTIVITY_HEADER_API_VERSION || typeof data.render !== 'function') {
    return null
  }

  // Give the callback its own React identity/hooks, with immutable props in production too.
  const element = createElement(data.render, context)
  Object.freeze(element.props)

  return element
}

function HeaderEntry({ context, contribution }: HeaderProps & { contribution: Contribution }) {
  // Reuse the host boundary. Its identity follows the registration, not the
  // changing context: state survives updates, and replacement retries failures.
  const Guarded = useMemo(
    () =>
      function GuardedHeader(props: HeaderProps) {
        return (
          <ErrorBoundary fallback={() => null} label={`contrib:${contribution.id}`}>
            <HeaderContent {...props} contribution={contribution} />
          </ErrorBoundary>
        )
      },
    [contribution]
  )

  return <Guarded context={context} />
}

interface ToolActivityHeaderProps {
  /** Specialized cards keep their own chrome; only ordinary rows are decorated. */
  card: boolean
  expanded: boolean
  hasDetails: boolean
  part: ToolPart
  view: Pick<ToolView, 'status' | 'terminalExitCode'>
}

/** Additive only: no wrapper DOM or native-row changes when no plugin contributes. */
export function ToolActivityHeader({ card, expanded, hasDetails, part, view }: ToolActivityHeaderProps) {
  const entries = useContributions(TOOL_ACTIVITY_HEADER_AREA)

  if (card || entries.length === 0) {
    return null
  }

  const context: ToolActivityHeaderContext = {
    toolName: part.toolName,
    innerToolName: part.innerToolName,
    status: view.status,
    hasResult: part.result !== undefined,
    interrupted: part.interrupted,
    startedAt: part.timestamp,
    completedAt: part.completedAt,
    exitCode: view.terminalExitCode,
    hasDetails,
    expanded
  }

  return (
    <>
      {entries.map(contribution => (
        <HeaderEntry context={context} contribution={contribution} key={contribution.id} />
      ))}
    </>
  )
}
