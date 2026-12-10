import { useStore } from '@nanostores/react'
import { type FC, useMemo } from 'react'

import { ErrorBoundary } from '@/components/error-boundary'
import { type Contribution, useContributions } from '@/contrib'
import {
  TOOL_ARGUMENT_RENDERER_AREA,
  toolArgumentPatternMatches,
  type ToolArgumentRendererContribution,
  type ToolArgumentRendererProps
} from '@/lib/tool-argument-renderers'
import { toolArgumentsForSession, type ToolArgumentStreamCall } from '@/store/tool-arguments'

/**
 * The single per-thread slot for plugin-owned previews of opted-in tool arguments.
 * It is outside individual message rows so one streamed fragment never wakes every
 * transcript message.
 */
export const ToolArgumentPreviewSlot: FC<{ inline?: boolean; sessionId: null | string }> = ({ inline = false, sessionId }) => {
  const claims = useContributions(TOOL_ARGUMENT_RENDERER_AREA)
  const calls = useStore(toolArgumentsForSession(sessionId ?? ''))

  if (!sessionId || claims.length === 0) {
    return null
  }

  const previews = Object.values(calls).flatMap(call => {
    const contribution = claims.find(
      claim => claim.source === `plugin:${call.pluginId}` && claimMatches(claim, call.toolName)
    )

    return contribution ? [{ call, contribution }] : []
  })

  if (previews.length === 0) {
    return null
  }

  return (
    <div
      className={inline
        ? 'flex w-full min-w-0 max-w-full flex-col gap-2'
        : 'pointer-events-none absolute inset-x-0 bottom-[var(--composer-measured-height,0px)] z-10 flex max-h-[40vh] justify-center overflow-hidden px-2 pb-2'}
      data-slot="tool-argument-preview"
    >
      <div className={inline ? 'w-full min-w-0 max-w-full' : 'pointer-events-auto max-h-[40vh] max-w-full overflow-auto'}>
        {previews.map(({ call, contribution }) => (
          <ErrorBoundary fallback={() => null} key={call.callKey} label={`contrib:${contribution.id}`}>
            <ToolArgumentRendererLeaf
              call={call}
              contribution={contribution}
              sessionId={sessionId}
            />
          </ErrorBoundary>
        ))}
      </div>
    </div>
  )
}

const ToolArgumentRendererLeaf: FC<{
  call: ToolArgumentStreamCall
  contribution: Contribution
  sessionId: string
}> = ({ call, contribution, sessionId }) => {
  const render = (contribution.data as ToolArgumentRendererContribution).render

  const props: ToolArgumentRendererProps = {
    aborted: call.aborted,
    argumentsText: call.argumentsText,
    callId: call.callId,
    callIndex: call.callIndex,
    callKey: call.callKey,
    final: call.final,
    offset: call.offset,
    running: call.running,
    sessionId,
    toolName: call.toolName,
    turnId: call.turnId
  }

  // Keep the plugin component type stable between fragments so its local state survives.
  const Leaf = useMemo(
    () =>
      function ToolArgumentRendererHost({ value }: { value: ToolArgumentRendererProps }) {
        return <>{render(value)}</>
      },
    [render]
  )

  return <Leaf value={props} />
}

function claimMatches(claim: Contribution, toolName: string): boolean {
  const tools = (claim.data as Partial<ToolArgumentRendererContribution> | undefined)?.tools

  return (
    Array.isArray(tools) &&
    typeof (claim.data as Partial<ToolArgumentRendererContribution> | undefined)?.render === 'function' &&
    tools.some(pattern => typeof pattern === 'string' && toolArgumentPatternMatches(pattern, toolName))
  )
}
