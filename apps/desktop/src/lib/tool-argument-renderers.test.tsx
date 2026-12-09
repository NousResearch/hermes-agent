// @vitest-environment jsdom
import { act, cleanup, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { handleToolArgumentsDeltaEvent } from '@/app/session/hooks/use-message-stream/gateway-event/tools'
import type { GatewayEventContext } from '@/app/session/hooks/use-message-stream/gateway-event/types'
import { registry } from '@/contrib/registry'
import { clearToolArgumentsForSession } from '@/store/tool-arguments'

import { ToolArgumentPreviewSlot } from './tool-argument-preview-slot'
import {
  TOOL_ARGUMENT_RENDERER_AREA,
  type ToolArgumentRendererContribution,
  type ToolArgumentRendererProps
} from './tool-argument-renderers'

const SID = 'tool-argument-preview-session'
const seen: ToolArgumentRendererProps[] = []
let dispose: (() => void) | undefined

const event = (
  seq: number,
  fragment: string,
  offset: number,
  extra: Partial<ToolArgumentRendererProps> = {}
) => ({
  seq,
  type: 'tool.arguments.delta' as const,
  payload: {
    session_id: SID,
    plugin_id: 'genui-reader',
    turn_id: 'turn-preview',
    call_key: 'index:0:call-1',
    call_index: 0,
    call_id: 'call-1',
    tool_name: 'show_blocks',
    fragment,
    offset,
    final: extra.final ?? false,
    aborted: extra.aborted ?? false
  }
})

const dispatch = (gatewayEvent: ReturnType<typeof event>) =>
  handleToolArgumentsDeltaEvent({
    event: gatewayEvent,
    sessionId: SID,
    deps: { upsertToolCall: vi.fn() }
  } as unknown as GatewayEventContext)

function register(tools: string[]) {
  return registry.register({
    id: 'genui-reader:in-progress',
    area: TOOL_ARGUMENT_RENDERER_AREA,
    source: 'plugin:genui-reader',
    data: {
      tools,
      render: props => {
        seen.push(props)

        return <div data-testid="argument-preview">{props.argumentsText}</div>
      }
    } satisfies ToolArgumentRendererContribution
  })
}

describe('in-progress tool argument renderer', () => {
  beforeEach(() => {
    seen.length = 0
    clearToolArgumentsForSession(SID)
  })

  afterEach(() => {
    dispose?.()
    dispose = undefined
    cleanup()
  })

  it('renders only the plugin contribution whose tool owns the argument stream', () => {
    const ownerDispose = register(['show_blocks'])
    const foreignRender = vi.fn(() => <div data-testid="foreign-preview">unrelated</div>)
    const foreignDispose = registry.register({
      id: 'unrelated:in-progress',
      area: TOOL_ARGUMENT_RENDERER_AREA,
      source: 'plugin:unrelated',
      data: { tools: ['show_blocks'], render: foreignRender } satisfies ToolArgumentRendererContribution
    })
    dispose = () => {
      ownerDispose()
      foreignDispose()
    }
    render(<ToolArgumentPreviewSlot sessionId={SID} />)

    act(() => {
      dispatch(event(1, '{"blocks":[]}', 0))
    })

    expect(screen.getByTestId('argument-preview').textContent).toBe('{"blocks":[]}')
    expect(screen.queryByTestId('foreign-preview')).toBeNull()
    expect(foreignRender).not.toHaveBeenCalled()
  })

  it('renders incremental arguments and reports call identity, final and running state', () => {
    dispose = register(['show_blocks'])
    render(<ToolArgumentPreviewSlot sessionId={SID} />)

    expect(screen.queryByTestId('argument-preview')).toBeNull()

    act(() => {
      dispatch(event(1, '{"blocks":[', 0))
    })
    expect(screen.getByTestId('argument-preview').textContent).toBe('{"blocks":[')
    expect(seen.at(-1)).toMatchObject({
      aborted: false,
      argumentsText: '{"blocks":[',
      callId: 'call-1',
      callIndex: 0,
      callKey: 'index:0:call-1',
      final: false,
      offset: 11,
      running: true,
      sessionId: SID,
      toolName: 'show_blocks',
      turnId: 'turn-preview'
    })

    act(() => {
      dispatch(event(2, ']}', 11, { final: true }))
    })
    expect(screen.getByTestId('argument-preview').textContent).toBe('{"blocks":[]}')
    expect(seen.at(-1)).toMatchObject({ final: true, running: false, offset: 13 })
  })

  it('renders only the named tool patterns claimed by a plugin', () => {
    dispose = register(['different_tool'])
    render(<ToolArgumentPreviewSlot sessionId={SID} />)

    act(() => {
      dispatch(event(1, '{', 0))
    })

    expect(screen.queryByTestId('argument-preview')).toBeNull()
    expect(seen).toHaveLength(0)
  })

  it('sits above the composer instead of behind it', () => {
    dispose = register(['show_blocks'])
    const { container } = render(<ToolArgumentPreviewSlot sessionId={SID} />)

    act(() => {
      dispatch(event(1, '{', 0))
    })

    // The composer floats over the bottom of the thread; its measured height is the clearance.
    expect(container.querySelector('[data-slot="tool-argument-preview"]')?.className).toContain(
      'bottom-[var(--composer-measured-height'
    )
  })

  it('can render the same contribution as normal-width transcript content', () => {
    dispose = register(['show_blocks'])
    const { container } = render(<ToolArgumentPreviewSlot inline sessionId={SID} />)

    act(() => {
      dispatch(event(1, '{', 0))
    })

    const slot = container.querySelector('[data-slot="tool-argument-preview"]')
    expect(slot?.className).toContain('w-full')
    expect(slot?.className).not.toContain('absolute')
    expect(slot?.querySelector('[data-testid="argument-preview"]')).not.toBeNull()
  })
})
