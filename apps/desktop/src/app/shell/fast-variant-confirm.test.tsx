import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { useModelControls } from '@/app/session/hooks/use-model-controls'
import { DropdownMenu, DropdownMenuContent } from '@/components/ui/dropdown-menu'
import { $confirmRequest, settleConfirm } from '@/store/confirm'
import { $modelPresets, getModelPreset, setModelPreset } from '@/store/model-presets'
import { $visibleModels } from '@/store/model-visibility'
import { $activeSessionId, $currentModel, setCurrentModel, setCurrentProvider } from '@/store/session'

import { deferred } from '../../test/deferred'

import { ModelMenuPanel } from './model-menu-panel'
import { ReasoningMenuPanel } from './reasoning-menu-panel'

const BASE = 'glm-5.3'
const FAST = `${BASE}-fast`
const PROVIDER = 'opencode-go'

let select: ReturnType<typeof useModelControls>['selectModel']
let answerConfirmed: () => Promise<unknown>
let queryClient: QueryClient

// A chat with a large measured context: switching between the two ids asks first.
const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
  if (method !== 'config.set') {
    return {
      providers: [
        {
          capabilities: { [BASE]: { fast: false, reasoning: true }, [FAST]: { fast: false, reasoning: true } },
          models: [BASE, FAST, 'kimi-k3'],
          name: 'OpenCode Go',
          slug: PROVIDER
        }
      ]
    }
  }

  if (String(params?.value).startsWith('kimi-k3')) {
    return {}
  }

  return params?.confirm_expensive_model ? answerConfirmed() : { confirm_message: 'Large chat', confirm_required: true }
})

function Host({ menu, open }: { menu: 'effort' | 'model'; open: boolean }) {
  const requestGateway = request as never
  const { selectModel } = useModelControls({ queryClient, requestGateway })
  select = selectModel
  const Menu = menu === 'model' ? ModelMenuPanel : ReasoningMenuPanel

  return open ? (
    <DropdownMenu open>
      <DropdownMenuContent>
        <Menu onSelectModel={selectModel} requestGateway={requestGateway} />
      </DropdownMenuContent>
    </DropdownMenu>
  ) : null
}

/** Flip Fast in the open menu and wait for the dialog. */
async function flipFast(menu: 'effort' | 'model', from: string) {
  setCurrentModel(from)
  setModelPreset(PROVIDER, BASE, { fast: from === FAST })

  const ui = (open: boolean) => (
    <QueryClientProvider client={queryClient}>
      <Host menu={menu} open={open} />
    </QueryClientProvider>
  )

  const view = render(ui(true))

  if (menu === 'model') {
    const row = await screen.findByRole('menuitem', { name: /GLM/ })

    act(() => row.focus())
    fireEvent.keyDown(row, { key: 'ArrowRight' })
  }

  fireEvent.click(await screen.findByRole('switch', { name: 'Fast' }))
  await waitFor(() => expect($confirmRequest.get()).not.toBeNull())

  return { closeMenu: () => view.rerender(ui(false)) }
}

const settle = () => new Promise(resolve => setTimeout(resolve, 0))

const answer = (accepted: boolean) =>
  act(async () => {
    settleConfirm(accepted)
    await settle()
  })

const remembered = () => getModelPreset(PROVIDER, BASE).fast

beforeEach(() => {
  Element.prototype.scrollIntoView = vi.fn()
  Element.prototype.hasPointerCapture = vi.fn(() => false)
  Element.prototype.releasePointerCapture = vi.fn()
  queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  answerConfirmed = async () => ({})
  $activeSessionId.set('large-chat')
  $modelPresets.set({})
  $visibleModels.set(null)
  setCurrentProvider(PROVIDER)
})

afterEach(() => {
  settleConfirm(false)
  cleanup()
  $activeSessionId.set(null)
  $modelPresets.set({})
  setCurrentModel('')
  setCurrentProvider('')
})

describe.each(['model', 'effort'] as const)('Fast on a `-fast` id that has to be confirmed (%s menu)', menu => {
  it.each([
    { fast: true, from: BASE, to: FAST },
    { fast: false, from: FAST, to: BASE }
  ])('remembers Fast $fast once the switch is accepted', async ({ fast, from, to }) => {
    await flipFast(menu, from)
    expect(remembered()).toBe(!fast)

    await answer(true)

    await waitFor(() => expect(remembered()).toBe(fast))
    expect($currentModel.get()).toBe(to)
  })

  it('remembers it when the menu closed before the answer', async () => {
    const { closeMenu } = await flipFast(menu, BASE)
    closeMenu()

    await answer(true)

    await waitFor(() => expect(remembered()).toBe(true))
  })

  it('remembers nothing when the switch is declined', async () => {
    await flipFast(menu, BASE)

    await answer(false)

    expect(remembered()).toBe(false)
    expect($currentModel.get()).toBe(BASE)
  })

  it('remembers nothing when the accepted switch fails', async () => {
    answerConfirmed = async () => {
      throw new Error('refused')
    }

    await flipFast(menu, BASE)

    await answer(true)

    await waitFor(() => expect($currentModel.get()).toBe(BASE))
    expect(remembered()).toBe(false)
  })

  it('remembers nothing when a newer pick was made while the dialog was open', async () => {
    await flipFast(menu, BASE)
    await act(async () => void (await select({ model: 'kimi-k3', provider: PROVIDER })))

    await answer(true)

    expect(remembered()).toBe(false)
    expect($currentModel.get()).toBe('kimi-k3')
  })

  it('remembers nothing when a newer pick overtakes the accepted switch', async () => {
    const late = deferred<unknown>()
    answerConfirmed = () => late.promise

    await flipFast(menu, BASE)
    await answer(true)
    await act(async () => void (await select({ model: 'kimi-k3', provider: PROVIDER })))
    await act(async () => {
      late.resolve({})
      await settle()
    })

    expect(remembered()).toBe(false)
    expect($currentModel.get()).toBe('kimi-k3')
  })
})

it('an ordinary pick still answers no while its dialog is open', async () => {
  setCurrentModel('kimi-k3')
  render(
    <QueryClientProvider client={queryClient}>
      <Host menu="model" open={false} />
    </QueryClientProvider>
  )

  await act(async () => expect(await select({ model: BASE, provider: PROVIDER })).toBe(false))
  expect($confirmRequest.get()).not.toBeNull()
})
