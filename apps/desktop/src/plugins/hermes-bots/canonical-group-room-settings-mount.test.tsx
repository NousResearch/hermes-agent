import { useStore } from '@nanostores/react'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import type { ComponentProps, ReactNode } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

const { request, toggleOverviewPane } = vi.hoisted(() => ({ request: vi.fn(), toggleOverviewPane: vi.fn() }))
vi.mock('@hermes/plugin-sdk', async () => {
  const { pluginSdkMock, createGroupGateway } = await import('./group-test-utils')
  const gateway = createGroupGateway()
  const { en } = await import('@/i18n/en')
  const { CANONICAL_GROUP_LOCALES } = await import('./canonical-group-locales')
  const { ConfirmDialog } = await import('@/components/ui/confirm-dialog')

  return { ...await pluginSdkMock(gateway.host), atom, useValue: useStore, ConfirmDialog,
    Dialog: ({ children, open }: { children: ReactNode; open: boolean }) => (open ? <div role="dialog">{children}</div> : null),
    DialogContent: ({ children }: { children: ReactNode }) => <div>{children}</div>,
    DialogFooter: ({ children }: { children: ReactNode }) => <div>{children}</div>,
    DialogHeader: ({ children }: { children: ReactNode }) => <div>{children}</div>,
    DialogTitle: ({ children }: { children: ReactNode }) => <h2>{children}</h2>,
    useI18n: () => ({ t: en }),
    usePluginI18n: () => (key: string) => CANONICAL_GROUP_LOCALES.en[key.replace('canonical.', '') as keyof typeof CANONICAL_GROUP_LOCALES.en] ?? key,
    Button: (p: ComponentProps<'button'>) => <button {...p} />,
    Input: (p: ComponentProps<'input'>) => <input {...p} />,
    RowButton: (p: ComponentProps<'button'>) => <button type="button" {...p} />,
    host: { ...gateway.host, requestProfile: request, toggleOverviewPane } }
})

import { $groupOverviews } from './canonical-group-overview-store'
import { CanonicalGroupWorkspace } from './canonical-group-workspace'

const originalDesktop = window.hermesDesktop
beforeEach(() => { Object.defineProperty(window, 'hermesDesktop', { configurable: true, writable: true, value: undefined }) })
afterEach(() => { cleanup(); request.mockReset(); toggleOverviewPane.mockReset(); $groupOverviews.set({}); localStorage.clear(); window.hermesDesktop = originalDesktop })

it('publishes room purpose and settings trigger to Overview without mounting a bespoke details aside', async () => {
  const binding = { connectionId: 'local', profile: 'team', roomId: 'with-purpose' }
  const members = [{ member_id: 'ops', profile: 'ops', handle: 'ops', display_name: 'Ops' }]

  request.mockImplementation(async (_route, method) => method === 'groups.state'
    ? { room: { name: 'Release room', members }, context: { purpose: 'Ship the release', notes: '' }, driver_status: {} }
    : method === 'groups.log' ? { events: [] } : {})
  render(<CanonicalGroupWorkspace binding={binding} />)

  const entry = await waitFor(() => {
    const published = Object.values($groupOverviews.get())[0]
    expect(published?.context?.purpose).toBe('Ship the release')

    return published!
  })

  fireEvent.click(await screen.findByRole('button', { name: 'Group details' }))
  expect(toggleOverviewPane).toHaveBeenCalledOnce()
  expect(screen.queryByRole('complementary', { name: 'Group details' })).toBeNull()

  act(() => entry.onOpenSettings?.())
  expect(await screen.findByRole('dialog')).toBeTruthy()
  expect((screen.getByDisplayValue('Ship the release') as HTMLInputElement).value).toBe('Ship the release')
})
