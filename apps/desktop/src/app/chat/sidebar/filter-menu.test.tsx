import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

import { I18nProvider, resolveTranslations, useI18n } from '@/i18n'
import type { I18nContextValue } from '@/i18n'
import { setInterfaceMode } from '@/store/interface-mode'
import {
  $sidebarListGroupIds,
  $sidebarOrdering,
  $sidebarStatusFilter,
  resetSidebarView,
  setSidebarGrouping,
  setSidebarOrdering,
  toggleSidebarProjectFilter
} from '@/store/layout'
import { $projectTree } from '@/store/project-tree'

import { SidebarFilterMenu } from './filter-menu'

let i18n: I18nContextValue

function Menu() {
  i18n = useI18n()

  return <SidebarFilterMenu />
}

afterEach(() => {
  cleanup()
  $projectTree.set([])
  resetSidebarView()
})

it('translates the live filter menu while preserving selected values and the current grouping order', async () => {
  setInterfaceMode('advanced')
  setSidebarGrouping('date')
  setSidebarOrdering('manual')
  $sidebarListGroupIds.set(['today'])
  render(
    <I18nProvider configClient={null} initialLocale="zh">
      <Menu />
    </I18nProvider>
  )
  const zh = resolveTranslations('zh').sidebar.filter
  fireEvent.keyDown(screen.getByRole('button', { name: zh.filters }), { key: 'Enter' })
  const group = screen.getByRole('menuitem', { name: new RegExp(zh.grouping) })
  fireEvent.keyDown(group, { key: 'ArrowRight' })
  expect(screen.getByRole('menuitemradio', { name: zh.updated }).getAttribute('aria-checked')).toBe('true')
  fireEvent.keyDown(screen.getByRole('menuitemradio', { name: zh.updated }), { key: 'Escape' })
  fireEvent.keyDown(screen.getByRole('button', { name: zh.filters }), { key: 'Enter' })
  fireEvent.keyDown(screen.getByRole('menuitem', { name: zh.status }), { key: 'ArrowRight' })
  fireEvent.click(screen.getByRole('menuitemcheckbox', { name: zh.needsInput }))
  expect($sidebarStatusFilter.get()).toContain('needs-input')
  await act(() => i18n.setLocale('ja'))
  const ja = resolveTranslations('ja').sidebar.filter
  expect(screen.getByText(resolveTranslations('ja').sidebar.profileRail)).toBeTruthy()
  expect(screen.getByText(resolveTranslations('ja').sidebar.markAllRead)).toBeTruthy()
  expect(screen.queryByText(resolveTranslations('en').sidebar.profileRail)).toBeNull()
  expect(screen.queryByText(resolveTranslations('en').sidebar.markAllRead)).toBeNull()
  fireEvent.keyDown(screen.getByRole('menuitem', { name: ja.status }), { key: 'ArrowRight' })
  expect(screen.getByRole('menuitemcheckbox', { name: ja.needsInput }).getAttribute('aria-checked')).toBe('true')
  expect(screen.queryByRole('menuitemcheckbox', { name: zh.needsInput })).toBeNull()
  expect($sidebarOrdering.get()).toBe('manual')
})

it("leaves an archived project's folder out of the project filter, unless it is the filter in use", async () => {
  const node = (id: string, inArchivedProject = false) => ({
    id,
    inArchivedProject,
    label: id,
    path: `/work/${id}`,
    repos: [],
    sessionCount: 1
  })
  $projectTree.set([node('docs'), node('shop'), node('retired', true)])
  render(<SidebarFilterMenu />)
  const { filters, project } = resolveTranslations('en').sidebar.filter
  fireEvent.keyDown(screen.getByRole('button', { name: filters }), { key: 'Enter' })
  fireEvent.keyDown(screen.getByRole('menuitem', { name: project }), { key: 'ArrowRight' })
  expect(screen.getByRole('menuitemcheckbox', { name: 'shop' })).toBeTruthy()
  expect(screen.queryByRole('menuitemcheckbox', { name: 'retired' })).toBeNull()

  act(() => toggleSidebarProjectFilter('retired'))
  expect(screen.getByRole('menuitemcheckbox', { name: 'retired' }).getAttribute('aria-checked')).toBe('true')
})
