// @vitest-environment jsdom
import { beforeEach, expect, it, vi } from 'vitest'

const NEWCOMER = JSON.stringify({ renameSplash: 'not_applicable' })

/** A fresh app start: the stores are built again from what the ledger persisted. */
async function launch() {
  vi.resetModules()

  return import('./starter-ideas')
}

beforeEach(() => {
  window.localStorage.clear()
  window.localStorage.setItem('hermes.desktop.guidance.v1', NEWCOMER)
})

it('shows no example until asked for, at most three, and never brings back a dismissed one', async () => {
  let ideas = await launch()

  // The default landing is the HADESK-65 one: nothing shows, the tray only offers.
  expect(ideas.$exampleTasks.get()).toEqual([])
  expect(ideas.$exampleTasksOffered.get()).toBe(true)

  ideas.showExampleTasks()
  expect(ideas.$exampleTasks.get()).toEqual(['summarize_file', 'plan_checklist', 'compare_options'])
  expect(ideas.$exampleTasksOffered.get()).toBe(false)

  ideas.dismissExampleTask('plan_checklist')
  ideas.dismissExampleTask('plan_checklist')
  expect(ideas.$exampleTasks.get()).toEqual(['summarize_file', 'compare_options'])

  // Relaunch: the dismissal and the request both survive, and nothing takes the empty place.
  ideas = await launch()
  expect(ideas.$exampleTasks.get()).toEqual(['summarize_file', 'compare_options'])

  // Hide, then ask again from the tray: still only the two that were never dismissed.
  ideas.hideExampleTasks()
  expect(ideas.$exampleTasks.get()).toEqual([])
  expect(ideas.$exampleTasksOffered.get()).toBe(true)
  ideas.showExampleTasks()
  ideas = await launch()
  expect(ideas.$exampleTasks.get()).toEqual(['summarize_file', 'compare_options'])

  ideas.dismissExampleTask('summarize_file')
  ideas.dismissExampleTask('compare_options')
  expect(ideas.$exampleTasks.get()).toEqual([])
  ideas.hideExampleTasks()
  // Every one dismissed: the tray stops offering them.
  expect(ideas.$exampleTasksOffered.get()).toBe(false)
})

it('is never offered to someone who used Hermes before', async () => {
  window.localStorage.setItem('hermes.desktop.guidance.v1', JSON.stringify({ renameSplash: 'seen' }))
  const ideas = await launch()

  expect(ideas.$exampleTasksOffered.get()).toBe(false)
  ideas.showExampleTasks()
  expect(ideas.$exampleTasks.get()).toEqual([])
})
