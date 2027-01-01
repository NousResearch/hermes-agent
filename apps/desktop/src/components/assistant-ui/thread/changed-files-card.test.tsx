import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

import { $fileHistoryTarget } from '@/store/file-history'
import { $reviewOpen } from '@/store/review'

import { ChangedFilesCard } from './changed-files-card'

const edit = (path: string, device?: string) => ({
  args: { device, path },
  result: { inline_diff: `--- a/${path}\n+++ b/${path}\n@@ -1 +1 @@\n-old\n+new\n`, resolved_path: path },
  toolName: 'patch',
  type: 'tool-call'
})

afterEach(() => {
  cleanup()
  $fileHistoryTarget.set(null)
  $reviewOpen.set(false)
})

it("opens a file's version history from its row, and the row itself still opens the diff", () => {
  render(<ChangedFilesCard parts={[edit('/work/a.txt')]} />)

  fireEvent.click(screen.getByTestId('changed-file-history'))
  expect($fileHistoryTarget.get()?.path).toBe('/work/a.txt')
  expect($reviewOpen.get()).toBe(false)

  $fileHistoryTarget.set(null)
  fireEvent.click(screen.getByText('a.txt'))
  expect($reviewOpen.get()).toBe(true)
  expect($fileHistoryTarget.get()).toBeNull()
})

it("offers no history for a file edited on another machine: the same path on the chat's own is a different file", () => {
  render(<ChangedFilesCard parts={[edit('/work/a.txt', 'user')]} />)

  expect(screen.getByText('a.txt')).toBeTruthy()
  expect(screen.queryByTestId('changed-file-history')).toBeNull()
  expect(screen.queryByTestId('changed-file-preview')).toBeNull()
})
