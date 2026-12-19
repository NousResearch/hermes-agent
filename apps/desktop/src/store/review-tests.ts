import { atom, computed, onMount } from 'nanostores'

import type { HermesReviewFile } from '@/global'
import { desktopGit } from '@/lib/desktop-git'
import { classifyTestChange, isTestPath, type TestSignal } from '@/lib/review-test-signals'

import { $reviewFiles, reviewReadParams, reviewRepoCwd } from './review'

// Changed-test flags for the Review pane. Only test files are read, through the
// same per-file diff the pane already shows, and only while something renders
// them. The flags are heuristics a reviewer checks by opening the raw diff; a
// failed check comes from running tests, never from here.

/** A changed test file plus whatever the heuristics flagged in it (empty = nothing to look at). */
export interface ReviewTestChange {
  file: HermesReviewFile
  signals: TestSignal[]
}

// A scan reads one diff per test file; past this many the rest stay unscanned
// and the summary says so instead of implying they are clean.
export const MAX_SCANNED_TEST_FILES = 40

/** Narrow the Review tree to test files (presentation-only, per window). */
export const $reviewTestsOnly = atom(false)

export function toggleReviewTestsOnly(): void {
  $reviewTestsOnly.set(!$reviewTestsOnly.get())
}

/** Test-file paths in the current list → their flags. A path absent from the map was not scanned. */
export const $reviewTestSignals = atom<Record<string, TestSignal[]>>({})

export const $reviewTestFiles = computed($reviewFiles, files => files.filter(file => isTestPath(file.path)))

export const $reviewTestChanges = computed([$reviewTestFiles, $reviewTestSignals], (files, signals) =>
  files.map<ReviewTestChange>(file => ({ file, signals: signals[file.path] ?? [] }))
)

let scanSeq = 0

async function scanTestFiles(files: readonly HermesReviewFile[]): Promise<void> {
  const seq = (scanSeq += 1)
  const cwd = reviewRepoCwd()
  const review = desktopGit()?.review
  const owns = () => seq === scanSeq && reviewRepoCwd() === cwd

  if (!cwd || !review || files.length === 0) {
    $reviewTestSignals.set({})

    return
  }

  const { scope, baseRef } = reviewReadParams()

  const entries = await Promise.all(
    files.slice(0, MAX_SCANNED_TEST_FILES).map(async file => {
      // A deleted file has no lines worth reading: the deletion is the signal.
      if (file.status === 'D') {
        return [file.path, classifyTestChange('D', '')] as const
      }

      try {
        const diff = await review.diff(cwd, file.path, scope, baseRef, file.staged)

        return [file.path, classifyTestChange(file.status, diff || '')] as const
      } catch {
        return null
      }
    })
  )

  if (owns()) {
    $reviewTestSignals.set(Object.fromEntries(entries.filter(entry => entry !== null)))
  }
}

// Rescan whenever the list changes, but only while a consumer is mounted.
onMount($reviewTestSignals, () =>
  $reviewTestFiles.subscribe(files => {
    void scanTestFiles(files)
  })
)
