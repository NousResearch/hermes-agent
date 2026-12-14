// Changed-test heuristics for the Review pane. A green run says the tests that
// still exist pass; it says nothing about assertions that were deleted, tests
// that were skipped, or expectations that were rewritten to match new output.
// These markers are conservative on purpose: every flag is a "look at this
// hunk" hint, never a verdict, and a rename that only swaps identifiers (a
// fixture rename) stays quiet.

/** What one changed test file did that a reviewer should look at. */
export type TestSignalKind = 'assertionChanged' | 'assertionRemoved' | 'fileDeleted' | 'skipAdded' | 'testRemoved'

export interface TestSignal {
  kind: TestSignalKind
  count: number
}

const TEST_DIRS = new Set(['__tests__', 'spec', 'specs', 'test', 'tests'])

const TEST_FILE_NAMES = [
  /^test_.+\.py$/,
  /_test\.(go|py)$/,
  /^conftest\.py$/,
  /\.(spec|test)\.[cm]?[jt]sx?$/,
  /Tests?\.(cs|java|kt|swift)$/,
  /_spec\.rb$/,
  /_test\.rs$/
]

/** Conventional test locations across the common ecosystems (pytest, Jest/Vitest, Go, JUnit, RSpec, XCTest). */
export function isTestPath(path: string): boolean {
  const segments = path.split(/[\\/]/).filter(Boolean)
  const name = segments.pop() ?? ''

  return segments.some(segment => TEST_DIRS.has(segment)) || TEST_FILE_NAMES.some(pattern => pattern.test(name))
}

// A line that checks something. Comment lines never count: commenting an
// assertion out reads as removing it, which is what it is.
const ASSERTION =
  /(^|[^\w.])(assert\w*\b|expect\s*\(|XCTAssert\w*|pytest\.raises|self\.assert\w+|t\.(Errorf?|Fatalf?)\s*\(|require\.\w+\s*\(|\.should\b|\.to(Be|Equal|Match|Throw)\w*\s*\()/

// Markers that stop a test from running, or focus a run so the rest stop.
const SKIP_MARKER =
  /@pytest\.mark\.(skip|skipif|xfail)\b|\bpytest\.(skip|xfail)\s*\(|@unittest\.skip|\b(it|test|describe|context)\.(skip|todo|only)\s*\(|\b(xit|xtest|xdescribe|fit|fdescribe)\s*\(|@Disabled\b|@Ignore\b|\bt\.Skip(Now|f)?\s*\(|#\[ignore\]/

const TEST_DECLARATION = /^\s*((async\s+)?def\s+test\w*\s*\(|(it|test)\s*\(|func\s+Test\w*\s*\(|@Test\b)/

const COMMENT = /^\s*(#|\/\/|\/\*|\*)/

const IDENT = /^[A-Za-z_$][\w$]*$/

const tokens = (line: string): string[] => line.trim().match(/[A-Za-z_$][\w$]*|\d+(?:\.\d+)?|\S/g) ?? []

/** Two lines that differ only by identifiers in the same positions: a rename, not a changed expectation. */
function sameShape(a: string, b: string): boolean {
  const left = tokens(a)
  const right = tokens(b)

  return left.length === right.length && left.every((token, i) => token === right[i] || (IDENT.test(token) && IDENT.test(right[i])))
}

interface Hunk {
  added: string[]
  removed: string[]
}

function parseHunks(diff: string): Hunk[] {
  const hunks: Hunk[] = []
  let current: Hunk | null = null

  for (const line of diff.split('\n')) {
    if (line.startsWith('@@')) {
      current = { added: [], removed: [] }
      hunks.push(current)
    } else if (current && line.startsWith('+') && !line.startsWith('+++')) {
      current.added.push(line.slice(1))
    } else if (current && line.startsWith('-') && !line.startsWith('---')) {
      current.removed.push(line.slice(1))
    }
  }

  return hunks
}

const matching = (lines: string[], pattern: RegExp) => lines.filter(line => !COMMENT.test(line) && pattern.test(line))

/** Removed assertions in one hunk, split into ones with no counterpart and ones rewritten to a different expectation. */
function assertionDelta(hunk: Hunk): { changed: number; removed: number } {
  const removed = matching(hunk.removed, ASSERTION)
  const added = matching(hunk.added, ASSERTION)

  // An identical or rename-only counterpart keeps the check: drop both sides.
  const unmatched = removed.filter(line => {
    const index = added.findIndex(candidate => sameShape(line, candidate))

    if (index === -1) {
      return true
    }

    added.splice(index, 1)

    return false
  })

  const changed = Math.min(unmatched.length, added.length)

  return { changed, removed: unmatched.length - changed }
}

/** Heuristic flags for one changed test file. `status` is the git status letter; `diff` its unified diff. */
export function classifyTestChange(status: string, diff: string): TestSignal[] {
  if (status === 'D') {
    return [{ count: 1, kind: 'fileDeleted' }]
  }

  const totals: Record<TestSignalKind, number> = {
    assertionChanged: 0,
    assertionRemoved: 0,
    fileDeleted: 0,
    skipAdded: 0,
    testRemoved: 0
  }

  const hunks = parseHunks(diff)

  for (const hunk of hunks) {
    const { changed, removed } = assertionDelta(hunk)

    totals.assertionChanged += changed
    totals.assertionRemoved += removed
    totals.skipAdded += Math.max(0, matching(hunk.added, SKIP_MARKER).length - matching(hunk.removed, SKIP_MARKER).length)
  }

  // Test declarations move between hunks when a file is reorganized, so they net out file-wide.
  const removedTests = hunks.reduce((sum, hunk) => sum + matching(hunk.removed, TEST_DECLARATION).length, 0)
  const addedTests = hunks.reduce((sum, hunk) => sum + matching(hunk.added, TEST_DECLARATION).length, 0)

  totals.testRemoved = Math.max(0, removedTests - addedTests)

  return (Object.keys(totals) as TestSignalKind[])
    .filter(kind => totals[kind] > 0)
    .map(kind => ({ count: totals[kind], kind }))
}
