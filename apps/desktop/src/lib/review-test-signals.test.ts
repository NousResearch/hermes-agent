import { describe, expect, it } from 'vitest'

import { classifyTestChange, isTestPath } from './review-test-signals'

const diff = (...lines: string[]) =>
  ['diff --git a/tests/test_math.py b/tests/test_math.py', '--- a/tests/test_math.py', '+++ b/tests/test_math.py', ...lines].join(
    '\n'
  )

describe('classifyTestChange', () => {
  it('points at an assertion deleted alongside a fix, and stays quiet for a fixture rename', () => {
    // The fix-and-delete case: the second check is gone, nothing replaced it.
    const deleted = diff(
      '@@ -1,6 +1,5 @@',
      ' def test_add(numbers):',
      '     assert add(1, 2) == 3',
      '-    assert add(-1, 1) == 0',
      ' '
    )

    expect(classifyTestChange('M', deleted)).toEqual([{ count: 1, kind: 'assertionRemoved' }])

    // A fixture rename rewrites the assertions' identifiers only: same checks, no flag.
    const renamed = diff(
      '@@ -1,6 +1,6 @@',
      '-def test_add(numbers):',
      '-    assert add(numbers.a, numbers.b) == 3',
      '+def test_add(operands):',
      '+    assert add(operands.a, operands.b) == 3'
    )

    expect(classifyTestChange('M', renamed)).toEqual([])
    expect(classifyTestChange('R', '')).toEqual([])
  })

  it.each([
    ['a rewritten expectation', ['-    assert add(1, 2) == 3', '+    assert add(1, 2) == 4'], 'assertionChanged'],
    ['a commented-out assertion', ['-    assert add(1, 2) == 3', '+    # assert add(1, 2) == 3'], 'assertionRemoved'],
    ['an added skip marker', ['+@pytest.mark.skip(reason="flaky")', ' def test_add():'], 'skipAdded'],
    ['a focused JS test', ['-  it("adds", () => {', '+  it.only("adds", () => {'], 'skipAdded'],
    ['a deleted test function', ['-def test_sub():', '-    pass'], 'testRemoved']
  ])('flags %s', (_name, lines, kind) => {
    expect(classifyTestChange('M', diff('@@ -1 +1 @@', ...lines)).map(signal => signal.kind)).toContain(kind)
  })

  it('treats a deleted test file as one signal without reading a diff', () => {
    expect(classifyTestChange('D', '')).toEqual([{ count: 1, kind: 'fileDeleted' }])
  })
})

describe('isTestPath', () => {
  it.each([
    ['tests/test_math.py', true],
    ['pkg/math_test.go', true],
    ['src/app/pane.test.tsx', true],
    ['src/__tests__/pane.tsx', true],
    ['spec/models/user_spec.rb', true],
    ['src/main/java/FooTest.java', true],
    ['src/testing.ts', false],
    ['src/contest.py', false],
    ['docs/latest.md', false]
  ])('%s → %s', (path, expected) => {
    expect(isTestPath(path)).toBe(expected)
  })
})
