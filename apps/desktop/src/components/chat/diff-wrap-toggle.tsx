import { useStore } from '@nanostores/react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { $diffWrapLines, toggleDiffWrapLines } from '@/store/diff-wrap'

/** Header button for the shared "wrap long lines" preference of the diff views. */
export function DiffWrapToggle() {
  const label = useI18n().t.rightSidebar.wrapLines
  const wrap = useStore($diffWrapLines)

  return (
    <Tip label={label}>
      <Button
        aria-label={label}
        aria-pressed={wrap}
        className="size-5"
        onClick={toggleDiffWrapLines}
        size="icon-xs"
        variant={wrap ? 'secondary' : 'ghost'}
      >
        <Codicon name="word-wrap" size="0.8125rem" />
      </Button>
    </Tip>
  )
}
