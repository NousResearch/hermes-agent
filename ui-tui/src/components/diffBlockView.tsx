import { Box, Text } from '@hermes/ink'
import type { ReactNode } from 'react'

import type { DiffFileSummary } from '../domain/diffSummary.js'
import { truncateMiddle } from '../lib/text.js'
import type { Theme } from '../theme.js'

import { Md } from './markdown.js'

export interface DiffBlockViewProps {
  cols: number
  compact?: boolean
  files: DiffFileSummary[]
  /** Producer chrome that belongs to no file, e.g. the preview's truncation notice. */
  notices?: string[]
  onToggle: (index: number) => void
  open: ReadonlySet<number>
  t: Theme
}

export const toggleOpen = (open: ReadonlySet<number>, index: number): ReadonlySet<number> => {
  const next = new Set(open)

  if (next.has(index)) {
    next.delete(index)
  } else {
    next.add(index)
  }

  return next
}

const FENCE = '```'

const statWidth = (added: number, removed: number): number =>
  (added ? ` +${added}`.length : 0) + (removed ? ` −${removed}`.length : 0)

/**
 * Pure fold list for one inline patch: one clickable `path +N −M` row per file,
 * the file's patch under it when open, and the producer's truncation notice as a
 * trailing dim line. Kept hook-free so the wiring can be tested directly.
 */
export function DiffBlockView({
  cols,
  compact = false,
  files,
  notices = [],
  onToggle,
  open,
  t
}: DiffBlockViewProps): ReactNode {
  return (
    <Box flexDirection="column">
      {files.map((file, index) => {
        const isOpen = open.has(index)
        const path = truncateMiddle(file.path, Math.max(4, cols - 6 - statWidth(file.added, file.removed)))

        return (
          <Box flexDirection="column" key={`${file.path}:${index}`}>
            <Box onClick={() => onToggle(index)} paddingLeft={2}>
              <Text color={t.color.accent}>{isOpen ? '▾ ' : '▸ '}</Text>
              <Text color={t.color.muted} wrap="truncate-end">
                {path}
              </Text>
              {file.added ? <Text color={t.color.ok}> +{file.added}</Text> : null}
              {file.removed ? <Text color={t.color.error}> −{file.removed}</Text> : null}
            </Box>

            {isOpen ? (
              <Md cols={cols} compact={compact} t={t} text={`${FENCE}diff\n${file.body}\n${FENCE}`} />
            ) : null}
          </Box>
        )
      })}

      {notices.map((notice, index) => (
        <Box key={`notice:${index}`} paddingLeft={2}>
          <Text color={t.color.muted} dimColor wrap="truncate-end">
            {notice}
          </Text>
        </Box>
      ))}
    </Box>
  )
}
