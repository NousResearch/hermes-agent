import type { CSSProperties, ReactNode } from 'react'

import type { SessionInfo } from '@/types/hermes'

import { SessionSettlementControl } from './session-settlement-control'

interface SessionRowControlsProps {
  row: SessionInfo
  children: ReactNode
}

// Paint containment bounds pointer hit testing even if a trigger gains an
// absolute-position utility. Popup menus portal outside this contained slot.
const slotStyle: CSSProperties = {
  position: 'relative',
  isolation: 'isolate',
  contain: 'paint',
  overflow: 'hidden',
  display: 'grid',
  placeItems: 'center',
  width: '1.75rem',
  height: '1.75rem'
}

export function SessionRowControls({ row, children }: SessionRowControlsProps) {
  const showSettlement = !row.archived && !row.provisional
  return (
    <div
      className="grid shrink-0 gap-1"
      data-session-row-controls=""
      style={{
        gridTemplateColumns: `repeat(${showSettlement ? 2 : 1}, 1.75rem)`,
        width: showSettlement ? '3.75rem' : '1.75rem'
      }}
    >
      {showSettlement && (
        <div data-session-control-slot="settle" style={slotStyle}>
          <SessionSettlementControl className="relative inset-auto size-7 focus-visible:ring-inset" row={row} />
        </div>
      )}
      <div data-session-control-slot="menu" style={slotStyle}>
        {children}
      </div>
    </div>
  )
}
