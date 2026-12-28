import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render } from '@testing-library/react'

import {
  bindGatewayGroupRoom,
  type CanonicalGroupOrigin,
  useGatewayGroupRoomRead,
  useGatewayGroupRooms
} from './canonical-group-registry'
import { CanonicalGroupRow } from './canonical-group-row'

function GatewayRooms({ onOpen }: { onOpen: (key: string, origin: CanonicalGroupOrigin) => void }) {
  const { rooms, unreadProfiles } = useGatewayGroupRoomRead()

  return (
    <>
      {/* What the read could not reach, from the same query result as the rows. */}
      <output
        aria-label="unread profiles"
        data-unread={unreadProfiles === null ? 'one profile' : unreadProfiles.join(',')}
      />
      {rooms.map(room => (
        <CanonicalGroupRow
          active={false}
          key={room.key}
          onOpen={() => onOpen(bindGatewayGroupRoom(room), 'key')}
          room={room}
        />
      ))}
    </>
  )
}

/** The Bots roster's gateway Group Chat rows, on a fresh query cache. */
export function renderGatewayRooms(onOpen: (key: string, origin: CanonicalGroupOrigin) => void = () => undefined) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

  return render(
    <QueryClientProvider client={client}>
      <GatewayRooms onOpen={onOpen} />
    </QueryClientProvider>
  )
}

/** Same rows, but from the combined cross-route hook: the active source plus
 *  every other (connection, profile) route this desktop holds. */
export function renderAllGatewayRooms(onOpen: (key: string, origin: CanonicalGroupOrigin) => void = () => undefined) {
  function AllGatewayRooms() {
    const rooms = useGatewayGroupRooms()

    return (
      <>
        {rooms.map(room => (
          <CanonicalGroupRow
            active={false}
            key={room.key}
            onOpen={() => onOpen(bindGatewayGroupRoom(room), 'key')}
            room={room}
          />
        ))}
      </>
    )
  }

  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

  return render(
    <QueryClientProvider client={client}>
      <AllGatewayRooms />
    </QueryClientProvider>
  )
}
