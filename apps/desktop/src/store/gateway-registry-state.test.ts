import { describe, expect, it } from 'vitest'

import { setPrimaryGatewayConnection } from './gateway'
import { primaryDialTarget } from './gateway-registry-state'

// A node test realm has no `import.meta.hot`: the packaged app's path, not the dev server's.
describe('the gateway registry state outside hot reload', () => {
  it('reads back the connection the primary was pointed at', () => {
    const tower = { connectionId: 'tower', mode: 'remote' as const }

    setPrimaryGatewayConnection(tower)

    expect(primaryDialTarget()).toEqual(tower)
  })
})
