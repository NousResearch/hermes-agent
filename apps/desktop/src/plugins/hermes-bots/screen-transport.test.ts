import { expect, it } from 'vitest'
import { screenObserveParams } from './screen-transport'

it('negotiates native frames without sending unknown params to older gateways', () => {
  expect(screenObserveParams(null)).toEqual({})
  expect(screenObserveParams({}, 'viewer-a')).toEqual({ viewer_id: 'viewer-a' })
  expect(screenObserveParams({ transport_negotiation: true }, 'viewer-a')).toEqual({
    viewer_id: 'viewer-a', supported_transports: ['rfb', 'native-window-v1']
  })
})
