/** Older gateways forbid unknown params; only negotiate when status advertises support. */
export function screenObserveParams(status: { transport_negotiation?: boolean } | null, viewerId?: string) {
  return {
    ...(viewerId ? { viewer_id: viewerId } : {}),
    ...(status?.transport_negotiation ? { supported_transports: ['rfb', 'native-window-v1'] } : {})
  }
}
