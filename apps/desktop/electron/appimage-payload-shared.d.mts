export interface PayloadKeyStamp {
  commit?: string | null
  builtAt?: string | null
  source?: string | null
  displayVersion?: string | null
}

export function payloadCopyKey(stamp: Readonly<PayloadKeyStamp> | null): string | null

export function mountTypeFor(target: string, mountinfo: string): string | null
