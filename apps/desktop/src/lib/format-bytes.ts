export function formatBytes(bytes: number): string {
  const mb = Math.max(0, Math.round(bytes / 1024 ** 2))

  return mb >= 1024 ? `${(bytes / 1024 ** 3).toFixed(1)} GB` : `${mb} MB`
}
