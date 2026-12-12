// Local-models hardware types, split out of hermes.ts as a topic module so
// that file stays under its line cap while the multi-GPU additions land.

export interface LocalHardwareGpu {
  /** Driver index (nvidia-smi), not a compacted list position. */
  index: number
  name: string
  util_percent: number | null
  vram_used_bytes: number | null
  vram_total_bytes: number | null
  vram_free_bytes: number | null
}