export interface LocalHardware {
  uma: boolean
  vram_total_bytes: number
  vram_usable_bytes: number
  ram_total_bytes: number
  ram_available_bytes: number
  vram_label: string
  gpu_name: string | null
  gpu_util_percent: number | null
  vram_used_bytes: number | null
  /** Every card, sent only by a host with several; the flat fields above are the first card's. */
  gpus?: LocalGpu[]
}

export interface LocalGpu {
  index: number
  name: string
  util_percent: number | null
  vram_used_bytes: number | null
  vram_total_bytes: number | null
}
