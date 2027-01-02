// Two-Path Partitioned-Block Frequency-Domain Acoustic Echo Canceller (PBFDAF)
// with Wiener Residual Echo Suppression (RES) for open-speaker voice barge-in.
//
// Operates at 16 kHz internal rate with B = 128 sample blocks (8 ms) and M = 256
// FFT size across P = 40 partitions (320 ms acoustic delay + room reverb tail).
// Zero external dependencies; pre-allocates all Float32Array buffers once so
// AudioWorklet process() performs zero per-frame heap allocations.

export const AEC_SAMPLE_RATE = 16_000
export const AEC_BLOCK_SIZE = 128
const AEC_FFT_SIZE = 256
const AEC_BINS = AEC_FFT_SIZE / 2 + 1
const AEC_PARTITIONS = 40

export interface PartitionedAec {
  /** False: nothing has been playing, and the microphone went through as it came. */
  processBlock: (mic128: Float32Array, ref128: Float32Array, output128: Float32Array) => boolean
  /** How much of the speakers reaches this microphone at most (a power ratio). */
  coupling: () => number
  /** The same for the microphone in the room that hears most of them. */
  hearRoom: (coupling: number) => void
}

interface Radix2Fft {
  forwardReal: (timeIn: Float32Array, reOut: Float32Array, imOut: Float32Array) => void
  inverseHalfSpectrum: (
    reHalf: Float32Array,
    imHalf: Float32Array,
    reScratch: Float32Array,
    imScratch: Float32Array
  ) => void
}

const RES_ALPHA = 2.2
const LEAK_BETA = 0.28
const MIN_DOUBLE_TALK_GAIN = 0.0375
const ECHO_ONLY_FLOOR = 0.01
const DOUBLE_TALK_RATIO = 0.36
const REF_RMS_THRESHOLD = 0.0008
/** Speaker-to-microphone power ratio from which the residual estimates below hold unscaled. */
const FULL_COUPLING = 0.4
/** The coupling estimate may rise again by ~6 dB a second (a louder speaker, another microphone). */
const COUPLING_RISE = 1.011
/** Another microphone raises the estimate to this at most: a softly spoken word still gets through. */
const ROOM_COUPLING = 0.01

function createRadix2Fft(size: number): Radix2Fft {
  const bits = Math.round(Math.log2(size))
  const rev = new Uint16Array(size)

  for (let i = 0; i < size; i += 1) {
    let x = i
    let r = 0

    for (let b = 0; b < bits; b += 1) {
      r = (r << 1) | (x & 1)
      x >>= 1
    }

    rev[i] = r
  }

  const halfSize = size >> 1
  const cosTable = new Float32Array(halfSize)
  const sinTable = new Float32Array(halfSize)

  for (let i = 0; i < halfSize; i += 1) {
    const angle = (-2 * Math.PI * i) / size
    cosTable[i] = Math.cos(angle)
    sinTable[i] = Math.sin(angle)
  }

  function transform(re: Float32Array, im: Float32Array, inverse: boolean): void {
    for (let i = 0; i < size; i += 1) {
      const j = rev[i]

      if (j > i) {
        const tr = re[i]
        re[i] = re[j]
        re[j] = tr
        const ti = im[i]
        im[i] = im[j]
        im[j] = ti
      }
    }

    for (let len = 2; len <= size; len <<= 1) {
      const half = len >> 1
      const step = size / len

      for (let i = 0; i < size; i += len) {
        for (let j = 0; j < half; j += 1) {
          const idx = j * step
          const wr = cosTable[idx]
          const wi = inverse ? -sinTable[idx] : sinTable[idx]
          const k = i + j
          const l = k + half
          const tr = wr * re[l] - wi * im[l]
          const ti = wr * im[l] + wi * re[l]
          re[l] = re[k] - tr
          im[l] = im[k] - ti
          re[k] += tr
          im[k] += ti
        }
      }
    }

    if (inverse) {
      const invN = 1 / size

      for (let i = 0; i < size; i += 1) {
        re[i] *= invN
        im[i] *= invN
      }
    }
  }

  return {
    forwardReal(timeIn, reOut, imOut) {
      for (let i = 0; i < size; i += 1) {
        reOut[i] = timeIn[i]
        imOut[i] = 0
      }

      transform(reOut, imOut, false)
    },
    inverseHalfSpectrum(reHalf, imHalf, reScratch, imScratch) {
      reScratch[0] = reHalf[0]
      imScratch[0] = 0
      reScratch[halfSize] = reHalf[halfSize]
      imScratch[halfSize] = 0

      for (let k = 1; k < halfSize; k += 1) {
        reScratch[k] = reHalf[k]
        imScratch[k] = imHalf[k]
        reScratch[size - k] = reHalf[k]
        imScratch[size - k] = -imHalf[k]
      }

      transform(reScratch, imScratch, true)
    }
  }
}

export function createPartitionedAec(partitions = AEC_PARTITIONS): PartitionedAec {
  const fft = createRadix2Fft(AEC_FFT_SIZE)

  // Far-end sliding window [prev 128, curr 128]
  const refPrev = new Float32Array(AEC_BLOCK_SIZE)
  const refWindow = new Float32Array(AEC_FFT_SIZE)

  // Ring of P far-end spectra X[p][k]
  const xRe = Array.from({ length: partitions }, () => new Float32Array(AEC_BINS))
  const xIm = Array.from({ length: partitions }, () => new Float32Array(AEC_BINS))
  let xHead = 0

  // Main (stable) and shadow (fast-adapting) partition filter weights
  const wMainRe = Array.from({ length: partitions }, () => new Float32Array(AEC_BINS))
  const wMainIm = Array.from({ length: partitions }, () => new Float32Array(AEC_BINS))
  const wShadRe = Array.from({ length: partitions }, () => new Float32Array(AEC_BINS))
  const wShadIm = Array.from({ length: partitions }, () => new Float32Array(AEC_BINS))

  // Scratch FFT and overlap-save buffers
  const tmpRe = new Float32Array(AEC_FFT_SIZE)
  const tmpIm = new Float32Array(AEC_FFT_SIZE)
  const yMainRe = new Float32Array(AEC_BINS)
  const yMainIm = new Float32Array(AEC_BINS)
  const yShadRe = new Float32Array(AEC_BINS)
  const yShadIm = new Float32Array(AEC_BINS)
  const yMainTime = new Float32Array(AEC_BLOCK_SIZE)
  const yShadTime = new Float32Array(AEC_BLOCK_SIZE)

  const errMainTime = new Float32Array(AEC_FFT_SIZE)
  const errShadTime = new Float32Array(AEC_FFT_SIZE)
  const errMainRe = new Float32Array(AEC_FFT_SIZE)
  const errMainIm = new Float32Array(AEC_FFT_SIZE)
  const errShadRe = new Float32Array(AEC_FFT_SIZE)
  const errShadIm = new Float32Array(AEC_FFT_SIZE)

  // Overlap-add synthesis buffers for smooth residual echo post-filtering
  const resInWindow = new Float32Array(AEC_FFT_SIZE)
  const resRe = new Float32Array(AEC_FFT_SIZE)
  const resIm = new Float32Array(AEC_FFT_SIZE)
  const resPrev = new Float32Array(AEC_BLOCK_SIZE)
  const resOverlap = new Float32Array(AEC_BLOCK_SIZE)
  const hann = new Float32Array(AEC_FFT_SIZE)

  for (let i = 0; i < AEC_FFT_SIZE; i += 1) {
    hann[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / AEC_FFT_SIZE))
  }

  // Smoothed per-bin power estimates
  const xPowerSmooth = new Float32Array(AEC_BINS)
  const yPowerSmooth = new Float32Array(AEC_BINS)
  const ePowerSmooth = new Float32Array(AEC_BINS)
  const gainSmooth = new Float32Array(AEC_BINS)
  gainSmooth.fill(1)

  let frameCounter = 0
  let refTailFrames = 0
  let refRunFrames = 0
  let refPowerBroad = 0
  let micPowerBroad = 0
  let errMainPowerBroad = 0
  let errShadPowerBroad = 0
  let doubleTalk = false
  let doubleTalkStreak = 0
  let micLong = 0
  let refLong = 0
  // The quietest the microphone has been against what plays: no more of the speakers than that reaches it.
  // Over headphones it drops to nothing, and softly spoken words are not taken for residual echo.
  let coupling = Infinity
  // The browser's canceller makes speakers look like headphones too, until it lets some of the voice slip:
  // a capture without it knows better.
  let roomCoupling = 0

  function constrainPartition(wReArr: Float32Array[], wImArr: Float32Array[], partIdx: number): void {
    fft.inverseHalfSpectrum(wReArr[partIdx], wImArr[partIdx], tmpRe, tmpIm)

    for (let i = AEC_BLOCK_SIZE; i < AEC_FFT_SIZE; i += 1) {
      tmpRe[i] = 0
    }

    fft.forwardReal(tmpRe, tmpRe, tmpIm)
    const reDst = wReArr[partIdx]
    const imDst = wImArr[partIdx]

    for (let k = 0; k < AEC_BINS; k += 1) {
      reDst[k] = tmpRe[k]
      imDst[k] = tmpIm[k]
    }
  }

  function processBlock(mic128: Float32Array, ref128: Float32Array, output128: Float32Array): boolean {
    let refEnergy = 0
    let micEnergy = 0

    for (let i = 0; i < AEC_BLOCK_SIZE; i += 1) {
      const r = ref128[i]
      const m = mic128[i]
      refEnergy += r * r
      micEnergy += m * m
    }

    const refRms = Math.sqrt(refEnergy / AEC_BLOCK_SIZE)
    const micRms = Math.sqrt(micEnergy / AEC_BLOCK_SIZE)

    if (refRms > REF_RMS_THRESHOLD) {
      // Keep AEC tail active across the full room reverb window after far-end drops.
      refTailFrames = partitions + 6
      refRunFrames = Math.min(partitions, refRunFrames + 1)
    } else if (refTailFrames > 0) {
      refTailFrames -= 1
    } else {
      refRunFrames = 0
    }

    // Drive refActive strictly from real far-end audio energy so a missed playback-stop
    // event can never hold the user's mic gated after barge-in.
    const refActive = refTailFrames > 0

    for (let i = 0; i < AEC_BLOCK_SIZE; i += 1) {
      refWindow[i] = refPrev[i]
      refWindow[AEC_BLOCK_SIZE + i] = ref128[i]
      refPrev[i] = ref128[i]
    }

    xHead = (xHead + partitions - 1) % partitions
    fft.forwardReal(refWindow, tmpRe, tmpIm)
    const curXRe = xRe[xHead]
    const curXIm = xIm[xHead]

    for (let k = 0; k < AEC_BINS; k += 1) {
      curXRe[k] = tmpRe[k]
      curXIm[k] = tmpIm[k]
    }

    // Transparent bypass when no far-end speech has been active across the tail.
    if (!refActive) {
      for (let i = 0; i < AEC_BLOCK_SIZE; i += 1) {
        output128[i] = mic128[i]
        resPrev[i] = mic128[i]
        resOverlap[i] = 0
      }

      for (let k = 0; k < AEC_BINS; k += 1) {
        gainSmooth[k] = 0.7 * gainSmooth[k] + 0.3
      }

      doubleTalk = false
      doubleTalkStreak = 0

      return false
    }

    yMainRe.fill(0)
    yMainIm.fill(0)
    yShadRe.fill(0)
    yShadIm.fill(0)

    for (let p = 0; p < partitions; p += 1) {
      const idx = (xHead + p) % partitions
      const xr = xRe[idx]
      const xi = xIm[idx]
      const wmr = wMainRe[p]
      const wmi = wMainIm[p]
      const wsr = wShadRe[p]
      const wsi = wShadIm[p]

      for (let k = 0; k < AEC_BINS; k += 1) {
        const a = xr[k]
        const b = xi[k]
        yMainRe[k] += a * wmr[k] - b * wmi[k]
        yMainIm[k] += a * wmi[k] + b * wmr[k]
        yShadRe[k] += a * wsr[k] - b * wsi[k]
        yShadIm[k] += a * wsi[k] + b * wsr[k]
      }
    }

    fft.inverseHalfSpectrum(yMainRe, yMainIm, tmpRe, tmpIm)

    for (let i = 0; i < AEC_BLOCK_SIZE; i += 1) {
      yMainTime[i] = tmpRe[AEC_BLOCK_SIZE + i]
    }

    fft.inverseHalfSpectrum(yShadRe, yShadIm, tmpRe, tmpIm)

    for (let i = 0; i < AEC_BLOCK_SIZE; i += 1) {
      yShadTime[i] = tmpRe[AEC_BLOCK_SIZE + i]
    }

    errMainTime.fill(0, 0, AEC_BLOCK_SIZE)
    errShadTime.fill(0, 0, AEC_BLOCK_SIZE)
    let eMainEnergy = 0
    let eShadEnergy = 0

    for (let i = 0; i < AEC_BLOCK_SIZE; i += 1) {
      const em = mic128[i] - yMainTime[i]
      const es = mic128[i] - yShadTime[i]
      errMainTime[AEC_BLOCK_SIZE + i] = em
      errShadTime[AEC_BLOCK_SIZE + i] = es
      eMainEnergy += em * em
      eShadEnergy += es * es
    }

    refPowerBroad = 0.85 * refPowerBroad + 0.15 * refEnergy
    micPowerBroad = 0.82 * micPowerBroad + 0.18 * micEnergy
    errMainPowerBroad = 0.82 * errMainPowerBroad + 0.18 * eMainEnergy
    errShadPowerBroad = 0.82 * errShadPowerBroad + 0.18 * eShadEnergy

    micLong = 0.98 * micLong + 0.02 * micEnergy
    refLong = 0.98 * refLong + 0.02 * refEnergy

    if (refRunFrames === partitions) {
      coupling = Math.min(coupling * COUPLING_RISE, micLong / (refLong + 1e-9))
    }

    // Two-path selection: promote shadow filter when it clearly outperforms main.
    let useShadowErr = false

    if (errShadPowerBroad < errMainPowerBroad * 0.88 && errShadPowerBroad < micPowerBroad * 0.92) {
      for (let p = 0; p < partitions; p += 1) {
        wMainRe[p].set(wShadRe[p])
        wMainIm[p].set(wShadIm[p])
      }

      errMainPowerBroad = errShadPowerBroad
      useShadowErr = true
    } else if (errShadPowerBroad > micPowerBroad * 1.35) {
      for (let p = 0; p < partitions; p += 1) {
        wShadRe[p].set(wMainRe[p])
        wShadIm[p].set(wMainIm[p])
      }

      errShadPowerBroad = errMainPowerBroad
    }

    let linearErr: Float32Array | null = useShadowErr ? errShadTime : errMainTime
    let linearErrEnergy = useShadowErr ? eShadEnergy : eMainEnergy

    if (linearErrEnergy > micEnergy * 1.25) {
      linearErr = null
      linearErrEnergy = micEnergy
    }

    // Double-talk confirmation across 3 consecutive blocks (~24 ms) prevents single-frame
    // plosive echo residuals from relaxing the gate while keeping real barge-in responsive.
    const predictedEnergy = Math.max(0, micPowerBroad - errMainPowerBroad)
    const echoConverged = predictedEnergy > micPowerBroad * 0.25
    const residualRatio = (eMainEnergy + 1e-8) / (micEnergy + 1e-8)
    const rawDoubleTalk =
      micRms > 0.02 &&
      eMainEnergy > refEnergy * 0.08 &&
      ((echoConverged && eMainEnergy > predictedEnergy * DOUBLE_TALK_RATIO) ||
        (!echoConverged && residualRatio > 0.88 && micRms > Math.max(0.06, refRms * 1.15)))

    if (rawDoubleTalk) {
      doubleTalkStreak = Math.min(20, doubleTalkStreak + 1)
    } else {
      doubleTalkStreak = Math.max(0, doubleTalkStreak - 2)
    }

    doubleTalk = doubleTalkStreak >= 3

    // Frequency-domain NLMS filter adaptation
    fft.forwardReal(errMainTime, errMainRe, errMainIm)
    fft.forwardReal(errShadTime, errShadRe, errShadIm)

    for (let k = 0; k < AEC_BINS; k += 1) {
      let pSum = 0

      for (let p = 0; p < partitions; p += 1) {
        const xr = xRe[p][k]
        const xi = xIm[p][k]
        pSum += xr * xr + xi * xi
      }

      xPowerSmooth[k] = 0.7 * xPowerSmooth[k] + 0.3 * pSum
    }

    const muShadow = 0.42
    const muMain = doubleTalk ? 0.03 : 0.22
    const leak = 0.9997

    if (refPowerBroad > 1e-7) {
      for (let p = 0; p < partitions; p += 1) {
        const idx = (xHead + p) % partitions
        const xr = xRe[idx]
        const xi = xIm[idx]
        const wsr = wShadRe[p]
        const wsi = wShadIm[p]
        const wmr = wMainRe[p]
        const wmi = wMainIm[p]

        for (let k = 0; k < AEC_BINS; k += 1) {
          const denom = xPowerSmooth[k] + 1e-3
          const a = xr[k]
          const b = xi[k]

          const esr = errShadRe[k]
          const esi = errShadIm[k]
          wsr[k] = wsr[k] * leak + (muShadow * (a * esr + b * esi)) / denom
          wsi[k] = wsi[k] * leak + (muShadow * (a * esi - b * esr)) / denom

          const emr = errMainRe[k]
          const emi = errMainIm[k]
          wmr[k] = wmr[k] * leak + (muMain * (a * emr + b * emi)) / denom
          wmi[k] = wmi[k] * leak + (muMain * (a * emi - b * emr)) / denom
        }
      }

      // Round-robin overlap-save gradient constraint (2 partitions per frame)
      constrainPartition(wShadRe, wShadIm, frameCounter % partitions)
      constrainPartition(wMainRe, wMainIm, (frameCounter + (partitions >> 1)) % partitions)
    }

    // Residual Echo Suppression (Wiener post-filter in Hann overlap-add STFT)
    for (let i = 0; i < AEC_BLOCK_SIZE; i += 1) {
      const sample = linearErr ? linearErr[AEC_BLOCK_SIZE + i] : mic128[i]
      resInWindow[i] = resPrev[i] * hann[i]
      resInWindow[AEC_BLOCK_SIZE + i] = sample * hann[AEC_BLOCK_SIZE + i]
      resPrev[i] = sample
    }

    fft.forwardReal(resInWindow, resRe, resIm)

    const activeYRe = useShadowErr ? yShadRe : yMainRe
    const activeYIm = useShadowErr ? yShadIm : yMainIm
    const floor = doubleTalk ? MIN_DOUBLE_TALK_GAIN : ECHO_ONLY_FLOOR
    const coldWarmup = !echoConverged && !doubleTalk
    const leakCoeff =
      (coldWarmup ? Math.max(LEAK_BETA, 2.5) : LEAK_BETA) *
      Math.min(1, Math.max(coupling, roomCoupling) / FULL_COUPLING)
    const activePartitions = coldWarmup ? Math.max(1, refRunFrames) : partitions

    for (let k = 0; k < AEC_BINS; k += 1) {
      const ePow = resRe[k] * resRe[k] + resIm[k] * resIm[k]
      const yPow = activeYRe[k] * activeYRe[k] + activeYIm[k] * activeYIm[k]

      ePowerSmooth[k] = 0.55 * ePowerSmooth[k] + 0.45 * ePow
      yPowerSmooth[k] = 0.65 * yPowerSmooth[k] + 0.35 * yPow

      // Before the adaptive filter converges on a cold session (yPowerSmooth ~ 0),
      // normalize over activePartitions rather than full partitions so the first
      // 320 ms of speaker playback cannot trigger false barge-in while weights warm up.
      const resEchoPow = RES_ALPHA * yPowerSmooth[k] + (leakCoeff * xPowerSmooth[k]) / activePartitions
      const targetGain = Math.max(floor, Math.min(1, 1 - resEchoPow / (ePowerSmooth[k] + 1e-7)))
      const alpha = targetGain > gainSmooth[k] ? 0.55 : coldWarmup ? 0.65 : 0.25
      gainSmooth[k] += alpha * (targetGain - gainSmooth[k])

      resRe[k] *= gainSmooth[k]
      resIm[k] *= gainSmooth[k]
    }

    fft.inverseHalfSpectrum(resRe, resIm, tmpRe, tmpIm)

    for (let i = 0; i < AEC_BLOCK_SIZE; i += 1) {
      output128[i] = resOverlap[i] + tmpRe[i]
      resOverlap[i] = tmpRe[AEC_BLOCK_SIZE + i]
    }

    frameCounter += 1

    return true
  }

  return {
    coupling: () => coupling,
    hearRoom: heard => void (roomCoupling = Math.min(ROOM_COUPLING, heard)),
    processBlock
  }
}
