// Temporary probe 2: signed world-space delta of a distal point per bone per
// local axis, so bend vs twist vs lateral axes can be told apart empirically.
// Writes to scratch/vivi-bone-probe.txt.
import { readFileSync, writeFileSync } from 'node:fs'

globalThis.self ??= globalThis
globalThis.window ??= globalThis
globalThis.document ??= { createElementNS: () => ({ getContext: () => null }), createElement: () => ({}) }

const THREE = await import('three')
const { GLTFLoader } = await import('three/addons/loaders/GLTFLoader.js')
const { VRMLoaderPlugin } = await import('@pixiv/three-vrm')

const { TextureLoader } = THREE
TextureLoader.prototype.load = function (_url, onLoad) {
  const t = new THREE.Texture()
  t.image = { width: 1, height: 1 }
  onLoad?.(t)
  return t
}

const OUT = 'C:/Users/eldog/AppData/Local/hermes/cache/scratch/vivi-bone-probe.txt'

const buf = readFileSync('C:/Tools/MateEngineAvatars/Vivi.vrm')
const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength)
const loader = new GLTFLoader()
loader.register(parser => new VRMLoaderPlugin(parser))

// bone -> node whose world position tells us where the bone's direction went
const TIPS = {
  head: 'leftEye',
  hips: 'spine',
  spine: 'chest',
  chest: 'leftUpperArm',
  leftUpperArm: 'leftHand',
  leftLowerArm: 'leftHand',
  rightUpperArm: 'rightHand',
  rightLowerArm: 'rightHand',
  leftShoulder: 'leftHand',
  rightShoulder: 'rightHand',
  leftUpperLeg: 'leftFoot',
  rightUpperLeg: 'rightFoot',
  leftHand: 'leftIndexProximal'
}

loader.parse(ab, '', (gltf) => {
  const vrm = gltf.userData.vrm
  const lines = []
  const node = (n) => vrm.humanoid.getNormalizedBoneNode(n)
  const worldOf = (n) => {
    const b = node(n)
    if (!b) return null
    b.updateWorldMatrix(true, false)
    return new THREE.Vector3().setFromMatrixPosition(b.matrixWorld)
  }

  lines.push(`finger bones present: ${['leftIndexProximal', 'leftThumbMetacarpal'].map(n => `${n}:${node(n) ? 'y' : 'n'}`).join(' ')}`)

  for (const [bone, tip] of Object.entries(TIPS)) {
    const b = node(bone)
    if (!b) {
      lines.push(`${bone}: MISSING`)
      continue
    }
    const rest = b.rotation.clone()
    b.rotation.copy(rest)
    vrm.scene.updateMatrixWorld(true)
    const tipRest = node(tip) ? worldOf(tip) : null
    if (!tipRest) {
      lines.push(`${bone}: tip ${tip} missing`)
      continue
    }

    const rows = []
    for (const axis of ['x', 'y', 'z']) {
      b.rotation.copy(rest)
      b.rotation[axis] += 1.0
      vrm.scene.updateMatrixWorld(true)
      const d = worldOf(tip).clone().sub(tipRest)
      rows.push(`${axis}:[${d.x.toFixed(2)},${d.y.toFixed(2)},${d.z.toFixed(2)}]`)
    }
    b.rotation.copy(rest)
    vrm.scene.updateMatrixWorld(true)
    lines.push(`${bone.padEnd(14)} tip=${tip.padEnd(16)} ${rows.join(' ')}`)
  }

  writeFileSync(OUT, lines.join('\n') + '\n')
  process.exit(0)
}, (err) => {
  writeFileSync(OUT, `PARSE FAIL: ${err && err.stack ? err.stack : String(err)}\n`)
  process.exit(1)
})