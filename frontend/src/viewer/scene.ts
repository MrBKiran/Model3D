import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'

export type ViewMode = 'colour' | 'clay' | 'wireframe'

export interface Counts {
  vertices: number
  triangles: number
}

const BACKGROUND = 0x1b1d22

function meshes(root: THREE.Object3D): THREE.Mesh[] {
  const found: THREE.Mesh[] = []
  root.traverse((child) => {
    if ((child as THREE.Mesh).isMesh) found.push(child as THREE.Mesh)
  })
  return found
}

function disposeMaterial(material: THREE.Material | THREE.Material[]) {
  for (const item of [material].flat()) {
    for (const value of Object.values(item)) if (value instanceof THREE.Texture) value.dispose()
    item.dispose()
  }
}

function lights(camera: THREE.Camera, scene: THREE.Scene) {
  scene.add(new THREE.HemisphereLight(0xffffff, 0x50505a, 2.1))
  const key = new THREE.DirectionalLight(0xffffff, 1.4)
  key.position.set(0.6, 0.9, 1)
  camera.add(key) // the key light follows the view, so the underside is never black
  scene.add(camera)
}

/** Point the camera at the whole model from a three-quarter angle. */
function fit(camera: THREE.PerspectiveCamera, object: THREE.Object3D) {
  const sphere = new THREE.Box3().setFromObject(object).getBoundingSphere(new THREE.Sphere())
  const radius = sphere.radius || 1
  const vertical = THREE.MathUtils.degToRad(camera.fov)
  const narrow = Math.min(vertical, 2 * Math.atan(Math.tan(vertical / 2) * camera.aspect))
  const distance = (radius / Math.sin(narrow / 2)) * 1.05
  const direction = new THREE.Vector3(0.55, 0.35, 1).normalize()
  camera.position.copy(sphere.center).addScaledVector(direction, distance)
  camera.near = distance / 100
  camera.far = distance * 20
  camera.lookAt(sphere.center)
  camera.updateProjectionMatrix()
  return sphere.center
}

export class ViewerScene {
  private renderer = new THREE.WebGLRenderer({ antialias: true })
  private scene = new THREE.Scene()
  private camera = new THREE.PerspectiveCamera(35, 1, 0.01, 100)
  private controls: OrbitControls
  private grid = new THREE.GridHelper(4, 20, 0x4a4e58, 0x30333b)
  private model: THREE.Object3D | null = null
  private originals = new Map<THREE.Mesh, THREE.Material | THREE.Material[]>()
  private clay = new THREE.MeshStandardMaterial({ color: 0xbdb6ac, roughness: 0.9 })
  private wire = new THREE.MeshBasicMaterial({ color: 0x9db8d6, wireframe: true })
  private mode: ViewMode = 'colour'
  private generation = 0
  private framed = false // whether the camera was fitted while the view had a real size
  private observer: ResizeObserver

  constructor(private container: HTMLElement) {
    this.scene.background = new THREE.Color(BACKGROUND)
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2))
    this.renderer.domElement.className = 'block h-full w-full'
    this.renderer.domElement.setAttribute('aria-label', '3D view. Drag to orbit, scroll to zoom, right-drag to pan.')
    container.appendChild(this.renderer.domElement)
    lights(this.camera, this.scene)
    this.scene.add(this.grid)
    this.camera.position.set(1.4, 1, 2.4)
    this.controls = new OrbitControls(this.camera, this.renderer.domElement)
    this.controls.enableDamping = true
    this.observer = new ResizeObserver(() => this.resize())
    this.observer.observe(container)
    this.resize()
    this.renderer.setAnimationLoop(() => {
      this.controls.update()
      this.renderer.render(this.scene, this.camera)
    })
  }

  private resize() {
    const { clientWidth: width, clientHeight: height } = this.container
    if (!width || !height) return // hidden behind a tab
    this.renderer.setSize(width, height, false)
    this.camera.aspect = width / height
    this.camera.updateProjectionMatrix()
    if (!this.framed) this.reset() // the model arrived while this view was hidden
  }

  /** Returns null when a newer load replaced this one. */
  async load(data: ArrayBuffer): Promise<Counts | null> {
    const generation = ++this.generation
    const gltf = await new GLTFLoader().parseAsync(data, '')
    if (generation !== this.generation) return null
    this.clear()
    this.model = gltf.scene
    const counts = { vertices: 0, triangles: 0 }
    for (const mesh of meshes(this.model)) {
      this.originals.set(mesh, mesh.material)
      const { geometry } = mesh
      counts.vertices += geometry.attributes.position.count
      counts.triangles += (geometry.index?.count ?? geometry.attributes.position.count) / 3
    }
    this.scene.add(this.model)
    this.grid.position.y = new THREE.Box3().setFromObject(this.model).min.y - 0.005
    this.setMode(this.mode)
    this.reset()
    return counts
  }

  clear() {
    if (!this.model) return
    this.scene.remove(this.model)
    for (const mesh of meshes(this.model)) {
      mesh.geometry.dispose()
      disposeMaterial(this.originals.get(mesh) ?? mesh.material)
    }
    this.originals.clear()
    this.model = null
  }

  /** Cancel any load in flight and empty the view. */
  cancel() {
    this.generation++
    this.clear()
  }

  setMode(mode: ViewMode) {
    this.mode = mode
    for (const [mesh, original] of this.originals) {
      mesh.material = mode === 'colour' ? original : mode === 'clay' ? this.clay : this.wire
    }
  }

  setGrid(visible: boolean) {
    this.grid.visible = visible
  }

  reset() {
    if (!this.model) return
    this.framed = this.container.clientWidth > 0 && this.container.clientHeight > 0
    if (!this.framed) return
    this.camera.aspect = this.container.clientWidth / this.container.clientHeight
    this.controls.target.copy(fit(this.camera, this.model))
    this.controls.update()
  }

  dispose() {
    this.cancel()
    this.observer.disconnect()
    this.renderer.setAnimationLoop(null)
    this.controls.dispose()
    this.grid.dispose()
    this.clay.dispose()
    this.wire.dispose()
    this.renderer.dispose()
    this.renderer.domElement.remove()
  }
}

/** A 256px picture of a GLB, used for library cards in browser mode and for the sample. */
export async function renderThumbnail(glb: Blob): Promise<Blob> {
  const gltf = await new GLTFLoader().parseAsync(await glb.arrayBuffer(), '')
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true })
  try {
    renderer.setSize(256, 256, false)
    const scene = new THREE.Scene()
    const camera = new THREE.PerspectiveCamera(30, 1, 0.01, 100)
    lights(camera, scene)
    scene.add(gltf.scene)
    fit(camera, gltf.scene)
    renderer.render(scene, camera)
    return await new Promise((resolve, reject) =>
      renderer.domElement.toBlob((png) => (png ? resolve(png) : reject(new Error('No thumbnail'))), 'image/png'),
    )
  } finally {
    for (const mesh of meshes(gltf.scene)) {
      mesh.geometry.dispose()
      disposeMaterial(mesh.material)
    }
    renderer.dispose()
    renderer.forceContextLoss()
  }
}
