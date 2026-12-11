// First-person hands: one continuous skinned mesh per arm (hand_mesh.json, built by hand_model/build_hand.py),
// a small set of joint angles as the pose, and a grip solver that closes the fingers onto an object
// (given as a distance function) until they touch it. A grip is solved once and stored as data
// (wrist frame + joint angles); at run time the hand simply follows the thing it holds.
//
// Hand space: wrist at the origin, +Y back of the hand, +Z toward the elbow, fingers along -Z, palm facing -Y.
// The pinky is on +X for the right hand; the left hand is the mirror image (thumb on +X).
import * as THREE from 'three';

const DIGITS = ['index', 'middle', 'ring', 'pinky'];
// pose layout: 4 fingers x [spread, knuckle, middle joint, end joint], then thumb [flex, swing, roll, knuckle, end joint]
export const POSE_SIZE = 21;
const THUMB = 16;
const LIMIT = {knuckle: 1.5, mid: 1.85, end: 1.25};
const THUMB_MIN = [-.5, -1.0, -.9, -.15, -.15], THUMB_MAX = [1.3, 1.1, .9, 1.0, 1.25];
const FINGER_MIN = [-.3, -.2, 0, 0], FINGER_MAX = [.3, 1.5, 1.85, 1.25];
const THUMB_STARTS = []; for (const f of [0, .5, 1]) for (const w of [-.6, 0, .6]) for (const r of [-.6, 0, .6]) THUMB_STARTS.push([f, w, r, .4, .3]);

export const Pose = {
  make: (...v) => { const p = new Float32Array(POSE_SIZE); p.set(v); return p; },
  // relaxed open hand: fingers slightly curled, thumb out to the side
  relaxed: () => Pose.make(.05, .22, .3, .2, 0, .26, .34, .22, -.03, .3, .36, .24, -.08, .34, .38, .26, .1, .15, 0, .15, .2),
  lerp(a, b, t, out = new Float32Array(POSE_SIZE)) { for (let i = 0; i < POSE_SIZE; i++) out[i] = a[i] + (b[i] - a[i]) * t; return out; },
};

function decode(b64, Type) {
  const s = atob(b64), u = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
  return new Type(u.buffer);
}

export async function loadHandData(url) {
  const d = await (await fetch(url)).json(), g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(decode(d.position, Float32Array), 3));
  g.setAttribute('normal', new THREE.BufferAttribute(decode(d.normal, Float32Array), 3));
  g.setAttribute('color', new THREE.BufferAttribute(decode(d.color, Float32Array), 3));
  g.setAttribute('uv', new THREE.BufferAttribute(decode(d.uv, Float32Array), 2));
  g.setAttribute('skinIndex', new THREE.BufferAttribute(decode(d.skinIndex, Uint16Array), 4));
  g.setAttribute('skinWeight', new THREE.BufferAttribute(decode(d.skinWeight, Float32Array), 4));
  g.setIndex(new THREE.BufferAttribute(decode(d.index, Uint32Array), 1));
  return {geometry: g, bones: d.bones, colliders: d.colliders, palm: d.palm};
}

function canvasTexture(size, draw) {
  const c = document.createElement('canvas'); c.width = c.height = size; draw(c.getContext('2d'), size);
  const t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; return t;
}
let MATERIALS = null;
function materials() {
  if (MATERIALS) return MATERIALS;
  const pores = canvasTexture(256, (g, n) => { g.fillStyle = '#808080'; g.fillRect(0, 0, n, n);
    for (let i = 0; i < 5200; i++) { const v = 96 + Math.random() * 64 | 0; g.fillStyle = `rgb(${v},${v},${v})`; g.fillRect(Math.random() * n, Math.random() * n, 1 + Math.random(), 1 + Math.random()); }
    g.strokeStyle = 'rgba(70,70,70,.35)'; g.lineWidth = 1;
    for (let i = 0; i < 90; i++) { const x = Math.random() * n, y = Math.random() * n, a = Math.random() * 6.28, l = 5 + Math.random() * 12; g.beginPath(); g.moveTo(x, y); g.lineTo(x + Math.cos(a) * l, y + Math.sin(a) * l); g.stroke(); } });
  const cloth = canvasTexture(256, (g, n) => { g.fillStyle = '#55553c'; g.fillRect(0, 0, n, n);
    for (let i = 0; i < 2600; i++) { g.fillStyle = `rgba(${Math.random() < .5 ? '30,30,15' : '140,135,95'},${Math.random() * .12})`; g.fillRect(Math.random() * n, Math.random() * n, 1 + Math.random() * 3, 1); }
    for (let y = 0; y < n; y += 3) { g.fillStyle = 'rgba(0,0,0,.05)'; g.fillRect(0, y, n, 1); } });
  cloth.colorSpace = THREE.SRGBColorSpace; cloth.repeat.set(3, 1);
  MATERIALS = {
    skin: new THREE.MeshPhysicalMaterial({vertexColors: true, roughness: .56, bumpMap: pores, bumpScale: .5, sheen: .35, sheenRoughness: .55, sheenColor: new THREE.Color(0xff9d80)}),
    sleeve: new THREE.MeshStandardMaterial({map: cloth, bumpMap: cloth, bumpScale: 1.4, roughness: 1, side: THREE.DoubleSide}),
  };
  return MATERIALS;
}

// loose sleeve from mid-forearm up the arm, with a few folds, carried by the forearm bone. It runs on well past the elbow so its end is never on screen.
function sleeveGeometry() {
  const R = 28, S = 22, pos = [], uv = [], idx = [];
  for (let j = 0; j <= S; j++) {
    const t = j / S, z = .105 + t * t * .75 + t * .1, k = Math.min(1, z / .25), s = k * k * (3 - 2 * k);
    const cuff = j === 0 ? -.0035 : j === 1 ? .003 : 0, fold = .0022 * Math.sin(z * 160) * (j > 1 ? 1 : 0), grow = Math.min(.03, z * .06);
    const a = .031 + .019 * s + .007 + cuff + fold + grow, b = .0225 + .0215 * s + .007 + cuff + fold + grow;
    for (let i = 0; i <= R; i++) { const th = i / R * Math.PI * 2, w = 1 + .035 * Math.sin(th * 3 + z * 45);
      pos.push(Math.cos(th) * a * w, Math.sin(th) * b * w, z); uv.push(i / R, z * 5); }
  }
  for (let j = 0; j < S; j++) for (let i = 0; i < R; i++) { const p = j * (R + 1) + i, q = p + R + 1; idx.push(p, p + 1, q, p + 1, q + 1, q); }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  g.setIndex(idx); g.computeVertexNormals(); return g;
}

const _inv = new THREE.Matrix4(), _v = new THREE.Vector3(), _ax = new THREE.Vector3(), _q = new THREE.Quaternion(), _e = new THREE.Euler(), _Z = new THREE.Vector3(0, 0, 1);

export class Hand {
  // side: 1 = right hand, -1 = left hand. root is placed (as a rigid frame) in the space of `parent`.
  constructor(data, side, parent) {
    this.side = side;
    this.root = new THREE.Group(); parent.add(this.root);
    const flip = new THREE.Group(); flip.scale.x = side; this.root.add(flip);
    const bones = data.bones.map(b => { const o = new THREE.Bone(); o.name = b.name; return o; }), restWorld = [], restRot = [];
    this.bone = {}; this.rest = {};
    data.bones.forEach((b, i) => {
      const R = new THREE.Matrix4().set(b.rot[0], b.rot[3], b.rot[6], 0, b.rot[1], b.rot[4], b.rot[7], 0, b.rot[2], b.rot[5], b.rot[8], 0, 0, 0, 0, 1);
      const world = R.clone().setPosition(b.head[0], b.head[1], b.head[2]);
      const local = b.parent < 0 ? world.clone() : new THREE.Matrix4().copy(restWorld[b.parent]).invert().multiply(world);
      restWorld.push(world); restRot.push(R);
      bones[i].position.setFromMatrixPosition(local); bones[i].quaternion.setFromRotationMatrix(local);
      this.bone[b.name] = bones[i]; this.rest[b.name] = bones[i].quaternion.clone();
      (b.parent < 0 ? flip : bones[b.parent]).add(bones[i]);
    });
    const mat = materials();
    this.mesh = new THREE.SkinnedMesh(data.geometry, mat.skin); this.mesh.frustumCulled = false; flip.add(this.mesh);
    this.root.updateMatrixWorld(true); this.mesh.bind(new THREE.Skeleton(bones));
    const sleeve = new THREE.Mesh(sleeveGeometry(), mat.sleeve); sleeve.frustumCulled = false; sleeve.position.z = -data.bones[1].head[2]; this.bone.forearm.add(sleeve);
    // collider spheres, stored in the local space of the bone that carries them
    this.colliders = data.colliders.map(c => { const b = data.bones[c.bone];
      return {bone: bones[c.bone], name: b.name, r: c.r, c: new THREE.Vector3(c.c[0] - b.head[0], c.c[1] - b.head[1], c.c[2] - b.head[2]).applyMatrix4(restRot[c.bone].clone().invert())}; });
    this.palmCentre = new THREE.Vector3(data.palm.centre[0] * side, data.palm.centre[1], data.palm.centre[2]);   // root space
    this.pose = Pose.relaxed(); this.setPose(this.pose);
    this.wristBend = 0;
  }

  setPose(p) {
    if (p !== this.pose) this.pose.set(p);
    DIGITS.forEach((n, f) => {
      const o = f * 4;
      this.bone[n + '1'].quaternion.copy(this.rest[n + '1']).multiply(_q.setFromEuler(_e.set(-p[o + 1], p[o], 0, 'YXZ')));
      this.bone[n + '2'].quaternion.setFromEuler(_e.set(-p[o + 2], 0, 0));
      this.bone[n + '3'].quaternion.setFromEuler(_e.set(-p[o + 3], 0, 0));
    });
    this.bone.thumb1.quaternion.copy(this.rest.thumb1).multiply(_q.setFromEuler(_e.set(-p[THUMB], p[THUMB + 1], p[THUMB + 2], 'YXZ')));
    this.bone.thumb2.quaternion.setFromEuler(_e.set(-p[THUMB + 3], 0, 0));
    this.bone.thumb3.quaternion.setFromEuler(_e.set(-p[THUMB + 4], 0, 0));
  }

  // place the wrist frame (a rigid matrix in the parent's space); the forearm leaves the wrist along `toElbow` (a direction in the same space)
  place(frame, toElbow) {
    frame.decompose(this.root.position, this.root.quaternion, _v); this.root.scale.set(1, 1, 1);
    if (!toElbow) return;
    _v.copy(toElbow).applyQuaternion(_q.copy(this.root.quaternion).invert()).normalize(); _v.x *= this.side;   // into unmirrored hand space
    const bend = Math.acos(Math.min(1, Math.max(-1, _v.z))); this.wristBend = bend;
    if (bend > 1.0) { _ax.crossVectors(_Z, _v).normalize(); _v.copy(_Z).applyAxisAngle(_ax, 1.0); }   // a wrist only bends so far
    this.bone.forearm.quaternion.setFromUnitVectors(_Z, _v);
  }

  // collider spheres in root space: [{name, p, r}]
  spheres() {
    this.root.updateMatrixWorld(true); _inv.copy(this.root.matrixWorld).invert();
    return this.colliders.map(c => ({name: c.name, r: c.r, p: c.c.clone().applyMatrix4(c.bone.matrixWorld).applyMatrix4(_inv)}));
  }
}

// Wrist frame from where the palm should be and which way the hand faces.
// at: point the centre of the palm should touch; fingers: direction the open fingers point; back: direction the back of the hand faces.
export function gripFrame(hand, at, fingers, back) {
  const z = new THREE.Vector3(...fingers).normalize().negate(), y = new THREE.Vector3(...back); y.addScaledVector(z, -y.dot(z)).normalize();
  const x = new THREE.Vector3().crossVectors(y, z), m = new THREE.Matrix4().makeBasis(x, y, z);
  return m.setPosition(new THREE.Vector3(...at).sub(hand.palmCentre.clone().applyMatrix4(m)));
}

const FINGER_BONES = {index: ['index1', 'index2', 'index3'], middle: ['middle1', 'middle2', 'middle3'], ring: ['ring1', 'ring2', 'ring3'], pinky: ['pinky1', 'pinky2', 'pinky3'], thumb: ['thumb1', 'thumb2', 'thumb3']};

// Close a hand onto an object.
//   sdf(p)  distance from point p (object space, metres) to the object's surface, negative inside
//   frame   wrist frame in object space (Matrix4); it is moved along `seat` until the palm rests on the surface
//   opts.open     starting pose (fingers open)            opts.seat   root-space direction the palm is pressed along (default: palm normal; false = keep the frame)
//   opts.limit    per finger joint limits, e.g. {index: [1.2, 1.5, .9]}
//   opts.reach    per digit (index … pinky, thumb): {tip: where its tip goes (object space), aim: direction its last joints point}
//                 a finger without one wraps round the object; the thumb needs one to move at all
// Returns {frame, pose, clearance, gaps}: gaps is the distance from each segment to the surface; clearance is the smallest of them (>= 0: nothing goes in).
export function solveGrip(hand, sdf, frame, opts = {}) {
  const margin = opts.margin ?? .0006, pose = opts.open ? Pose.make(...opts.open) : Pose.make(), F = frame.clone(), p = new THREE.Vector3();
  const savedPose = Pose.make(...hand.pose), savedPos = hand.root.position.clone(), savedQ = hand.root.quaternion.clone(), parent = hand.root.parent;
  parent.remove(hand.root); hand.root.position.set(0, 0, 0); hand.root.quaternion.identity(); hand.setPose(pose); hand.root.updateMatrixWorld(true);   // solve with the wrist at the origin
  const byBone = {}; for (const c of hand.colliders) (byBone[c.name] ||= []).push(c);
  // gap between the object and the colliders of the given bones (after re-posing `digit`, if one is named)
  const gap = (bones, digit) => { if (digit) { hand.setPose(pose); hand.bone[digit + '1'].updateWorldMatrix(false, true); }
    let g = Infinity; for (const b of bones) for (const c of byBone[b]) g = Math.min(g, sdf(p.copy(c.c).applyMatrix4(c.bone.matrixWorld).applyMatrix4(F)) - c.r);
    return g; };
  // 1. seat the palm: slide the whole hand along the seat direction until the palm just touches
  if (opts.seat !== false) {
    const dir = new THREE.Vector3(...(opts.seat || [0, -1, 0])).normalize().transformDirection(F);
    for (let i = 0; i < 30; i++) { const g = gap(['hand']) - margin; if (Math.abs(g) < 5e-5) break;
      const k = Math.max(-.004, Math.min(.004, g * .8)); F.elements[12] += dir.x * k; F.elements[13] += dir.y * k; F.elements[14] += dir.z * k; }
  }
  // a digit sent to a target: the joint angles that put its tip there, pointing along `aim`, without going into the object.
  // Found in two passes: first the best pose ignoring the object, then that pose is eased out of the object. Starting from the
  // unobstructed answer keeps the digit on the natural side of the object instead of wandering off round it.
  const reach = (digit, o, lo, hi, T, starts) => {
    const bones = FINGER_BONES[digit], tip = new THREE.Vector3(...T.tip), aim = T.aim && new THREE.Vector3(...T.aim).normalize(), n = lo.length;
    const last = byBone[bones[2]], cEnd = last[last.length - 1], cBase = last[0], end = new THREE.Vector3(), base = new THREE.Vector3();
    const cost = solid => { hand.setPose(pose); hand.bone[bones[0]].updateWorldMatrix(false, true);
      let c = 0; if (solid) for (const b of bones) for (const s of byBone[b]) { const g = sdf(p.copy(s.c).applyMatrix4(s.bone.matrixWorld).applyMatrix4(F)) - s.r - margin; if (g < 0) c += g * g * 400; }
      end.copy(cEnd.c).applyMatrix4(cEnd.bone.matrixWorld).applyMatrix4(F); base.copy(cBase.c).applyMatrix4(cBase.bone.matrixWorld).applyMatrix4(F);
      c += end.distanceToSquared(tip); if (aim) c += (1 - base.subVectors(end, base).normalize().dot(aim)) * 6e-4;
      for (let k = 0; k < n; k++) c += pose[o + k] * pose[o + k] * 1.5e-6;                   // of two ways to get there, prefer the less bent one
      return c; };
    const descend = (solid, step) => { let best = cost(solid);
      for (let it = 0; it < 80 && step > .003; it++) { let moved = false;
        for (let k = 0; k < n; k++) for (const sgn of [1, -1]) { const old = pose[o + k]; pose[o + k] = Math.min(hi[k], Math.max(lo[k], old + sgn * step));
          const c = cost(solid); if (c < best - 1e-10) { best = c; moved = true; } else pose[o + k] = old; }
        if (!moved) step *= .5; }
      return best; };
    let bestAll = Infinity, bestPose = null;
    for (const start of starts) { pose.set(start, o); const c = descend(false, .25); if (c < bestAll) { bestAll = c; bestPose = Array.from(pose.subarray(o, o + n)); } }
    pose.set(bestPose, o); descend(true, .06);
  };
  // 2. fingers: wrap each one (knuckle first, then the middle joint, then the tip, each until it touches) unless it has a target
  const close = (digit, bones, i, to) => { let a = pose[i];
    if (gap(bones, digit) < margin) return;                // already touching: leave this joint where it is
    while (a < to - 1e-4) { pose[i] = Math.min(to, a + .02); if (gap(bones, digit) < margin) { pose[i] = a; return; } a = pose[i]; } };   // (pose is float32: compare with a tolerance)
  DIGITS.forEach((n, f) => {
    const T = opts.reach?.[n], o = f * 4, b = FINGER_BONES[n], lim = opts.limit?.[n] || [LIMIT.knuckle, LIMIT.mid, LIMIT.end];
    if (T) { reach(n, o, FINGER_MIN, FINGER_MAX, T, [[0, .1, .1, .1], [0, .6, .6, .3]]); return; }
    close(n, b, o + 1, lim[0]); close(n, b.slice(1), o + 2, lim[1]); close(n, b.slice(2), o + 3, lim[2]);
  });
  // 3. thumb: always sent to a target
  if (opts.reach?.thumb) reach('thumb', THUMB, THUMB_MIN, THUMB_MAX, opts.reach.thumb, THUMB_STARTS);
  hand.setPose(pose); hand.root.updateMatrixWorld(true);
  // what is checked: finger and thumb segments and the rim of the palm. The first thumb segment (web and ball of the thumb) is soft and may press in.
  const gaps = {}; for (const b in byBone) gaps[b] = gap([b]);
  const clearance = Math.min(...Object.keys(gaps).filter(b => b !== 'thumb1').map(b => gaps[b]));
  parent.add(hand.root); hand.setPose(savedPose); hand.root.position.copy(savedPos); hand.root.quaternion.copy(savedQ);
  return {frame: F, pose, clearance, gaps};
}

// A hand moving between holds: start on one, then ease toward others; apply() poses the hand and places its wrist.
const _tp = new THREE.Vector3(), _tq = new THREE.Quaternion(), _ts = new THREE.Vector3(), _one = new THREE.Vector3(1, 1, 1), _tm = new THREE.Matrix4();
export class HoldMix {
  constructor() { this.p = new THREE.Vector3(); this.q = new THREE.Quaternion(); this.pose = Pose.make(); }
  set(frame, pose) { frame.decompose(this.p, this.q, _ts); this.pose.set(pose); return this; }
  mix(frame, pose, t) { if (t > 0) { frame.decompose(_tp, _tq, _ts); this.p.lerp(_tp, t); this.q.slerp(_tq, t); Pose.lerp(this.pose, pose, t, this.pose); } return this; }
  apply(hand, toElbow) { hand.setPose(this.pose); hand.place(_tm.compose(this.p, this.q, _one), toElbow); }
}
