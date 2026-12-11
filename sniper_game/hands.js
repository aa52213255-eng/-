// Gloved first-person hands with jointed fingers and posable grips.
// Hand space: wrist at the origin, fingers along +Y, palm facing +Z,
// thumb on +X for the right hand (side = 1) and -X for the left (side = -1).
import * as THREE from 'three';

function canvasTex(size, draw) {
  const c = document.createElement('canvas'); c.width = c.height = size;
  draw(c.getContext('2d'), size);
  const t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; return t;
}
// woven glove fabric: colour + bump
const weaveCol = canvasTex(256, (g, n) => {
  g.fillStyle = '#7a6d55'; g.fillRect(0, 0, n, n);
  for (let y = 0; y < n; y += 2) for (let x = 0; x < n; x += 2) {
    const v = ((x + y) / 2) % 2 ? 10 : -8, j = Math.random() * 14 - 7;
    g.fillStyle = `rgba(${v > 0 ? 255 : 0},${v > 0 ? 240 : 0},${v > 0 ? 210 : 0},${Math.abs(v + j) / 160})`; g.fillRect(x, y, 2, 2);
  }
  for (let i = 0; i < 40; i++) { g.fillStyle = `rgba(60,50,35,${Math.random() * .12})`; g.beginPath(); g.arc(Math.random() * n, Math.random() * n, 6 + Math.random() * 18, 0, 7); g.fill(); }
});
weaveCol.colorSpace = THREE.SRGBColorSpace; weaveCol.repeat.set(3, 3);
const weaveBump = canvasTex(128, (g, n) => {
  for (let y = 0; y < n; y += 2) for (let x = 0; x < n; x += 2) { const v = ((x >> 1) + (y >> 1)) % 2 ? 190 : 90; g.fillStyle = `rgb(${v},${v},${v})`; g.fillRect(x, y, 2, 2); }
});
weaveBump.repeat.set(6, 6);
const sleeveTex = canvasTex(256, (g, n) => {
  g.fillStyle = '#5b5a40'; g.fillRect(0, 0, n, n);
  for (let i = 0; i < 2500; i++) { g.fillStyle = `rgba(${Math.random() < .5 ? '30,30,15' : '140,135,95'},${Math.random() * .12})`; g.fillRect(Math.random() * n, Math.random() * n, 1 + Math.random() * 3, 1); }
  for (let i = 0; i < 7; i++) { const y = Math.random() * n; g.strokeStyle = 'rgba(25,25,12,.18)'; g.lineWidth = 2 + Math.random() * 3; g.beginPath(); g.moveTo(0, y); g.bezierCurveTo(n * .3, y + 14, n * .6, y - 10, n, y + 4); g.stroke(); }
});
sleeveTex.colorSpace = THREE.SRGBColorSpace; sleeveTex.repeat.set(2, 3);

const glove = new THREE.MeshStandardMaterial({map: weaveCol, bumpMap: weaveBump, bumpScale: .6, roughness: .92, color: 0xffffff});
const leather = new THREE.MeshStandardMaterial({color: 0x3c3328, roughness: .6, metalness: 0, bumpMap: weaveBump, bumpScale: .2});
const strap = new THREE.MeshStandardMaterial({color: 0x2c2a24, roughness: .85});
const sleeveMat = new THREE.MeshStandardMaterial({map: sleeveTex, bumpMap: sleeveTex, bumpScale: 1.2, roughness: 1, side: THREE.DoubleSide});

// rounded slab (super-ellipsoid): n = 2 is an ellipsoid, larger n is boxier
function blob(w, h, d, n = 3, ws = 24, hs = 16) {
  const g = new THREE.SphereGeometry(1, ws, hs), p = g.attributes.position, e = 2 / n;
  for (let i = 0; i < p.count; i++) {
    const x = p.getX(i), y = p.getY(i), z = p.getZ(i), f = v => Math.sign(v) * Math.abs(v) ** e;
    p.setXYZ(i, f(x) * w / 2, f(y) * h / 2, f(z) * d / 2);
  }
  g.computeVertexNormals(); return g;
}
// one finger bone: tapered capsule from r0 at the joint to r1 at the next joint, length L along +Y
function bone(L, r0, r1, flat = .86) {
  const pts = [];
  for (let i = 0; i <= 6; i++) { const a = -Math.PI / 2 + i / 6 * Math.PI / 2; pts.push(new THREE.Vector2(Math.cos(a) * r0, Math.sin(a) * r0)); }
  for (let i = 1; i <= 6; i++) { const a = i / 6 * Math.PI / 2; pts.push(new THREE.Vector2(Math.cos(a) * r1, L + Math.sin(a) * r1)); }
  pts[0].x = pts[pts.length - 1].x = 0;
  const g = new THREE.LatheGeometry(pts, 14); g.scale(1, 1, flat); g.computeVertexNormals(); return g;
}

//                 x(thumb side +)  y      lengths [proximal, middle, distal]   radii at each joint + tip
const FINGERS = [
  {x: .0285, y: .084, len: [.043, .026, .021], r: [.0108, .0099, .0089, .0080]},   // index
  {x: .0095, y: .088, len: [.047, .029, .023], r: [.0111, .0102, .0091, .0082]},   // middle
  {x: -.0095, y: .085, len: [.044, .028, .022], r: [.0106, .0097, .0087, .0078]},  // ring
  {x: -.0275, y: .077, len: [.035, .021, .019], r: [.0096, .0088, .0080, .0072]},  // little
];

// poses: curl of [knuckle, middle joint, tip joint] per finger, spread, thumb [swing out, flex base, flex mid, flex tip]
export const POSES = {
  grip:    {f: [[.55, .7, .35], [1.45, 1.5, .75], [1.5, 1.55, .8], [1.55, 1.5, .8]], spread: .005, thumb: [.15, .95, .45, .35]},
  knob:    {f: [[1.15, 1.25, .6], [1.3, 1.4, .75], [1.35, 1.45, .75], [1.4, 1.45, .75]], spread: .01, thumb: [.3, .85, .35, .3]},
  pinch:   {f: [[.75, .85, .45], [1.3, 1.45, .8], [1.45, 1.55, .85], [1.55, 1.5, .85]], spread: .005, thumb: [.45, .95, .3, .35]},
  support: {f: [[.5, .55, .3], [.55, .6, .35], [.6, .65, .35], [.65, .7, .4]], spread: .025, thumb: [.85, .25, .15, .1]},
  pistolR: {f: [[.3, .38, .2], [1.3, 1.45, .75], [1.36, 1.5, .78], [1.42, 1.5, .78]], spread: .003, thumb: [2.6, -.3, .06, .05], splay: 0},    // three fingers wrapped, index straight along the frame, thumb forward
  pistolRH: {f: [[.3, .38, .2], [1.3, 1.45, .75], [1.36, 1.5, .78], [1.42, 1.5, .78]], spread: .003, thumb: [1.1, 1.1, .55, .35], splay: .1},   // hip: thumb wrapped round the left side
  pistolRT: {f: [[.1, .28, .22], [1.3, 1.45, .75], [1.36, 1.5, .78], [1.42, 1.5, .78]], spread: .003, thumb: [2.6, -.3, .06, .05], splay: 0},   // same, finger on the trigger
  pistolL: {f: [[1.18, 1.3, .65], [1.22, 1.34, .68], [1.27, 1.38, .7], [1.32, 1.4, .7]], spread: .003, thumb: [2.7, -.3, .06, .05], splay: 0},   // support hand wrapped over the firing hand, thumb forward
  relax:   {f: [[.35, .5, .3], [.4, .55, .3], [.45, .6, .35], [.5, .6, .35]], spread: .05, thumb: [.6, .3, .2, .15]},
};

export function makeArm(side, parent) {
  const root = new THREE.Group(); parent.add(root);
  const hand = new THREE.Group(); root.add(hand);
  const add = (geo, mat, x, y, z, to = hand) => { const m = new THREE.Mesh(geo, mat); m.position.set(x, y, z); m.frustumCulled = false; to.add(m); return m; };

  // palm, heel pads and the back-of-hand knuckle guard
  add(blob(.084, .092, .03, 3.2), glove, 0, .043, 0);
  add(blob(.034, .046, .024, 2.2), glove, side * .022, .024, .008);              // thenar (thumb heel)
  add(blob(.03, .05, .018, 2.2), glove, -side * .026, .03, .006);               // hypothenar
  add(blob(.066, .02, .012, 2.6), leather, 0, .079, -.013);                     // knuckle pad
  add(blob(.07, .03, .006, 3), leather, 0, .05, .016);                          // palm reinforcement
  // cuff with velcro strap
  add(new THREE.CylinderGeometry(.032, .034, .05, 20), glove, 0, -.012, 0).scale.set(1, 1, .62);
  const st = add(new THREE.CylinderGeometry(.0345, .0355, .018, 20), strap, 0, -.008, 0); st.scale.set(1, 1, .66);
  add(new THREE.BoxGeometry(.024, .02, .006), strap, side * .01, -.008, -.022);

  // fingers: three joints each
  const joints = [];
  for (const F of FINGERS) {
    let at = new THREE.Group(); at.position.set(side * F.x, F.y, -.002); hand.add(at);
    const chain = [];
    for (let k = 0; k < 3; k++) {
      chain.push(at);
      add(bone(F.len[k], F.r[k], F.r[k + 1]), glove, 0, 0, 0, at);
      const next = new THREE.Group(); next.position.y = F.len[k]; at.add(next); at = next;
    }
    add(blob(F.r[3] * 2.1, F.r[3] * 2.6, F.r[3] * 1.4, 2.4), leather, 0, -.005, .004, chain[2]);  // grip pad on the fingertip
    joints.push(chain);
  }
  // thumb: metacarpal + two bones
  const tBase = new THREE.Group(); tBase.position.set(side * .03, .02, .012); hand.add(tBase);
  const tLen = [.036, .03, .026], tR = [.0128, .011, .0098, .0084], tj = [];
  let at = tBase;
  for (let k = 0; k < 3; k++) {
    const j = new THREE.Group(); at.add(j); tj.push(j);
    add(bone(tLen[k], tR[k], tR[k + 1], .9), glove, 0, 0, 0, j);
    at = new THREE.Group(); at.position.y = tLen[k]; j.add(at);
  }
  add(blob(.017, .02, .011, 2.4), leather, 0, -.006, .004, tj[2]);
  const pinch = new THREE.Group(); pinch.position.set(side * .03, .1, .035); hand.add(pinch);   // where a held round sits

  // sleeve: stretches from the wrist back to the elbow; soft wrinkles bunched near the cuff
  const sg = new THREE.CylinderGeometry(.045, .056, 1, 28, 40, true).translate(0, -.5, 0), sp = sg.attributes.position;
  const seed = Math.random() * 10;
  for (let i = 0; i < sp.count; i++) {
    const x = sp.getX(i), y = sp.getY(i), z = sp.getZ(i), a = Math.atan2(z, x), near = Math.exp(y * 6);  // y runs 0 .. -1
    const k = 1 + near * (.07 * Math.sin(y * 70 + Math.sin(a * 2 + seed) * 2.2) + .03 * Math.sin(a * 3 + y * 25 + seed)) + .015 * Math.sin(a * 5 + y * 9 + seed);
    sp.setXYZ(i, x * k, y, z * k);
  }
  sg.computeVertexNormals();
  const sleeve = new THREE.Mesh(sg, sleeveMat);
  sleeve.position.y = -.022; sleeve.scale.z = .8; sleeve.frustumCulled = false; root.add(sleeve);
  const cuffEdge = new THREE.Mesh(new THREE.TorusGeometry(.046, .004, 8, 28), sleeveMat); cuffEdge.rotation.x = Math.PI / 2; cuffEdge.position.y = -.022; cuffEdge.scale.y = .8; root.add(cuffEdge);

  const cur = JSON.parse(JSON.stringify(POSES.relax));
  const basis = new THREE.Matrix4(), X = new THREE.Vector3(), Y = new THREE.Vector3(), Z = new THREE.Vector3();
  return {
    root, pinch,
    // weights: {grip: w, knob: w, ...}; blended pose applied to every joint
    pose(weights) {
      let tot = 0; for (const k in weights) tot += weights[k];
      const f = [0, 1, 2, 3].map(() => [0, 0, 0]), th = [0, 0, 0, 0, 0]; let spread = 0;
      for (const k in weights) { const w = weights[k] / (tot || 1), P = POSES[k];
        P.f.forEach((c, i) => c.forEach((v, j) => f[i][j] += v * w)); P.thumb.forEach((v, j) => th[j] += v * w); th[4] += (P.splay ?? P.thumb[0] * .4) * w; spread += P.spread * w; }
      joints.forEach((chain, i) => { chain.forEach((j, k) => { j.rotation.x = f[i][k]; });
        chain[0].rotation.z = -side * Math.sign(FINGERS[i].x) * spread * (i === 1 ? .3 : 1) - side * (i - 1.5) * .008; });
      tBase.rotation.set(.25 + th[1] * .6, side * th[4], -side * (1.05 - th[0] * .55));   // th[4]: sideways splay (a pose may set it with `splay`)
      tj[0].rotation.x = th[1] * .25; tj[1].rotation.x = th[2]; tj[2].rotation.x = th[3];
      Object.assign(cur, {f, thumb: th, spread});
    },
    // put the palm on `target` (camera space), forearm toward `elbow`, palm facing `palmDir`
    place(target, elbow, palmDir, reach = .05) {
      Y.subVectors(target, elbow).normalize();
      Z.copy(palmDir).addScaledVector(Y, -palmDir.dot(Y)).normalize();
      X.crossVectors(Y, Z);
      basis.makeBasis(X, Y, Z); root.quaternion.setFromRotationMatrix(basis);
      root.position.copy(target).addScaledVector(Y, -reach).addScaledVector(Z, -.03);
      const d = root.position.distanceTo(elbow); sleeve.scale.y = Math.max(.25, d + .1);
    },
  };
}
