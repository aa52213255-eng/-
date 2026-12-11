// Bare first-person hands with jointed fingers, posable grips, and a solver that
// closes the fingers onto an object (given as a distance function) until they touch it.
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

// skin: warm base, soft mottling and faint pores
const skinCol = canvasTex(256, (g, n) => {
  g.fillStyle = '#c99377'; g.fillRect(0, 0, n, n);
  for (let i = 0; i < 70; i++) { const r = 10 + Math.random() * 30; const gr = g.createRadialGradient(0, 0, 0, 0, 0, r);
    gr.addColorStop(0, Math.random() < .5 ? 'rgba(190,105,90,.10)' : 'rgba(235,195,165,.10)'); gr.addColorStop(1, 'rgba(0,0,0,0)');
    g.save(); g.translate(Math.random() * n, Math.random() * n); g.fillStyle = gr; g.fillRect(-r, -r, 2 * r, 2 * r); g.restore(); }
  for (let i = 0; i < 1800; i++) { g.fillStyle = `rgba(110,60,45,${Math.random() * .07})`; g.fillRect(Math.random() * n, Math.random() * n, 1, 1); }
});
skinCol.colorSpace = THREE.SRGBColorSpace; skinCol.repeat.set(2, 2);
const skinBump = canvasTex(128, (g, n) => { g.fillStyle = '#808080'; g.fillRect(0, 0, n, n);
  for (let i = 0; i < 1400; i++) { const v = 90 + Math.random() * 80 | 0; g.fillStyle = `rgb(${v},${v},${v})`; g.fillRect(Math.random() * n, Math.random() * n, 1 + Math.random() * 1.5, 1); } });
skinBump.repeat.set(5, 5);
const glove = new THREE.MeshStandardMaterial({map: skinCol, bumpMap: skinBump, bumpScale: .35, roughness: .62, color: 0xffffff});   // bare skin
const nail = new THREE.MeshStandardMaterial({color: 0xe6bfae, roughness: .32});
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

//                 x(thumb side +)  y      lengths [proximal, middle, distal]   radii at each joint + tip  (short, solid fingers)
const FINGERS = [
  {x: .0285, y: .084, len: [.035, .021, .017], r: [.0107, .0099, .0090, .0083]},   // index
  {x: .0095, y: .087, len: [.038, .023, .018], r: [.0110, .0102, .0092, .0084]},   // middle
  {x: -.0095, y: .085, len: [.036, .022, .017], r: [.0105, .0097, .0088, .0080]},  // ring
  {x: -.0275, y: .078, len: [.029, .017, .015], r: [.0095, .0088, .0081, .0074]},  // little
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
  // wrist: a rounded heel of the hand that blends into the forearm
  add(blob(.06, .06, .036, 2.3), glove, 0, -.004, -.002);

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
    add(blob(F.r[3] * 1.55, F.len[2] * .62, F.r[3] * .5, 2.6), nail, 0, F.len[2] * .66, -F.r[3] * .7, chain[2]);   // fingernail
    add(blob(.017, .014, .009, 2.2), glove, side * F.x, F.y - .006, -.011);                                    // knuckle
    joints.push(chain);
  }
  // thumb: metacarpal + two bones
  const tBase = new THREE.Group(); tBase.position.set(side * .03, .02, .012); hand.add(tBase);
  const tLen = [.033, .026, .022], tR = [.013, .0115, .0103, .0092], tj = [];
  let at = tBase;
  for (let k = 0; k < 3; k++) {
    const j = new THREE.Group(); at.add(j); tj.push(j);
    add(bone(tLen[k], tR[k], tR[k + 1], .9), glove, 0, 0, 0, j);
    at = new THREE.Group(); at.position.y = tLen[k]; j.add(at);
  }
  add(blob(.0145, .016, .005, 2.6), nail, 0, .015, -.008, tj[2]);   // thumbnail
  const pinch = new THREE.Group(); pinch.position.set(side * .03, .1, .035); hand.add(pinch);   // where a held round sits

  // sleeve: stretches from the wrist back to the elbow; soft wrinkles bunched near the cuff
  const sg = new THREE.CylinderGeometry(.04, .052, 1, 28, 40, true).translate(0, -.5, 0), sp = sg.attributes.position;
  const seed = Math.random() * 10;
  for (let i = 0; i < sp.count; i++) {
    const x = sp.getX(i), y = sp.getY(i), z = sp.getZ(i), a = Math.atan2(z, x), near = Math.exp(y * 6);  // y runs 0 .. -1
    const k = 1 + near * (.07 * Math.sin(y * 70 + Math.sin(a * 2 + seed) * 2.2) + .03 * Math.sin(a * 3 + y * 25 + seed)) + .015 * Math.sin(a * 5 + y * 9 + seed);
    sp.setXYZ(i, x * k, y, z * k);
  }
  sg.computeVertexNormals();
  // the forearm is its own piece: it runs from the wrist to the elbow, so the wrist can bend
  const fore = new THREE.Group(); parent.add(fore);
  const arm = new THREE.Mesh(new THREE.CylinderGeometry(.027, .033, .2, 20, 1, true).translate(0, -.1, 0), glove); arm.scale.z = .72; arm.frustumCulled = false; fore.add(arm);
  const wristBall = new THREE.Mesh(blob(.05, .04, .034, 2.2), glove); wristBall.frustumCulled = false; fore.add(wristBall);
  const sleeve = new THREE.Mesh(sg, sleeveMat);
  sleeve.position.y = -.075; sleeve.scale.z = .8; sleeve.frustumCulled = false; fore.add(sleeve);
  const cuffEdge = new THREE.Mesh(new THREE.TorusGeometry(.041, .004, 8, 28), sleeveMat); cuffEdge.rotation.x = Math.PI / 2; cuffEdge.position.y = -.075; cuffEdge.scale.y = .8; fore.add(cuffEdge);
  let shown = true; Object.defineProperty(root, 'visible', {get: () => shown, set: v => { shown = v; fore.visible = v; }});
  const elbowAt = new THREE.Vector3(0, -.5, .2), wristAt = new THREE.Vector3(), Yd = new THREE.Vector3(0, -1, 0);
  const aimFore = () => {
    wristAt.set(0, -.012, -.002).applyQuaternion(root.quaternion).add(root.position);
    const d = tmpV.subVectors(elbowAt, wristAt), len = d.length();
    fore.position.copy(wristAt); fore.quaternion.setFromUnitVectors(Yd, d.divideScalar(len)); sleeve.scale.y = Math.max(.25, len + .1);
  };

  const cur = JSON.parse(JSON.stringify(POSES.relax));
  // ---- contact solver: everything here works in hand space, then maps points to the world once
  const fp = new THREE.Vector3(), fq = new THREE.Quaternion(), fs = new THREE.Vector3();
  const wp = new THREE.Vector3(), M = new THREE.Matrix4(), tmpQ = new THREE.Quaternion(), tmpV = new THREE.Vector3();
  const sdfAt = (sdf, x, y, z) => sdf(wp.set(x, y, z).applyMatrix4(M));
  // does any sample on segments k..2 of finger i (spread s, base b, angles A) come closer than its radius?
  function fingerHits(sdf, F, b, s, A, k0) {
    const cs = Math.cos(s), sn = Math.sin(s);
    let x = b.x, y = b.y, z = b.z, c = 0, worst = 1;
    for (let k = 0; k < 3; k++) {
      c += A[k]; const dy = Math.cos(c), dz = Math.sin(c), L = F.len[k] + (k === 2 ? F.r[3] * .6 : 0);
      const dx = -sn * dy, dyy = cs * dy;
      if (k >= k0) for (const t of [.35, .7, 1]) {
        const r = F.r[k] + (F.r[k + 1] - F.r[k]) * Math.min(1, t);
        const d = sdfAt(sdf, x + dx * L * t, y + dyy * L * t, z + dz * L * t) - r - .0008; if (d < worst) worst = d;
      }
      x += dx * F.len[k]; y += dyy * F.len[k]; z += dz * F.len[k];
    }
    return worst;
  }
  function thumbHits(sdf, A, k0) {
    tmpQ.setFromEuler(tBase.rotation); let c = 0, p = tBase.position.clone(), worst = 1;
    for (let k = 0; k < 3; k++) {
      c += A[k]; tmpV.set(0, Math.cos(c), Math.sin(c)).applyQuaternion(tmpQ);
      if (k >= k0) for (const t of [.4, .8, 1.15]) {
        const d = sdfAt(sdf, p.x + tmpV.x * tLen[k] * t, p.y + tmpV.y * tLen[k] * t, p.z + tmpV.z * tLen[k] * t) - tR[k] - .0008; if (d < worst) worst = d;
      }
      p.addScaledVector(tmpV, tLen[k]);
    }
    return worst;
  }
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
      elbowAt.copy(elbow); aimFore();
    },
    // close the hand on an object. sdf(worldPoint) -> signed distance (m).
    // wrap[i]: finger i closes until it touches; otherwise it keeps its pose but backs off if it would go in.
    // The palm is first slid along its normal so it rests on the surface.
    conform(sdf, wrap = [true, true, true, true], weight = 1, slide = true, fingerDir = null, fingersOnly = false) {
      if (weight <= 0) return;
      root.updateMatrixWorld(true);
      if (!fingersOnly) {
      // turn the palm flat onto the surface: palm normal = -surface normal, fingers keep their heading
      const pc = new THREE.Vector3(), n = new THREE.Vector3(), e = .0015, pq = new THREE.Quaternion();
      const settle = () => {
      for (let it = 0; it < 3; it++) {
        const c = root.localToWorld(pc.set(0, .052, .0155));
        n.set(sdf(tmpV.copy(c).setX(c.x + e)) - sdf(tmpV.copy(c).setX(c.x - e)), sdf(tmpV.copy(c).setY(c.y + e)) - sdf(tmpV.copy(c).setY(c.y - e)),
              sdf(tmpV.copy(c).setZ(c.z + e)) - sdf(tmpV.copy(c).setZ(c.z - e)));
        if (n.lengthSq() < 1e-12) break;
        n.normalize().applyQuaternion(root.parent.getWorldQuaternion(pq).invert());   // to the parent's (camera's) space
        const before = root.position.clone().add(new THREE.Vector3(0, .052, .0155).applyQuaternion(root.quaternion));
        const Zn = n.clone().negate(), Yc = fingerDir ? fingerDir.clone().applyQuaternion(root.parent.getWorldQuaternion(pq)).normalize() : new THREE.Vector3(0, 1, 0).applyQuaternion(root.quaternion);
        const Yn = Yc.addScaledVector(Zn, -Yc.dot(Zn)).normalize(), Xn = new THREE.Vector3().crossVectors(Yn, Zn);
        const target = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(Xn, Yn, Zn));
        root.quaternion.slerp(target, weight);
        const after = root.position.clone().add(new THREE.Vector3(0, .052, .0155).applyQuaternion(root.quaternion));
        root.position.add(before.sub(after)); root.updateMatrixWorld(true);
      }
      const PALM_PTS = [[-.028, .03], [0, .03], [.028, .03], [-.028, .062], [0, .062], [.028, .062], [-.024, .082], [.024, .082]];
      for (let it = 0; it < 4; it++) {                 // slide the palm onto the surface (out if it went in, in if it floats)
        M.copy(root.matrixWorld); let dmin = 1;
        for (const [x, y] of PALM_PTS) dmin = Math.min(dmin, sdfAt(sdf, x, y, .0155));
        dmin = Math.min(dmin, sdfAt(sdf, side * .022, .024, .02), sdfAt(sdf, -side * .026, .03, .015));
        const move = Math.max(-.03, Math.min(.025, dmin - .0012)) * weight, zAxis = new THREE.Vector3(0, 0, 1).applyQuaternion(root.quaternion);
        if (Math.abs(move) < .0002) break;
        root.position.addScaledVector(zAxis, move); root.updateMatrixWorld(true);
      }
      };
      settle();
      // slide the hand along its fingers until the knuckle line sits at the edge of the surface,
      // so the fingers have an edge to wrap round (a palm in the middle of a flat side cannot close)
      if (slide) {
        const yAxis = new THREE.Vector3(0, 1, 0).applyQuaternion(root.quaternion), start = root.position.clone();
        let best = 0;
        for (let t = -.03; t <= .045; t += .0025) {
          root.position.copy(start).addScaledVector(yAxis, t); root.updateMatrixWorld(true); M.copy(root.matrixWorld);
          if (sdfAt(sdf, 0, .079, .0155) < .004 && sdfAt(sdf, 0, .06, .0155) < .004) best = t;
        }
        root.position.copy(start).addScaledVector(yAxis, best * weight); root.updateMatrixWorld(true);
        settle();
      }
      }
      M.copy(root.matrixWorld);
      const LO = [.08, .08, .05], HI = [1.75, 1.95, 1.45], STEP = .05;
      joints.forEach((chain, i) => {
        const F = FINGERS[i], b = chain[0].position, s = chain[0].rotation.z, A = chain.map(j => j.rotation.x), P = A.slice();
        if (wrap[i]) {
          for (let k = 0; k < 3; k++) {                // classic grasp closing: bend each joint until the finger touches
            for (let j = k; j < 3; j++) A[j] = LO[j];
            let a = LO[k];
            while (a < HI[k]) { A[k] = a + STEP; if (fingerHits(sdf, F, b, s, A, k) < 0) break; a += STEP; }
            A[k] = a;
          }
        } else {
          for (let k = 0; k < 3; k++) { let g = 0; while (fingerHits(sdf, F, b, s, A, k) < 0 && g++ < 20) A[k] -= STEP; }
        }
        chain.forEach((j, k) => { j.rotation.x = P[k] + (A[k] - P[k]) * weight; });
      });
      const TA = tj.map(j => j.rotation.x), TP = TA.slice();
      for (let k = 0; k < 3; k++) { let g = 0; while (thumbHits(sdf, TA, k) < 0 && g++ < 24) TA[k] -= STEP; }
      tj.forEach((j, k) => { j.rotation.x = TP[k] + (TA[k] - TP[k]) * weight; });
      aimFore();
    },
    // remember the hand exactly as it is now, relative to `ref` (the gun): transform and every joint angle
    capture(ref) {
      root.updateMatrixWorld(true); ref.updateMatrixWorld(true);
      return {m: new THREE.Matrix4().copy(ref.matrixWorld).invert().multiply(root.matrixWorld),
        f: joints.map(c => c.map(j => [j.rotation.x, j.rotation.z])), tb: [tBase.rotation.x, tBase.rotation.y, tBase.rotation.z], t: tj.map(j => j.rotation.x)};
    },
    // move toward a captured grip by weight w (1 = locked to the gun, rigid with it). No solving, so nothing can jitter.
    follow(ref, cap, w = 1, elbow = null) {
      ref.updateMatrixWorld(true); root.parent.updateMatrixWorld(true);
      M.copy(root.parent.matrixWorld).invert().multiply(ref.matrixWorld).multiply(cap.m); M.decompose(fp, fq, fs);
      if (w >= 1) { root.position.copy(fp); root.quaternion.copy(fq); } else { root.position.lerp(fp, w); root.quaternion.slerp(fq, w); }
      joints.forEach((c, i) => c.forEach((j, k) => { j.rotation.x += (cap.f[i][k][0] - j.rotation.x) * w; j.rotation.z += (cap.f[i][k][1] - j.rotation.z) * w; }));
      tBase.rotation.set(tBase.rotation.x + (cap.tb[0] - tBase.rotation.x) * w, tBase.rotation.y + (cap.tb[1] - tBase.rotation.y) * w, tBase.rotation.z + (cap.tb[2] - tBase.rotation.z) * w);
      tj.forEach((j, k) => { j.rotation.x += (cap.t[k] - j.rotation.x) * w; });
      if (elbow) elbowAt.copy(elbow); aimFore();
    },
    // finger and thumb angles only (for an object the hand itself carries)
    fingers(cap) { joints.forEach((c, i) => c.forEach((j, k) => { j.rotation.x = cap.f[i][k][0]; j.rotation.z = cap.f[i][k][1]; })); tBase.rotation.set(...cap.tb); tj.forEach((j, k) => { j.rotation.x = cap.t[k]; }); },
    bend(i, add) { joints[i].forEach((j, k) => { j.rotation.x += add[k]; }); },   // extra curl on one finger (trigger pull)
    // worst penetration (m, negative = inside) of fingers, thumb and palm, for checks
    clearance(sdf, detail) {
      root.updateMatrixWorld(true); M.copy(root.matrixWorld); let w = 1;
      if (detail) return {f: joints.map((chain, i) => +fingerHits(sdf, FINGERS[i], chain[0].position, chain[0].rotation.z, chain.map(j => j.rotation.x), 0).toFixed(4)),
        th: +thumbHits(sdf, tj.map(j => j.rotation.x), 0).toFixed(4), palm: [[-.028, .03], [0, .045], [.028, .03], [0, .075]].map(([x, y]) => +sdfAt(sdf, x, y, .0155).toFixed(4)),
        ang: joints.map(c => c.map(j => +j.rotation.x.toFixed(2)))};
      joints.forEach((chain, i) => { w = Math.min(w, fingerHits(sdf, FINGERS[i], chain[0].position, chain[0].rotation.z, chain.map(j => j.rotation.x), 0)); });
      w = Math.min(w, thumbHits(sdf, tj.map(j => j.rotation.x), 0));
      for (const [x, y] of [[-.028, .03], [0, .045], [.028, .03], [0, .075]]) w = Math.min(w, sdfAt(sdf, x, y, .0155));
      return w;
    },
  };
}
