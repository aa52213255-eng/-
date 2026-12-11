// How each weapon is held. Every hold is solved once from the weapon's shape (a distance function) and stored as
// {frame, pose}: the wrist frame in the space of the thing being held, and the joint angles. Nothing here runs per frame.
// Weapon model space (metres): +X toward the muzzle / blade tip, +Y up, +Z to the shooter's right.
import * as THREE from 'three';
import {Pose, gripFrame, solveGrip} from './hands.js';

const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
// rounded box: centre c, half size h, edge radius r
function box(p, cx, cy, cz, hx, hy, hz, r = 0) {
  const x = Math.abs(p.x - cx) - hx + r, y = Math.abs(p.y - cy) - hy + r, z = Math.abs(p.z - cz) - hz + r;
  return Math.hypot(Math.max(x, 0), Math.max(y, 0), Math.max(z, 0)) + Math.min(Math.max(x, y, z), 0) - r;
}
function capsule(p, ax, ay, az, bx, by, bz, r) {
  const dx = bx - ax, dy = by - ay, dz = bz - az, t = clamp(((p.x - ax) * dx + (p.y - ay) * dy + (p.z - az) * dz) / (dx * dx + dy * dy + dz * dz), 0, 1);
  return Math.hypot(p.x - ax - dx * t, p.y - ay - dy * t, p.z - az - dz * t) - r;
}

// pistol (pistol_sdf.json): distance to the side profile + half width, with rounded edges
export function pistolSdf(SD) {
  const bil = (a, fu, fv) => { const i = Math.min(SD.nu - 2, fu | 0), j = Math.min(SD.nv - 2, fv | 0), tu = fu - i, tv = fv - j, n = SD.nv;
    return (a[i * n + j] * (1 - tv) + a[i * n + j + 1] * tv) * (1 - tu) + (a[(i + 1) * n + j] * (1 - tv) + a[(i + 1) * n + j + 1] * tv) * tu; };
  return p => { const S = SD.S, fu = (SD.XC - p.x / S - SD.u0) / SD.h, fv = (SD.YB - p.y / S - SD.v0) / SD.h;
    const cu = clamp(fu, 0, SD.nu - 1.001), cv = clamp(fv, 0, SD.nv - 1.001);
    const d = bil(SD.d, cu, cv) + Math.hypot(fu - cu, fv - cv) * SD.h, hw = bil(SD.hw, cu, cv), r = bil(SD.r, cu, cv);
    const qa = d + r, qb = Math.abs(p.z) / S - hw + r;
    return (Math.min(Math.max(qa, qb), 0) + Math.hypot(Math.max(qa, 0), Math.max(qb, 0)) - r) * S; };
}
// rifle (rifle_sdf.json): the stock as a loft of rounded sections, the trigger guard, and the barrel / receiver above it
export function rifleSdf(RS, meta) {
  const tbl = (T, x) => { if (x <= T[0][0]) return T[0][1]; for (let i = 1; i < T.length; i++) if (x <= T[i][0]) { const [x0, y0] = T[i - 1], [x1, y1] = T[i]; return y0 + (y1 - y0) * (x - x0) / (x1 - x0); } return T[T.length - 1][1]; };
  const ay = meta.axis[1];
  return p => { const S = RS.S, px = p.x / S + RS.C[0], py = -p.y / S + RS.C[1], pz = p.z / S;
    const x = clamp(px, 22, 557), top = tbl(RS.TOP, x), bot = tbl(RS.BOT, x), hw = tbl(RS.WID, x), n = tbl(RS.POW, x);
    const hy = (bot - top) / 2, u = Math.abs(py - (top + bot) / 2) / hy, v = Math.abs(pz) / hw;
    let d = ((u ** n + v ** n) ** (1 / n) - 1) * Math.min(hy, hw) + Math.abs(px - x);
    const [g0, g1, g2, g3, gz] = RS.guard, gx = Math.max(g0 - px, px - g1, 0), gy = Math.max(g2 - py, py - g3, 0), gzz = Math.max(Math.abs(pz) - gz, 0);
    const inG = Math.max(g0 - px, px - g1, g2 - py, py - g3, Math.abs(pz) - gz);
    d = Math.min(d, inG > 0 ? Math.hypot(gx, gy, gzz) : inG) * S;
    return Math.min(d, capsule(p, -.2, ay, 0, .02, ay, 0, .017), capsule(p, .02, ay, 0, .62, ay, 0, .0125)); };
}
// knife: handle, guard and blade as rounded boxes (knife space: +X tip, handle behind the origin)
export const KNIFE_GRIP = [-.074, 0, 0];           // middle of the handle
export const knifeSdf = p => Math.min(box(p, -.074, -.001, 0, .062, .0165, .0115, .007), box(p, -.0028, -.0071, 0, .0103, .0269, .008, .003), box(p, .088, -.0008, 0, .088, .0178, .0024, .001));
// a hand as an obstacle for the other hand (spheres in the weapon's space)
const spheresSdf = list => p => { let d = Infinity; for (const s of list) d = Math.min(d, p.distanceTo(s.p) - s.r); return d; };
const inSpace = (hand, pose, frame) => { const keep = Pose.make(...hand.pose), pos = hand.root.position.clone(), q = hand.root.quaternion.clone();
  hand.root.position.set(0, 0, 0); hand.root.quaternion.identity(); hand.setPose(pose);
  const out = hand.spheres().map(s => ({r: s.r, p: s.p.applyMatrix4(frame)}));
  hand.setPose(keep); hand.root.position.copy(pos); hand.root.quaternion.copy(q); return out; };

// The holds as data. at: where the centre of the palm goes; fingers: which way the open fingers point; back: which way the back of the hand faces
// (all in the space of the thing held). fingers / limit / thumb / seat are passed to solveGrip.
export const SPEC = {
  pistol: {
    // firing hand: palm on the right side of the grip and round the backstrap, web high under the tang,
    // three fingers round the front strap, index straight along the frame, thumb forward on the left side
    fire: {at: [-.084, .062, .018], fingers: [.88, -.38, .3], back: [-.3, -.05, .88], seat: false,
      reach: {index: {tip: [.02, .1, .0245], aim: [1, .05, -.05]}, thumb: {tip: [-.04, .1, -.03], aim: [1, .05, 0]}}},
    trigger: {tip: [-.011, .089, .006], aim: [.2, -.3, -1]},   // index finger when it is on the trigger
    // support hand: wraps over the firing hand's fingers from the left, thumb forward under the slide
    support: {at: [-.06, .055, -.03], fingers: [.8, -.45, -.3], back: [.2, -.1, -1],
      reach: {thumb: {tip: [.02, .09, -.026], aim: [1, 0, 0]}}},
    // magazine in the left hand (space: magazine base at the origin, +Y up the magazine, +X its front): palm on its left side, fingers round the front
    mag: {at: [0, -.02, -.0105], fingers: [.9, .2, -.15], back: [.1, 0, -1], reach: {thumb: {tip: [-.012, .0, .016], aim: [.6, .5, .6]}}},
    // racking the slide: left hand over the top of the rear of the slide, fingers down the right side, thumb down the left
    rack: {at: [-.058, .1385, .002], fingers: [.15, 0, .99], back: [0, 1, 0], reach: {thumb: {tip: [-.05, .122, -.0225], aim: [.5, -.8, 0]}}},
  },
  rifle: {
    // firing hand on the wrist of the stock: palm on the right side behind the grip, fingers round the front of the grip to the left, thumb over the top,
    // index finger straight along the stock above the trigger guard (positions are relative to meta.grip)
    grip: {at: [-.027, -.003, .004], fingers: [.75, -.66, .2], back: [-.2, 0, .98],
      reach: {index: {tip: [.083, .017, .008], aim: [1, .2, -.2]}, thumb: {tip: [-.007, .052, -.029], aim: [.6, -.2, -.7]}}},
    trigger: {tip: [.088, -.012, -.014], aim: [.3, -.5, -1]},
    // support hand under the fore-end: back of the hand down, fingers up the right side, thumb up the left (relative to meta.fore)
    fore: {at: [0, .003, .006], fingers: [.3, 0, .95], back: [0, -1, 0], reach: {thumb: {tip: [.035, .045, -.021], aim: [.5, .85, 0]}}},
    // bolt knob held by thumb and two fingers (space: origin at the ball of the knob)
    knob: {at: [-.03, -.05, .04], fingers: [.45, .6, -.66], back: [.3, -.7, .6], seat: false,
      limit: {ring: [1.3, 1.5, .9], pinky: [1.4, 1.6, 1]},
      reach: {index: {tip: [.0125, .003, .002]}, middle: {tip: [.009, -.01, .009]}, thumb: {tip: [-.0135, 0, .004]}}},
    // a cartridge held from the right: two fingertips on top of it, thumb underneath (space: the cartridge, +X toward the bullet)
    pinch: {at: [-.01, .018, .078], fingers: [.1, -.1, -.99], back: [0, 1, -.1], seat: false,
      limit: {ring: [1.3, 1.6, 1], pinky: [1.4, 1.6, 1]},
      reach: {index: {tip: [.01, .0065, -.007]}, middle: {tip: [-.012, .0065, -.007]}, thumb: {tip: [0, -.0065, .007]}}},
    // box magazine in the left hand (space: centre of the magazine): palm under it, fingers up the right side, thumb up the left
    mag: {at: [0, -.04, 0], fingers: [.2, 0, .98], back: [0, -1, 0], reach: {thumb: {tip: [.01, -.005, -.021], aim: [.4, .9, 0]}}},
  },
  knife: {
    // hammer grip: palm on one flat of the handle, fingers round the belly (edge side) to the other flat, thumb round the spine,
    // blade out of the thumb side, forearm leaving along the spine side
    hold: {at: [-.074, 0, .0115], fingers: [0, -1, 0], back: [0, 0, 1], reach: {thumb: {tip: [-.05, -.002, -.0195], aim: [.7, -.6, -.2]}}},
  },
};
const shift = (T, o) => T && {...T, tip: T.tip.map((v, i) => v + o[i])};
const solve = (hand, sdf, s, origin = [0, 0, 0], extra = {}) => { const reach = {}; for (const k in s.reach) reach[k] = shift(s.reach[k], origin);
  return solveGrip(hand, sdf, gripFrame(hand, s.at.map((v, i) => v + origin[i]), s.fingers, s.back), {limit: s.limit, seat: s.seat, reach: {...reach, ...extra}}); };

export function pistolHolds(R, L, SD, meta) {
  const gun = pistolSdf(SD), ax = meta.magAxis, P = SPEC.pistol;
  const fire = solve(R, gun, P.fire), fireTrigger = solve(R, gun, P.fire, [0, 0, 0], {index: P.trigger});
  const fireHand = spheresSdf(inSpace(R, fire.pose, fire.frame));
  const support = solve(L, p => Math.min(gun(p), fireHand(p)), P.support);
  // magazine space -> gun space: origin at the magazine well, +Y up the magazine
  const magBasis = new THREE.Matrix4().makeBasis(new THREE.Vector3(-ax[1], ax[0], 0), new THREE.Vector3(-ax[0], -ax[1], 0), new THREE.Vector3(0, 0, 1));
  const mag = solve(L, p => box(p, 0, .03, 0, .0155, .075, .0105, .004), P.mag); mag.frame.premultiply(magBasis);   // -> wrist frame at the magazine well, gun axes
  const rack = solve(L, gun, P.rack);
  return {fire, fireTrigger, support, mag, rack};
}

export function rifleHolds(R, L, RS, meta) {
  const gun = rifleSdf(RS, meta), P = SPEC.rifle;
  const grip = solve(R, gun, P.grip, meta.grip), gripTrigger = solve(R, gun, P.grip, meta.grip, {index: shift(P.trigger, meta.grip)});
  const fore = solve(L, gun, P.fore, meta.fore);
  const knob = solve(R, p => Math.min(p.length() - .0115, capsule(p, 0, 0, 0, -.002, .045, -.022, .0055)), P.knob);
  const pinch = solve(R, p => capsule(p, -.026, 0, 0, .042, 0, 0, .0058), P.pinch);
  const mag = solve(L, p => box(p, 0, 0, 0, .033, .04, .012, .004), P.mag);
  return {grip, gripTrigger, fore, knob, pinch, mag};
}

export function knifeHolds(R) {
  const hold = solve(R, knifeSdf, SPEC.knife.hold);
  const loose = {frame: hold.frame, pose: Pose.lerp(hold.pose, Pose.relaxed(), .55)};      // fingers opened while the knife spins through them
  return {hold, loose};
}
