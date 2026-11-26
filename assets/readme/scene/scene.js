// README banner scene: a sectioned inline-four powertrain (block, liners,
// pistons, rods, crank, flywheel, gearbox gears, output shaft) rendered as a
// still with three.js, then annotated in SVG/HTML with drawing-style callouts
// for the seven input features of fuel_consumption.py. Values on the tags are
// the training-median row of the reference split; the readout in the title
// block is the monotone model's prediction for that row (see render.sh).
// Studio setup (lights, floor, contact shadow, grid, room reflections) follows
// the IQCR hero so the two repos share one look.
import * as THREE from "three";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";

const LIME = 0xC6F432;
const PAINT = 0xEDECE8;
const GRAPHITE = 0x242427;
const STEEL = 0x8e9096;

function radialTexture(inner, outer, size = 256, hold = 0) {
  const c = document.createElement("canvas");
  c.width = c.height = size;
  const g = c.getContext("2d");
  const grad = g.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
  grad.addColorStop(0, inner);
  if (hold > 0) grad.addColorStop(hold, inner);
  grad.addColorStop(1, outer);
  g.fillStyle = grad;
  g.fillRect(0, 0, size, size);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

// ---------------------------------------------------------------- renderer
const host = document.getElementById("host");
const canvas = host.querySelector("canvas");
const W = host.clientWidth, H = host.clientHeight;
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: "high-performance" });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setSize(W, H, false);
renderer.setClearColor(0x000000, 0);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
renderer.localClippingEnabled = true;

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(21, W / H, 10, 8000);
camera.position.set(1130, 740, 1980);
camera.lookAt(-95, 135, 0);

// section plane: everything in the "cut" group loses its z > 0 half so the
// bores, pistons, crank and gears read as a section view
const SECTION = new THREE.Plane(new THREE.Vector3(0, 0, -1), 0);

// ---------------------------------------------------------------- materials
const paint = new THREE.MeshPhysicalMaterial({ color: PAINT, roughness: 0.42, metalness: 0.0, clearcoat: 0.5, clearcoatRoughness: 0.3, envMapIntensity: 0.6, clippingPlanes: [SECTION], side: THREE.DoubleSide });
const castIron = new THREE.MeshStandardMaterial({ color: GRAPHITE, roughness: 0.55, metalness: 0.7, envMapIntensity: 0.8, clippingPlanes: [SECTION], side: THREE.DoubleSide });
const castIronSolid = new THREE.MeshStandardMaterial({ color: GRAPHITE, roughness: 0.55, metalness: 0.7, envMapIntensity: 0.8 });
const steel = new THREE.MeshStandardMaterial({ color: STEEL, roughness: 0.3, metalness: 0.95, envMapIntensity: 1.0 });
const liner = new THREE.MeshStandardMaterial({ color: 0x5c5e63, roughness: 0.35, metalness: 0.9, envMapIntensity: 0.9, clippingPlanes: [SECTION], side: THREE.DoubleSide });
const rubber = new THREE.MeshStandardMaterial({ color: 0x151517, roughness: 0.9, metalness: 0.1 });
const limeMat = new THREE.MeshStandardMaterial({ color: LIME, emissive: LIME, emissiveIntensity: 0.35, roughness: 0.5, metalness: 0.1 });

function mesh(geo, mat, x = 0, y = 0, z = 0, shadow = true) {
  const m = new THREE.Mesh(geo, mat);
  m.position.set(x, y, z);
  m.castShadow = shadow; m.receiveShadow = shadow;
  scene.add(m);
  return m;
}
const box = (w, h, d, mat, x, y, z) => mesh(new THREE.BoxGeometry(w, h, d), mat, x, y, z);
// cylinder whose axis runs along x
function xcyl(r, len, mat, x, y, z, open = false, seg = 48) {
  const m = mesh(new THREE.CylinderGeometry(r, r, len, seg, 1, open), mat, x, y, z);
  m.rotation.z = Math.PI / 2;
  return m;
}

// ---------------------------------------------------------------- engine
const CRANK_Y = 120, STROKE_R = 45, ROD_L = 150, DECK_Y = 355;  // deck = crank + stroke/2 + rod + piston, so TDC lands just under the deck
const BORES = [-165, -55, 55, 165];

// block, pan, head, valve cover (all sectioned)
box(440, 295, 200, castIron, 0, 207.5, 0);               // block, y 60..355
box(420, 60, 170, castIron, 0, 30, 0);                   // oil pan, y 0..60
box(440, 60, 200, castIron, 0, DECK_Y + 30, 0);          // head, y 355..415
box(400, 40, 170, paint, 0, DECK_Y + 80, 0);             // valve cover, y 415..455
box(440, 3, 204, steel, 0, DECK_Y, 0);                   // head gasket line
// end plates are solid so the section only opens the long side
box(14, 395, 200, castIronSolid, -227, 257.5, 0);
box(14, 395, 200, castIronSolid, 227, 257.5, 0);
// timing cover and water pump on the front end, starter on the bell housing
box(40, 330, 150, castIronSolid, -248, 225, 0);
xcyl(62, 44, castIronSolid, -250, CRANK_Y, 0);
xcyl(38, 60, castIronSolid, -262, 300, 40);
xcyl(30, 120, castIronSolid, 300, 50, -110);

// liners, pistons, rods, crank throws. Inline-four crank: 1 and 4 share a
// phase, 2 and 3 sit 180 degrees away.
const PHASE = [0.6, 0.6 + Math.PI, 0.6 + Math.PI, 0.6];
const crankGroup = new THREE.Group();
scene.add(crankGroup);
const anchors = {};
BORES.forEach((bx, i) => {
  // liner: open tube from just above the crank webs to the deck
  const l = mesh(new THREE.CylinderGeometry(44, 44, 120, 48, 1, true), liner, bx, DECK_Y - 60, 0);
  l.castShadow = false;
  const th = PHASE[i];
  const pinY = CRANK_Y + STROKE_R * Math.cos(th);
  const pinZ = STROKE_R * Math.sin(th);
  const pistonY = CRANK_Y + STROKE_R * Math.cos(th) + Math.sqrt(ROD_L * ROD_L - (STROKE_R * Math.sin(th)) ** 2);
  const piston = mesh(new THREE.CylinderGeometry(41, 41, 58, 48), steel, bx, pistonY + 10, 0);
  // ring grooves
  for (const dy of [22, 14, 6]) mesh(new THREE.TorusGeometry(41.2, 1.2, 8, 48), rubber, bx, pistonY + 10 + dy, 0, false).rotation.x = Math.PI / 2;
  // connecting rod: from piston pin to crank pin
  const from = new THREE.Vector3(bx, pistonY, 0), to = new THREE.Vector3(bx, pinY, pinZ);
  const len = from.distanceTo(to);
  const rod = mesh(new THREE.BoxGeometry(16, len, 24), steel, (from.x + to.x) / 2, (from.y + to.y) / 2, (from.z + to.z) / 2);
  rod.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), to.clone().sub(from).normalize());
  // crank throw: two webs and the crank pin
  for (const dx of [-32, 32]) {
    const web = mesh(new THREE.BoxGeometry(14, 2 * STROKE_R + 36, 44), castIronSolid, bx + dx, CRANK_Y, 0);
    web.rotation.x = -th;
    web.position.y = CRANK_Y + (STROKE_R / 2) * Math.cos(th);
    web.position.z = (STROKE_R / 2) * Math.sin(th);
  }
  xcyl(14, 52, steel, bx, pinY, pinZ);
  if (i === 0) anchors.piston = new THREE.Vector3(bx, pistonY + 36, 30);
});
// main journals between throws and the nose, plus the front pulley
for (const x of [-220, -110, 0, 110, 220]) xcyl(16, 52, steel, x, CRANK_Y, 0);
xcyl(12, 70, steel, -262, CRANK_Y, 0);
const pulley = xcyl(46, 18, castIronSolid, -290, CRANK_Y, 0);
mesh(new THREE.TorusGeometry(46, 3, 10, 64), rubber, -290, CRANK_Y, 0).rotation.y = Math.PI / 2;
anchors.crank = new THREE.Vector3(-298, CRANK_Y, 0);

// ---------------------------------------------------------------- gearbox
// flywheel inside a sectioned bell housing, then a sectioned case with two
// meshing gear pairs on the input and counter shafts, then the output flange
const flywheel = xcyl(92, 22, castIronSolid, 250, CRANK_Y, 0);
mesh(new THREE.TorusGeometry(92, 4, 10, 96), steel, 250, CRANK_Y, 0).rotation.y = Math.PI / 2;
const bell = mesh(new THREE.CylinderGeometry(110, 78, 90, 48, 1, true), castIron, 285, CRANK_Y, 0);
bell.rotation.z = -Math.PI / 2;
box(160, 150, 140, castIron, 410, 125, 0);               // case x 330..490
xcyl(12, 270, steel, 420, CRANK_Y + 20, 0);              // input shaft
xcyl(9, 190, steel, 430, CRANK_Y - 40, 0);               // counter shaft
function gear(r, x, y, teeth) {
  xcyl(r, 20, steel, x, y, 0);
  for (let k = 0; k < teeth; k++) {
    const a = (k / teeth) * Math.PI * 2;
    const t = mesh(new THREE.BoxGeometry(20, 7, 5), steel, x, y + (r + 2.5) * Math.cos(a), (r + 2.5) * Math.sin(a));
    t.rotation.x = -a;
  }
}
gear(34, 380, CRANK_Y + 20, 24); gear(26, 380, CRANK_Y - 40, 18);
gear(22, 460, CRANK_Y + 20, 16); gear(38, 460, CRANK_Y - 40, 28);
anchors.gear = new THREE.Vector3(410, 200, -40);
xcyl(11, 70, steel, 525, CRANK_Y + 20, 0);               // output shaft
const flange = xcyl(34, 12, castIronSolid, 562, CRANK_Y + 20, 0);
mesh(new THREE.TorusGeometry(26, 2, 8, 48), limeMat, 569, CRANK_Y + 20, 0).rotation.y = Math.PI / 2;
anchors.output = new THREE.Vector3(570, CRANK_Y + 20, 0);

// ---------------------------------------------------------------- manifolds
// intake plenum and runners on the rear top, exhaust runners low on the rear
const plenum = xcyl(28, 380, paint, 0, DECK_Y + 70, -150);
const tube = (pts, r, mat) => mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), 24, r, 14, false), mat, 0, 0, 0);
BORES.forEach((bx) => {
  tube([new THREE.Vector3(bx, DECK_Y + 70, -150), new THREE.Vector3(bx, DECK_Y + 55, -125), new THREE.Vector3(bx, DECK_Y + 36, -102)], 11, paint);
  tube([new THREE.Vector3(bx, DECK_Y - 25, -100), new THREE.Vector3(bx, 226, -140), new THREE.Vector3(bx * 0.7 + 60, 170, -180), new THREE.Vector3(200, 150, -190)], 12, castIronSolid);
});
tube([new THREE.Vector3(200, 150, -190), new THREE.Vector3(340, 120, -200), new THREE.Vector3(470, 110, -200)], 16, castIronSolid);
anchors.cover = new THREE.Vector3(120, DECK_Y + 100, -40);
// camshaft with lobes in the sectioned head
xcyl(11, 424, steel, 0, DECK_Y + 40, -22);
BORES.forEach((bx) => { for (const dx of [-16, 16]) { const lobe = mesh(new THREE.CylinderGeometry(17, 17, 12, 24), steel, bx + dx, DECK_Y + 40, -22); lobe.rotation.z = Math.PI / 2; lobe.position.y += 4; } });

// ---------------------------------------------------------------- chassis rails and mounts
box(960, 26, 36, castIronSolid, 190, -14, 150);
box(960, 26, 36, castIronSolid, 190, -14, -150);
for (const [x, z] of [[-150, 150], [150, 150], [-150, -150], [150, -150]]) {
  box(40, 30, 40, rubber, x, 15, z);
  box(60, 8, 50, steel, x, 34, z);
}
anchors.rail = new THREE.Vector3(-150, 20, 172);

// displacement dimension: across the four bores at the front of the deck
const dimA = new THREE.Vector3(BORES[0] - 44, DECK_Y - 2, 102);
const dimB = new THREE.Vector3(BORES[3] + 44, DECK_Y - 2, 102);

// ---------------------------------------------------------------- studio
const key = new THREE.DirectionalLight(0xfff0dc, 2.6);
key.position.set(500, 900, 700);
key.castShadow = true;
key.shadow.mapSize.set(2048, 2048);
key.shadow.radius = 4;
key.shadow.bias = -0.0005;
Object.assign(key.shadow.camera, { left: -900, right: 900, top: 900, bottom: -900, near: 200, far: 3000 });
scene.add(key);
const rim = new THREE.DirectionalLight(0xbcd0ff, 1.6);
rim.position.set(-700, 500, -600);
scene.add(rim);
const fill = new THREE.DirectionalLight(0xffffff, 0.45);
fill.position.set(-300, 250, 900);
scene.add(fill);

const floor = new THREE.Mesh(
  new THREE.CircleGeometry(2600, 72),
  new THREE.MeshStandardMaterial({ color: 0x0d0d0f, roughness: 0.96, metalness: 0.0, transparent: true, alphaMap: radialTexture("#ffffff", "#000000", 512, 0.18), envMapIntensity: 0.08 })
);
floor.rotation.x = -Math.PI / 2;
floor.position.y = -27;
floor.receiveShadow = true;
scene.add(floor);
const contact = new THREE.Mesh(
  new THREE.PlaneGeometry(1300, 700),
  new THREE.MeshBasicMaterial({ map: radialTexture("rgba(0,0,0,0.85)", "rgba(0,0,0,0)"), transparent: true, depthWrite: false })
);
contact.rotation.x = -Math.PI / 2;
contact.position.set(150, -26.4, 0);
scene.add(contact);
// calibration grid, 100 unit cells, very faint, plus lime reach rings
const pts = [];
for (let v = -1600; v <= 1600; v += 100) pts.push(v, -26, -1600, v, -26, 1600, -1600, -26, v, 1600, -26, v);
const gridGeo = new THREE.BufferGeometry();
gridGeo.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3));
scene.add(new THREE.LineSegments(gridGeo, new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.045 })));
const ringPts = [];
for (let r = 300; r <= 1200; r += 300) for (let k = 0; k < 128; k++) {
  const a0 = (k / 128) * Math.PI * 2, a1 = ((k + 1) / 128) * Math.PI * 2;
  ringPts.push(150 + r * Math.cos(a0), -25.8, r * Math.sin(a0), 150 + r * Math.cos(a1), -25.8, r * Math.sin(a1));
}
const ringGeo = new THREE.BufferGeometry();
ringGeo.setAttribute("position", new THREE.Float32BufferAttribute(ringPts, 3));
scene.add(new THREE.LineSegments(ringGeo, new THREE.LineBasicMaterial({ color: LIME, transparent: true, opacity: 0.11 })));

const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(renderer), 0.04).texture;
pmrem.dispose();

// ---------------------------------------------------------------- overlay
const svgNS = "http://www.w3.org/2000/svg";
const svg = host.querySelector("svg");
const el = (name, attrs, cls) => { const e = document.createElementNS(svgNS, name); for (const k in attrs) e.setAttribute(k, attrs[k]); if (cls) e.setAttribute("class", cls); svg.appendChild(e); return e; };
const project = (v) => { const p = v.clone().project(camera); return [(p.x * 0.5 + 0.5) * W, (-p.y * 0.5 + 0.5) * H]; };

function drawOverlay() {
  svg.innerHTML = "";
  // sheet frame with zone ticks, like a drawing border
  el("rect", { x: 14, y: 14, width: W - 28, height: H - 28 }, "frame");
  for (let i = 1; i < 8; i++) { const x = 14 + ((W - 28) * i) / 8; el("line", { x1: x, y1: 14, x2: x, y2: 22 }, "frame-tick"); el("line", { x1: x, y1: H - 14, x2: x, y2: H - 22 }, "frame-tick"); }
  "ABCDEFGH".split("").forEach((c, i) => { const x = 14 + ((W - 28) * (i + 0.5)) / 8; const t = el("text", { x, y: 32, "text-anchor": "middle" }, "frame-label"); t.textContent = c; });

  const tags = Array.from(host.querySelectorAll(".tag"));
  const tagW = (t) => t.offsetWidth, tagH = tags[0].offsetHeight, pitch = tagH + 8;
  const copy = host.querySelector(".copy"), tb = host.querySelector(".tb");

  // displacement: a real dimension line with extension lines and arrowheads
  const dimTag = tags.find((t) => t.dataset.anchor === "dim");
  const [ax, ay] = project(dimA), [bx, by] = project(dimB);
  const dy = 26;
  el("line", { x1: ax, y1: ay, x2: ax, y2: ay + dy + 6 }, "ext");
  el("line", { x1: bx, y1: by, x2: bx, y2: by + dy + 6 }, "ext");
  const ly = Math.max(ay, by) + dy;
  el("line", { x1: ax, y1: ly, x2: bx, y2: ly }, "dim");
  el("polygon", { points: `${ax},${ly} ${ax + 9},${ly - 3} ${ax + 9},${ly + 3}` }, "arrow");
  el("polygon", { points: `${bx},${ly} ${bx - 9},${ly - 3} ${bx - 9},${ly + 3}` }, "arrow");
  dimTag.style.transform = `translate(${((ax + bx) / 2 - tagW(dimTag) / 2).toFixed(1)}px,${(ly + 7).toFixed(1)}px)`;

  // the other six: left or right column by screen x, stacked without overlap
  const rest = tags.filter((t) => t !== dimTag);
  const screen = rest.map((t) => project(anchors[t.dataset.anchor]));
  const order = rest.map((_, i) => i).sort((a, b) => screen[a][0] - screen[b][0]);
  const pad = 48, top = 44;
  [order.slice(0, 3), order.slice(3)].forEach((side, s) => {
    const left = s === 0;
    const bottom = (left ? copy.offsetTop : tb.offsetTop) - 14 - tagH;
    side.sort((a, b) => screen[a][1] - screen[b][1]);
    const ys = side.map((i) => Math.min(bottom, Math.max(top, screen[i][1] - tagH / 2)));
    for (let k = 1; k < ys.length; k++) ys[k] = Math.max(ys[k], ys[k - 1] + pitch);
    ys[ys.length - 1] = Math.min(ys[ys.length - 1], bottom);
    for (let k = ys.length - 2; k >= 0; k--) ys[k] = Math.min(ys[k], ys[k + 1] - pitch);
    // leaders must not cross: swap the slots of any pair that would, until stable
    const startX = (i, k) => { const w = tagW(rest[i]); return left ? pad + w + 4 : W - pad - w - 4; };
    const cross = (p1, p2, p3, p4) => {
      const d = (a, b, c) => (c[0] - a[0]) * (b[1] - a[1]) - (b[0] - a[0]) * (c[1] - a[1]);
      return d(p1, p2, p3) * d(p1, p2, p4) < 0 && d(p3, p4, p1) * d(p3, p4, p2) < 0;
    };
    for (let pass = 0; pass < 6; pass++) {
      let swapped = false;
      for (let a = 0; a < side.length; a++) for (let b = a + 1; b < side.length; b++) {
        const ia = side[a], ib = side[b];
        if (cross([startX(ia, a), ys[a] + tagH / 2], screen[ia], [startX(ib, b), ys[b] + tagH / 2], screen[ib])) { side[a] = ib; side[b] = ia; swapped = true; }
      }
      if (!swapped) break;
    }
    side.forEach((i, k) => {
      const t = rest[i], w = tagW(t), tx = left ? pad : W - pad - w, ty = ys[k];
      t.style.transform = `translate(${tx.toFixed(1)}px,${ty.toFixed(1)}px)`;
      const [x, y] = screen[i];
      el("line", { x1: left ? tx + w + 4 : tx - 4, y1: ty + tagH / 2, x2: x, y2: y }, "leader");
      el("circle", { cx: x, cy: y, r: 3 }, "dot");
    });
  });
}

async function finish() {
  await document.fonts.ready;
  renderer.render(scene, camera);
  drawOverlay();
  await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
  host.dataset.ready = "1";
}
finish();
