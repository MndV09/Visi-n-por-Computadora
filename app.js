/* app.js (sin imports ni módulos)
   - Detección con Haar (face/eye/smile)
   - Frames desde canvas (sin cv.VideoCapture)
   - Cejas: fondo + píxeles activos (rápido y sensible)
*/

// =========== Cascades ===========
const CascadeStore = {
  files: [
    { url: "https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/haarcascade_frontalface_default.xml", name: "haarcascade_frontalface_default.xml" },
    { url: "https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/haarcascade_eye_tree_eyeglasses.xml", name: "haarcascade_eye_tree_eyeglasses.xml" },
    { url: "https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/haarcascade_smile.xml", name: "haarcascade_smile.xml" }
  ],
  loaded: false
};

async function loadCascadeToFS(url, dstName) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`No se pudo descargar ${url}`);
  const buf = await res.arrayBuffer();
  const data = new Uint8Array(buf);
  cv.FS_createDataFile("/", dstName, data, true, false, false);
}

async function loadAllCascades() {
  if (CascadeStore.loaded) return;
  for (const f of CascadeStore.files) await loadCascadeToFS(f.url, f.name);
  CascadeStore.loaded = true;
}

function createClassifier(xmlFile) {
  const c = new cv.CascadeClassifier();
  if (!c.load(xmlFile)) throw new Error(`No se pudo cargar ${xmlFile}`);
  return c;
}

const Haar = { face: null, eye: null, smile: null };

async function initDetectors() {
  await new Promise(res => { const ck = () => (typeof cv !== "undefined" && cv.Mat) ? res() : setTimeout(ck, 50); ck(); });
  await loadAllCascades();
  Haar.face  = createClassifier("haarcascade_frontalface_default.xml");
  Haar.eye   = createClassifier("haarcascade_eye_tree_eyeglasses.xml");
  Haar.smile = createClassifier("haarcascade_smile.xml");
  return true;
}

// =========== Detección de rasgos ===========
function detectFaceFeatures(srcGray) {
  const faces = new cv.RectVector();
  const msize = new cv.Size(0, 0);
  Haar.face.detectMultiScale(srcGray, faces, 1.1, 3, 0, msize, msize);
  if (faces.size() === 0) { faces.delete(); return null; }

  let faceRect = faces.get(0);
  for (let i = 1; i < faces.size(); i++) {
    const r = faces.get(i);
    if (r.width * r.height > faceRect.width * faceRect.height) faceRect = r;
  }

  const faceROI = srcGray.roi(faceRect);

  // OJOS
  const eyeRegion = new cv.Rect(0, 0, faceROI.cols, Math.floor(faceROI.rows * 0.55));
  const eyesROI = faceROI.roi(eyeRegion);
  const eyesRects = new cv.RectVector();
  Haar.eye.detectMultiScale(eyesROI, eyesRects, 1.1, 2, 0, msize, msize);

  const eyes = [];
  for (let i = 0; i < eyesRects.size(); i++) {
    const e = eyesRects.get(i);
    eyes.push(new cv.Rect(faceRect.x + e.x, faceRect.y + e.y, e.width, e.height));
  }

  // BOCA
  const mouthRegion = new cv.Rect(0, Math.floor(faceROI.rows * 0.55), faceROI.cols, Math.floor(faceROI.rows * 0.45));
  const mouthROI = faceROI.roi(mouthRegion);
  const mouthRects = new cv.RectVector();
  Haar.smile.detectMultiScale(mouthROI, mouthRects, 1.2, 15, 0, msize, msize);

  let mouth = null;
  if (mouthRects.size() > 0) {
    let m = mouthRects.get(0);
    for (let i = 1; i < mouthRects.size(); i++) {
      const r = mouthRects.get(i);
      if (r.width * r.height > m.width * m.height) m = r;
    }
    mouth = new cv.Rect(faceRect.x + mouthRegion.x + m.x, faceRect.y + mouthRegion.y + m.y, m.width, m.height);
  }

  faces.delete(); eyesRects.delete(); mouthRects.delete();
  eyesROI.delete(); mouthROI.delete(); faceROI.delete();

  return { faceRect, eyes, mouth };
}

// ROI cejas (centrada y baja)
function getBrowROI(frameGray, faceRect) {
  const y = faceRect.y + Math.floor(faceRect.height * 0.20);
  const h = Math.floor(faceRect.height * 0.15);
  const x = faceRect.x + Math.floor(faceRect.width * 0.25);
  const w = Math.floor(faceRect.width * 0.50);
  if (x < 0 || y < 0 || x + w > frameGray.cols || y + h > frameGray.rows) return null;
  return new cv.Rect(x, y, w, h);
}

// =========== App ===========
const els = {
  video: null, canvas: null, ctx: null,
  startBtn: null, stopBtn: null, resetBtn: null, status: null,
  blinksCount: null, mouthOpensCount: null, browMovesCount: null,
  eyesState: null, mouthState: null, browState: null,
  blinkFrames: null, mouthOpenPct: null, browSens: null, drawROIs: null
};

let running = false;
let stream = null;
let src = null, gray = null;
let frameReq = null;

// Contadores
let eyesOpenPrev = true, eyesClosedFrames = 0, blinkCounter = 0;
let mouthOpenPrev = false, mouthOpenCounter = 0;
let browBg = null, browMovePrev = false, browMovesCounter = 0;

function setStatus(msg) { els.status.textContent = `Estado: ${msg}`; }
function updateCountersUI() {
  els.blinksCount.textContent = String(blinkCounter);
  els.mouthOpensCount.textContent = String(mouthOpenCounter);
  els.browMovesCount.textContent = String(browMovesCounter);
}
function resetCounters() {
  blinkCounter = 0; mouthOpenCounter = 0; browMovesCounter = 0;
  eyesClosedFrames = 0; eyesOpenPrev = true; mouthOpenPrev = false; browMovePrev = false;
  if (browBg) { browBg.delete(); browBg = null; }
  updateCountersUI();
  els.eyesState.textContent = '—'; els.mouthState.textContent = '—'; els.browState.textContent = '—';
}

async function startCamera() {
  stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
  els.video.srcObject = stream;
  await new Promise(res => {
    const onMeta = () => { els.video.removeEventListener('loadedmetadata', onMeta); res(); };
    if (els.video.readyState >= 1 && els.video.videoWidth && els.video.videoHeight) res();
    else els.video.addEventListener('loadedmetadata', onMeta, { once: true });
  });
  await els.video.play();
  const w = els.video.videoWidth, h = els.video.videoHeight;
  els.canvas.width = w; els.canvas.height = h;
  if (src) src.delete(); if (gray) gray.delete();
  src = new cv.Mat(h, w, cv.CV_8UC4); gray = new cv.Mat(h, w, cv.CV_8UC1);
}

function stopCamera() {
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  if (src) { src.delete(); src = null; }
  if (gray) { gray.delete(); gray = null; }
  if (browBg) { browBg.delete(); browBg = null; }
}

function drawRect(r, color = 'lime', thickness = 2) {
  els.ctx.strokeStyle = color; els.ctx.lineWidth = thickness;
  els.ctx.strokeRect(r.x, r.y, r.width, r.height);
}

function processFrame() {
  if (!running) return;
  const vw = els.video.videoWidth, vh = els.video.videoHeight;
  if (!vw || !vh) { frameReq = requestAnimationFrame(processFrame); return; }

  if (!src || src.cols !== vw || src.rows !== vh) {
    if (src) src.delete(); if (gray) gray.delete();
    src = new cv.Mat(vh, vw, cv.CV_8UC4); gray = new cv.Mat(vh, vw, cv.CV_8UC1);
    els.canvas.width = vw; els.canvas.height = vh;
  }

  els.ctx.drawImage(els.video, 0, 0, els.canvas.width, els.canvas.height);
  const imageData = els.ctx.getImageData(0, 0, vw, vh);
  src.data.set(imageData.data);

  cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);
  cv.equalizeHist(gray, gray);

  const feat = detectFaceFeatures(gray);

  if (!feat) {
    els.eyesState.textContent = 'No rostro';
    els.mouthState.textContent = 'No rostro';
    els.browState.textContent  = 'No rostro';
    if (browBg) { browBg.delete(); browBg = null; }
    frameReq = requestAnimationFrame(processFrame);
    return;
  }

  const { faceRect, eyes, mouth } = feat;
  if (els.drawROIs.checked) drawRect(faceRect, '#0d6efd');

  // Parpadeo
  const eyesOpen = eyes.length >= 1;
  els.eyesState.textContent = eyesOpen ? 'Abiertos' : 'Cerrados';
  if (els.drawROIs.checked) eyes.forEach(e => drawRect(e, 'lime'));
  if (!eyesOpen) eyesClosedFrames++;
  else {
    const minClosed = parseInt(els.blinkFrames.value, 10) || 2;
    if (!eyesOpenPrev && eyesClosedFrames >= minClosed) { blinkCounter++; updateCountersUI(); }
    eyesClosedFrames = 0;
  }
  eyesOpenPrev = eyesOpen;

  // Boca
  if (mouth && els.drawROIs.checked) drawRect(mouth, 'orange');
  let mouthOpened = false;
  if (mouth) {
    const relH = mouth.height / faceRect.height;
    const threshold = (parseInt(els.mouthOpenPct.value, 10) || 15) / 100;
    mouthOpened = relH >= threshold;
  }
  els.mouthState.textContent = mouthOpened ? 'Abierta' : 'Cerrada';
  if (mouthOpened && !mouthOpenPrev) { mouthOpenCounter++; updateCountersUI(); }
  mouthOpenPrev = mouthOpened;

  // ====== Cejas: píxeles activos ======
  const browRect = getBrowROI(gray, faceRect);
  if (browRect) {
    if (els.drawROIs.checked) drawRect(browRect, 'yellow');
    const browROI = gray.roi(browRect);

    if (!browBg || browBg.rows !== browROI.rows || browBg.cols !== browROI.cols) {
      if (browBg) browBg.delete();
      browBg = new cv.Mat(browROI.rows, browROI.cols, cv.CV_32FC1);
      const initF32 = new cv.Mat();
      browROI.convertTo(initF32, cv.CV_32FC1);
      initF32.copyTo(browBg);
      initF32.delete();
      els.browState.textContent = 'Iniciando…';
    } else {
      const alpha = 0.05;
      const browF32 = new cv.Mat();
      browROI.convertTo(browF32, cv.CV_32FC1);
      cv.addWeighted(browF32, alpha, browBg, 1.0 - alpha, 0.0, browBg);
      browF32.delete();

      const bgU8 = new cv.Mat();
      browBg.convertTo(bgU8, cv.CV_8UC1);
      const diff = new cv.Mat();
      cv.absdiff(browROI, bgU8, diff);

      const deltaPix = 8;
      const bin = new cv.Mat();
      cv.threshold(diff, bin, deltaPix, 255, cv.THRESH_BINARY);

      const active = cv.countNonZero(bin);
      const total = bin.rows * bin.cols;
      const activePct = (active / total) * 100.0;

      const pctThreshold = Math.max(0.1, parseFloat(els.browSens.value) || 0.8);

      const moving = activePct >= pctThreshold;
      els.browState.textContent = moving
        ? `Moviendo (${activePct.toFixed(2)}% activos)`
        : `Quietas (${activePct.toFixed(2)}% activos)`;

      if (moving && !browMovePrev) { browMovesCounter++; updateCountersUI(); }
      browMovePrev = moving;

      bin.delete(); diff.delete(); bgU8.delete();
    }
    browROI.delete();
  } else {
    els.browState.textContent = '—';
    if (browBg) { browBg.delete(); browBg = null; }
  }

  frameReq = requestAnimationFrame(processFrame);
}

async function start() {
  try {
    els.startBtn.disabled = true;
    setStatus('inicializando OpenCV…');
    await new Promise(res => { const ck = () => (typeof cv !== 'undefined' && cv.Mat) ? res() : setTimeout(ck, 50); ck(); });
    setStatus('cargando Haar Cascades…'); await initDetectors();
    setStatus('solicitando cámara…'); await startCamera();
    running = true; els.stopBtn.disabled = false; els.resetBtn.disabled = false;
    setStatus('procesando'); processFrame();
  } catch (err) {
    console.error(err); setStatus('error: ' + err.message); els.startBtn.disabled = false;
  }
}

function stop() {
  running = false;
  if (frameReq) cancelAnimationFrame(frameReq);
  stopCamera(); els.stopBtn.disabled = true; els.startBtn.disabled = false;
  setStatus('detenido');
}

function reset() { resetCounters(); }

function hookUI() {
  const get = id => document.getElementById(id);
  els.video = get('video'); els.canvas = get('canvas');
  els.ctx = els.canvas.getContext('2d', { willReadFrequently: true });
  els.startBtn = get('startBtn'); els.stopBtn  = get('stopBtn'); els.resetBtn = get('resetBtn');
  els.status = get('status');
  els.blinksCount = get('blinksCount'); els.mouthOpensCount = get('mouthOpensCount'); els.browMovesCount = get('browMovesCount');
  els.eyesState = get('eyesState'); els.mouthState = get('mouthState'); els.browState = get('browState');
  els.blinkFrames = get('blinkFrames'); els.mouthOpenPct = get('mouthOpenPct'); els.browSens = get('browSens'); els.drawROIs = get('drawROIs');
  els.startBtn.addEventListener('click', start);
  els.stopBtn.addEventListener('click', stop);
  els.resetBtn.addEventListener('click', reset);
  resetCounters();
}

document.addEventListener('DOMContentLoaded', hookUI);
