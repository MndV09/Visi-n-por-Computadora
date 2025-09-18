/* detectors.js
   Carga de cascadas y funciones de detección con OpenCV.js
*/

const CascadeStore = {
  files: [
    // Rostro y rasgos (Haar oficiales)
    { url: "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml", name: "haarcascade_frontalface_default.xml" },
    { url: "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_eye_tree_eyeglasses.xml", name: "haarcascade_eye_tree_eyeglasses.xml" },
    // Alternativas: eyes, mouth (mcs) y smile
    { url: "https://raw.githubusercontent.com/opencv/opencv_contrib/master/modules/face/data/cascades/haarcascade_mcs_mouth.xml", name: "haarcascade_mcs_mouth.xml" },
    { url: "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_smile.xml", name: "haarcascade_smile.xml" }
  ],
  loaded: false
};

async function loadCascadeToFS(url, dstName) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`No se pudo descargar ${url}`);
  const buf = await res.arrayBuffer();
  const data = new Uint8Array(buf);
  // Escribir en FS de OpenCV
  cv.FS_createDataFile("/", dstName, data, true, false, false);
}

async function loadAllCascades() {
  if (CascadeStore.loaded) return;
  for (const f of CascadeStore.files) {
    await loadCascadeToFS(f.url, f.name);
  }
  CascadeStore.loaded = true;
}

function createClassifier(xmlFile) {
  const classifier = new cv.CascadeClassifier();
  if (!classifier.load(xmlFile)) {
    throw new Error(`No se pudo cargar ${xmlFile}`);
  }
  return classifier;
}

const Haar = {
  face: null,
  eye: null,
  mouth: null,
  smile: null
};

async function initDetectors() {
  await new Promise(res => {
    // Esperar a OpenCV
    const check = () => (typeof cv !== "undefined" && cv.Mat) ? res() : setTimeout(check, 50);
    check();
  });

  await loadAllCascades();

  Haar.face = createClassifier("haarcascade_frontalface_default.xml");
  Haar.eye = createClassifier("haarcascade_eye_tree_eyeglasses.xml");
  Haar.mouth = createClassifier("haarcascade_mcs_mouth.xml");
  Haar.smile = createClassifier("haarcascade_smile.xml");

  return true;
}

/** Detecta rostro y devuelve ROI, más ojos y boca dentro del rostro */
function detectFaceFeatures(srcGray) {
  const faces = new cv.RectVector();
  const msize = new cv.Size(0, 0);
  Haar.face.detectMultiScale(srcGray, faces, 1.1, 3, 0, msize, msize);

  if (faces.size() === 0) {
    faces.delete();
    return null;
  }
  // Elegir el rostro más grande
  let faceRect = faces.get(0);
  for (let i = 1; i < faces.size(); i++) {
    const r = faces.get(i);
    if (r.width * r.height > faceRect.width * faceRect.height) faceRect = r;
  }

  // ROI de rostro
  const faceROI = srcGray.roi(faceRect);

  // OJOS: buscar en parte superior del rostro
  const eyeRegion = new cv.Rect(0, 0, faceROI.cols, Math.floor(faceROI.rows * 0.55));
  const eyesROI = faceROI.roi(eyeRegion);
  const eyesRects = new cv.RectVector();
  Haar.eye.detectMultiScale(eyesROI, eyesRects, 1.1, 2, 0, msize, msize);

  // BOCA: buscar en parte inferior
  const mouthRegion = new cv.Rect(0, Math.floor(faceROI.rows * 0.55), faceROI.cols, Math.floor(faceROI.rows * 0.45));
  const mouthROI = faceROI.roi(mouthRegion);
  const mouthRects = new cv.RectVector();
  Haar.mouth.detectMultiScale(mouthROI, mouthRects, 1.1, 15, 0, msize, msize);

  // Construir objetos con offsets al marco global
  const eyes = [];
  for (let i = 0; i < eyesRects.size(); i++) {
    const e = eyesRects.get(i);
    eyes.push(new cv.Rect(
      faceRect.x + e.x,
      faceRect.y + e.y,
      e.width,
      e.height
    ));
  }

  let mouth = null;
  if (mouthRects.size() > 0) {
    // tomar la boca más grande (más probable)
    let m = mouthRects.get(0);
    for (let i = 1; i < mouthRects.size(); i++) {
      const r = mouthRects.get(i);
      if (r.width * r.height > m.width * m.height) m = r;
    }
    mouth = new cv.Rect(
      faceRect.x + mouthRegion.x + m.x,
      faceRect.y + mouthRegion.y + m.y,
      m.width,
      m.height
    );
  }

  // Limpiezas
  faces.delete(); eyesRects.delete(); mouthRects.delete();
  eyesROI.delete(); mouthROI.delete(); faceROI.delete();

  return { faceRect, eyes, mouth };
}

/** ROI de frente/cejas para medir "movimiento" (frame diff) */
function getBrowROI(frameGray, faceRect) {
  const topH = Math.floor(faceRect.height * 0.25);   // frente/cejas
  const y = Math.max(faceRect.y + Math.floor(faceRect.height * 0.05), 0);
  const h = Math.min(topH, frameGray.rows - y);
  const x = faceRect.x + Math.floor(faceRect.width * 0.15);
  const w = Math.floor(faceRect.width * 0.70);
  if (x < 0 || y < 0 || x + w > frameGray.cols || y + h > frameGray.rows) return null;
  return new cv.Rect(x, y, w, h);
}

export { initDetectors, detectFaceFeatures, getBrowROI, Haar };
// al final de detectors.js
window.Detectors = { initDetectors, detectFaceFeatures, getBrowROI };
