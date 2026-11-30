import { FilesetResolver, HandLandmarker, PoseLandmarker } from "@mediapipe/tasks-vision";
import { decideNote, predictProbabilities } from "./classifier.js";
import { getBodyZone, getNoteCandidates, getRaisedHands, getShoulderReference, getWristCropCandidates } from "./position.js";
import "./style.css";

const labels = ["do", "do_high", "fa", "la", "mi", "re", "sol", "ti"];
const noteOrder = ["do", "re", "mi", "fa", "sol", "la", "ti", "do_high"];
const displayNames = {
  do: "Do", re: "Re", mi: "Mi", fa: "Fa", sol: "Sol", la: "La", ti: "Ti", do_high: "High Do",
};
const zones = {
  do: [-0.87, -0.29],
  re: [-0.69, 0.13],
  mi: [-0.66, 0.2],
  fa: [-0.23, 0.57],
  sol: [-0.13, 0.72],
  la: [0.45, 1.06],
  ti: [0.37, 1.19],
  do_high: [0.61, 1.53],
};
const connections = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15],
  [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];
const element = id => document.getElementById(id);
const video = element("camera");
const canvas = element("overlay");
const context = canvas.getContext("2d");
let handLandmarker;
let cropLandmarker;
let poseLandmarker;
let model;
let stream;
let running = false;
let mirrored = true;
let soundOn = true;
let lastTimestamp = -1;
let lastSpoken = null;
let history = [];
let shownNote = null;
const processingCanvas = document.createElement("canvas");
const processingContext = processingCanvas.getContext("2d");
const cropCanvas = document.createElement("canvas");
cropCanvas.width = 256;
cropCanvas.height = 256;
const cropContext = cropCanvas.getContext("2d");

function setStatus(message, state = "idle") {
  element("status").textContent = message;
  element("camera-badge").dataset.state = state;
}

async function loadModels() {
  if (handLandmarker && cropLandmarker && poseLandmarker && model) return;
  setStatus("กำลังโหลดโมเดล…", "loading");
  element("help-text").textContent = "ดาวน์โหลดโมเดลครั้งแรก โปรดรอสักครู่";
  const vision = await FilesetResolver.forVisionTasks("/wasm");
  const [hand, crop, pose, classifier] = await Promise.all([
    HandLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: "/models/hand_landmarker.task" },
      runningMode: "VIDEO",
      numHands: 2,
      minHandDetectionConfidence: 0.3,
      minHandPresenceConfidence: 0.3,
      minTrackingConfidence: 0.4,
    }),
    HandLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: "/models/hand_landmarker.task" },
      runningMode: "IMAGE",
      numHands: 1,
      minHandDetectionConfidence: 0.3,
      minHandPresenceConfidence: 0.3,
    }),
    PoseLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: "/models/pose_landmarker_full.task" },
      runningMode: "VIDEO",
      numPoses: 1,
    }),
    fetch("/handshape.json").then(response => {
      if (!response.ok) throw new Error("โหลดโมเดลจำแนกท่ามือไม่สำเร็จ");
      return response.json();
    }),
  ]);
  handLandmarker = hand;
  cropLandmarker = crop;
  poseLandmarker = pose;
  model = classifier;
}

function handFeatures(hand, width, height, isLeft) {
  const points = hand.map(point => [point.x * width, point.y * height, point.z * width]);
  const wrist = points[0];
  for (const point of points) {
    point[0] -= wrist[0];
    point[1] -= wrist[1];
    point[2] -= wrist[2];
  }
  const distance = index => Math.hypot(points[index][0], points[index][1]);
  const palm = (distance(5) + distance(9) + distance(17)) / 3;
  const scale = Math.max(palm, 1e-6);
  return points.flatMap(point => [point[0] * (isLeft ? -1 : 1) / scale, point[1] / scale, point[2] / scale]);
}

function augmentWristCrops(hands, handedness, pose) {
  if (hands.length >= 2 || !pose.length) return;
  const shoulders = getShoulderReference(pose, processingCanvas.width, processingCanvas.height);
  if (!shoulders) return;

  const candidates = getWristCropCandidates(
    pose, processingCanvas.width, processingCanvas.height, shoulders);
  for (const candidate of candidates) {
    const alreadyFound = hands.some(hand => {
      const center = hand.reduce((sum, point) => ({
        x: sum.x + point.x / hand.length,
        y: sum.y + point.y / hand.length,
      }), { x: 0, y: 0 });
      return Math.hypot(center.x * processingCanvas.width - candidate.centerX,
        center.y * processingCanvas.height - candidate.centerY) < 0.5 * candidate.size;
    });
    if (alreadyFound) continue;

    cropContext.fillStyle = "#000";
    cropContext.fillRect(0, 0, cropCanvas.width, cropCanvas.height);
    cropContext.drawImage(
      processingCanvas, candidate.x, candidate.y, candidate.size, candidate.size,
      0, 0, cropCanvas.width, cropCanvas.height,
    );
    const cropResult = cropLandmarker.detect(cropCanvas);
    for (const [index, points] of (cropResult.landmarks ?? []).entries()) {
      const mapped = points.map(point => ({
        x: (candidate.x + point.x * candidate.size) / processingCanvas.width,
        y: (candidate.y + point.y * candidate.size) / processingCanvas.height,
        z: point.z * candidate.size / processingCanvas.width,
      }));
      const center = mapped.reduce((sum, point) => ({
        x: sum.x + point.x / mapped.length,
        y: sum.y + point.y / mapped.length,
      }), { x: 0, y: 0 });
      const duplicate = hands.some(hand => {
        const existing = hand.reduce((sum, point) => ({
          x: sum.x + point.x / hand.length,
          y: sum.y + point.y / hand.length,
        }), { x: 0, y: 0 });
        return Math.hypot((center.x - existing.x) * processingCanvas.width,
          (center.y - existing.y) * processingCanvas.height) < 0.3 * candidate.size;
      });
      if (!duplicate) {
        hands.push(mapped);
        handedness.push(cropResult.handedness?.[index] ?? []);
      }
      if (hands.length >= 2) break;
    }
    if (hands.length >= 2) break;
  }
}

function stabilize(note, timestamp) {
  history.push([timestamp, note]);
  history = history.filter(([time]) => timestamp - time <= 500);
  const counts = new Map();
  for (const [, value] of history) counts.set(value, (counts.get(value) ?? 0) + 1);
  let top = null;
  let count = 0;
  for (const [value, n] of counts) {
    if (n > count) {
      top = value;
      count = n;
    }
  }
  if (history.length && count / history.length >= 0.6) shownNote = top;
  return shownNote;
}

function speak(note) {
  if (note === lastSpoken) return;
  lastSpoken = note;
  if (!note) return;
  if (soundOn && "speechSynthesis" in window) {
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(displayNames[note]);
    utterance.lang = "en-US";
    utterance.rate = 0.85;
    window.speechSynthesis.speak(utterance);
  }
}

function drawLandmarks(hands, activeHands, pose, width, height) {
  context.clearRect(0, 0, width, height);
  context.lineWidth = Math.max(2, width / 320);
  const activeIndices = new Set(activeHands.map(hand => hand.index));
  for (const [index, hand] of hands.entries()) {
    context.strokeStyle = activeIndices.has(index) ? "#69e0b0" : "#7f8798";
    context.fillStyle = activeIndices.has(index) ? "#fff" : "#a4a9b5";
    context.beginPath();
    for (const [start, end] of connections) {
      context.moveTo(hand[start].x * width, hand[start].y * height);
      context.lineTo(hand[end].x * width, hand[end].y * height);
    }
    context.stroke();
    for (const point of hand) {
      context.beginPath();
      context.arc(point.x * width, point.y * height, Math.max(2, width / 240), 0, Math.PI * 2);
      context.fill();
    }
  }
  if (pose?.length) {
    const left = pose[0][11];
    const right = pose[0][12];
    if (left?.visibility >= 0.5 && right?.visibility >= 0.5) {
      context.strokeStyle = "#f4ce72";
      context.beginPath();
      context.moveTo(left.x * width, left.y * height);
      context.lineTo(right.x * width, right.y * height);
      context.stroke();
    }
  }
}

function render(hands, handedness, pose, timestamp) {
  const width = video.videoWidth;
  const height = video.videoHeight;
  canvas.width = width;
  canvas.height = height;
  const shoulders = getShoulderReference(pose, processingCanvas.width, processingCanvas.height);
  const activeHands = getRaisedHands(hands, handedness, shoulders, processingCanvas.height);
  const handHeight = activeHands.length
    ? activeHands.reduce((sum, hand) => sum + hand.height, 0) / activeHands.length
    : null;
  drawLandmarks(hands, activeHands, pose, width, height);

  let result = { note: null, confidence: 0 };
  if (activeHands.length) {
    const probabilities = new Array(labels.length).fill(0);
    for (const [index, hand] of activeHands.entries()) {
      const values = predictProbabilities(
        handFeatures(hand.landmarks, processingCanvas.width, processingCanvas.height, hand.isLeft), model);
      values.forEach((value, classIndex) => {
        probabilities[classIndex] += value / activeHands.length;
      });
    }
    result = decideNote(probabilities, labels, handHeight, zones);
  }

  const confirmed = stabilize(result.note, timestamp);
  speak(confirmed);
  element("note-name").textContent = confirmed ? displayNames[confirmed] : "—";
  element("note-caption").textContent = confirmed ? "ตรวจพบท่ามือแล้ว" : "รอท่ามือ";
  const position = shoulders
    ? activeHands.length
      ? `${getBodyZone(handHeight)} · ${handHeight >= 0 ? "+" : ""}${handHeight.toFixed(2)}×ช่วงไหล่`
      : hands.length ? "มืออยู่ต่ำกว่าระดับโน้ต" : "ยังไม่พบมือ"
    : "ไม่เห็นไหล่";
  const candidates = getNoteCandidates(handHeight, noteOrder, zones).map(label => displayNames[label]);
  element("height-value").textContent = position;
  element("position-help").textContent = candidates.length
    ? `ระดับนี้พบได้ในช่วง: ${candidates.join(" / ")}`
    : "ยกมือให้อยู่ในเฟรมและเห็นไหล่ทั้งสองข้าง";
  element("confidence-value").textContent = confirmed && confirmed === result.note
    ? `${(result.confidence * 100).toFixed(0)}%`
    : result.note ? "กำลังยืนยัน…" : "—";

  if (!hands.length) setStatus("ไม่พบมือ", "idle");
  else if (!shoulders) setStatus("ขยับให้เห็นไหล่ทั้งสองข้าง", "warning");
  else if (!activeHands.length) setStatus("ยกมือขึ้นมาในเฟรม", "warning");
  else if (confirmed) setStatus("ตรวจพบท่ามือ", "active");
  else setStatus("จัดท่ามือตามภาพตัวอย่าง", "warning");
}

function animationFrame() {
  if (!running || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
    if (running) requestAnimationFrame(animationFrame);
    return;
  }
  const timestamp = Math.max(performance.now(), lastTimestamp + 1);
  lastTimestamp = timestamp;
  const scale = Math.max(1, 720 / video.videoHeight);
  processingCanvas.width = Math.round(video.videoWidth * scale);
  processingCanvas.height = Math.round(video.videoHeight * scale);
  processingContext.drawImage(video, 0, 0, processingCanvas.width, processingCanvas.height);
  const handResult = handLandmarker.detectForVideo(processingCanvas, timestamp);
  const poseResult = poseLandmarker.detectForVideo(processingCanvas, timestamp);
  const hands = [...(handResult.landmarks ?? [])];
  const handedness = [...(handResult.handedness ?? [])];
  const pose = poseResult.landmarks ?? [];
  augmentWristCrops(hands, handedness, pose);
  render(hands, handedness, pose, timestamp);
  requestAnimationFrame(animationFrame);
}

async function startCamera() {
  element("start-button").disabled = true;
  try {
    await loadModels();
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
    });
    video.srcObject = stream;
    await video.play();
    running = true;
    element("camera-placeholder").hidden = true;
    element("stop-button").disabled = false;
    element("help-text").textContent = "ประมวลผลเฉพาะในเบราว์เซอร์ของคุณ";
    setStatus("กำลังเปิดกล้อง…", "loading");
    requestAnimationFrame(animationFrame);
  } catch (error) {
    stopCamera();
    element("start-button").disabled = false;
    setStatus("เปิดกล้องไม่สำเร็จ", "error");
    element("help-text").textContent = error.name === "NotAllowedError"
      ? "ไม่ได้รับอนุญาตใช้กล้อง โปรดอนุญาตสิทธิ์กล้องในเบราว์เซอร์"
      : error.message || "โปรดลองเปิดผ่าน Chrome หรือ Edge และตรวจสอบการเชื่อมต่อ";
  }
}

function stopCamera() {
  running = false;
  if (stream) stream.getTracks().forEach(track => track.stop());
  stream = null;
  video.srcObject = null;
  context.clearRect(0, 0, canvas.width, canvas.height);
  element("camera-placeholder").hidden = false;
  element("start-button").disabled = false;
  element("stop-button").disabled = true;
  element("note-name").textContent = "—";
  element("note-caption").textContent = "รอท่ามือ";
  element("height-value").textContent = "—";
  element("position-help").textContent = "ยกมือให้อยู่ในเฟรมและเห็นไหล่ทั้งสองข้าง";
  element("confidence-value").textContent = "—";
  history = [];
  shownNote = null;
  lastSpoken = null;
  window.speechSynthesis?.cancel();
  setStatus("ปิดกล้องแล้ว", "idle");
}

element("start-button").addEventListener("click", startCamera);
element("stop-button").addEventListener("click", stopCamera);
element("mirror-button").addEventListener("click", event => {
  mirrored = !mirrored;
  video.classList.toggle("mirrored", mirrored);
  canvas.classList.toggle("mirrored", mirrored);
  event.currentTarget.setAttribute("aria-pressed", String(mirrored));
});
element("sound-button").addEventListener("click", event => {
  soundOn = !soundOn;
  event.currentTarget.setAttribute("aria-pressed", String(soundOn));
  event.currentTarget.classList.toggle("muted", !soundOn);
  if (!soundOn) window.speechSynthesis?.cancel();
});
video.classList.add("mirrored");
canvas.classList.add("mirrored");
window.addEventListener("beforeunload", () => {
  stopCamera();
  handLandmarker?.close();
  cropLandmarker?.close();
  poseLandmarker?.close();
});
