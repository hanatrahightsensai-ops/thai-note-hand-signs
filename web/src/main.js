import { FilesetResolver, HandLandmarker, PoseLandmarker } from "@mediapipe/tasks-vision";
import { decideNote, predictProbabilities } from "./classifier.js";
import "./style.css";

const labels = ["do", "do_high", "fa", "la", "mi", "re", "sol", "ti"];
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

function setStatus(message, state = "idle") {
  element("status").textContent = message;
  element("camera-badge").dataset.state = state;
}

async function loadModels() {
  if (handLandmarker && poseLandmarker && model) return;
  setStatus("กำลังโหลดโมเดล…", "loading");
  element("help-text").textContent = "ดาวน์โหลดโมเดลครั้งแรก โปรดรอสักครู่";
  const vision = await FilesetResolver.forVisionTasks("/wasm");
  const [hand, pose, classifier] = await Promise.all([
    HandLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: "/models/hand_landmarker.task" },
      runningMode: "VIDEO",
      numHands: 2,
      minHandDetectionConfidence: 0.2,
      minHandPresenceConfidence: 0.2,
      minTrackingConfidence: 0.4,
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

function getHandHeight(hands, pose, width, height) {
  if (!pose?.length) return null;
  const body = pose[0];
  const left = body[11];
  const right = body[12];
  if (!left || !right || left.visibility < 0.5 || right.visibility < 0.5
      || left.x < 0 || left.x >= 1 || right.x < 0 || right.x >= 1
      || left.y < 0 || left.y >= 1 || right.y < 0 || right.y >= 1) return null;
  const shoulderX = (left.x - right.x) * width;
  const shoulderY = (left.y - right.y) * height;
  const shoulderWidth = Math.hypot(shoulderX, shoulderY);
  if (shoulderWidth < 1) return null;
  const centerY = hands.length
    ? hands.reduce((sum, hand) => sum + hand.reduce((total, point) => total + point.y, 0) / hand.length, 0)
      / hands.length * height
    : null;
  if (centerY === null) return null;
  return (((left.y + right.y) / 2) * height - centerY) / shoulderWidth;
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

function drawLandmarks(hands, pose, width, height) {
  context.clearRect(0, 0, width, height);
  context.lineWidth = Math.max(2, width / 320);
  context.strokeStyle = "#69e0b0";
  context.fillStyle = "#fff";
  for (const hand of hands) {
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
  drawLandmarks(hands, pose, width, height);

  let result = { note: null, confidence: 0 };
  const handHeight = getHandHeight(hands, pose, width, height);
  if (hands.length && handHeight !== null) {
    const probabilities = new Array(labels.length).fill(0);
    for (const [index, hand] of hands.entries()) {
      const isLeft = handedness?.[index]?.[0]?.categoryName === "Left";
      const values = predictProbabilities(handFeatures(hand, width, height, isLeft), model);
      values.forEach((value, index) => { probabilities[index] += value / hands.length; });
    }
    result = decideNote(probabilities, labels, handHeight, zones);
  }

  const confirmed = stabilize(result.note, timestamp);
  speak(confirmed);
  element("note-name").textContent = confirmed ? displayNames[confirmed] : "—";
  element("note-caption").textContent = confirmed ? "ตรวจพบท่ามือแล้ว" : "รอท่ามือ";
  element("height-value").textContent = handHeight === null ? "ไม่เห็นไหล่" : `${handHeight >= 0 ? "+" : ""}${handHeight.toFixed(2)}`;
  element("confidence-value").textContent = confirmed ? `${(result.confidence * 100).toFixed(0)}%` : "—";

  if (!hands.length) setStatus("ไม่พบมือ", "idle");
  else if (handHeight === null) setStatus("ขยับให้เห็นไหล่ทั้งสองข้าง", "warning");
  else if (confirmed) setStatus("ตรวจพบท่ามือ", "active");
  else setStatus("กำลังตรวจจับท่ามือ…", "warning");
}

function animationFrame() {
  if (!running || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
    if (running) requestAnimationFrame(animationFrame);
    return;
  }
  const timestamp = Math.max(performance.now(), lastTimestamp + 1);
  lastTimestamp = timestamp;
  const handResult = handLandmarker.detectForVideo(video, timestamp);
  const poseResult = poseLandmarker.detectForVideo(video, timestamp);
  render(handResult.landmarks ?? [], handResult.handedness ?? [], poseResult.landmarks ?? [], timestamp);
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
  poseLandmarker?.close();
});
