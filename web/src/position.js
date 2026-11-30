export function getShoulderReference(pose, width, height) {
  const body = pose?.[0];
  const left = body?.[11];
  const right = body?.[12];
  if (!left || !right || left.visibility < 0.5 || right.visibility < 0.5
      || left.x < 0 || left.x >= 1 || right.x < 0 || right.x >= 1
      || left.y < 0 || left.y >= 1 || right.y < 0 || right.y >= 1) return null;

  const shoulderWidth = Math.hypot((left.x - right.x) * width, (left.y - right.y) * height);
  if (shoulderWidth < 1) return null;
  return { midY: (left.y + right.y) * height / 2, width: shoulderWidth };
}

export function getHandHeight(hand, shoulders, frameHeight) {
  const centerY = hand.reduce((sum, point) => sum + point.y, 0) / hand.length * frameHeight;
  return (shoulders.midY - centerY) / shoulders.width;
}

export function getRaisedHands(hands, handedness, shoulders, frameHeight, minHeight = -1) {
  if (!shoulders) return [];
  return hands
    .map((landmarks, index) => ({
      landmarks,
      index,
      isLeft: handedness?.[index]?.[0]?.categoryName === "Left",
      height: getHandHeight(landmarks, shoulders, frameHeight),
    }))
    .filter(hand => hand.height >= minHeight);
}

export function getNoteCandidates(height, labels, zones) {
  if (height === null) return [];
  return labels.filter(label => zones[label][0] <= height && height <= zones[label][1]);
}

export function getBodyZone(height) {
  if (height === null) return "ไม่เห็นไหล่";
  if (height < -1.15) return "ต่ำกว่าท้อง";
  if (height < -0.75) return "ระดับสะดือ";
  if (height < -0.2) return "ระดับอก";
  if (height < 0.25) return "ระดับไหล่";
  if (height < 0.6) return "ระดับปาก";
  if (height < 0.95) return "ระดับตา";
  return "เหนือศีรษะ";
}

export function getWristCropCandidates(pose, width, height, shoulders, minHeight = -1) {
  const body = pose?.[0];
  if (!body || !shoulders) return [];

  const candidates = [];
  for (const [wristIndex, elbowIndex] of [[15, 13], [16, 14]]) {
    const wrist = body[wristIndex];
    const elbow = body[elbowIndex];
    if (!wrist || !elbow || wrist.visibility < 0.2) continue;

    const wristX = wrist.x * width;
    const wristY = wrist.y * height;
    const wristHeight = (shoulders.midY - wristY) / shoulders.width;
    if (wristHeight < minHeight) continue;

    const elbowX = elbow.x * width;
    const elbowY = elbow.y * height;
    const size = Math.max(48, 1.3 * Math.hypot(wristX - elbowX, wristY - elbowY));
    const centerX = wristX + 0.45 * (wristX - elbowX);
    const centerY = wristY + 0.45 * (wristY - elbowY);
    candidates.push({
      x: Math.round(centerX - size / 2),
      y: Math.round(centerY - size / 2),
      size: Math.round(size),
      centerX,
      centerY,
    });
  }
  return candidates;
}
