export function predictProbabilities(features, model) {
  if (features.length !== model.mean.length) {
    throw new Error(`Expected ${model.mean.length} hand features, got ${features.length}`);
  }

  let values = features.map((value, i) => (value - model.mean[i]) / model.scale[i]);
  for (let layer = 0; layer < model.weights.length; layer += 1) {
    const weights = model.weights[layer];
    const biases = model.biases[layer];
    const next = new Array(biases.length);
    for (let output = 0; output < biases.length; output += 1) {
      let sum = biases[output];
      for (let input = 0; input < values.length; input += 1) {
        sum += values[input] * weights[input][output];
      }
      next[output] = layer === model.weights.length - 1 ? sum : Math.max(0, sum);
    }
    values = next;
  }

  const max = Math.max(...values);
  const exponentials = values.map(value => Math.exp(value - max));
  const total = exponentials.reduce((sum, value) => sum + value, 0);
  return exponentials.map(value => value / total);
}

export function decideNote(probabilities, labels, height, zones) {
  if (height === null) return { note: null, confidence: 0, allowedMass: 0 };
  const allowed = labels
    .map((label, index) => ({ label, index }))
    .filter(({ label }) => zones[label][0] <= height && height <= zones[label][1]);
  if (!allowed.length) return { note: null, confidence: 0, allowedMass: 0 };

  const best = allowed.reduce((picked, candidate) =>
    probabilities[candidate.index] > probabilities[picked.index] ? candidate : picked);
  const allowedMass = allowed.reduce((sum, candidate) => sum + probabilities[candidate.index], 0);
  const confidence = allowedMass > 0 ? probabilities[best.index] / allowedMass : 0;
  if (allowedMass < 0.05 || confidence < 0.4) {
    return { note: null, confidence, allowedMass };
  }
  return { note: best.label, confidence, allowedMass };
}
