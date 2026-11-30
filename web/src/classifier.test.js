import test from "node:test";
import assert from "node:assert/strict";
import { decideNote, predictProbabilities } from "./classifier.js";

const labels = ["do", "do_high", "fa", "la", "mi", "re", "sol", "ti"];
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

test("MLP inference applies scaling, hidden ReLU, and normalized output", () => {
  const model = {
    mean: [1, 1],
    scale: [1, 2],
    weights: [[[1, -1], [1, 1]], [[1, -1], [-1, 1]]],
    biases: [[0, 0], [0, 0]],
  };
  const probabilities = predictProbabilities([2, 1], model);
  assert.equal(probabilities.length, 2);
  assert.ok(Math.abs(probabilities.reduce((sum, value) => sum + value, 0) - 1) < 1e-12);
  assert.ok(probabilities[0] > probabilities[1]);
});

test("note decision filters classes by hand height before applying confidence", () => {
  const probabilities = [0.01, 0.7, 0.01, 0.01, 0.01, 0.01, 0.01, 0.23];
  assert.equal(decideNote(probabilities, labels, 1.3, zones).note, "do_high");
  assert.equal(decideNote(probabilities, labels, null, zones).note, null);
  assert.equal(decideNote(probabilities, labels, -1.5, zones).note, null);
});
