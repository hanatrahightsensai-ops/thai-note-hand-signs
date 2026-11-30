import test from "node:test";
import assert from "node:assert/strict";
import { decideNote, predictProbabilities } from "./classifier.js";
import { getBodyZone, getNoteCandidates, getRaisedHands, getShoulderReference, getWristCropCandidates } from "./position.js";

const labels = ["do", "do_high", "fa", "la", "mi", "re", "sol", "ti"];
const noteOrder = ["do", "re", "mi", "fa", "sol", "la", "ti", "do_high"];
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

test("position logic ignores a resting hand and identifies useful note-height guidance", () => {
  const body = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, visibility: 1 }));
  body[11] = { x: 0.4, y: 0.4, visibility: 1 };
  body[12] = { x: 0.6, y: 0.4, visibility: 1 };
  body[13] = { x: 0.38, y: 0.55, visibility: 1 };
  body[15] = { x: 0.35, y: 0.48, visibility: 1 };
  body[14] = { x: 0.62, y: 0.75, visibility: 1 };
  body[16] = { x: 0.65, y: 0.95, visibility: 1 };
  const shoulders = getShoulderReference([body], 640, 480);
  const raised = [[{ x: 0.35, y: 0.48 }], [{ x: 0.65, y: 0.95 }]];
  const active = getRaisedHands(raised, [[], []], shoulders, 480);

  assert.equal(active.length, 1);
  assert.equal(getBodyZone(active[0].height), "ระดับอก");
  assert.deepEqual(getNoteCandidates(active[0].height, noteOrder, zones), ["do", "re", "mi"]);
  assert.equal(getWristCropCandidates([body], 640, 480, shoulders).length, 1);
});
