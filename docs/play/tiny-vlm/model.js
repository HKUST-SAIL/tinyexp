import {tensors, linear, decode, softmax} from '../transformer.js';

// CPU inference for the default TinyVLM in tinyexp/examples/vision_language/tiny_vlm_exp.py.
// The only inputs are RGB pixels (or null for text only) and the three fixed questions.
export const colors = {
  blue: [38, 101, 224], red: [224, 48, 61], green: [17, 158, 91],
  orange: [255, 143, 20], purple: [146, 64, 204], yellow: [244, 211, 28],
};
export const shapes = ['triangle', 'circle', 'square', 'diamond', 'cross'];
const words = [...Object.keys(colors), ...shapes, 'What', 'color', 'is', 'it?', 'shape', 'Describe', 'the', 'whole', 'image.', '<eos>', '<pad>'];
const prompts = [[11, 12, 13, 14], [11, 15, 13, 14], [16, 17, 18, 19]];

// A centered instance of clip_exp.draw_batch, with the rightmost columns painted white.
export function draw(color, shape, covered) {
  const pixels = new Uint8ClampedArray(32 * 32 * 4).fill(255);
  for (let row = 0; row < 32; row++) {
    for (let col = 0; col < 32 - covered; col++) {
      const x = Math.abs(col - 15.5) / 10, y = (row - 15.5) / 10;
      const inside = {
        triangle: 2 * x <= 1 + y && y <= 1,
        circle: x * x + y * y <= 1,
        square: x <= 1 && Math.abs(y) <= 1,
        diamond: x + Math.abs(y) <= 1,
        cross: (x <= 0.35 && Math.abs(y) <= 1) || (x <= 1 && Math.abs(y) <= 0.35),
      };
      if (inside[shape]) pixels.set(colors[color], (row * 32 + col) * 4);
    }
  }
  return pixels;
}

// Channel-first 3x3 convolution with zero padding, inference BatchNorm, ReLU and pooling.
function visionStage(input, side, w, stage) {
  const conv = w[`vision.${stage}.weight`], bn = `vision.${stage + 1}.`;
  const area = side * side, channels = input.length / area;
  const pool = stage === 8 ? 4 : 2;
  const pooled = side / pool;
  const out = new Float32Array(w[bn + 'weight'].length * pooled * pooled);
  const plane = new Float32Array(area);
  for (let c = 0; c < w[bn + 'weight'].length; c++) {
    plane.fill(0);
    for (let b = 0; b < channels; b++) {
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const weight = conv[(c * channels + b) * 9 + (dy + 1) * 3 + dx + 1];
          const offset = b * area + dy * side + dx;
          for (let y = Math.max(0, -dy); y < side - Math.max(0, dy); y++) {
            const end = (y + 1) * side - Math.max(0, dx);
            for (let i = y * side + Math.max(0, -dx); i < end; i++) plane[i] += input[i + offset] * weight;
          }
        }
      }
    }
    const scale = w[bn + 'weight'][c] / Math.sqrt(w[bn + 'running_var'][c] + 1e-5);
    const shift = w[bn + 'bias'][c] - scale * w[bn + 'running_mean'][c];
    for (let y = 0; y < side; y++) {
      for (let x = 0; x < side; x++) {
        const j = (c * pooled + Math.floor(y / pool)) * pooled + Math.floor(x / pool);
        const v = Math.max(0, plane[y * side + x] * scale + shift);
        if (stage === 8) out[j] += v / 16;
        else out[j] = Math.max(out[j], v);
      }
    }
  }
  return out;
}

function encode(pixels, w) {
  let x = new Float32Array(3 * 1024);
  for (let i = 0; i < x.length; i++) x[i] = pixels[4 * (i % 1024) + Math.floor(i / 1024)] / 255;
  for (const stage of [0, 4, 8]) x = visionStage(x, 32 >> (stage / 4), w, stage);
  return [0, 1, 2, 3].map(i => {
    const patch = Float32Array.from({length: 64}, (_, c) => x[c * 4 + i]);
    return linear(patch, w, 'projector').map((v, j) => v + w.position[i * 64 + j]);
  });
}

export function loadModel(buffer) {
  const {weights: w} = tensors(buffer);
  return pixels => {
    const visual = pixels ? encode(pixels, w) : [];
    const caption = [];
    const answers = prompts.map((prompt, question) => {
      const text = prompt.slice(), answer = [];
      for (let step = 0; step < 3; step++) {
        // Always reserve positions 0–3, including when the visual prefix is absent.
        const logits = decode(w, text, 4, visual);
        if (question === 2) caption.push(softmax(logits));
        const id = logits.indexOf(Math.max(...logits));
        if (id === 20) break;
        answer.push(words[id]);
        text.push(id);
      }
      return answer.join(' ');
    });
    return {answers, caption};
  };
}
