// CPU inference for the default TinyVLM in tinyexp/examples/vision_language/tiny_vlm_exp.py.
// The only inputs are RGB pixels (or null for text only) and the three fixed questions.
export const colors = {
  blue: [38, 101, 224], red: [224, 48, 61], green: [17, 158, 91],
  orange: [255, 143, 20], purple: [146, 64, 204], yellow: [244, 211, 28],
};
export const shapes = ['triangle', 'circle', 'square', 'diamond', 'cross'];
export const heldOut = ['blue triangle', 'red circle', 'green square', 'orange diamond', 'purple cross', 'yellow triangle'];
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

function tensors(buffer) {
  const length = Number(new DataView(buffer).getBigUint64(0, true));
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, length)));
  const weights = {};
  for (const [name, tensor] of Object.entries(header)) {
    if (tensor.dtype !== 'F32') continue; // Skip metadata and BatchNorm counters.
    const [start, end] = tensor.data_offsets;
    weights[name] = new Float32Array(buffer, 8 + length + start, (end - start) / 4);
  }
  return weights;
}

function linear(x, w, layer) {
  const weight = w[layer + '.weight'], result = w[layer + '.bias'].slice();
  for (let i = 0, k = 0; i < result.length; i++) {
    let sum = result[i];
    for (let j = 0; j < x.length; j++) sum += x[j] * weight[k++];
    result[i] = sum;
  }
  return result;
}

function norm(x, w, layer) {
  const mean = x.reduce((a, b) => a + b, 0) / x.length;
  const variance = x.reduce((a, b) => a + (b - mean) ** 2, 0) / x.length;
  const scale = 1 / Math.sqrt(variance + 1e-5);
  return x.map((v, i) => (v - mean) * scale * w[layer + '.weight'][i] + w[layer + '.bias'][i]);
}

// GELU with the Abramowitz–Stegun 7.1.26 approximation to erf.
function gelu(x) {
  const t = 1 / (1 + 0.3275911 * Math.abs(x) / Math.SQRT2);
  const p = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  return 0.5 * x * (1 + Math.sign(x) * (1 - p * Math.exp(-0.5 * x * x)));
}

function block(tokens, w, layer) {
  const qkv = tokens.map(x => linear(norm(x, w, layer + '.norm'), w, layer + '.qkv'));
  return tokens.map((x, i) => {
    const attention = new Float32Array(64);
    for (let h = 0; h < 64; h += 16) {
      const scores = new Float64Array(i + 1); // causal mask
      for (let j = 0; j <= i; j++) {
        for (let k = h; k < h + 16; k++) scores[j] += qkv[i][k] * qkv[j][64 + k];
        scores[j] /= 4;
      }
      const max = Math.max(...scores);
      const weights = scores.map(v => Math.exp(v - max));
      const total = weights.reduce((a, b) => a + b, 0);
      for (let j = 0; j <= i; j++) {
        for (let k = h; k < h + 16; k++) attention[k] += (weights[j] / total) * qkv[j][128 + k];
      }
    }
    const y = linear(attention, w, layer + '.projection').map((v, k) => v + x[k]);
    const hidden = linear(norm(y, w, layer + '.mlp.0'), w, layer + '.mlp.1').map(gelu);
    return linear(hidden, w, layer + '.mlp.3').map((v, k) => v + y[k]);
  });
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
  const w = tensors(buffer);
  return pixels => {
    const visual = pixels ? encode(pixels, w) : [];
    return prompts.map(prompt => {
      const text = prompt.slice(), answer = [];
      for (let step = 0; step < 3; step++) {
        // Always reserve positions 0–3, including when the visual prefix is absent.
        const tokens = text.map((id, i) => w['token.weight'].slice(id * 64, (id + 1) * 64)
          .map((v, j) => v + w.position[(4 + i) * 64 + j]));
        const hidden = block(block(visual.concat(tokens), w, 'blocks.0'), w, 'blocks.1');
        const logits = linear(norm(hidden[hidden.length - 1], w, 'head.0'), w, 'head.1');
        const id = logits.indexOf(Math.max(...logits));
        if (id === 20) break;
        answer.push(words[id]);
        text.push(id);
      }
      return answer.join(' ');
    });
  };
}
