// Shared by the two 64-wide, four-head transformers in the CPU lab.
export async function load() {
  const {url, sha256} = await (await fetch('./checkpoint.json')).json();
  // Pages mirrors the checkpoint. A source checkout can fetch the same verified file directly.
  for (const source of ['./model.safetensors', url]) {
    try {
      const response = await fetch(source, {signal: AbortSignal.timeout?.(10000)});
      if (!response.ok) continue;
      const buffer = await response.arrayBuffer();
      const hash = await crypto.subtle.digest('SHA-256', buffer);
      if (Array.from(new Uint8Array(hash), b => b.toString(16).padStart(2, '0')).join('') === sha256) {
        return buffer;
      }
    } catch (error) {
      console.warn('TinyExp:', error.message);
    }
  }
  throw new Error('No verified TinyExp checkpoint available');
}

export function tensors(buffer) {
  const length = Number(new DataView(buffer).getBigUint64(0, true));
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, length)));
  const weights = {};
  for (const [name, tensor] of Object.entries(header)) {
    if (tensor.dtype !== 'F32') continue; // Skip metadata and BatchNorm counters.
    const [start, end] = tensor.data_offsets;
    weights[name] = new Float32Array(buffer, 8 + length + start, (end - start) / 4);
  }
  return {weights, metadata: header.__metadata__};
}

export function linear(x, w, layer) {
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

export function softmax(logits, temperature = 1) {
  const max = Math.max(...logits);
  const weights = Float64Array.from(logits, v => Math.exp((v - max) / temperature));
  const total = weights.reduce((a, b) => a + b, 0);
  return weights.map(v => v / total);
}

function block(tokens, w, layer, heads) {
  const qkv = tokens.map(x => linear(norm(x, w, layer + '.norm'), w, layer + '.qkv'));
  return tokens.map((x, i) => {
    const attention = new Float32Array(64);
    for (let h = 0; h < 64; h += 16) {
      const scores = new Float64Array(i + 1); // causal mask
      for (let j = 0; j <= i; j++) {
        for (let k = h; k < h + 16; k++) scores[j] += qkv[i][k] * qkv[j][64 + k];
        scores[j] /= 4;
      }
      const weights = softmax(scores);
      if (heads && i === tokens.length - 1) heads.push(weights);
      for (let j = 0; j <= i; j++) {
        for (let k = h; k < h + 16; k++) attention[k] += weights[j] * qkv[j][128 + k];
      }
    }
    const y = linear(attention, w, layer + '.projection').map((v, k) => v + x[k]);
    const hidden = linear(norm(y, w, layer + '.mlp.0'), w, layer + '.mlp.1').map(gelu);
    return linear(hidden, w, layer + '.mlp.3').map((v, k) => v + y[k]);
  });
}

export function decode(w, ids, offset, prefix, heads) {
  const tokens = ids.map((id, i) => w['token.weight'].slice(id * 64, (id + 1) * 64)
    .map((v, j) => v + w.position[(offset + i) * 64 + j]));
  const first = block(prefix.concat(tokens), w, 'blocks.0', heads);
  const hidden = block(first, w, 'blocks.1', heads);
  return linear(norm(hidden[hidden.length - 1], w, 'head.0'), w, 'head.1');
}
