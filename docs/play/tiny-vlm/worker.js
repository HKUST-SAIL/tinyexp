import {colors, draw, loadModel, shapes} from './model.js';

async function load() {
  const {url, sha256} = await (await fetch('./checkpoint.json')).json();
  // Pages mirrors the checkpoint. A source checkout can fetch the same verified file directly.
  for (const source of ['./model.safetensors', url]) {
    try {
      const response = await fetch(source, {signal: AbortSignal.timeout?.(10000)});
      if (!response.ok) continue;
      const buffer = await response.arrayBuffer();
      const hash = await crypto.subtle.digest('SHA-256', buffer);
      if (Array.from(new Uint8Array(hash), b => b.toString(16).padStart(2, '0')).join('') === sha256) {
        return loadModel(buffer);
      }
    } catch (error) {
      console.warn('TinyVLM:', error.message);
    }
  }
  throw new Error('No verified TinyVLM checkpoint available');
}

const cache = new Map();
let pending, scan, timer;

load().then(predict => {
  function infer(color, shape, cover) {
    const key = cover === -1 ? 'text' : `${color}:${shape}:${cover}`;
    if (!cache.has(key)) cache.set(key, predict(cover === -1 ? null : draw(color, shape, cover)));
    return cache.get(key);
  }

  function run({color, shape, cover, id}) {
    postMessage({id, answers: infer(color, shape, cover)});
    if (scan === cover) return;
    scan = cover;
    clearTimeout(timer);
    // Let the current picture take priority over the grid while dragging the slider.
    const captions = {};
    const pairs = shapes.flatMap(s => Object.keys(colors).map(c => [c, s]));
    function step() {
      const [c, s] = pairs.shift();
      captions[`${c} ${s}`] = infer(c, s, cover)[2];
      if (pairs.length) timer = setTimeout(step, 0);
      else postMessage({cover, captions});
    }
    timer = setTimeout(step, 120);
  }
  self.onmessage = e => run(e.data);
  if (pending) run(pending);
}).catch(() => postMessage({error: true}));

self.onmessage = e => { pending = e.data; };
