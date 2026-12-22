const $ = id => document.getElementById(id);
const samples = [
  ['when suddenly a White ', 'Rabbit'],
  ['said Alice to ', 'herself'],
  ['“Well!” thought ', 'Alice'],
];
const zh = document.documentElement.lang.startsWith('zh');
let index = 0, state = 'loading';

function render() {
  $('page').textContent = `${index + 1} / ${samples.length}`;
  $('prompt').textContent = '…' + samples[index][0];
  $('comparison').hidden = $('replay').hidden = state !== 'done';
  $('run').disabled = state === 'loading' || state === 'writing';
  $('run').textContent = {
    loading: ['加载模型…', 'Loading model…'],
    ready: ['让 Tiny GPT 接着写 →', 'Let Tiny GPT write →'],
    writing: ['正在逐字生成…', 'Writing…'],
    done: index === samples.length - 1 ? ['回到第一句 ↻', 'Back to the first line ↻'] : ['再试一句 →', 'Try another line →'],
    error: ['模型加载失败，点击重试', 'Model unavailable. Retry'],
  }[state][zh ? 0 : 1];
}

function write() {
  state = 'writing';
  $('word').textContent = '';
  render();
  worker.postMessage(samples[index][0]);
}

$('replay').onclick = write;
$('run').onclick = () => {
  if (state === 'error') return location.reload();
  if (state === 'ready') return write();
  index = (index + 1) % samples.length;
  $('word').textContent = '';
  state = 'ready';
  render();
};

render();
const worker = new Worker(new URL('worker.js', import.meta.url), {type: 'module'});
worker.onerror = () => { state = 'error'; render(); };
worker.onmessage = async ({data}) => {
  if (data.error) state = 'error';
  else if (data.ready) state = 'ready';
  else {
    const animate = !matchMedia('(prefers-reduced-motion: reduce)').matches;
    for (const letter of data.final) {
      $('word').textContent += letter;
      if (animate) await new Promise(resolve => setTimeout(resolve, 200));
    }
    $('early').textContent = data.early;
    $('final').textContent = data.final;
    $('match').hidden = data.final !== samples[index][1];
    state = 'done';
  }
  render();
};
