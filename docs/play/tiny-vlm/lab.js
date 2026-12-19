import {colors, shapes, heldOut, draw} from './model.js';

const $ = id => document.getElementById(id);
const params = new URLSearchParams(location.search);
let zh = params.get('lang') === 'zh' || (!params.has('lang') && navigator.language.startsWith('zh'));
let color = Object.hasOwn(colors, params.get('color')) ? params.get('color') : 'blue';
let shape = shapes.includes(params.get('shape')) ? params.get('shape') : 'triangle';
let covered = Math.min(32, Math.max(0, parseInt(params.get('cover'), 10) || 0));
let vision = params.get('view') !== 'text';
let worker, current = 0, result, lastGrid, urlTimer;

const translations = {
  lab: '互动实验室', share: '分享', trainLink: '亲手训练', title: '模型真的在', see: '看图吗？',
  intro: '它见过蓝色圆形和红色三角形，却从没见过蓝色三角形。换个图形，看看它怎么回答。',
  picture: '你的图片', random: '换一张', noInput: '未输入图片', color: '颜色', shape: '形状', cover: '从右侧遮住',
  askColor: '是什么颜色？', askShape: '是什么形状？', askCaption: '描述整张图片。', hide: '拿走图片，看看它怎么猜',
  error: '模型加载失败，请检查网络后重试。', retry: '重新加载', challenge: '挑战它的弱点',
  local: '在本机运行 · 131,430 个参数 · 518 KiB', weights: '模型权重', second: '30 张图的对照实验',
  testAll: '刚才只是猜对了吗？', scanText: '格子里是原图。模型按你的设置看图，测试全部 30 种组合。有多少次完整描述与原图一致？',
  seen: '训练中见过', unseen: '训练中未见', harder: '遮住 21 列', inspect: '点一张图查看回答', wrong: '描述错误',
  inside: '模型原理', how: '从像素到词。',
  explain: '一个小型卷积网络把图片变成四个视觉词元。两层 Transformer 先读这些词元，再读问题。三个答案都是独立生成的，所以颜色和形状都答对了，完整描述仍可能出错。',
  scope: '这里只使用一份训练好的权重和三个固定的英文问题。格子里是居中的图形，与教程里随机生成的测试集不同。模型不能描述真实照片。',
  read: '阅读实验教程', yourTurn: '轮到你了', train: '亲手训练一个。', training: '安装后，用两个 CPU 线程按默认配置跑一次，实测约 25 秒。打开 PyTorch 实验文件，把训练从 1,000 步缩短到 100 步。它先学会识别颜色，还是形状？',
  colab: '在 Colab 训练', source: 'PyTorch 源码', more: '探索一分钟 CPU 实验室', shareTitle: '分享这次实验',
  same: '打开链接，朋友就能用同一张图和相同设置继续实验。', copy: '复制链接', save: '保存结果图',
  blue: '蓝色', red: '红色', green: '绿色', orange: '橙色', purple: '紫色', yellow: '黄色',
  triangle: '三角形', circle: '圆形', square: '正方形', diamond: '菱形', cross: '十字形',
};
const english = Object.fromEntries([...document.querySelectorAll('[data-i]')].map(el => [el.dataset.i, el.textContent]));
const tr = key => zh ? translations[key] : (english[key] || key);
const label = pair => zh ? pair.split(' ').map(tr).join('') : pair;
const icons = {
  triangle: 'M12 2 23 22H1Z', circle: 'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0',
  square: 'M3 3h18v18H3Z', diamond: 'M12 1 23 12 12 23 1 12Z', cross: 'M8 2h8v6h6v8h-6v6H8v-6H2V8h6Z',
};
const pair = () => `${color} ${shape}`;
const mode = () => vision ? covered : -1;
const percent = () => `${Math.round(covered * 100 / 32)}%`;
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
const showBench = () => $('bench').scrollIntoView({behavior: reduced.matches ? 'instant' : 'smooth', block: 'nearest'});

function paint(canvas, pixels) {
  canvas.getContext('2d').putImageData(new ImageData(pixels, 32, 32), 0, 0);
}

for (const key of [...Object.keys(colors), ...shapes]) {
  const button = document.createElement('button');
  button.dataset.value = key;
  if (colors[key]) {
    button.style.setProperty('--swatch', `rgb(${colors[key]})`);
    $('colors').append(button);
  } else {
    button.innerHTML = `<svg aria-hidden="true" viewBox="0 0 24 24"><path d="${icons[key]}"/></svg>`;
    $('shapes').append(button);
  }
  button.onclick = () => {
    if (colors[key]) color = key;
    else shape = key;
    update();
  };
}

for (const s of shapes) {
  for (const c of Object.keys(colors)) {
    const name = `${c} ${s}`;
    const cell = document.createElement('button');
    cell.className = 'cell' + (heldOut.includes(name) ? ' unseen' : '');
    cell.dataset.pair = name;
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 32;
    canvas.setAttribute('aria-hidden', 'true');
    paint(canvas, draw(c, s, 0));
    cell.append(canvas);
    cell.onclick = () => {
      color = c; shape = s;
      update();
      showBench();
    };
    $('matrix').append(cell);
  }
}

function language() {
  document.documentElement.lang = zh ? 'zh-CN' : 'en';
  document.title = zh ? '模型真的在看图吗？ · TinyExp 互动实验室' : 'Does this AI really see? · TinyVLM by TinyExp';
  for (const node of document.querySelectorAll('[data-i]')) node.textContent = tr(node.dataset.i);
  $('language').textContent = zh ? 'EN' : '中文';
  $('language').lang = zh ? 'en' : 'zh-CN';
  $('home').href = zh ? '../../index.zh-CN/' : '../../';
  $('more').href = zh ? '../../index.zh-CN/#cpu' : '../../#one-minute-cpu-lab';
  $('tutorial').href = `../../experiments/vision-language/tiny_vlm${zh ? '.zh-CN' : ''}/`;
  $('close').setAttribute('aria-label', zh ? '关闭' : 'Close');
  $('reset').title = zh ? '重置' : 'Reset';
  $('reset').setAttribute('aria-label', $('reset').title);
  $('random').setAttribute('aria-label', tr('random'));
  $('colors').setAttribute('aria-label', tr('color'));
  $('shapes').setAttribute('aria-label', tr('shape'));
  for (const b of document.querySelectorAll('.choices button')) {
    b.title = tr(b.dataset.value);
    b.setAttribute('aria-label', b.title);
  }
}

function experimentURL() {
  const url = new URL(location.href);
  url.search = new URLSearchParams({color, shape, cover: covered, view: vision ? 'image' : 'text', lang: zh ? 'zh' : 'en'});
  return url.href;
}

function update() {
  clearTimeout(urlTimer);
  urlTimer = setTimeout(() => history.replaceState(null, '', experimentURL()), 180);
  $('intro').textContent = pair() === 'orange diamond' ? (zh ?
    '模型能分别说对颜色和形状，描述整张图时却会答错吗？试试在遮住 12 列和 13 列之间切换。' :
    'Can it get both parts right but the caption wrong? Switch between 12 and 13 hidden columns.') : tr('intro');
  for (const button of document.querySelectorAll('.choices button')) {
    button.setAttribute('aria-pressed', [color, shape].includes(button.dataset.value));
  }
  $('color-label').textContent = tr(color);
  $('shape-label').textContent = tr(shape);
  $('cover').value = covered;
  $('cover').disabled = !vision;
  $('cover').setAttribute('aria-valuetext', `${percent()} (${covered}/32)`);
  $('percent').textContent = vision ? `${percent()} · ${covered}/32` : '—';
  $('mask').hidden = !vision || !covered;
  $('mask').style.width = `${covered / 32 * 100}%`;
  $('stage').classList.toggle('off', !vision);
  $('stage').title = vision ? (zh ? '在图上左右拖动，遮住一部分' : 'Drag across the picture to cover it') : '';
  $('disconnected').hidden = vision;
  $('pixels').setAttribute('aria-label', vision ? `${label(pair())}, ${tr('cover')} ${percent()}` : tr('noInput'));
  paint($('pixels'), draw(color, shape, vision ? covered : 0));
  const unseen = heldOut.includes(pair());
  $('split').classList.toggle('seen', !unseen);
  $('split').textContent = tr(unseen ? 'unseen' : 'seen');
  $('vision').setAttribute('aria-pressed', vision);
  $('vision').querySelector('span').textContent = vision ? tr('hide') : zh ? '把图片还给它' : 'Give the image back';
  $('slash').style.display = vision ? '' : 'none';
  const hard = covered === 21 && vision;
  $('harder').querySelector('span').textContent = hard || !vision ? (zh ? '看完整图片' : 'Show full pictures') : tr('harder');
  $('condition').textContent = !vision ? tr('noInput') : covered === 0 ? (zh ? '完整图片' : 'Full pictures') :
    zh ? `每张图遮住 ${covered} 列（${percent()}）` : `${covered} of 32 columns covered (${percent()})`;
  $('challenge').querySelector('span').textContent = !vision ? (zh ? '改用纯白图' : 'Try a white image') :
    pair() === 'orange diamond' && covered === 13 ? (zh ? '再露出一列' : 'Reveal one column') :
    pair() === 'orange diamond' && covered === 12 ? (zh ? '再遮住一列' : 'Cover one more') : tr('challenge');
  if (!result) $('status').textContent = zh ? '加载模型中…' : 'Loading model…';
  $('share').disabled = true;
  if (lastGrid?.cover !== mode()) {
    $('seen').textContent = $('unseen').textContent = '…';
    $('matrix').setAttribute('aria-busy', 'true');
  }
  grid();
  worker?.postMessage({id: ++current, color, shape, cover: mode()});
}

function grid() {
  const scores = [0, 0];
  const ready = lastGrid?.cover === mode();
  for (const cell of $('matrix').children) {
    const name = cell.dataset.pair;
    const answer = ready ? lastGrid.captions[name] : null;
    const group = heldOut.includes(name) ? 1 : 0;
    if (answer === name) scores[group]++;
    cell.classList.toggle('miss', ready && answer !== name);
    cell.setAttribute('aria-current', name === pair());
    cell.title = `${label(name)} · ${tr(group ? 'unseen' : 'seen')}` + (ready ? ` → ${answer || '∅'}` : '');
    cell.setAttribute('aria-label', cell.title);
  }
  if (ready) {
    $('matrix').setAttribute('aria-busy', 'false');
    $('seen').textContent = `${scores[0]} / 24`;
    $('unseen').textContent = `${scores[1]} / 6`;
  }
}

function explain([c, s, caption]) {
  if (!vision) return zh ? '它只读到了三个问题。换个颜色或形状，它的回答还会变吗？' : 'It only gets the questions. Change the color or shape. Do its guesses change?';
  if (covered === 32) return zh ? '白图也会产生四个视觉词元。再拿走图片，比较两次猜测。' : 'A white image still produces four visual tokens. Take the image away and compare the guesses.';
  if (pair() === 'orange diamond' && covered === 12) return zh ? '现在它认出了菱形。再遮住一列，它还能答对三个问题吗？' : 'It recognizes a diamond. Cover just one more column. Will it still get all three right?';
  if (c === color && s === shape && caption !== pair()) return zh ? '颜色和形状都答对了，整句却错了！三个问题是分开回答的。' : 'Both parts are right, but the caption is wrong! The three answers are generated independently.';
  if (caption === pair() && (c !== color || s !== shape)) return zh ? '整句答对了，单问却答错了。这是三次独立预测。' : 'The caption is right, but a separate answer is wrong. Each question gets its own prediction.';
  if (caption !== pair()) return zh ? `原图是${label(pair())}。试试少遮住几列，答案会变回来吗？` : `Original: ${pair()}. Reveal a few columns. When does the answer flip?`;
  if (covered) return zh ? '遮挡部分在输入中是纯白色。继续拖动，看看它在哪里改变答案。' : 'Hatched pixels are white to the model. Drag the slider to find the point where its answer changes.';
  if (heldOut.includes(pair())) return zh ? `训练时，它没见过${label(pair())}。拿走图片，它还会怎么猜？` : `It got “${pair()}” right without training on that pair. What will it say without the image?`;
  return zh ? '这种组合出现在训练中。试试蓝色三角形，或在下方选择虚线框中的图形。' : 'This combination was in training. Try a blue triangle or a dashed tile below.';
}

function showAnswers(answers) {
  result = answers;
  $('status').textContent = vision ? (zh ? '正在看图' : 'Image on') : (zh ? '仅文字' : 'Text only');
  answers.forEach((text, i) => {
    const node = $('answer' + i);
    const hit = text === [color, shape, pair()][i];
    node.textContent = text || '∅';
    node.className = hit ? 'hit' : 'miss';
    node.setAttribute('aria-label', `${text || '∅'} · ${hit ? (zh ? '正确' : 'correct') : (zh ? '错误' : 'incorrect')}`);
  });
  $('insight').textContent = explain(answers);
  $('share').disabled = false;
}

function start() {
  worker?.terminate();
  $('failure').hidden = true;
  $('insight').textContent = '';
  $('vision').disabled = false;
  function fail() {
    $('failure').hidden = false;
    $('insight').textContent = tr('error');
    $('share').disabled = true;
    $('vision').disabled = true;
    $('matrix').setAttribute('aria-busy', 'false');
  }
  try {
    worker = new Worker(new URL('worker.js', import.meta.url), {type: 'module'});
    worker.onerror = fail;
    worker.onmessage = ({data}) => {
      if (data.error) fail();
      else if (data.answers && data.id === current) showAnswers(data.answers);
      else if (data.captions && data.cover === mode()) { lastGrid = data; grid(); }
    };
    update();
  } catch { fail(); }
}

$('language').onclick = () => {
  zh = !zh;
  language();
  update();
  if (!$('failure').hidden) $('insight').textContent = tr('error');
};
$('cover').oninput = e => { covered = Number(e.target.value); update(); };
$('stage').onpointerdown = e => {
  if (!vision || e.button !== 0) return;
  const stage = $('stage');
  stage.setPointerCapture(e.pointerId);
  const {right, width} = stage.getBoundingClientRect();
  stage.onpointermove = event => {
    const n = Math.min(32, Math.max(0, Math.round(32 * (right - event.clientX) / width)));
    if (covered !== n) { covered = n; update(); }
  };
  stage.onlostpointercapture = () => { stage.onpointermove = null; };
};
$('vision').onclick = () => { vision = !vision; update(); };
$('reset').onclick = () => { color = 'blue'; shape = 'triangle'; covered = 0; vision = true; update(); };
$('random').onclick = () => {
  const choices = heldOut.filter(name => name !== pair());
  [color, shape] = choices[Math.floor(Math.random() * choices.length)].split(' ');
  update();
};
$('harder').onclick = () => { covered = vision && covered !== 21 ? 21 : 0; vision = true; update(); };
$('challenge').onclick = () => {
  if (!vision) { vision = true; covered = 32; }
  else {
    covered = pair() === 'orange diamond' && covered === 12 ? 13 : 12;
    color = 'orange'; shape = 'diamond';
  }
  update();
  showBench();
};
$('retry').onclick = start;

function postcard() {
  const canvas = $('postcard'), ctx = canvas.getContext('2d');
  ctx.fillStyle = '#181d27'; ctx.fillRect(0, 0, 1200, 630);
  ctx.fillStyle = '#cffb76'; ctx.font = 'bold 30px monospace'; ctx.fillText('TinyExp / TinyVLM', 56, 66);
  ctx.font = '26px sans-serif'; ctx.textAlign = 'right';
  ctx.fillText(zh ? '131K 参数 · 浏览器内运行' : '131K parameters · In your browser', 1144, 66);
  ctx.textAlign = 'left';
  ctx.fillStyle = '#fff'; ctx.font = 'bold 58px sans-serif'; ctx.fillText(tr('title') + tr('see'), 56, 147);
  ctx.imageSmoothingEnabled = false; ctx.drawImage($('pixels'), 56, 192, 320, 320);
  if (vision && covered) {
    const boundary = 56 + (32 - covered) * 10;
    ctx.fillStyle = '#e2e6ef'; ctx.fillRect(boundary, 192, 320 + 56 - boundary, 320);
    ctx.strokeStyle = '#586476'; ctx.lineWidth = 3; ctx.setLineDash([8, 8]);
    ctx.beginPath(); ctx.moveTo(boundary, 192); ctx.lineTo(boundary, 512); ctx.stroke(); ctx.setLineDash([]);
  } else if (!vision) {
    ctx.fillStyle = '#181d27d9'; ctx.fillRect(56, 192, 320, 320);
    ctx.fillStyle = '#fff'; ctx.font = 'bold 28px sans-serif'; ctx.fillText(tr('noInput'), 96, 362, 245);
  }
  result.forEach((answer, i) => {
    ctx.fillStyle = '#bac4d8'; ctx.font = '27px sans-serif'; ctx.fillText(tr(['askColor','askShape','askCaption'][i]), 435, 226 + i * 110);
    const correct = answer === [color, shape, pair()][i];
    ctx.fillStyle = correct ? '#cffb76' : '#ffac94';
    ctx.font = 'bold 46px monospace'; ctx.fillText((answer || '∅') + (correct ? ' ✓' : ' ×'), 435, 278 + i * 110, 695);
  });
  ctx.font = '26px sans-serif'; ctx.fillStyle = '#fff';
  const condition = zh ? `遮住 ${covered} 列` : `${covered} columns covered`;
  ctx.fillText(`${label(pair())} · ${vision ? condition : tr('noInput')}`, 56, 580, 560);
  ctx.fillStyle = '#cffb76'; ctx.fillText('hkust-sail.github.io/tinyexp/play/tiny-vlm/', 643, 580, 505);
  $('download').href = canvas.toDataURL('image/png');
}
$('share').onclick = () => {
  postcard();
  $('link-field').value = experimentURL();
  $('copy').textContent = tr('copy');
  $('share-box').showModal();
};
$('close').onclick = () => $('share-box').close();
$('link-field').onclick = e => e.target.select();
$('copy').onclick = async () => {
  try {
    await navigator.clipboard.writeText($('link-field').value);
    $('copy').textContent = zh ? '已复制 ✓' : 'Copied ✓';
  } catch {
    $('link-field').select();
    $('copy').textContent = zh ? '请手动复制' : 'Copy manually';
  }
};
language();
start();
