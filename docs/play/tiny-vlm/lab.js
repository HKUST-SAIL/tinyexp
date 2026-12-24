import {colors, shapes, draw} from './model.js';

const $ = id => document.getElementById(id);
const zh = document.documentElement.lang.startsWith('zh');
const names = {
  blue: '蓝色', red: '红色', green: '绿色', orange: '橙色', purple: '紫色', yellow: '黄色',
  triangle: '三角形', circle: '圆形', square: '正方形', diamond: '菱形', cross: '十字形',
};
const params = new URLSearchParams(location.search);
for (const [id, choices, initial] of [['color', Object.keys(colors), 'orange'], ['shape', shapes, 'diamond']]) {
  for (const value of choices) $(id).add(new Option(zh ? names[value] : value, value));
  $(id).value = choices.includes(params.get(id)) ? params.get(id) : initial;
}
$('cover').value = params.get('cover') ?? 12;
$('text-only').checked = params.get('view') === 'text';

const button = $('challenge');
let current = 0;
function update() {
  const color = $('color').value, shape = $('shape').value;
  const cover = Number($('cover').value), textOnly = $('text-only').checked;
  const pixels = draw(color, shape, textOnly ? 0 : cover);
  $('pixels').getContext('2d').putImageData(new ImageData(pixels, 32, 32), 0, 0);
  $('pixels').hidden = textOnly;
  $('mask').hidden = textOnly || !cover;
  $('mask').style.width = `${cover / 32 * 100}%`;
  $('original').textContent = zh ? `原图：${names[color]}${names[shape]}` : `Original: ${color} ${shape}`;
  $('hidden-columns').textContent = textOnly ? (zh ? '未输入图片' : 'No image') :
    (zh ? `遮住 ${cover} / 32 列` : `${cover}/32 hidden`);
  $('cover').disabled = textOnly;
  if (textOnly) button.textContent = zh ? '放回图片' : 'Show the picture';
  else if (cover === 12) button.textContent = zh ? '再遮住一列 →' : 'Cover one more column →';
  else if (cover === 13) button.textContent = zh ? '再遮住三列 →' : 'Cover three more columns →';
  else button.textContent = zh ? '回到遮住 12 列 ↩' : 'Back to 12 hidden columns ↩';
  worker.postMessage({id: ++current, pixels: textOnly ? null : pixels});
}

function save() {
  const url = new URL(location.href);
  const settings = new URLSearchParams();
  if ($('color').value !== 'orange') settings.set('color', $('color').value);
  if ($('shape').value !== 'diamond') settings.set('shape', $('shape').value);
  if ($('cover').value !== '12') settings.set('cover', $('cover').value);
  if ($('text-only').checked) settings.set('view', 'text');
  url.search = settings;
  history.replaceState(history.state, '', url);
  for (const link of document.querySelectorAll('.md-select__link[hreflang]')) link.search = url.search;
}

$('settings').oninput = update;
$('settings').onchange = save;
button.onclick = () => {
  if ($('text-only').checked) $('text-only').checked = false;
  else $('cover').value = {12: 13, 13: 16}[$('cover').value] ?? 12;
  update();
  save();
};

function fail() {
  $('settings').disabled = true;
  button.disabled = false;
  button.textContent = zh ? '模型加载失败，点击重试' : 'Model unavailable. Retry';
  button.onclick = () => location.reload();
}

const worker = new Worker(new URL('worker.js', import.meta.url), {type: 'module'});
worker.onerror = fail;
worker.onmessage = ({data}) => {
  if (data.error) return fail();
  if (data.ready) {
    update();
    save();
    return;
  }
  if (data.id !== current) return;
  button.disabled = $('settings').disabled = false;
  const color = $('color').value, shape = $('shape').value;
  const original = [color, shape, `${color} ${shape}`];
  data.answers.forEach((answer, i) => {
    const hit = answer === original[i];
    const node = $('answer' + i);
    node.textContent = answer || '∅';
    node.className = hit ? 'hit' : 'miss';
    node.setAttribute('aria-label', `${node.textContent} · ${hit ? 'correct' : 'incorrect'}`);
  });
  const [c, s, caption] = data.answers;
  if ($('text-only').checked) {
    $('insight').textContent = zh ? '模型只读到了问题。换一张图，答案会变吗？' :
      'TinyVLM only sees the questions. Do its answers change if you switch pictures?';
  } else if (c === color && s === shape && caption !== original[2]) {
    $('insight').textContent = zh ? '颜色和形状都答对了，整句却错了。模型单独生成描述，不会把前两个答案拼起来。' :
      'Both parts are right, but the caption is wrong. TinyVLM writes it without seeing its first two answers.';
  } else {
    $('insight').textContent = zh ? '模型在本机运行。斜线区域的像素会被涂成白色。' :
      'TinyVLM runs on your device. It sees the hatched area as white pixels.';
  }
};
