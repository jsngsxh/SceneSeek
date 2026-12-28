const main = document.querySelector('#main');
const toastNode = document.querySelector('#toast');
const isAdmin = location.pathname === '/admin';
if (!isAdmin) main.classList.add('contributor-main');
let language = !isAdmin && new URL(location.href).searchParams.get('lang') === 'en' ? 'en' : 'zh';
const tr = (chinese, english) => language === 'en' ? english : chinese;
const isElement = (value) => value instanceof Node;
const labels = { pending: '待审核', approved: '已通过', rejected: '已退回' };

function useInvitationLanguage(locale) {
  language = locale === 'en' ? 'en' : 'zh';
  const title = tr('SceneSeek 标注工作台', 'SceneSeek Annotation Workspace');
  document.documentElement.lang = tr('zh-CN', 'en');
  document.title = title;
  document.querySelector('.brand').setAttribute('aria-label', title);
  document.querySelector('.brand-label').textContent = tr('标注工作台', 'Annotation Workspace');
  document.querySelector('nav').setAttribute('aria-label', tr('工作台', 'Workspace'));
  document.querySelector('#submit-nav').textContent = tr('标注提交', 'Submit annotations');
  document.querySelector('#admin-nav').textContent = tr('接收后台', 'Review dashboard');
}

function el(tag, options = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(options)) {
    if (value === undefined || value === null) continue;
    if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
    else if (key === 'class') node.className = value;
    else if (key === 'checked' || key === 'disabled' || key === 'hidden') node[key] = value;
    else node.setAttribute(key, String(value));
  }
  for (const child of children.flat()) {
    if (child !== undefined && child !== null) node.append(isElement(child) ? child : document.createTextNode(String(child)));
  }
  return node;
}
const text = (value, style = 'muted small') => el('p', { class: style }, value);
const button = (label, callback, style = '', extra = {}) => el('button',
  { type: 'button', class: style, onclick: callback, ...extra }, label);
const heading = (name, detail, actions) => el('section', { class: 'page-top' },
  el('div', {}, el('h1', {}, name), detail && el('p', {}, detail)), actions);
const card = (title, content, action) => el('section', { class: 'panel' },
  el('div', { class: 'panel-head' }, el('h2', {}, title), action),
  el('div', { class: 'panel-body' }, content));
const field = (name, ...inputs) => el('label', { class: 'field' }, el('span', { class: 'field-title' }, name), ...inputs);
const input = (attrs = {}) => el('input', attrs);
const notice = (message = '', error = false) => el('p', {
  class: 'notice' + (error ? ' error' : ''), role: 'status', hidden: !message,
}, message);
const emptyQuery = () => ({ text: '', answer: 'segments', segments: [] });
const clone = (value) => JSON.parse(JSON.stringify(value));
const stateTag = (state) => el('span', { class: 'flag ' + state }, labels[state] || state);
const dateText = (iso) => iso ? new Intl.DateTimeFormat('zh-CN', { month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit' }).format(new Date(iso)) : '';
const sizeText = (n) => n < 1024 ** 2 ? (n / 1024).toFixed(0) + ' KB' : (n / 1024 ** 2).toFixed(1) + ' MB';
let toastTimer;
function toast(message) {
  clearTimeout(toastTimer);
  toastNode.textContent = message;
  toastNode.hidden = false;
  toastTimer = setTimeout(() => { toastNode.hidden = true; }, 4200);
}
function alertAt(node, message, error = true) {
  node.textContent = message;
  node.classList.toggle('error', error);
  node.hidden = !message;
}

const uploadErrors = {
  401: 'This invitation is invalid or has expired. Ask the administrator for a new link.',
  403: 'This request was blocked. Reopen your invitation and try again.',
  404: 'This upload could not be found.',
  409: 'The upload changed or is still being processed.',
  413: 'The selected file or submission is too large.',
  415: 'The upload chunk has an unsupported format.',
  422: 'Check the video and annotation times, then try again.',
};
const englishMediaErrors = {
  '请上传 MP4、MOV 或 WebM 格式的有效视频。': 'Upload a valid MP4, MOV, or WebM video.',
  '服务器无法读取原片。': 'The server could not read the original video.',
  '原片缺少有效的视频画面或时长。': 'The file has no readable video or duration.',
  '播放器和服务器读取的时长不同，请重新选择原片并标注。': 'The browser and server read different durations. Select the original video again and update your annotations.',
};

async function api(url, { method = 'GET', data, invite, body, headers = {}, signal } = {}) {
  if (invite) headers.Authorization = 'Bearer ' + invite;
  if (data !== undefined) {
    headers['Content-Type'] = 'application/json';
    body = JSON.stringify(data);
  }
  const response = await fetch(url, { method, headers, body, signal, credentials: 'same-origin' });
  const result = await response.json();
  if (!response.ok) {
    const error = new Error(tr(result.message || '操作未完成，请重试。',
      englishMediaErrors[result.message] || uploadErrors[response.status] || 'The request could not be completed. Please try again.'));
    error.status = response.status;
    error.details = result;
    throw error;
  }
  return result;
}
async function runButton(node, operation) {
  node.disabled = true;
  try { await operation(); } catch (error) { toast(error.message); }
  finally { node.disabled = false; }
}

function formatTime(ms) {
  const duration = Math.max(0, Math.round(ms || 0));
  const format = (number, length = 2) => String(number).padStart(length, '0');
  return `${format(Math.floor(duration / 60000))}:${format(Math.floor(duration / 1000) % 60)}.${format(duration % 1000, 3)}`;
}
function parseTime(label) {
  const value = label.trim();
  if (/^\d+(?:\.\d{1,3})?$/.test(value)) return Math.round(Number(value) * 1000);
  if (/^\d+:\d{1,2}(?:\.\d{1,3})?$/.test(value)) {
    const [min, sec] = value.split(':').map(Number);
    if (sec < 60) return Math.round((min * 60 + sec) * 1000);
  }
  return NaN;
}
function validate(queries, duration) {
  return queries.map((item, index) => {
    const tag = tr(`第 ${index + 1} 条查询`, `Query ${index + 1}`);
    if (!item.text.trim() && item.original_text === undefined) throw new Error(tag + tr('还没有填写。', ' is empty.'));
    const query = { text: item.text.trim(), ...(item.source_index === undefined ? {} : { source_index: item.source_index }) };
    if (item.answer === 'none') return { ...query, answer: 'none', segments: [] };
    if (!item.segments.length) throw new Error(tag + tr('请添加时间段，或选择无匹配。', ' needs a time range or a No match answer.'));
    const sorted = [...item.segments].sort((a, b) => a.start_ms - b.start_ms);
    sorted.forEach((clip, i) => {
      if (clip.start_ms < 0 || clip.end_ms > duration || clip.start_ms >= clip.end_ms
          || (i && clip.start_ms < sorted[i - 1].end_ms)) {
        throw new Error(tag + tr('的起止时间无效或有重叠。', ' has invalid or overlapping times.'));
      }
    });
    return { ...query, answer: 'segments', segments: sorted };
  });
}

function player({ inlineControls = false } = {}) {
  const video = el('video', { class: 'player', controls: inlineControls ? undefined : true,
    playsinline: '', preload: 'metadata', hidden: true });
  const position = el('output', { class: 'mono small' }, formatTime(0));
  const length = el('span', { class: 'mono small' });
  const marks = el('div', { class: 'timeline', 'aria-hidden': 'true' });
  const needle = el('div', { class: 'needle' });
  const play = inlineControls ? button(tr('播放', 'Play'), togglePlayback, 'minor subtle playback-switch',
    { 'aria-label': tr('播放视频', 'Play video') }) : null;
  const seek = input({ type: 'range', class: 'timeline-slider', min: 0, max: 0, step: 1,
    value: 0, 'aria-label': tr('原片播放位置', 'Video position'),
    onpointerdown: inlineControls ? pauseScrub : undefined,
    oninput: () => { (inlineControls ? scrub : go)(Number(seek.value)); } });
  const section = el('div', { hidden: true },
    el('div', { class: 'position' }, el('div', { class: 'position-current' }, play, position), length), marks, seek);
  let total = 0, stop, previewRequest = 0, pendingSeek, seekFrame;
  function current() { return Math.min(total, Math.round((video.currentTime || 0) * 1000)); }
  function showPosition(ms) {
    seek.value = String(ms);
    position.textContent = formatTime(ms);
    needle.style.setProperty('--position', total ? Math.min(100, ms / total * 100) + '%' : '0%');
  }
  function clearScrub() {
    pendingSeek = undefined;
    if (seekFrame !== undefined) cancelAnimationFrame(seekFrame);
    seekFrame = undefined;
  }
  function go(ms) {
    stop = undefined;
    clearScrub();
    if (video.readyState < 1) return;
    video.currentTime = Math.max(0, Math.min(total, ms)) / 1000;
    showPosition(ms);
  }
  function pauseScrub() {
    previewRequest++;
    stop = undefined;
    if (!video.paused) video.pause();
  }
  function scheduleScrub() {
    if (pendingSeek === undefined || video.seeking || seekFrame !== undefined) return;
    seekFrame = requestAnimationFrame(() => {
      seekFrame = undefined;
      if (video.seeking || video.readyState < 1) return;
      // Keep the newest requested position while the decoder finishes the previous seek.
      const seconds = Math.min(pendingSeek, Math.max(0, total - 1)) / 1000;
      pendingSeek = undefined;
      if (Math.abs(video.currentTime - seconds) >= .0005) video.currentTime = seconds;
    });
  }
  function scrub(ms) {
    pauseScrub();
    if (!total || video.readyState < 1) return;
    pendingSeek = Math.max(0, Math.min(total, ms));
    showPosition(pendingSeek);
    scheduleScrub();
  }
  function playVideo() {
    video.play().catch((error) => {
      if (error.name !== 'AbortError') toast(tr('暂时无法播放，请重试。', 'Could not play the video. Please try again.'));
    });
  }
  function togglePlayback() {
    if (!video.paused) return video.pause();
    if (pendingSeek !== undefined) go(pendingSeek);
    playVideo();
  }
  function preview(clip) {
    const request = ++previewRequest;
    function seekToAnswer() {
      if (request !== previewRequest) return;
      go(clip.start_ms);
      stop = clip.end_ms;
    }
    if (video.readyState >= 1) seekToAnswer();
    else video.addEventListener('loadedmetadata', seekToAnswer, { once: true });
    video.scrollIntoView({ block: 'nearest' });
    playVideo();
  }
  video.addEventListener('seeked', scheduleScrub);
  if (play) {
    const updatePlay = () => {
      const paused = video.paused || video.ended;
      play.textContent = paused ? tr('播放', 'Play') : tr('暂停', 'Pause');
      play.setAttribute('aria-label', paused ? tr('播放视频', 'Play video') : tr('暂停视频', 'Pause video'));
    };
    for (const event of ['play', 'pause', 'ended', 'emptied']) video.addEventListener(event, updatePlay);
  }
  video.addEventListener('timeupdate', () => {
    const value = current();
    if (stop !== undefined && value >= stop && !video.seeking) {
      video.pause();
      go(stop);
    } else if (pendingSeek === undefined) showPosition(value);
  });
  function setMarkers(clips) {
    marks.replaceChildren();
    if (total) for (const clip of clips) {
      const item = el('div', { class: 'interval' });
      item.style.setProperty('--start', (clip.start_ms / total * 100) + '%');
      item.style.setProperty('--length', ((clip.end_ms - clip.start_ms) / total * 100) + '%');
      marks.append(item);
    }
    marks.append(needle);
  }
  return {
    video, section, go, scrub, pauseScrub, preview, setMarkers,
    setDuration(ms) {
      total = ms;
      previewRequest++;
      stop = undefined;
      clearScrub();
      seek.max = String(ms);
      if (!ms) showPosition(0);
      length.textContent = formatTime(ms);
      section.hidden = !ms;
      setMarkers([]);
    },
  };
}

function annotations(queries, viewer, total, timingHost) {
  const host = el('div', {});
  let selected = 0;
  function draw() {
    const item = queries[selected];
    const tabs = el('div', { class: 'query-tabs' });
    queries.forEach((_, index) => tabs.append(button(tr(`查询 ${index + 1}`, `Query ${index + 1}`), () => { selected = index; draw(); },
      'minor', { 'aria-selected': index === selected })));
    tabs.append(button(tr('添加查询', 'Add query'), () => { queries.push(emptyQuery()); selected = queries.length - 1; draw(); },
      'minor subtle', { disabled: queries.length >= 20 }));
    const query = el('textarea', { maxlength: 500, placeholder: tr('例如：找出穿黑色衣服的人做俯卧撑的片段',
      'e.g. Find the person in black doing push-ups') }, item.text);
    query.addEventListener('input', () => { item.text = query.value; });
    const none = input({ type: 'checkbox', checked: item.answer === 'none', onchange: () => {
      item.answer = none.checked ? 'none' : 'segments';
      draw();
    } });
    const selectNone = el('label', { class: 'check small' }, none, tr('这条查询在原片里无匹配', 'No match in this video'));
    const remove = queries.length > 1 ? button(tr('删除查询', 'Remove query'), () => {
      if ((item.text || item.original_text || item.segments.length) && !confirm(tr('删除这条查询和对应标注？',
        'Remove this query and its annotations?'))) return;
      queries.splice(selected, 1);
      selected = Math.min(selected, queries.length - 1);
      draw();
    }, 'minor subtle danger') : null;
    viewer.setMarkers(item.answer === 'segments' ? item.segments : []);
    if (timingHost) timingHost.replaceChildren();
    host.replaceChildren(tabs, field(tr('中文查询', 'English query'), query),
      item.original_text === undefined ? null : text('英文原文 ' + item.original_text),
      item.needs_translation ? notice('请填写中文译文后再审核通过。', true) : null,
      el('div', { class: 'section-title' }, selectNone, remove));
    if (item.answer === 'none') return;
    const error = notice();
    const first = input({ value: formatTime(0), inputmode: 'decimal', 'aria-label': tr('起点时间', 'Start time') });
    const last = input({ value: formatTime(Math.min(total, 1000)), inputmode: 'decimal', 'aria-label': tr('终点时间', 'End time') });
    const handles = new Map();
    function setTime(control, ms) {
      control.value = formatTime(ms);
      if (handles.has(control)) handles.get(control).value = String(ms);
    }
    let editing = -1;
    const apply = button(tr('添加时间段', 'Add time range'), () => {
      const start_ms = parseTime(first.value), end_ms = parseTime(last.value);
      if (!Number.isSafeInteger(start_ms) || !Number.isSafeInteger(end_ms) || start_ms < 0 || end_ms > total
          || end_ms <= start_ms) {
        return alertAt(error, tr('请填写原片内的起止时间，终点须晚于起点。', 'Enter times in the video. The end must be after the start.'));
      }
      if (item.segments.some((clip, i) => i !== editing && clip.start_ms < end_ms && start_ms < clip.end_ms)) {
        return alertAt(error, tr('这段与已有答案重叠，请调整时间。', 'This range overlaps another answer. Adjust its times.'));
      }
      if (editing >= 0) item.segments[editing] = { start_ms, end_ms };
      else item.segments.push({ start_ms, end_ms });
      item.segments.sort((a, b) => a.start_ms - b.start_ms);
      draw();
    }, 'primary minor', { disabled: !total || item.segments.length >= 50 });
    const cancelEdit = button(tr('取消编辑', 'Cancel editing'), draw, 'minor subtle', { hidden: true });
    function positionField(caption, control, sliderLabel) {
      const slider = input({ type: 'range', class: 'endpoint-slider', min: 0, max: total, step: 1,
        value: parseTime(control.value), disabled: !total, 'aria-label': sliderLabel });
      handles.set(control, slider);
      const moveVideo = timingHost ? viewer.scrub : viewer.go;
      if (timingHost) slider.addEventListener('pointerdown', viewer.pauseScrub);
      slider.addEventListener('input', () => {
        const time = Number(slider.value);
        setTime(control, time);
        moveVideo(time);
      });
      control.addEventListener('change', () => {
        const time = parseTime(control.value);
        if (Number.isFinite(time) && time <= total) {
          slider.value = String(time);
          moveVideo(time);
        }
      });
      return el('div', { class: 'clip-endpoint stack' }, slider, field(caption, control));
    }
    const intervals = el('div', { class: 'slices gap-top' });
    for (const [index, clip] of item.segments.entries()) {
      const time = el('span', { class: 'mono' }, `${formatTime(clip.start_ms)} – ${formatTime(clip.end_ms)}`);
      intervals.append(el('div', { class: 'slice' }, time, el('div', { class: 'actions' },
        button(tr('播放', 'Play'), () => viewer.preview(clip), 'minor subtle'),
        button(tr('编辑', 'Edit'), () => {
          editing = index;
          setTime(first, clip.start_ms);
          setTime(last, clip.end_ms);
          apply.textContent = tr('保存时间段', 'Save time range');
          apply.disabled = false;
          cancelEdit.hidden = false;
          (timingHost || host).scrollIntoView({ block: 'nearest' });
          handles.get(first).focus({ preventScroll: true });
        }, 'minor subtle'),
        button(tr('删除', 'Remove'), () => { item.segments.splice(index, 1); draw(); }, 'minor subtle danger',
          { 'aria-label': tr(`删除第 ${index + 1} 段`, `Remove range ${index + 1}`) }))));
    }
    if (total || !timingHost) (timingHost || host).append(el('div', { class: 'line stack' },
      el('div', { class: 'clip-times' }, positionField(tr('起点', 'Start'), first, tr('拖动起点', 'Adjust start')),
        positionField(tr('终点', 'End'), last, tr('拖动终点', 'Adjust end'))),
      el('div', { class: 'actions' }, apply, cancelEdit), error));
    if (item.segments.length) host.append(intervals);
  }
  draw();
  return host;
}

const invitation = new URLSearchParams(location.hash.slice(1)).get('invite');
window.addEventListener('hashchange', () => location.reload());
if (location.protocol === 'http:' && !['localhost', '127.0.0.1', '[::1]'].includes(location.hostname)) {
  document.querySelector('#admin-nav').hidden = true;
}
useInvitationLanguage(language);
if (invitation) document.querySelector('#submit-nav').href = location.pathname + location.search + location.hash;
document.querySelector(isAdmin ? '#admin-nav' : '#submit-nav').setAttribute('aria-current', 'page');

function invitationPage() {
  const inviteInput = input({ placeholder: tr('粘贴邀请链接或邀请码', 'Paste an invitation link or code'), required: true });
  const error = notice();
  const form = el('form', { class: 'stack', onsubmit: (event) => {
    event.preventDefault();
    const value = inviteInput.value.trim();
    let code = value, english = language === 'en';
    try {
      const pasted = new URL(value);
      code = new URLSearchParams(pasted.hash.slice(1)).get('invite') || '';
      english = pasted.searchParams.get('lang') === 'en';
    } catch {}
    if (!/^[A-Za-z0-9_-]{32}$/.test(code)) return alertAt(error, tr('请输入有效的 SceneSeek 邀请链接或邀请码。',
      'Enter a valid SceneSeek invitation link or code.'));
    location.href = (english ? '/?lang=en' : '/') + '#invite=' + code;
  } }, field(tr('邀请链接或邀请码', 'Invitation link or code'), inviteInput),
  el('div', { class: 'actions' }, el('button', { type: 'submit', class: 'primary' }, tr('打开标注页', 'Open submission page'))), error);
  main.replaceChildren(heading(tr('标注提交', 'Submit annotations'), tr('通过邀请提交一段原片和对应的标注。',
    'Use an invitation to submit a video and its annotations.')),
  el('div', { class: 'login' }, card(tr('使用邀请', 'Use an invitation'), form)));
}

function storageRead(key) {
  try { return JSON.parse(localStorage.getItem(key)) || null; } catch { return null; }
}
function storageWrite(key, value) {
  try {
    if (value) localStorage.setItem(key, JSON.stringify(value));
    else localStorage.removeItem(key);
  } catch {}
}
const newKey = () => crypto.randomUUID?.() || Array.from(crypto.getRandomValues(new Uint8Array(18)),
  v => v.toString(16).padStart(2, '0')).join('');

async function contributorPage() {
  if (!invitation) return invitationPage();
  main.append(heading(tr('标注提交', 'Submit annotations'), tr('正在检查邀请…', 'Checking the invitation…')));
  let info;
  try { info = await api('/api/invite', { invite: invitation }); }
  catch (error) {
    const message = error.status ? error.message : tr('暂时无法连接，请重试。', 'Could not connect. Please try again.');
    return main.replaceChildren(heading(tr('标注提交', 'Submit annotations'), message),
      el('a', { href: tr('/', '/?lang=en'), class: 'button' }, tr('使用新邀请', 'Use another invitation')));
  }
  useInvitationLanguage(info.locale);
  const address = new URL(location.href);
  if (language === 'en') address.searchParams.set('lang', 'en');
  else address.searchParams.delete('lang');
  history.replaceState(null, '', address);
  document.querySelector('#submit-nav').href = address.pathname + address.search + address.hash;
  const persistent = 'sceneseek-upload-' + invitation.slice(0, 16);
  let resume = storageRead(persistent), queries = [emptyQuery()], source = null, total = 0, objectUrl, busy = false;
  let controller;
  const viewer = player({ inlineControls: true });
  const picker = input({ type: 'file', accept: 'video/mp4,video/quicktime,video/webm,.mp4,.mov,.webm', hidden: true });
  const drop = el('button', { class: 'drop', type: 'button', onclick: () => picker.click() },
    el('span', { class: 'stack' }, el('span', { class: 'upload-glyph', 'aria-hidden': 'true' }, '+'),
      el('strong', {}, tr('选择原片', 'Choose a video')), el('span', { class: 'muted small' },
        tr(`MP4、MOV 或 WebM，最大 ${sizeText(info.max_bytes)}`, `MP4, MOV, or WebM up to ${sizeText(info.max_bytes)}`))));
  const meta = el('div', { class: 'player-meta small muted', hidden: true });
  const change = button(tr('更换原片', 'Change video'), () => picker.click(), 'minor subtle', { hidden: true });
  const currentEditor = el('div', {});
  const timingEditor = el('div', { class: 'timing-editor' });
  const consent = input({ type: 'checkbox' });
  const help = notice(resume ? tr('有一条上传记录。重新选择原片后可继续上传。', 'Select the same video to resume your upload.') : '');
  const meter = el('progress', { class: 'upload-bar', max: 100, value: 0, hidden: true,
    'aria-label': tr('视频上传进度', 'Video upload progress') });
  const percent = text('', 'small muted mono');
  const pause = button(tr('暂停', 'Pause'), () => controller?.abort(), 'subtle', { hidden: true });
  const upload = button(tr('提交标注', 'Submit annotations'), () => submit(), 'primary', { disabled: true });
  const receipt = el('div', {});
  function buildEditor() { currentEditor.replaceChildren(annotations(queries, viewer, total, timingEditor)); }
  function keyOf(file) {
    return `${file.name}\u0001${file.size}\u0001${file.lastModified}`;
  }
  function selectFile(file) {
    if (busy || !file) return;
    if (file.size > info.max_bytes || file.size === 0) return alertAt(help,
      tr(`视频大小须在 ${sizeText(info.max_bytes)} 内。`, `Choose a non-empty video up to ${sizeText(info.max_bytes)}.`));
    if (source && keyOf(source) !== keyOf(file) && queries.some(q => q.text || q.segments.length)
        && !confirm(tr('更换原片会清空当前标注。继续吗？', 'Changing the video will clear these annotations. Continue?'))) return;
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    viewer.video.pause();
    total = 0;
    source = file;
    objectUrl = URL.createObjectURL(file);
    viewer.video.src = objectUrl;
    viewer.video.hidden = false;
    drop.hidden = true;
    change.hidden = false;
    viewer.setDuration(0);
    queries = resume?.file === keyOf(file) ? clone(resume.draft.queries) : [emptyQuery()];
    consent.checked = resume?.file === keyOf(file);
    meta.replaceChildren(el('strong', {}, file.name), el('span', {}, sizeText(file.size)));
    meta.hidden = false;
    upload.disabled = true;
    alertAt(help, '');
    buildEditor();
  }
  picker.addEventListener('change', () => { selectFile(picker.files[0]); picker.value = ''; });
  for (const name of ['dragenter', 'dragover']) drop.addEventListener(name, (event) => {
    event.preventDefault(); drop.classList.add('dragging');
  });
  drop.addEventListener('dragleave', () => drop.classList.remove('dragging'));
  drop.addEventListener('drop', (event) => {
    event.preventDefault(); drop.classList.remove('dragging');
    selectFile(event.dataTransfer.files[0]);
  });
  viewer.video.addEventListener('error', () => {
    total = 0;
    upload.disabled = true;
    alertAt(help, tr('这个浏览器无法播放原片编码。可以换一个浏览器或使用 H.264 MP4。',
      'This browser cannot play the video format. Try another browser or use an H.264 MP4.'));
  });
  viewer.video.addEventListener('loadedmetadata', () => {
    if (!source) return;
    total = Math.floor(viewer.video.duration * 1000);
    if (!Number.isSafeInteger(total) || total <= 0) return alertAt(help, tr('无法读取原片时长。', 'The video duration could not be read.'));
    viewer.setDuration(total);
    upload.disabled = false;
    buildEditor();
  });
  function progress(bytes) {
    const n = Math.floor(bytes / source.size * 100);
    meter.value = n;
    percent.textContent = n >= 100 ? tr('已上传，正在处理提交…', 'Uploaded. Processing your submission…')
      : `${n}% · ${sizeText(bytes)} / ${sizeText(source.size)}`;
  }
  async function attemptChunk(id, offset, signal) {
    const stop = Math.min(source.size, offset + info.chunk_bytes);
    for (let trial = 0; trial < 3; trial++) {
      try {
        return (await api('/api/submissions/' + id, { method: 'PUT', invite: invitation, signal,
          headers: { 'Content-Type': 'application/octet-stream', 'Upload-Offset': String(offset) },
          body: source.slice(offset, stop) })).offset;
      } catch (error) {
        if (signal.aborted || (error.status && error.status < 500 && error.status !== 409)) throw error;
        if (Number.isSafeInteger(error.details?.offset)) return error.details.offset;
        if (trial === 2) throw error;
        await new Promise(resolve => setTimeout(resolve, 450 * (trial + 1)));
        try {
          const state = await api('/api/submissions/' + id, { invite: invitation, signal });
          if (state.offset !== offset) return state.offset;
        } catch (checkError) { if (signal.aborted) throw checkError; }
      }
    }
    throw new Error(tr('上传连接暂时不可用。', 'The upload connection is temporarily unavailable.'));
  }
  async function submit() {
    if (!source || !total || busy) return;
    let draft;
    try {
      if (!consent.checked) throw new Error(tr('请确认你有权提供素材用于训练。', 'Confirm you have permission to provide this video for training.'));
      draft = { filename: source.name, bytes: source.size, duration_ms: total, queries: validate(queries, total), consent: true };
    } catch (error) { alertAt(help, error.message); return; }
    const serialized = JSON.stringify(draft);
    const reusable = resume?.file === keyOf(source) && JSON.stringify(resume.draft) === serialized;
    const client_key = reusable ? resume.client_key : newKey();
    resume = { file: keyOf(source), draft, client_key };
    storageWrite(persistent, resume);
    busy = true;
    currentEditor.inert = true;
    timingEditor.inert = true;
    consent.disabled = change.disabled = upload.disabled = true;
    pause.hidden = meter.hidden = false;
    controller = new AbortController();
    const signal = controller.signal;
    alertAt(help, '');
    try {
      const start = await api('/api/submissions', { invite: invitation, signal, method: 'POST',
        data: { ...draft, client_key } });
      let finished = start;
      if (start.status === 'uploading') {
        let offset = start.offset;
        progress(offset);
        while (offset < source.size) {
          offset = await attemptChunk(start.id, offset, signal);
          progress(offset);
        }
        finished = await api('/api/submissions/' + start.id + '/finish', { invite: invitation, method: 'POST', signal });
      }
      storageWrite(persistent, null);
      if (objectUrl) URL.revokeObjectURL(objectUrl);
      viewer.video.pause();
      receipt.replaceChildren(el('section', { class: 'panel goal stack' },
        el('h2', { class: 'success' }, tr('提交成功', 'Submission received')),
        text(tr('原片和标注已收齐，管理员可以在后台审核。', 'Your video and annotations were received for review.')),
        text(tr('提交编号 ', 'Submission ID ') + finished.id, 'mono micro'),
        el('div', { class: 'actions' }, button(tr('提交下一条', 'Submit another video'), () => location.reload(), 'primary'))));
      page.hidden = true;
    } catch (error) {
      const errorMessage = error.status ? error.message : tr(error.message, 'The upload could not be completed.');
      let message = signal.aborted ? tr('上传已暂停。再次提交即可继续。', 'Upload paused. Submit again to resume.')
        : errorMessage + tr(' 再次提交可从已上传的位置继续。', ' Submit again to resume from where it stopped.');
      if (error.status === 422) message = error.message;
      alertAt(help, message);
    } finally {
      busy = false;
      currentEditor.inert = false;
      timingEditor.inert = false;
      consent.disabled = change.disabled = upload.disabled = false;
      pause.hidden = true;
    }
  }
  const settings = el('div', { class: 'stack gap-top line' },
    el('label', { class: 'check small' }, consent, tr('我有权提供这段视频用于 SceneSeek 模型训练。',
      'I have permission to provide this video for SceneSeek model training.')),
    help, meter, percent, el('div', { class: 'actions right' }, pause, upload));
  const preview = card(tr('原片预览', 'Video preview'), el('div', {}, picker, drop, viewer.video,
    viewer.section, timingEditor, meta), change);
  preview.classList.add('contributor-video');
  const page = el('div', { class: 'grid contributor-workspace' }, preview,
    card(tr('查询与答案', 'Queries and answers'), el('div', {}, currentEditor, settings)));
  buildEditor();
  main.replaceChildren(heading(tr('标注提交', 'Submit annotations'), tr('选一段视频，为你输入的查询标出正确片段。',
    'Choose a video and mark the time ranges that answer your query.'),
  language === 'zh' ? el('span', { class: 'flag' }, info.label) : null), receipt, page);
}

function loginPage() {
  const code = input({ type: 'password', autocomplete: 'current-password', placeholder: '输入管理员口令', required: true });
  const error = notice();
  const submit = el('button', { type: 'submit', class: 'primary' }, '登录');
  const form = el('form', { class: 'stack', onsubmit: async (event) => {
    event.preventDefault();
    submit.disabled = true;
    try { await api('/api/admin/session', { method: 'POST', data: { code: code.value } }); await dashboard(); }
    catch (problem) { alertAt(error, problem.message); }
    finally { submit.disabled = false; }
  } }, field('管理员口令', code), el('div', { class: 'actions' }, submit), error);
  main.replaceChildren(heading('接收后台', '收取朋友提交的视频，审核后导出训练数据。'),
    el('div', { class: 'login' }, card('管理员登录', form)));
}

async function dashboard() {
  let samples = [], selected = null, filter = 'all', changed = false;
  const metrics = el('section', { class: 'metrics', 'aria-label': '提交概览' });
  const list = el('div', { class: 'sample-list' });
  const selection = el('div', { class: 'stack' });
  const reviewArea = el('div', { class: 'grid admin-grid' });
  const showInvites = button('邀请管理', () => {
    invitesPanel.hidden = !invitesPanel.hidden;
    if (!invitesPanel.hidden) invitesPanel.scrollIntoView({ block: 'nearest' });
  }, 'subtle');
  const exportLink = el('a', { class: 'button primary', href: '/api/admin/export', hidden: true }, '导出已通过样本');
  const error = notice();
  const inviteName = input({ placeholder: '例如：运动素材协作者', maxlength: 80, required: true });
  const inviteLanguage = el('select', { 'aria-label': '邀请语言' },
    el('option', { value: 'zh' }, '中文'), el('option', { value: 'en' }, 'English'));
  const inviteRows = el('div', { class: 'invite-list' });
  const newLink = input({ readonly: true, 'aria-label': '新邀请链接' });
  const inviteReceipt = el('div', { class: 'stack', hidden: true },
    field('新邀请链接', newLink), el('div', { class: 'actions' }, button('复制邀请链接', async () => {
      try { await navigator.clipboard.writeText(newLink.value); toast('邀请链接已复制。'); }
      catch { newLink.select(); toast('链接已选中，可以手动复制。'); }
    }, 'subtle')));
  const createInvite = el('button', { type: 'submit', class: 'primary' }, '生成邀请');
  const inviteForm = el('form', { class: 'invite-form', onsubmit: async (event) => {
    event.preventDefault();
    await runButton(createInvite, async () => {
      const result = await api('/api/admin/invites', { method: 'POST', data: { label: inviteName.value, locale: inviteLanguage.value } });
      newLink.value = result.link;
      inviteReceipt.hidden = false;
      inviteName.value = '';
      await listInvites();
    });
  } }, field('邀请名称', inviteName), field('邀请语言', inviteLanguage), createInvite);
  const invitesPanel = card('邀请管理', el('div', { class: 'stack' }, inviteForm, inviteReceipt, inviteRows),
    button('关闭', () => { invitesPanel.hidden = true; }, 'minor subtle'));
  invitesPanel.classList.add('gap-top');
  invitesPanel.hidden = true;

  function renderList() {
    const approved = samples.filter(s => s.status === 'approved').length;
    metrics.replaceChildren(...['pending', 'approved', 'rejected'].map(status =>
      el('div', { class: 'metric' }, el('strong', {}, samples.filter(s => s.status === status).length),
        el('span', {}, labels[status]))));
    exportLink.hidden = approved === 0;
    const items = samples.filter(s => filter === 'all' || filter === s.status);
    const filters = el('div', { class: 'actions' }, ...['all', 'pending', 'approved', 'rejected'].map(status => button(
      status === 'all' ? '全部' : labels[status], () => { filter = status; renderList(); },
      'minor subtle filter', { 'aria-pressed': status === filter })));
    list.replaceChildren(filters, ...items.map(item => button(
      [el('div', { class: 'sample-top' }, el('span', { class: 'sample-title' }, item.filename), stateTag(item.status)),
        el('span', { class: 'sample-query' }, item.queries[0].text || '待补充中文译文'),
        el('span', { class: 'sample-meta' }, el('span', {}, item.invite_label),
          el('span', {}, dateText(item.submitted_at)), el('span', {}, `${item.queries.length} 条查询`))],
      () => {
        if (changed && item.id !== selected && !confirm('已有修改尚未保存，切换到这条提交吗？')) return;
        if (item.id === selected) return;
        selected = item.id;
        changed = false;
        renderList();
        renderSample(item);
      }, 'sample', { 'aria-current': item.id === selected ? 'true' : undefined })),
      ...(items.length ? [] : [el('p', { class: 'empty' },
        filter === 'all' ? '还没有收到提交。可以先创建一个邀请链接。' : '暂无此状态的提交。')]));
  }

  function renderSample(item) {
    if (!item) {
      selection.replaceChildren(el('p', { class: 'empty' }, '选择一条提交，预览原片和标注。'));
      return;
    }
    const viewer = player();
    const media = `/api/admin/submissions/${item.id}`;
    const usePreview = item.bytes >= 8 * 1024 ** 2;
    const loading = notice();
    let attempt = 0, bufferTimer;
    const retry = button('重试播放', () => { void loadVideo(usePreview); }, 'subtle', { hidden: true });
    const original = button('播放原片', () => { void loadVideo(false); }, 'subtle', { hidden: !usePreview });
    function waitForVideo(message) {
      clearTimeout(bufferTimer);
      alertAt(loading, message, false);
      bufferTimer = setTimeout(() => {
        if (!viewer.video.isConnected) return;
        alertAt(loading, '视频传输较慢，可以继续等待或重试播放。');
        retry.hidden = false;
      }, 20_000);
    }
    function videoReady() {
      clearTimeout(bufferTimer);
      alertAt(loading, '');
      retry.hidden = true;
    }
    async function loadVideo(preview) {
      const current = ++attempt;
      clearTimeout(bufferTimer);
      retry.hidden = true;
      alertAt(loading, preview ? '正在准备轻量预览，首次打开可能需要一些时间。' : '正在加载原片…', false);
      try {
        if (preview) await api(media + '/preview', { method: 'POST', signal: AbortSignal.timeout(115_000) });
        if (current !== attempt || !viewer.video.isConnected) return;
        const src = media + (preview ? '/preview.mp4' : '/video');
        if (viewer.video.getAttribute('src') === src) viewer.video.load();
        else viewer.video.src = src;
        waitForVideo('正在加载视频…');
      } catch (problem) {
        if (current !== attempt || !viewer.video.isConnected) return;
        alertAt(loading, problem.status ? problem.message : '视频加载超时或连接中断，请重试。');
        retry.hidden = false;
      }
    }
    const queries = clone(item.queries);
    const metadata = el('div', { class: 'sample-meta' }, el('span', {}, item.invite_label),
      el('span', {}, dateText(item.submitted_at)), el('span', {}, sizeText(item.bytes)));
    viewer.video.hidden = false;
    viewer.setDuration(item.duration_ms);
    viewer.video.addEventListener('loadeddata', videoReady);
    viewer.video.addEventListener('waiting', () => waitForVideo('正在缓冲视频…'));
    viewer.video.addEventListener('playing', videoReady);
    viewer.video.addEventListener('error', () => {
      clearTimeout(bufferTimer);
      alertAt(loading, '视频加载失败，可重试播放。');
      retry.hidden = false;
    });
    const editor = annotations(queries, viewer, item.duration_ms);
    for (const type of ['input', 'change', 'click']) editor.addEventListener(type, () => {
      changed = JSON.stringify(queries) !== JSON.stringify(item.queries);
    });
    const update = (status) => async (event) => runButton(event.currentTarget, async () => {
      const latest = validate(queries, item.duration_ms);
      await api(`/api/admin/submissions/${item.id}`, { method: 'PATCH', data: { status, queries: latest } });
      changed = false;
      await reload(true);
      toast(status === item.status ? '标注已保存。' : '审核状态已更新。');
    });
    const discard = async (event) => {
      if (!confirm('删除这条提交及其原片？')) return;
      await runButton(event.currentTarget, async () => {
        await api(`/api/admin/submissions/${item.id}`, { method: 'DELETE' });
        selected = null;
        changed = false;
        await reload(true);
      });
    };
    const caption = el('div', { class: 'section-title' }, el('h3', { class: 'sample-title' }, item.filename), stateTag(item.status));
    const reviewButtons = el('div', { class: 'actions line' },
      button('保存标注', update(item.status), 'subtle'),
      item.status === 'approved' ? button('移回待审核', update('pending'), 'subtle') : button('审核通过', update('approved'), 'primary'),
      item.status !== 'rejected' ? button('退回', update('rejected'), 'subtle') : null,
      button('删除提交', discard, 'danger'));
    selection.replaceChildren(caption, metadata, viewer.video, loading,
      el('div', { class: 'actions' }, retry, original), viewer.section, editor, reviewButtons);
    void loadVideo(usePreview);
    viewer.video.classList.add('gap-top');
    editor.classList.add('line', 'gap-top');
  }

  async function reload(redraw = false) {
    const result = await api('/api/admin/submissions');
    samples = result.items;
    if (!samples.some(item => item.id === selected) && !changed) selected = null;
    renderList();
    if (redraw || !selected) renderSample(samples.find(item => item.id === selected));
  }
  async function listInvites() {
    const result = await api('/api/admin/invites');
    inviteRows.replaceChildren(...result.invites.map(invite =>
      el('div', { class: 'invite-row' },
        el('div', {}, el('strong', { class: 'small' }, invite.label),
          text(`${invite.locale === 'en' ? 'English' : '中文'} · 已收 ${invite.received} 条 · ${invite.revoked_at ? '已停用' : '可提交'}`, 'micro')),
        invite.revoked_at ? null : button('停用', (event) => runButton(event.currentTarget, async () => {
          if (!confirm('停用此邀请？已收的素材仍可审核。')) return;
          await api('/api/admin/invites/' + invite.id, { method: 'DELETE' });
          await listInvites();
        }), 'minor subtle danger')
      )), ...(result.invites.length ? [] : [text('还没有邀请。')]));
  }
  reviewArea.append(card('提交列表', list, button('刷新', (event) => runButton(event.currentTarget, () => reload(false)), 'minor subtle')),
    card('审核与标注', selection));
  main.replaceChildren(
    heading('接收后台', '查看各设备提交的原片和标注，审核后生成一批训练数据。',
      el('div', { class: 'actions' }, showInvites, exportLink,
        button('退出', (event) => runButton(event.currentTarget, async () => {
          await api('/api/admin/session', { method: 'DELETE' });
          loginPage();
        }), 'subtle'))),
    metrics, error, reviewArea, invitesPanel);
  document.querySelector('#submit-nav').href = '/';
  try { await Promise.all([reload(true), listInvites()]); }
  catch (problem) { alertAt(error, problem.message); }
}

if (isAdmin) {
  main.append(heading('接收后台', '正在读取登录状态…'));
  api('/api/admin/session').then(result => result.authenticated ? dashboard() : loginPage())
    .catch(error => main.replaceChildren(heading('接收后台', error.message)));
} else {
  contributorPage();
}
