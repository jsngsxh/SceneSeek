import { createHash, randomBytes, randomUUID, timingSafeEqual } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { link, mkdir, mkdtemp, open, readFile, rename, rm, stat, unlink, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { isIPv4 } from 'node:net';
import { basename, dirname, join, resolve } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { pipeline } from 'node:stream/promises';
import { execFile, spawn } from 'node:child_process';
import { promisify } from 'node:util';
import { fileURLToPath } from 'node:url';

const root = dirname(fileURLToPath(import.meta.url));
const data = resolve(process.env.SCENESEEK_PLATFORM_DATA || join(root, '..', '.runtime', 'annotation-platform'));
const bind = process.env.SCENESEEK_PLATFORM_BIND || '127.0.0.1';
const port = Number(process.env.SCENESEEK_PLATFORM_PORT ?? 8765);
const publicUrl = process.env.SCENESEEK_PUBLIC_URL && new URL(process.env.SCENESEEK_PUBLIC_URL);
const publicSubmitPort = process.env.SCENESEEK_PUBLIC_SUBMIT_PORT === undefined
  ? null : Number(process.env.SCENESEEK_PUBLIC_SUBMIT_PORT);
const publicSubmitBind = process.env.SCENESEEK_PUBLIC_SUBMIT_BIND || '127.0.0.1';
const lanIp = process.env.SCENESEEK_PLATFORM_LAN_IP;
let lanOrigin;
const maxBytes = Number(process.env.SCENESEEK_MAX_VIDEO_BYTES ?? 256 * 1024 ** 2);
const chunkBytes = 4 * 1024 ** 2;
const cookieName = 'sceneseek_annotation_session';
const day = 86_400_000;
const cli = promisify(execFile);
const ffmpeg = process.env.SCENESEEK_FFMPEG || join(root, '..', '.runtime', 'quality-review', 'ffmpeg', 'ffmpeg');
const translationModel = process.env.SCENESEEK_TRANSLATION_MODEL;
const translationPython = process.env.SCENESEEK_TRANSLATION_PYTHON || 'python3';
let translationQueue = Promise.resolve();
const active = new Set();
const loginFailures = new Map();
let previewWork;
const digest = (value) => createHash('sha256').update(value).digest('hex');
const token = () => randomBytes(24).toString('base64url');
const now = () => new Date().toISOString();

if (publicUrl && (publicUrl.protocol !== 'https:' || publicUrl.pathname !== '/'
    || publicUrl.username || publicUrl.password || publicUrl.search || publicUrl.hash)) {
  throw new Error('SCENESEEK_PUBLIC_URL must be an HTTPS origin.');
}
if (publicSubmitPort !== null && (!publicUrl || bind !== '127.0.0.1'
    || !Number.isInteger(publicSubmitPort) || publicSubmitPort < 0 || publicSubmitPort > 65535
    || (publicSubmitPort !== 0 && publicSubmitPort === port))) {
  throw new Error('SCENESEEK_PUBLIC_SUBMIT_PORT requires a distinct local port and an HTTPS public URL.');
}
if (publicSubmitBind !== '127.0.0.1' && (publicSubmitBind !== '0.0.0.0' || publicSubmitPort === null)) {
  throw new Error('SCENESEEK_PUBLIC_SUBMIT_BIND=0.0.0.0 requires a separate public submission port.');
}
if (lanIp && (!isIPv4(lanIp) || !/^(10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.)/.test(lanIp)
    || bind !== '127.0.0.1' || (publicUrl && publicSubmitPort === null))) {
  throw new Error('SCENESEEK_PLATFORM_LAN_IP requires a private IPv4 address and a loopback admin listener.');
}
if (!Number.isSafeInteger(maxBytes) || maxBytes < chunkBytes) {
  throw new Error('SCENESEEK_MAX_VIDEO_BYTES must be at least 4194304.');
}

await mkdir(join(data, 'videos'), { recursive: true, mode: 0o700 });
const keyFile = join(data, 'admin-code.txt');
let password = process.env.SCENESEEK_ADMIN_CODE;
if (!password) {
  try {
    await writeFile(keyFile, token() + '\n', { flag: 'wx', mode: 0o600 });
  } catch (error) {
    if (error.code !== 'EEXIST') throw error;
  }
  password = (await readFile(keyFile, 'utf8')).trim();
}
if (password.length < 12) throw new Error('SCENESEEK_ADMIN_CODE must have at least 12 characters.');
const passwordDigest = Buffer.from(digest(password), 'hex');

const db = new DatabaseSync(join(data, 'platform.sqlite'));
db.exec(`
  PRAGMA journal_mode = WAL;
  PRAGMA foreign_keys = ON;
  CREATE TABLE IF NOT EXISTS invites(
    id TEXT PRIMARY KEY, token_hash TEXT UNIQUE NOT NULL, label TEXT NOT NULL,
    locale TEXT NOT NULL DEFAULT 'zh' CHECK(locale IN ('zh','en')),
    created_at TEXT NOT NULL, revoked_at TEXT
  );
  CREATE TABLE IF NOT EXISTS sessions(token_hash TEXT PRIMARY KEY, expires_at INTEGER NOT NULL);
  CREATE TABLE IF NOT EXISTS submissions(
    id TEXT PRIMARY KEY, invite_id TEXT REFERENCES invites(id),
    client_key TEXT NOT NULL, filename TEXT NOT NULL, bytes INTEGER NOT NULL,
    duration_ms INTEGER NOT NULL, queries TEXT NOT NULL, consent_at TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('uploading','pending','approved','rejected')),
    mime TEXT, sha256 TEXT, submitted_at TEXT, reviewed_at TEXT, source_queries TEXT,
    UNIQUE(invite_id, client_key)
  );
  CREATE INDEX IF NOT EXISTS submissions_status ON submissions(status, submitted_at);
`);
if (!db.prepare('PRAGMA table_info(invites)').all().some((column) => column.name === 'locale')) {
  db.exec("ALTER TABLE invites ADD COLUMN locale TEXT NOT NULL DEFAULT 'zh' CHECK(locale IN ('zh','en'))");
}
if (!db.prepare('PRAGMA table_info(submissions)').all().some((column) => column.name === 'source_queries')) {
  db.exec('ALTER TABLE submissions ADD COLUMN source_queries TEXT');
}
const mediaPath = (id) => join(data, 'videos', id + '.media');
const previewPath = (id) => join(data, 'videos', id + '.preview-v2.mp4');
const previewTemp = (id) => join(data, 'videos', id + '.preview.partial.mp4');
const row = (id) => db.prepare('SELECT * FROM submissions WHERE id = ?').get(id);

class RequestError extends Error {
  constructor(status, message, extra = {}) {
    super(message);
    this.status = status;
    this.extra = extra;
  }
}
function fail(status, message, extra) {
  throw new RequestError(status, message, extra);
}
function json(res, status, body, headers = {}) {
  res.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store', ...headers });
  res.end(JSON.stringify(body));
}
function safeText(value, maxLength, label) {
  if (typeof value !== 'string' || !value.trim() || value.trim().length > maxLength) {
    fail(422, `${label}需填写，最多 ${maxLength} 字。`);
  }
  return value.trim();
}
function validatedQueries(queries, duration, sources = []) {
  if (!Array.isArray(queries) || queries.length < 1 || queries.length > 20) {
    fail(422, '请填写 1 至 20 条查询。');
  }
  return queries.map((query) => {
    if (!query || typeof query !== 'object') fail(422, '查询格式有误。');
    const sourceIndex = Number.isInteger(query.source_index) && sources[query.source_index] !== undefined
      ? query.source_index : null;
    const text = sourceIndex !== null && query.text === '' ? '' : safeText(query.text, 500, '查询');
    const queryText = { text, ...(sourceIndex === null ? {} : { source_index: sourceIndex }) };
    if (!['segments', 'none'].includes(query.answer) || !Array.isArray(query.segments)) {
      fail(422, '请选择已标注片段或无匹配。');
    }
    if (query.answer === 'none') {
      if (query.segments.length) fail(422, '无匹配答案应清空所有时间段。');
      return { ...queryText, answer: 'none', segments: [] };
    }
    if (query.segments.length < 1 || query.segments.length > 50) {
      fail(422, '每条查询请标注 1 至 50 段。');
    }
    const segments = query.segments.map((segment) => {
      const { start_ms, end_ms } = segment || {};
      if (!Number.isSafeInteger(start_ms) || !Number.isSafeInteger(end_ms)
          || start_ms < 0 || end_ms <= start_ms || end_ms > duration) {
        fail(422, '起止位置需落在原片内，且终点须晚于起点。');
      }
      return { start_ms, end_ms };
    }).sort((a, b) => a.start_ms - b.start_ms);
    if (segments.some((s, i) => i > 0 && s.start_ms < segments[i - 1].end_ms)) {
      fail(422, '同一查询的时间段有重叠，请先合并或调整。');
    }
    return { ...queryText, answer: 'segments', segments };
  });
}

function needsChinese(query) {
  return query.source_index !== undefined && !/\p{Script=Han}/u.test(query.text);
}

async function translateEnglish(sources) {
  if (!translationModel) return sources.map(() => '');
  const job = translationQueue.then(() => new Promise((resolve, reject) => {
    const child = execFile(translationPython, [join(root, 'translate.py'), translationModel],
      { timeout: 32000, maxBuffer: 128 * 1024 }, (error, output) => error ? reject(error) : resolve(output));
    child.stdin.on('error', () => {});
    child.stdin.end(JSON.stringify(sources));
  }));
  translationQueue = job.catch(() => {});
  try {
    const results = JSON.parse(await job);
    if (!Array.isArray(results) || results.length !== sources.length) throw new Error('Unexpected translation response');
    return results.map((value) => typeof value === 'string' && value.trim().length <= 500
      && /\p{Script=Han}/u.test(value) ? value.trim() : '');
  } catch {
    console.error('English query translation failed. Chinese review text is required.');
    return sources.map(() => '');
  }
}

function reviewQueries(sample) {
  const sources = JSON.parse(sample.source_queries || '[]');
  return JSON.parse(sample.queries).map((query) => sources[query.source_index] === undefined ? query
    : { ...query, original_text: sources[query.source_index], needs_translation: needsChinese(query) });
}
async function readBody(req, max) {
  const declared = req.headers['content-length'];
  if (declared !== undefined && Number(declared) > max) fail(413, '请求内容太大。');
  let size = 0;
  const chunks = [];
  // Keep the stream open so an over-limit request can receive a useful response.
  for await (const chunk of req.iterator({ destroyOnReturn: false })) {
    size += chunk.length;
    if (size > max) fail(413, '请求内容太大。');
    chunks.push(chunk);
  }
  return Buffer.concat(chunks, size);
}
async function readJson(req) {
  if (!(req.headers['content-type'] || '').startsWith('application/json')) fail(415, '请求需要 JSON 格式。');
  const body = await readBody(req, 128 * 1024);
  let value;
  try { value = JSON.parse(body); } catch { fail(400, 'JSON 内容无效。'); }
  if (!value || typeof value !== 'object' || Array.isArray(value)) fail(400, '请求内容无效。');
  return value;
}
function inviteFor(req) {
  const value = /^Bearer ([A-Za-z0-9_-]{32})$/.exec(req.headers.authorization || '')?.[1];
  const invite = value && db.prepare('SELECT * FROM invites WHERE token_hash = ? AND revoked_at IS NULL').get(digest(value));
  if (!invite) fail(401, '邀请链接已失效，请向管理员获取新链接。');
  return invite;
}
function session(req) {
  const value = (req.headers.cookie || '').match(new RegExp(`(?:^|;\\s*)${cookieName}=([A-Za-z0-9_-]{32})(?:;|$)`))?.[1];
  return value && db.prepare('SELECT token_hash FROM sessions WHERE token_hash = ? AND expires_at > ?')
    .get(digest(value), Date.now());
}
function requireAdmin(req) {
  if (!session(req)) fail(401, '请先登录接收后台。');
}
function cookie(value, age) {
  const secure = publicUrl && publicSubmitPort === null;
  return `${cookieName}=${value}; Path=/; Max-Age=${age}; HttpOnly; SameSite=Strict${secure ? '; Secure' : ''}`;
}
function originFor(req, fromPublic = false) {
  if (publicUrl && (fromPublic || publicSubmitPort === null)) return publicUrl.origin;
  return `http://${req.headers.host}`;
}
function authorizeOrigin(req, fromPublic) {
  if (req.headers['sec-fetch-site'] === 'cross-site'
      || (req.headers.origin && req.headers.origin !== originFor(req, fromPublic))) {
    fail(403, '请求来源无效。');
  }
}
function publicSubmission(s) {
  return {
    id: s.id, filename: s.filename, bytes: s.bytes, duration_ms: s.duration_ms,
    queries: reviewQueries(s), status: s.status, submitted_at: s.submitted_at,
    reviewed_at: s.reviewed_at, invite_label: s.invite_label,
  };
}
async function storedBytes(id) {
  try { return (await stat(mediaPath(id))).size; }
  catch (error) { if (error.code === 'ENOENT') return 0; throw error; }
}
async function locked(id, callback) {
  if (active.has(id)) fail(409, '上一次操作仍在处理，请稍后重试。');
  active.add(id);
  try { return await callback(); } finally { active.delete(id); }
}
function runFfmpeg(args, options) {
  return cli(ffmpeg, args, options).catch((error) => {
    if (error.code !== 'ENOENT' || process.env.SCENESEEK_FFMPEG) throw error;
    return cli('ffmpeg', args, options);
  });
}
async function inspectMedia(file, duration) {
  const fd = await open(file);
  let type;
  try {
    const head = Buffer.alloc(12);
    const { bytesRead } = await fd.read(head, 0, head.length, 0);
    if (bytesRead === 12 && ['ftyp', 'moov', 'mdat', 'wide'].includes(head.toString('ascii', 4, 8))) {
      type = head.toString('ascii', 8, 12) === 'qt  ' ? 'video/quicktime' : 'video/mp4';
    } else if (bytesRead >= 4 && head.readUInt32BE(0) === 0x1a45dfa3) {
      type = 'video/webm';
    }
  } finally { await fd.close(); }
  if (!type) fail(422, '请上传 MP4、MOV 或 WebM 格式的有效视频。');
  const inspectCommand = ['-hide_banner', '-nostdin', '-protocol_whitelist', 'file', '-i', file,
    '-map', '0:v:0', '-t', '0', '-f', 'null', '-'];
  let meta;
  try {
    ({ stderr: meta } = await runFfmpeg(inspectCommand, { timeout: 12_000, maxBuffer: 256 * 1024 }));
  } catch (error) {
    if (error.code === 'ENOENT' && !process.env.SCENESEEK_FFMPEG) fail(503, '视频校验服务暂不可用，请稍后重试。');
    fail(422, '服务器无法读取原片。');
  }
  const match = /Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)/.exec(meta);
  if (!match || !/Stream #[^\n]+Video:/.test(meta)) fail(422, '原片缺少有效的视频画面或时长。');
  const actual = Math.round((Number(match[1]) * 3600 + Number(match[2]) * 60 + Number(match[3])) * 1000);
  if (Math.abs(actual - duration) > 750) fail(422, '播放器和服务器读取的时长不同，请重新选择原片并标注。');
  const hash = createHash('sha256');
  for await (const chunk of createReadStream(file)) hash.update(chunk);
  return { type, sha256: hash.digest('hex') };
}

async function submissionApi(req, res, url) {
  const invite = inviteFor(req);
  if (url === '/api/invite' && req.method === 'GET') {
    return json(res, 200, { label: invite.label, locale: invite.locale, max_bytes: maxBytes, chunk_bytes: chunkBytes });
  }
  if (url === '/api/submissions' && req.method === 'POST') {
    const draft = await readJson(req);
    const key = typeof draft.client_key === 'string' && /^[a-f0-9-]{36}$/.test(draft.client_key)
      ? draft.client_key : null;
    if (!key) fail(422, '提交编号无效，请刷新页面。');
    if (draft.consent !== true) fail(422, '请确认你有权提供这段素材用于训练。');
    const name = basename(safeText(draft.filename, 250, '文件名').replaceAll('\\', '/'))
      .replace(/[\u0000-\u001f\u007f]/g, '');
    if (!name) fail(422, '文件名无效。');
    if (!Number.isSafeInteger(draft.bytes) || draft.bytes < 1 || draft.bytes > maxBytes) {
      fail(413, `视频大小须在 ${Math.floor(maxBytes / 1024 ** 2)} MB 以内。`);
    }
    if (!Number.isSafeInteger(draft.duration_ms) || draft.duration_ms < 1) fail(422, '视频时长无效。');
    const queryData = JSON.stringify(validatedQueries(draft.queries, draft.duration_ms));
    const existing = db.prepare('SELECT * FROM submissions WHERE invite_id = ? AND client_key = ?').get(invite.id, key);
    if (existing) {
      if (existing.filename !== name || existing.bytes !== draft.bytes || existing.duration_ms !== draft.duration_ms
          || (existing.status === 'uploading' && existing.queries !== queryData)) {
        fail(409, '提交内容已经改变，请新建一条提交。');
      }
      return json(res, 200, { id: existing.id, status: existing.status, offset: await storedBytes(existing.id) });
    }
    const id = randomUUID();
    db.prepare(`INSERT INTO submissions(id, invite_id, client_key, filename, bytes, duration_ms, queries,
                consent_at, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'uploading')`)
      .run(id, invite.id, key, name, draft.bytes, draft.duration_ms, queryData, now());
    return json(res, 201, { id, status: 'uploading', offset: 0 });
  }
  const match = /^\/api\/submissions\/([a-f0-9-]{36})(\/finish)?$/.exec(url);
  if (!match) fail(404, '接口不存在。');
  const [, id, finish] = match;
  const submission = row(id);
  if (!submission || submission.invite_id !== invite.id) fail(404, '找不到这条提交。');
  if (!finish && req.method === 'GET') {
    return json(res, 200, { id, status: submission.status, offset: await storedBytes(id) });
  }
  if (!finish && req.method === 'PUT') {
    if (!(req.headers['content-type'] || '').startsWith('application/octet-stream')) fail(415, '视频分片格式有误。');
    return locked(id, async () => {
      if (row(id).status !== 'uploading') fail(409, '此视频已经收齐。');
      const offset = await storedBytes(id);
      if (req.headers['upload-offset'] !== String(offset)) fail(409, '上传进度已更新。', { offset });
      const bytes = await readBody(req, chunkBytes);
      if (!bytes.length || offset + bytes.length > submission.bytes) fail(422, '分片长度与待上传文件不符。');
      const file = await open(mediaPath(id), 'a');
      try {
        await file.writeFile(bytes);
        await file.sync();
      } catch (error) {
        await file.truncate(offset).catch(() => {});
        throw error;
      } finally { await file.close(); }
      return json(res, 200, { offset: offset + bytes.length });
    });
  }
  if (finish && req.method === 'POST') {
    return locked(id, async () => {
      const current = row(id);
      if (current.status !== 'uploading') return json(res, 200, { id, status: current.status });
      if (await storedBytes(id) !== current.bytes) fail(409, '原片还未上传完整。');
      const { type, sha256 } = await inspectMedia(mediaPath(id), current.duration_ms);
      let queries = current.queries;
      let sources = null;
      if (invite.locale === 'en') {
        const english = JSON.parse(queries);
        sources = english.map((query) => query.text);
        const chinese = await translateEnglish(sources);
        queries = JSON.stringify(english.map((query, index) => ({ ...query, text: chinese[index], source_index: index })));
      }
      db.prepare("UPDATE submissions SET mime = ?, sha256 = ?, queries = ?, source_queries = ?, submitted_at = ?, status = 'pending' WHERE id = ?")
        .run(type, sha256, queries, sources && JSON.stringify(sources), now(), id);
      return json(res, 200, { id, status: 'pending' });
    });
  }
  fail(405, '不支持此操作。');
}

async function preparePreview(id) {
  try { await stat(previewPath(id)); return; }
  catch (error) { if (error.code !== 'ENOENT') throw error; }
  if (previewWork && previewWork.id !== id) fail(409, '服务器正在准备另一条预览，请稍后重试。');
  if (!previewWork) {
    const args = ['-nostdin', '-hide_banner', '-loglevel', 'error', '-y', '-protocol_whitelist', 'file',
      '-threads', '2', '-i', mediaPath(id), '-map', '0:v:0', '-map', '0:a:0?', '-filter_threads', '1',
      '-vf', "scale=w='min(540,iw)':h='min(540,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2",
      '-fps_mode', 'passthrough', '-c:v', 'libx264', '-preset', 'ultrafast', '-threads', '2', '-crf', '26',
      '-pix_fmt', 'yuv420p', '-maxrate', '420k', '-bufsize', '840k', '-force_key_frames', 'expr:gte(t,n_forced*2)',
      '-c:a', 'aac', '-ac', '2', '-b:a', '48k',
      '-movflags', '+faststart', previewTemp(id)];
    const task = runFfmpeg(args, { timeout: 100_000, maxBuffer: 256 * 1024 }).catch(() => {
      fail(503, '预览生成失败，可以重试或播放原片。');
    }).then(async () => {
      if (!row(id)) fail(404, '这条提交已删除。');
      await rename(previewTemp(id), previewPath(id));
      if (!row(id)) await rm(previewPath(id), { force: true });
    }).finally(async () => {
      try { await rm(previewTemp(id), { force: true }); }
      finally { previewWork = undefined; }
    });
    previewWork = { id, task };
  }
  await previewWork.task;
}

async function videoResponse(req, res, file, mime) {
  const size = await stat(file).then((info) => info.size, (error) => {
    if (error.code === 'ENOENT') fail(404, '视频文件暂不可用。');
    throw error;
  });
  const headers = { 'Content-Type': mime, 'Accept-Ranges': 'bytes', 'Cache-Control': 'private, no-store' };
  let start = 0, end = size - 1, status = 200;
  if (req.headers.range) {
    const range = /^bytes=(\d*)-(\d*)$/.exec(req.headers.range);
    if (!range || (!range[1] && !range[2])) {
      res.writeHead(416, { ...headers, 'Content-Range': `bytes */${size}` }).end();
      return;
    }
    start = range[1] ? Number(range[1]) : Math.max(0, size - Number(range[2]));
    end = range[1] && range[2] ? Math.min(end, Number(range[2])) : end;
    if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start > end || start >= size) {
      res.writeHead(416, { ...headers, 'Content-Range': `bytes */${size}` }).end();
      return;
    }
    status = 206;
    headers['Content-Range'] = `bytes ${start}-${end}/${size}`;
  }
  res.writeHead(status, { ...headers, 'Content-Length': end - start + 1 });
  if (req.method === 'HEAD') return res.end();
  await pipeline(createReadStream(file, { start, end }), res);
}

async function batchExport(res, selected) {
  const approved = db.prepare("SELECT * FROM submissions WHERE status = 'approved' ORDER BY submitted_at, id").all();
  const samples = selected ? approved.filter((s) => selected.has(s.id)) : approved;
  if (!samples.length) fail(422, '请先审核通过至少一条提交。');
  if (selected && samples.length !== selected.size) fail(409, '某些提交的审核状态已变化，请刷新后重新选择。');
  const batch = randomUUID(), created = now();
  const staging = await mkdtemp(join(data, 'batch-'));
  let archive;
  try {
    await mkdir(join(staging, 'videos'));
    const manifest = [];
    const videos = new Set();
    for (const s of samples) {
      const suffix = s.mime === 'video/webm' ? '.webm' : s.mime === 'video/quicktime' ? '.mov' : '.mp4';
      const video = `videos/${s.sha256}${suffix}`;
      if (!videos.has(video)) {
        await link(mediaPath(s.id), join(staging, video));
        videos.add(video);
      }
      reviewQueries(s).forEach((q, index) => manifest.push({
        id: `${s.id}-${index + 1}`, video, video_id: s.sha256, group_id: s.sha256,
        duration_ms: s.duration_ms, query: q.text, expected_ms: q.segments.map((span) => [span.start_ms, span.end_ms]),
        answer: q.answer, original_filename: s.filename, consent_at: s.consent_at,
        ...(q.original_text === undefined ? {} : { query_original: q.original_text, query_original_language: 'en' }),
      }));
    }
    await writeFile(join(staging, 'manifest.json'), JSON.stringify({
      schema_version: 1, batch_id: batch, created_at: created, submission_count: samples.length,
      video_count: videos.size, query_count: manifest.length,
    }, null, 2));
    await writeFile(join(staging, 'manifest.jsonl'), manifest.map((value) => JSON.stringify(value)).join('\n') + '\n');
    await writeFile(join(staging, 'cases.json'), JSON.stringify(manifest, null, 2));
    archive = spawn('zip', ['-q', '-0', '-r', '-', 'manifest.json', 'manifest.jsonl', 'cases.json', 'videos'],
      { cwd: staging, stdio: ['ignore', 'pipe', 'ignore'] });
    await new Promise((resolveSpawn, reject) => {
      archive.once('spawn', resolveSpawn);
      archive.once('error', reject);
    });
    const completed = new Promise((resolveCode) => archive.once('close', resolveCode));
    res.writeHead(200, {
      'Content-Type': 'application/zip', 'Cache-Control': 'no-store',
      'Content-Disposition': `attachment; filename="sceneseek-${created.slice(0, 10)}-${batch.slice(0, 8)}.zip"`,
    });
    await pipeline(archive.stdout, res);
    if (await completed !== 0) throw new Error('ZIP export failed.');
  } finally {
    if (archive?.exitCode === null) archive.kill();
    await rm(staging, { recursive: true, force: true });
  }
}

async function adminApi(req, res, url) {
  if (url === '/api/admin/session') {
    if (req.method === 'GET') return json(res, 200, { authenticated: !!session(req) });
    if (req.method === 'POST') {
      const addr = req.socket.remoteAddress;
      const prior = loginFailures.get(addr);
      if (prior && prior.count >= 8 && prior.since + 600_000 > Date.now()) fail(429, '尝试次数过多，请稍后再登录。');
      const input = await readJson(req);
      if (!timingSafeEqual(Buffer.from(digest(String(input.code || '')), 'hex'), passwordDigest)) {
        loginFailures.set(addr, prior && prior.since + 600_000 > Date.now()
          ? { ...prior, count: prior.count + 1 } : { count: 1, since: Date.now() });
        fail(401, '管理员口令不正确。');
      }
      loginFailures.delete(addr);
      const value = token();
      db.prepare('DELETE FROM sessions WHERE expires_at <= ?').run(Date.now());
      db.prepare('INSERT INTO sessions VALUES (?, ?)').run(digest(value), Date.now() + day);
      return json(res, 200, { authenticated: true }, { 'Set-Cookie': cookie(value, Math.floor(day / 1000)) });
    }
    if (req.method === 'DELETE') {
      const current = session(req);
      if (current) db.prepare('DELETE FROM sessions WHERE token_hash = ?').run(current.token_hash);
      return json(res, 200, { authenticated: false }, { 'Set-Cookie': cookie('', 0) });
    }
  }
  requireAdmin(req);
  if (url === '/api/admin/invites') {
    if (req.method === 'GET') {
      const invites = db.prepare(`SELECT i.id, i.label, i.locale, i.created_at, i.revoked_at,
        (SELECT count(*) FROM submissions s WHERE s.invite_id = i.id AND s.status != 'uploading') AS received
        FROM invites i ORDER BY i.created_at DESC`).all();
      return json(res, 200, { invites });
    }
    if (req.method === 'POST') {
      const input = await readJson(req);
      const label = safeText(input.label, 80, '邀请名称');
      const locale = input.locale ?? 'zh';
      if (locale !== 'zh' && locale !== 'en') fail(422, '请选择中文或英文。');
      const id = randomUUID(), key = token();
      db.prepare('INSERT INTO invites (id, token_hash, label, locale, created_at) VALUES (?, ?, ?, ?, ?)').run(id, digest(key), label, locale, now());
      const invitationOrigin = publicUrl?.origin || lanOrigin || originFor(req);
      const search = locale === 'en' ? '?lang=en' : '';
      return json(res, 201, { id, link: `${invitationOrigin}/${search}#invite=${key}` });
    }
  }
  const invitation = /^\/api\/admin\/invites\/([a-f0-9-]{36})$/.exec(url);
  if (invitation && req.method === 'DELETE') {
    if (!db.prepare('UPDATE invites SET revoked_at = coalesce(revoked_at, ?) WHERE id = ?')
        .run(now(), invitation[1]).changes) fail(404, '找不到这条邀请。');
    return json(res, 200, { revoked: true });
  }
  if (url === '/api/admin/submissions' && req.method === 'GET') {
    const items = db.prepare(`SELECT s.*, i.label AS invite_label FROM submissions s JOIN invites i ON s.invite_id = i.id
      WHERE s.status != 'uploading' ORDER BY s.submitted_at DESC, s.id`).all().map(publicSubmission);
    return json(res, 200, { items });
  }
  if (url === '/api/admin/export' && ['GET', 'POST'].includes(req.method)) {
    const { ids } = req.method === 'POST' ? await readJson(req) : {};
    if (ids !== undefined && (!Array.isArray(ids) || ids.some((id) => typeof id !== 'string' || !/^[a-f0-9-]{36}$/.test(id)))) {
      fail(422, '导出编号有误，请刷新重试。');
    }
    return batchExport(res, ids === undefined ? null : new Set(ids));
  }
  const match = /^\/api\/admin\/submissions\/([a-f0-9-]{36})(?:\/(video|preview|preview\.mp4))?$/.exec(url);
  if (!match) fail(404, '接口不存在。');
  const [, id, video] = match;
  const sample = row(id);
  if (!sample || sample.status === 'uploading') fail(404, '找不到已提交的视频。');
  if (video === 'video' && ['GET', 'HEAD'].includes(req.method)) {
    return videoResponse(req, res, mediaPath(id), sample.mime);
  }
  if (video === 'preview' && req.method === 'POST') {
    await preparePreview(id);
    return json(res, 200, { ready: true });
  }
  if (video === 'preview.mp4' && ['GET', 'HEAD'].includes(req.method)) {
    return videoResponse(req, res, previewPath(id), 'video/mp4');
  }
  if (!video && req.method === 'PATCH') {
    const update = await readJson(req);
    return locked(id, () => {
      const current = row(id);
      if (!current || current.status === 'uploading') fail(404, '找不到已提交的视频。');
      if (!['pending', 'approved', 'rejected'].includes(update.status)) fail(422, '审核状态无效。');
      const queries = update.queries === undefined ? JSON.parse(current.queries)
        : validatedQueries(update.queries, current.duration_ms, JSON.parse(current.source_queries || '[]'));
      if (update.status === 'approved' && current.source_queries && queries.some((query) => !/\p{Script=Han}/u.test(query.text))) {
        fail(422, '请先补充英文查询的中文译文。');
      }
      db.prepare('UPDATE submissions SET queries = ?, status = ?, reviewed_at = ? WHERE id = ?')
        .run(JSON.stringify(queries), update.status, now(), id);
      return json(res, 200, { item: publicSubmission(row(id)) });
    });
  }
  if (!video && req.method === 'DELETE') {
    return locked(id, async () => {
      // Unlink first so a storage error leaves the record available for a retry.
      await unlink(mediaPath(id)).catch((error) => { if (error.code !== 'ENOENT') throw error; });
      db.prepare('DELETE FROM submissions WHERE id = ?').run(id);
      await rm(previewPath(id), { force: true });
      if (previewWork?.id !== id) await rm(previewTemp(id), { force: true });
      return json(res, 200, { deleted: true });
    });
  }
  fail(405, '不支持此操作。');
}

const staticAssets = new Map([
  ['/', ['index.html', 'text/html']],
  ['/admin', ['index.html', 'text/html']],
  ['/app.js', ['app.js', 'text/javascript']],
  ['/style.css', ['style.css', 'text/css']],
]);
const options = { requestTimeout: 180_000, headersTimeout: 20_000 };
async function handleRequest(req, res, entry = 'admin') {
  const submitOnly = entry !== 'admin';
  const fromPublic = entry === 'public';
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('Referrer-Policy', 'no-referrer');
  res.setHeader('Content-Security-Policy',
    "default-src 'self'; media-src 'self' blob:; img-src 'self' blob: data:; style-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'");
  try {
    const address = new URL(req.url, 'http://localhost');
    const url = address.pathname;
    if (fromPublic && req.headers.host?.toLowerCase() !== publicUrl.host.toLowerCase()) {
      fail(421, '请通过邀请中的 HTTPS 地址访问。');
    }
    if (submitOnly && (url === '/admin' || url.startsWith('/api/admin/'))) {
      fail(403, '请通过管理员专用入口打开接收后台。');
    }
    if (req.method !== 'GET' && req.method !== 'HEAD') authorizeOrigin(req, fromPublic);
    if (url.startsWith('/api/admin/')) return await adminApi(req, res, url);
    if (url.startsWith('/api/')) return await submissionApi(req, res, url);
    const asset = staticAssets.get(url);
    if (!asset || !['GET', 'HEAD'].includes(req.method)) fail(404, '页面不存在。');
    let content = await readFile(join(root, 'public', asset[0]));
    if (submitOnly && asset[0] === 'index.html') {
      content = Buffer.from(content.toString('utf8').replace('id="admin-nav"', 'id="admin-nav" hidden'));
    }
    if (url === '/' && address.searchParams.get('lang') === 'en') {
      content = Buffer.from(content.toString('utf8')
        .replace('lang="zh-CN"', 'lang="en"')
        .replaceAll('标注工作台', 'Annotation Workspace')
        .replace('aria-label="工作台"', 'aria-label="Workspace"')
        .replace('标注提交', 'Submit annotations')
        .replace('接收后台', 'Review dashboard')
        .replace('请在浏览器中启用 JavaScript 后使用工作台。', 'Enable JavaScript to use the workspace.'));
    }
    res.writeHead(200, { 'Content-Type': asset[1] + '; charset=utf-8', 'Content-Length': content.length, 'Cache-Control': 'no-store' });
    res.end(req.method === 'HEAD' ? undefined : content);
  } catch (error) {
    if (res.headersSent || res.destroyed) {
      if (!res.destroyed && !res.writableEnded) res.destroy(error);
      return;
    }
    if (!(error instanceof RequestError)) console.error(error);
    json(res, error.status || 500, { message: error.status ? error.message : '服务器处理失败，请稍后重试。', ...error.extra });
    req.resume();
  }
}

const server = createServer(options, (req, res) => handleRequest(req, res));
server.listen(port, bind, () => {
  const address = server.address();
  const local = bind.includes(':') ? `[${bind}]` : bind;
  console.log(`Local: http://${local}:${address.port}/admin`);
  if (!process.env.SCENESEEK_ADMIN_CODE) console.log(`管理员口令文件: ${keyFile}`);
  if (lanIp) {
    const lan = createServer(options, (req, res) => handleRequest(req, res, 'lan'));
    lan.on('error', (error) => console.error('LAN submission listener could not start:', error.message));
    lan.listen(address.port, lanIp, () => {
      lanOrigin = `http://${lanIp}:${address.port}`;
      console.log(`LAN submissions: ${lanOrigin}/`);
    });
  }
  if (publicSubmitPort !== null) {
    const publicEntry = createServer(options, (req, res) => handleRequest(req, res, 'public'));
    publicEntry.listen(publicSubmitPort, publicSubmitBind, () => {
      console.log(`Public proxy target: http://${publicSubmitBind}:${publicEntry.address().port}`);
    });
  }
});
