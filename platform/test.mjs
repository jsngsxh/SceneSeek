import { after, before, test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash, randomUUID } from 'node:crypto';
import { spawn, execFile } from 'node:child_process';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { request as httpRequest } from 'node:http';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { Readable } from 'node:stream';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';

const here = dirname(fileURLToPath(import.meta.url));
const ffmpeg = process.env.SCENESEEK_FFMPEG || join(here, '..', '.runtime', 'quality-review', 'ffmpeg', 'ffmpeg');
const run = promisify(execFile);
const code = 'test-only-scene-admin';
const lanIp = process.env.SCENESEEK_TEST_LAN_IP || '';
const publicOrigin = process.env.SCENESEEK_TEST_PUBLIC === '1' ? 'https://submit.sceneseek.test' : '';
let server, url, lanUrl, proxyUrl, dir, video;

before(async () => {
  dir = await mkdtemp(join(tmpdir(), 'sceneseek-platform-'));
  const fixture = join(dir, 'synthetic.mp4');
  const args = ['-hide_banner', '-nostdin', '-loglevel', 'error', '-f', 'lavfi', '-i',
    'testsrc2=size=160x90:rate=12', '-t', '4', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', fixture];
  await run(ffmpeg, args).catch(async (error) => {
    if (error.code !== 'ENOENT' || process.env.SCENESEEK_FFMPEG) throw error;
    await run('ffmpeg', args);
  });
  video = await readFile(fixture);
  await startServer();
});

async function startServer() {
  const appPort = url ? new URL(url).port : '0';
  const proxyPort = proxyUrl ? new URL(proxyUrl).port : '0';
  server = spawn(process.execPath, [join(here, 'server.mjs')], {
    env: { ...process.env, SCENESEEK_PLATFORM_PORT: appPort, SCENESEEK_PLATFORM_BIND: '127.0.0.1',
      SCENESEEK_PUBLIC_URL: publicOrigin, SCENESEEK_PLATFORM_LAN_IP: lanIp,
      SCENESEEK_PUBLIC_SUBMIT_PORT: publicOrigin ? proxyPort : undefined,
      SCENESEEK_PLATFORM_DATA: dir, SCENESEEK_ADMIN_CODE: code },
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  server.stderr.setEncoding('utf8').on('data', (value) => { if (value) process.stderr.write(value); });
  await new Promise((resolve, reject) => {
    const boot = setTimeout(() => reject(new Error('server boot timed out')), 8000);
    server.once('error', reject);
    server.once('exit', (value) => { clearTimeout(boot); reject(new Error('server exited ' + value)); });
    let logged = '';
    server.stdout.setEncoding('utf8').on('data', (chunk) => {
      logged += chunk;
      url = /Local: (http:\/\/127\.0\.0\.1:\d+)\/admin/.exec(logged)?.[1];
      lanUrl = /LAN submissions: (http:\/\/[\d.]+:\d+)\//.exec(logged)?.[1];
      proxyUrl = /Public proxy target: (http:\/\/127\.0\.0\.1:\d+)/.exec(logged)?.[1];
      if (url && (!lanIp || lanUrl) && (!publicOrigin || proxyUrl)) { clearTimeout(boot); resolve(); }
    });
  });
}

async function stopServer() {
  if (server && server.exitCode === null && server.signalCode === null) {
    const finish = new Promise(resolve => server.once('close', resolve));
    server.kill();
    await finish;
  }
}

after(async () => {
  await stopServer();
  if (dir) await rm(dir, { recursive: true, force: true });
});

function requestProxy(path, { method = 'GET', headers = {}, body } = {}) {
  // Send the public Host header to the proxy target running on a local test port.
  return new Promise((resolve, reject) => {
    const outgoing = httpRequest(proxyUrl + path, { method, headers }, (incoming) => {
      resolve(new Response(Readable.toWeb(incoming), { status: incoming.statusCode, headers: incoming.headers }));
    });
    outgoing.on('error', reject);
    outgoing.end(body);
  });
}

async function request(path, status, { method = 'GET', admin, invite, body, data, headers = {}, raw = false } = {}) {
  if (admin) headers.Cookie = admin;
  if (invite) headers.Authorization = 'Bearer ' + invite;
  const base = invite ? proxyUrl || lanUrl || url : url;
  if (invite && proxyUrl) headers.Host = new URL(publicOrigin).host;
  if (invite && method !== 'GET') headers.Origin ??= publicOrigin || base;
  if (data !== undefined) {
    headers['Content-Type'] = 'application/json';
    body = JSON.stringify(data);
  }
  const result = invite && proxyUrl ? await requestProxy(path, { method, headers, body })
    : await fetch(base + path, { method, headers, body });
  const content = raw ? Buffer.from(await result.arrayBuffer()) : await result.json();
  assert.equal(result.status, status, `${method} ${path}: ${raw ? 'unexpected response' : JSON.stringify(content)}`);
  return { content, headers: result.headers };
}

test('invitations, submissions and partial uploads survive restart; admin exports exact private media', async () => {
  await request('/api/admin/submissions', 401);
  await request('/api/admin/session', 401, { method: 'POST', data: { code: 'wrong-test-only-password' } });
  const login = await request('/api/admin/session', 200, { method: 'POST', data: { code } });
  const admin = login.headers.get('set-cookie').split(';')[0];
  assert.match(login.headers.get('set-cookie'), /HttpOnly; SameSite=Strict/);
  if (lanUrl) {
    const page = await fetch(lanUrl + '/');
    assert.equal(page.status, 200);
    assert.equal((await fetch(lanUrl + '/api/admin/submissions', { headers: { Cookie: admin } })).status, 403);
  }
  if (proxyUrl) {
    const proxyHeaders = { Host: new URL(publicOrigin).host, Cookie: admin };
    assert.equal((await fetch(proxyUrl + '/')).status, 421);
    const page = await requestProxy('/', { headers: proxyHeaders });
    assert.equal(page.status, 200);
    assert.match(await page.text(), /id="admin-nav" hidden/);
    for (const path of ['/admin', '/api/admin/submissions']) {
      assert.equal((await requestProxy(path, { headers: proxyHeaders })).status, 403);
    }
  }
  const invites = [];
  for (const label of ['设备甲', '设备乙']) {
    const { content } = await request('/api/admin/invites', 201, { method: 'POST', admin, data: { label } });
    assert.equal(new URL(content.link).origin, publicOrigin || lanUrl || url);
    invites.push({ id: content.id, key: new URLSearchParams(new URL(content.link).hash.slice(1)).get('invite') });
  }
  const draft = {
    client_key: randomUUID(), filename: '测试原片.mp4', bytes: video.length, duration_ms: 4000, consent: true,
    queries: [
      { text: '找出两段测试片段', answer: 'segments', segments: [{ start_ms: 100, end_ms: 700 }, { start_ms: 1100, end_ms: 1900 }] },
      { text: '找出画面里没有的东西', answer: 'none', segments: [] },
    ],
  };
  const start = (invite, data = draft, status = 201) =>
    request('/api/submissions', status, { method: 'POST', invite, data });
  if (proxyUrl) {
    await request('/api/submissions', 403, { method: 'POST', invite: invites[0].key,
      data: draft, headers: { Origin: 'https://other.sceneseek.test' } });
  }
  const a = (await start(invites[0].key)).content.id;
  const b = (await start(invites[1].key, { ...draft, client_key: randomUUID(), filename: '第二设备.mp4' })).content.id;
  const split = Math.floor(video.length / 2);
  const pieces = (id, offset, body, invite, status = 200) => request('/api/submissions/' + id, status,
    { method: 'PUT', invite, headers: { 'Content-Type': 'application/octet-stream', 'Upload-Offset': String(offset) }, body });
  const finish = (id, invite, status = 200) => request('/api/submissions/' + id + '/finish', status, { method: 'POST', invite });
  await finish(a, invites[0].key, 409);
  await request('/api/submissions/' + a, 404, { invite: invites[1].key });
  await pieces(a, 0, video.subarray(0, split), invites[0].key);
  const conflict = await pieces(a, 0, video, invites[0].key, 409);
  assert.equal(conflict.content.offset, split);
  const resume = await start(invites[0].key, draft, 200);
  assert.equal(resume.content.id, a);
  assert.equal(resume.content.offset, split);
  await pieces(a, split, video.subarray(split), invites[0].key);
  assert.deepEqual((await request('/api/admin/submissions', 200, { admin })).content.items, []);
  await finish(a, invites[0].key);
  await finish(a, invites[0].key); // A lost response must not produce a duplicate.
  await pieces(b, 0, video.subarray(0, split), invites[1].key);
  await stopServer();
  await startServer();
  assert.equal((await request('/api/invite', 200, { invite: invites[1].key })).content.label, '设备乙');
  assert.equal((await request('/api/submissions/' + b, 200, { invite: invites[1].key })).content.offset, split);
  assert.equal((await request('/api/admin/submissions', 200, { admin })).content.items[0].id, a);
  await pieces(b, split, video.subarray(split), invites[1].key);
  await finish(b, invites[1].key);

  const entries = (await request('/api/admin/submissions', 200, { admin })).content.items;
  assert.equal(entries.length, 2);
  assert.deepEqual(new Set(entries.map(item => item.invite_label)), new Set(['设备甲', '设备乙']));
  assert.ok(entries.every(item => item.status === 'pending'));
  await request('/api/admin/submissions/' + a + '/video', 401);
  const playback = await request('/api/admin/submissions/' + a + '/video', 206,
    { admin, raw: true, headers: { Range: 'bytes=10-24' } });
  assert.deepEqual(playback.content, video.subarray(10, 25));
  await request('/api/admin/submissions/' + a + '/video', 416, { admin, raw: true, headers: { Range: 'bytes=999999-' } });
  const preview = '/api/admin/submissions/' + a + '/preview';
  await request(preview, 401, { method: 'POST' });
  await request(preview + '.mp4', 404, { admin });
  await Promise.all([request(preview, 200, { admin, method: 'POST' }), request(preview, 200, { admin, method: 'POST' })]);
  await request(preview + '.mp4', 401);
  const light = await request(preview + '.mp4', 206, { admin, raw: true, headers: { Range: 'bytes=0-4095' } });
  assert.equal(light.headers.get('content-type'), 'video/mp4');
  assert.equal(light.content.toString('ascii', 4, 8), 'ftyp');
  assert.notEqual(light.content.indexOf('moov'), -1);
  await request('/api/admin/export', 422, { admin });

  const own = '/api/admin/submissions/' + a;
  const edited = structuredClone(draft.queries);
  edited[0].segments[1].end_ms = 1950;
  await request(own, 422, { method: 'PATCH', admin, data: {
    status: 'approved', queries: [{ text: '无效重叠', answer: 'segments',
      segments: [{ start_ms: 100, end_ms: 700 }, { start_ms: 500, end_ms: 900 }] }],
  } });
  await request(own, 200, { method: 'PATCH', admin, data: { status: 'approved', queries: edited } });
  const exported = await request('/api/admin/export', 200, { admin, raw: true });
  const archive = join(dir, 'test-export.zip');
  await writeFile(archive, exported.content);
  assert.match(exported.headers.get('content-disposition'), /attachment/);
  const entriesJson = JSON.parse((await run('unzip', ['-p', archive, 'cases.json'])).stdout);
  assert.equal(entriesJson.length, 2);
  assert.ok(entriesJson.every(e => e.id.startsWith(a) && e.group_id === createHash('sha256').update(video).digest('hex')));
  assert.deepEqual(entriesJson[0].expected_ms, [[100, 700], [1100, 1950]]);
  assert.deepEqual(entriesJson[1].expected_ms, []);
  const raw = await run('unzip', ['-p', archive, entriesJson[0].video], { encoding: 'buffer' });
  assert.deepEqual(raw.stdout, video);

  await request('/api/admin/submissions/' + b, 200, { method: 'PATCH', admin, data: { status: 'approved' } });
  await writeFile(archive, (await request('/api/admin/export', 200, { admin, raw: true })).content);
  const batch = JSON.parse((await run('unzip', ['-p', archive, 'manifest.json'])).stdout);
  assert.equal(batch.submission_count, 2);
  assert.equal(batch.video_count, 1);
  assert.equal(batch.query_count, 4);
  await request('/api/admin/export', 409, { method: 'POST', admin, data: { ids: [a, randomUUID()] } });

  await request('/api/admin/invites/' + invites[0].id, 200, { admin, method: 'DELETE' });
  await request('/api/invite', 401, { invite: invites[0].key });
  await request('/api/admin/submissions/' + b, 200, { method: 'DELETE', admin });
  assert.equal((await request('/api/admin/submissions', 200, { admin })).content.items.length, 1);
});

test('English invitation preserves the source and exports Chinese training queries', async () => {
  const login = await request('/api/admin/session', 200, { method: 'POST', data: { code } });
  const admin = login.headers.get('set-cookie').split(';')[0];
  const invitation = (await request('/api/admin/invites', 201, { method: 'POST', admin,
    data: { label: 'English review fixture', locale: 'en' } })).content;
  const link = new URL(invitation.link);
  assert.equal(link.searchParams.get('lang'), 'en');
  const invite = new URLSearchParams(link.hash.slice(1)).get('invite');
  assert.equal((await request('/api/invite', 200, { invite })).content.locale, 'en');
  const html = (await request('/?lang=en', 200, { invite, raw: true })).content.toString();
  assert.match(html, /<html lang="en">/);
  assert.doesNotMatch(html, /\p{Script=Han}/u);

  const source = 'Find the person in a black shirt doing push-ups.';
  const item = (await request('/api/submissions', 201, { method: 'POST', invite, data: {
    client_key: randomUUID(), filename: 'english-synthetic.mp4', bytes: video.length, duration_ms: 4000, consent: true,
    queries: [{ text: source, answer: 'segments', segments: [{ start_ms: 250, end_ms: 1400 }] }],
  } })).content;
  await request('/api/submissions/' + item.id, 200, { method: 'PUT', invite, body: video,
    headers: { 'Content-Type': 'application/octet-stream', 'Upload-Offset': '0' } });
  await request('/api/submissions/' + item.id + '/finish', 200, { method: 'POST', invite });
  const review = (await request('/api/admin/submissions', 200, { admin })).content.items.find((entry) => entry.id === item.id);
  assert.equal(review.queries[0].original_text, source);
  assert.deepEqual(review.queries[0].segments, [{ start_ms: 250, end_ms: 1400 }]);
  const target = '/api/admin/submissions/' + item.id;
  if (process.env.SCENESEEK_TRANSLATION_MODEL) {
    assert.match(review.queries[0].text, /俯卧撑/);
    assert.equal(review.queries[0].needs_translation, false);
  } else {
    assert.equal(review.queries[0].needs_translation, true);
    await request(target, 422, { method: 'PATCH', admin, data: { status: 'approved' } });
  }
  const edited = { ...review.queries[0], text: '找出穿黑色上衣的人做俯卧撑的片段', original_text: 'must not overwrite the source' };
  const approved = (await request(target, 200, { method: 'PATCH', admin,
    data: { status: 'approved', queries: [edited] } })).content.item;
  assert.equal(approved.queries[0].original_text, source);
  const exported = await request('/api/admin/export', 200, { method: 'POST', admin, raw: true, data: { ids: [item.id] } });
  const archive = join(dir, 'english-export.zip');
  await writeFile(archive, exported.content);
  const [entry] = JSON.parse((await run('unzip', ['-p', archive, 'cases.json'])).stdout);
  assert.equal(entry.query, edited.text);
  assert.equal(entry.query_original, source);
  assert.equal(entry.query_original_language, 'en');
  assert.deepEqual(entry.expected_ms, [[250, 1400]]);
});
