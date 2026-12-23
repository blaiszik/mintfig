// Renders the star atlas page to numbered JPEG frames, for encode.swift.
//   node render_frames.mjs <page.html> <out-dir> <first> <last> [fps=60] [width=1080]
// Needs Node 22+ and a Chromium; set CHROME to its binary. Ranges can run side by side.
import {spawn} from 'node:child_process';
import {mkdtempSync, mkdirSync, writeFileSync, rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join, resolve} from 'node:path';
import {pathToFileURL} from 'node:url';

const [page, out, first, last, fps = 60, width = 1080] = process.argv.slice(2);
const LOOP = 28.8, W = +width, H = W * 1.25, profile = mkdtempSync(join(tmpdir(), 'atlas-'));
mkdirSync(out, {recursive: true});
const chrome = spawn(process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  ['--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profile}`, '--no-first-run', '--hide-scrollbars',
   '--use-angle=metal', '--force-color-profile=srgb', `--window-size=${W},${H + 200}`, 'about:blank'], {stdio: ['ignore', 'ignore', 'pipe']});
const guard = setTimeout(() => { console.error('timed out'); chrome.kill(); process.exit(1); }, 540e3);
const endpoint = await new Promise(ok => { let s = ''; chrome.stderr.on('data', d => { s += d; const m = s.match(/ws:\/\/\S+/); if (m) ok(m[0]); }); });
const ws = new WebSocket(endpoint); await new Promise(ok => ws.onopen = ok);
let id = 0; const waiting = new Map();
ws.onmessage = e => { const m = JSON.parse(e.data); if (!waiting.has(m.id)) return;
  const [ok, no] = waiting.get(m.id); waiting.delete(m.id); m.error ? no(Error(m.error.message)) : ok(m.result); };
let sessionId;
const send = (method, params = {}) => new Promise((ok, no) => { waiting.set(++id, [ok, no]); ws.send(JSON.stringify({id, method, params, sessionId})); });
const run = async expression => { const r = await send('Runtime.evaluate', {expression, awaitPromise: true, returnByValue: true});
  if (r.exceptionDetails) throw Error(r.exceptionDetails.exception?.description); return r.result.value; };

try {
  const {targetId} = await send('Target.createTarget', {url: 'about:blank'});
  ({sessionId} = await send('Target.attachToTarget', {targetId, flatten: true}));
  await send('Emulation.setDeviceMetricsOverride', {width: W, height: H + 200, deviceScaleFactor: 1, mobile: false});
  await send('Page.navigate', {url: pathToFileURL(resolve(page)).href});
  for (let i = 0; !(await run(`document.readyState === 'complete' && !!document.querySelector('#steps button')`)); i++) {
    if (i > 100) throw Error('page did not load'); await new Promise(ok => setTimeout(ok, 100)); }
  await run(`document.querySelector('main').style.width = '${W}px'; document.getElementById('seek').step = 'any';
    new Promise(ok => requestAnimationFrame(() => requestAnimationFrame(ok)))`);
  for (let f = +first; f <= +last; f++) {
    await run(`{ const s = document.getElementById('seek'); s.value = ${f / fps / LOOP}; s.dispatchEvent(new Event('input')); }`);
    const {data} = await send('Page.captureScreenshot', {format: 'jpeg', quality: 97, clip: {x: 0, y: 0, width: W, height: H, scale: 1}});
    writeFileSync(join(out, `${String(f).padStart(5, '0')}.jpg`), Buffer.from(data, 'base64'));
  }
} finally { clearTimeout(guard); ws.close(); chrome.kill(); await new Promise(ok => chrome.once('exit', ok)); rmSync(profile, {recursive: true, force: true, maxRetries: 5}); }
