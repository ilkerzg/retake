// One local, short-lived WebGL2 context. Only ordered binary layers go to stdout.
import { createReadStream, readFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { randomUUID } from 'node:crypto';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { once } from 'node:events';
import { join } from 'node:path';
import { chromium } from 'playwright-core';

const [executablePath, dir] = process.argv.slice(2);
const job = JSON.parse(readFileSync(join(dir, 'capture.json'), 'utf8'));
const imports = {
  three: './three/build/three.module.js',
  'three/webgpu': './three/build/three.webgpu.js', 'three/tsl': './three/build/three.tsl.js',
  'three/addons/': './three/examples/jsm/', 'gaussian-splat-lite': './splats.js',
};

const modules = join(import.meta.dirname, 'node_modules');
const layers = Object.keys(job.fields);
const prefix = `/${randomUUID()}/`;
const finished = Promise.withResolvers();
let received = 0;
const server = createServer((req, res) => {
  serve(req, res).catch(error => { res.destroy(); finished.reject(error); });
});
server.listen(0, '127.0.0.1');
await once(server, 'listening');
const host = `127.0.0.1:${server.address().port}`;
const origin = `http://${host}`;
const watchdog = setTimeout(() => finished.reject(new Error('No WebGL2 progress for 60 seconds')), 60000);

async function serve(req, res) {
  res.setHeader('Cache-Control', 'no-store');
  res.setHeader('Referrer-Policy', 'no-referrer');
  res.setHeader('Content-Security-Policy', "default-src 'self'; script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval'; worker-src 'self' blob:; frame-ancestors 'none'");
  if (req.headers.host !== host || !req.url.startsWith(prefix)) return res.writeHead(404).end();
  const path = req.url.slice(prefix.length);
  if (req.method === 'POST') {
    if (req.headers.origin !== origin) return res.writeHead(403).end();
    if (path === 'failed') {
      res.writeHead(204).end();
      finished.reject(new Error('WebGL2 capture failed: ' + decodeURIComponent(req.headers['x-error'] || 'unknown error')));
      return;
    }
    if (path === 'done' && received === job.cameras.length * layers.length) {
      return res.writeHead(204).end(() => finished.resolve());
    }
    if (path !== `frame/${received}` || Number(req.headers['content-length']) !== job.width * job.height * 4) {
      return res.writeHead(400).end();
    }
    for await (const data of req) {
      if (!process.stdout.write(data)) await once(process.stdout, 'drain');
    }
    received++;
    watchdog.refresh();
    return res.writeHead(204).end();
  }
  if (req.method !== 'GET') return res.writeHead(405).end();
  if (!path) {
    res.setHeader('Content-Type', 'text/html');
    return res.end(`<meta charset="utf-8"><title>Local Gaussian capture</title>
      <script type="importmap">${JSON.stringify({ imports })}</script>
      <script type="module">(${render.toString()})(${JSON.stringify(job)})
        .then(() => fetch('done', {method:'POST'}))
        .catch(error => fetch('failed', {method:'POST', headers:{'X-Error':encodeURIComponent(String(error).slice(0,500))}}));
      </script>`);
  }
  let file;
  if (layers.some(layer => path === `${layer}.bin`)) file = join(dir, path);
  else if (path === 'splats.js') file = join(modules, 'gaussian-splat-lite/dist/gaussian-splat-lite.module.js');
  else if (/^three\/(build|examples\/jsm)\/[\w./-]+\.js$/.test(path) && !path.includes('..')) file = join(modules, path);
  if (!file) return res.writeHead(404).end();
  res.setHeader('Content-Type', file.endsWith('.js') ? 'text/javascript' : 'application/octet-stream');
  createReadStream(file).on('error', error => { res.destroy(); finished.reject(error); }).pipe(res);
}

async function render({ width, height, lens, fields, cameras }) {
  const T = await import('three');
  const { GaussianSplatRenderer, ProceduralSplats, SplatMesh, SplatCapture } = await import('gaussian-splat-lite');
  const renderer = new T.WebGLRenderer({ alpha: true, antialias: false });
  renderer.setSize(width, height);
  renderer.setClearColor(0, 0);
  const scene = new T.Scene();
  const camera = new T.PerspectiveCamera(360 / Math.PI * Math.atan(height / (2 * lens)), width / height, .05, 2000);
  camera.matrixAutoUpdate = false;
  const splatRenderer = new GaussianSplatRenderer({ renderer, fastSort: false, preBlurAmount: .15, encodeLinear: true });
  scene.add(splatRenderer);
  const capture = new SplatCapture({ splatRenderer, target: { width, height, colorSpace: T.SRGBColorSpace } });
  const meshes = [];
  for (const [name, count] of Object.entries(fields)) {
    const data = new Float32Array(await (await fetch(`${name}.bin`)).arrayBuffer());
    if (data.length !== 13 * count) throw new Error('Invalid Gaussian field size');
    const n = 3 * count;
    const splats = new ProceduralSplats({ centers: data.subarray(0, n), scales: data.subarray(n, 2*n),
      colors: data.subarray(2*n, 3*n), quaternions: data.subarray(3*n) });
    const mesh = new SplatMesh({ splats });
    scene.add(mesh);
    await mesh.initialized;
    meshes.push(mesh);
  }
  let frame = 0;
  for (const pose of cameras) {
    camera.matrix.set(...pose.flat());
    camera.matrixWorldNeedsUpdate = true;
    camera.updateMatrixWorld(true);
    for (const active of meshes) {
      for (const mesh of meshes) mesh.visible = mesh === active;
      const rgba = await capture.renderReadTarget({ scene, camera, waitForSort: true });
      if (renderer.getContext().isContextLost()) throw new Error('Lost WebGL2 context');
      const result = await fetch(`frame/${frame++}`, { method: 'POST', body: rgba });
      if (!result.ok) throw new Error('Incomplete splat capture');
    }
  }
  await capture.dispose();
  for (const mesh of meshes) mesh.dispose();
  await splatRenderer.dispose();
  renderer.dispose();
}

const execute = promisify(execFile);
async function tern(op) {
  const { stdout } = await execute('tern', ['browser', JSON.stringify(op)], { timeout: 15000 });
  return JSON.parse(stdout).ok;
}

const url = origin + prefix;
let close;
process.once('SIGTERM', () => finished.reject(new Error('Capture cancelled')));
try {
  if (executablePath === 'tern') {
    // A parked WebKit page is available even on Macs where headless Chrome cannot start.
    const { block } = await tern({ op: 'open', owner: Number(process.env.TERN_PANE), url, show: false });
    close = () => tern({ op: 'close', block });
  } else {
    const browser = await chromium.launch({ executablePath, headless: true, chromiumSandbox: true });
    close = () => browser.close();
    const page = await browser.newPage({ serviceWorkers: 'block' });
    page.on('crash', () => finished.reject(new Error('Browser terminated during capture')));
    await page.goto(url);
  }
  await finished.promise;
} finally {
  clearTimeout(watchdog);
  server.close();
  server.closeAllConnections();
  await close?.();
}
