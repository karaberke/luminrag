// Build and serve the production frontend first. Install playwright-core and its Chromium externally.
// Usage: node scripts/benchmark-topic-map.cjs http://localhost:4173 [topics=10000] [links=80000] [children=20000]
// PLAYWRIGHT_MODULE accepts a module path. RUNS (3), CYCLES (3), DEVICES (desktop,mobile) override sampling.
// RENDERER=hardware requests the system GL driver. BRANCH_LAYER=sigma selects the earlier WebGL-only baseline.
// All workspace API responses are deterministic fixtures intercepted before they reach the server.
const assert = require('node:assert/strict')
const os = require('node:os')
const path = require('node:path')
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright-core')
const { zipSync, strToU8 } = require(require.resolve('fflate', { paths: [path.join(__dirname, '../frontend')] }))

const [appUrl, topics = '10000', links = '80000', children = '20000'] = process.argv.slice(2)
const topicCount = Number(topics)
const linkCount = Number(links)
const childCount = Number(children)
const runs = Number(process.env.RUNS || 3)
const cycles = Number(process.env.CYCLES || 3)
const devices = (process.env.DEVICES || 'desktop,mobile').split(',')
const rendererMode = process.env.RENDERER || 'software'
const svgBranches = process.env.BRANCH_LAYER !== 'sigma'
assert(appUrl && ['http:', 'https:'].includes(new URL(appUrl).protocol), 'Pass a frontend URL')
assert([topicCount, linkCount, childCount, runs, cycles].every(Number.isSafeInteger))
assert(topicCount >= 13 && childCount > 0 && topicCount + childCount <= 30000)
assert(linkCount >= 0 && linkCount <= topicCount * (topicCount - 1) / 2 && linkCount + childCount <= 100000)
assert(runs > 0 && cycles > 0)
assert(['software', 'hardware'].includes(rendererMode))
assert(devices.every(device => device === 'desktop' || device === 'mobile'))

const roots = Array.from({ length: topicCount }, (_, i) => ({
  id: 't' + i, name: 'Topic ' + String(i).padStart(5, '0'),
}))
const pairs = []
const strides = new Set([1, 3, 7, 13, 31, 67, 151, 231, 307, 467, 511])
for (let stride = 1; stride < topicCount; stride++) strides.add(stride)
for (const stride of strides) {
  for (let i = stride; i < topicCount && pairs.length < linkCount; i++) pairs.push([i - stride, i])
  if (pairs.length === linkCount) break
}
const fixture = JSON.stringify({ nodes: roots, edges: pairs })
const snapshot = Buffer.from(zipSync({
  'manifest.json': strToU8(JSON.stringify({ format: 'lumin', version: 1, workspace_version: 1 })),
  'graph.json': strToU8(JSON.stringify({ nodes: [], edges: [] })),
}))
const topicNode = node => ({ ...node, node_type: 'topic', source_ids: [] })

function explorerPage({ view, node_id, offset, limit }) {
  assert.equal(limit, 12)
  const isRootPage = view === 'topics'
  const total = isRootPage ? roots.length : childCount
  if (!isRootPage) {
    assert.equal(view, 'topic')
    assert.equal(node_id, 't12')
  }
  const items = isRootPage
    ? roots.slice(offset, offset + limit).map(topicNode)
    : Array.from({ length: Math.min(limit, total - offset) }, (_, i) => ({
      id: 'c' + (offset + i), name: 'Framework ' + (offset + i), node_type: 'content', source_ids: [],
    }))
  const edges = isRootPage ? [] : items.map(({ id }) => ({
    id: 't12|' + id, source: 't12', target: id, relation: 'HAS_CONTENT',
  }))
  return {
    nodes: isRootPage ? items : [topicNode(roots[12]), ...items], edges, total, offset,
    has_more: offset + items.length < total, child_counts: { t12: childCount }, edge_total: edges.length,
  }
}

async function provideFixture(route, calls) {
  const request = route.request()
  const endpoint = new URL(request.url()).pathname
  calls.push(endpoint)
  const respond = json => route.fulfill({ json })
  switch (endpoint) {
    case '/api/health': return respond({ features: { hosted: false } })
    case '/api/auth/status': return respond({ authenticated: true, token_required: false })
    case '/api/workspace/status':
      return respond({ loaded: true, version: 1, workspace_id: request.headers()['x-workspace-id'] })
    case '/api/workspace/export':
      return route.fulfill({ body: snapshot, contentType: 'application/zip', headers: { 'X-Workspace-Version': '1' } })
    case '/api/graph/summary': return respond({ has_nodes: true })
    case '/api/suggestions': return respond([])
    case '/api/graph/topics/map': return route.fulfill({ body: fixture, contentType: 'application/json' })
    case '/api/graph/explore': return respond(explorerPage(request.postDataJSON()))
    default: throw Error('Unexpected API request ' + endpoint)
  }
}

// Measure normal pointer input through the second animation frame after the visible result.
// A fresh page/context for every cold open excludes cached workspace data and frontend assets.
async function timeClick(page, button, result) {
  await button.scrollIntoViewIfNeeded()
  await page.evaluate(({ result, svgBranches }) => {
    window.benchClick = new Promise((resolve, reject) => {
      const timeout = setTimeout(() => reject(Error('Timed out waiting for ' + result)), 45000)
      document.addEventListener('pointerdown', () => {
        const started = performance.now()
        function waitForResult() {
          const map = document.querySelector('[aria-label="Topic map"] canvas')
          const branch = [...document.querySelectorAll('.topic-outline-row span')].some(el => el.textContent === 'Framework 0')
          const glyph = document.querySelector('.topic-branch-layer [data-node-id="c0"]')
          const ready = result === 'map' ? map && document.querySelector('.topic-outline-row')
            : result === 'expand' ? branch && (!svgBranches || glyph) : !branch && !glyph
          if (ready) {
            requestAnimationFrame(() => requestAnimationFrame(() => {
              clearTimeout(timeout)
              resolve(performance.now() - started)
            }))
          } else requestAnimationFrame(waitForResult)
        }
        requestAnimationFrame(waitForResult)
      }, { once: true, capture: true })
    })
  }, { result, svgBranches })
  await button.click()
  return page.evaluate(() => window.benchClick)
}

// Sample browser frame intervals during a fixed series of real mouse or touch movements.
async function pan(page, mobile) {
  const map = page.locator('[aria-label="Topic map"] .sigma-container')
  await map.scrollIntoViewIfNeeded()
  const box = await map.boundingBox()
  const x = box.x + 32
  const y = box.y + box.height * 0.55
  const session = mobile ? await page.context().newCDPSession(page) : null
  const touch = (type, points) => session.send('Input.dispatchTouchEvent', { type, touchPoints: points })
  await page.evaluate(() => {
    window.benchFinish = false
    window.benchPan = new Promise(resolve => {
      const frames = []
      let previous
      function sample(now) {
        if (previous !== undefined) frames.push(now - previous)
        previous = now
        if (window.benchFinish) resolve(frames)
        else requestAnimationFrame(sample)
      }
      requestAnimationFrame(sample)
    })
  })
  try {
    if (mobile) await touch('touchStart', [{ x, y }])
    else { await page.mouse.move(x, y); await page.mouse.down() }
    for (let i = 1; i <= 18; i++) {
      const target = { x: x + 4 * i, y: y + 12 * Math.sin(i / 4) }
      if (mobile) await touch('touchMove', [target])
      else await page.mouse.move(target.x, target.y)
    }
    if (mobile) await touch('touchEnd', [])
    else await page.mouse.up()
    return await page.evaluate(() => {
      window.benchFinish = true
      return window.benchPan
    })
  } finally {
    await session?.detach()
  }
}

async function sample(browser, device) {
  const mobile = device === 'mobile'
  const page = await browser.newPage({
    viewport: mobile ? { width: 390, height: 844 } : { width: 1440, height: 900 },
    hasTouch: mobile, deviceScaleFactor: 1,
  })
  const calls = []
  const errors = []
  try {
    page.on('pageerror', error => errors.push(error.message))
    await page.route('**/api/**', route => provideFixture(route, calls))
    await page.goto(appUrl)
    const graph = page.getByRole('button', { name: 'Graph', exact: true })
    await page.waitForFunction(() => document.querySelector('button[aria-label="Graph"]')?.disabled === false)
    if (mobile) {
      await page.getByRole('button', { name: 'More', exact: true }).click()
      await page.getByLabel('Reading text size').selectOption('150')
      await page.keyboard.press('Escape')
    }
    const before = calls.length
    const cold = await timeClick(page, graph, 'map')
    const renderer = await page.evaluate(() => {
      const canvas = document.querySelector('[aria-label="Topic map"] canvas')
      const gl = canvas.getContext('webgl2')
      const ext = gl?.getExtension('WEBGL_debug_renderer_info')
      return ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : 'WebGL2 renderer unavailable'
    })
    await page.getByRole('button', { name: 'Show more' }).click()
    const topic = page.locator('button.topic-outline-row').filter({ hasText: /^Topic 00012/ })
    await topic.waitFor()
    const panCollapsed = await pan(page, mobile)
    const expand = []
    const collapse = []
    let panExpanded
    for (let i = 0; i < cycles; i++) {
      expand.push(await timeClick(page, topic, 'expand'))
      if (i === 0) panExpanded = await pan(page, mobile)
      collapse.push(await timeClick(page, topic, 'collapse'))
    }
    const requests = {}
    for (const endpoint of calls.slice(before)) requests[endpoint] = (requests[endpoint] || 0) + 1
    assert.deepEqual(errors, [])
    assert.deepEqual(Object.keys(requests).sort(), ['/api/graph/explore', '/api/graph/topics/map'])
    assert.equal(requests['/api/graph/topics/map'], 1)
    assert(requests['/api/graph/explore'] >= 3 && requests['/api/graph/explore'] <= 2 + cycles)
    return { renderer, cold, expand, collapse, panCollapsed, panExpanded, requests }
  } finally {
    await page.close()
  }
}

function distribution(values) {
  const sorted = [...values].sort((a, b) => a - b)
  const percentile = fraction => Math.round(10 * sorted[Math.ceil(sorted.length * fraction) - 1]) / 10
  return { n: sorted.length, median: percentile(.50), p95: percentile(.95), max: percentile(1) }
}

async function main() {
  const args = rendererMode === 'hardware'
    ? ['--use-gl=angle', '--use-angle=gl', '--ignore-gpu-blocklist']
    : ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader']
  const browser = await chromium.launch({ args })
  try {
    const result = {
      browser: browser.version(), cpu: os.cpus()[0].model, os: os.type() + ' ' + os.release(),
      topics: topicCount, links: linkCount, children: childCount, bytesOfMapJson: Buffer.byteLength(fixture),
      runs, cycles, rendererMode, devices: {},
    }
    for (const device of devices) {
      const samples = []
      for (let run = 1; run <= runs; run++) {
        samples.push(await sample(browser, device))
        console.error(device, run + '/' + runs, Math.round(samples.at(-1).cold) + ' ms to open')
      }
      const timingsMs = {}
      for (const metric of ['cold', 'expand', 'collapse', 'panCollapsed', 'panExpanded']) {
        timingsMs[metric] = distribution(samples.flatMap(item => item[metric]))
      }
      timingsMs.firstExpand = distribution(samples.map(item => item.expand[0]))
      if (cycles > 1) timingsMs.reopen = distribution(samples.flatMap(item => item.expand.slice(1)))
      const framesPerSecond = intervals => 1000 * intervals.length / intervals.reduce((sum, interval) => sum + interval, 0)
      result.devices[device] = {
        timingsMs,
        medianPanFps: {
          collapsed: distribution(samples.map(s => framesPerSecond(s.panCollapsed))).median,
          expanded: distribution(samples.map(s => framesPerSecond(s.panExpanded))).median,
        },
        samples,
      }
    }
    console.log(JSON.stringify(result, null, 2))
  } finally {
    await browser.close()
  }
}

main().catch(error => { console.error(error); process.exitCode = 1 })
