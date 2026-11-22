import { expect, test } from '@playwright/test'

const midi = Buffer.from([
  0x4d, 0x54, 0x68, 0x64, 0, 0, 0, 6, 0, 0, 0, 1, 0, 96,
  0x4d, 0x54, 0x72, 0x6b, 0, 0, 0, 12,
  0, 0x90, 60, 90, 96, 0x80, 60, 0, 0, 0xff, 0x2f, 0,
])

test('landing, local preview, controls and honest unavailable actions', async ({ page }) => {
  const errors = []
  page.on('pageerror', error => errors.push(error.message))
  let uploads = 0
  page.on('request', request => { if (request.method() === 'POST') uploads++ })
  await page.goto('/')
  await expect(page.getByRole('heading', { level: 1 })).toContainText('Every melody')
  await page.getByRole('link', { name: 'Enter the Studio' }).click()
  await expect(page.getByRole('heading', { level: 1 })).toContainText('A phrase.')
  await page.locator('#melody-file').setInputFiles({ name: 'my-phrase.mid', mimeType: 'audio/midi', buffer: midi })
  await expect(page.getByText('Ready for local preview')).toBeVisible()
  await expect(page.getByRole('img', { name: /Original melody: 1 notes/ })).toBeVisible()
  await page.getByRole('radio', { name: /Bayati/ }).check()
  await expect(page.getByRole('radio', { name: /Bayati/ })).toBeChecked()
  await page.getByLabel('Composition model').selectOption('ngram')
  await page.getByLabel('Temperature').fill('0.8')
  await expect(page.locator('output')).toHaveText('0.8')
  await expect(page.getByRole('button', { name: 'Generate continuations' })).toBeDisabled()
  await expect(page.getByRole('button', { name: 'Playback unavailable' })).toBeDisabled()
  await expect(page.getByRole('button', { name: 'MIDI', exact: true })).toBeDisabled()
  await expect(page.getByRole('button', { name: 'WAV', exact: true })).toBeDisabled()
  await page.getByRole('button', { name: 'Remove selected MIDI file' }).click()
  await expect(page.getByText('Your melody begins here.')).toBeVisible()
  expect(uploads).toBe(0)
  expect(errors).toEqual([])
})

test('invalid files and offline API leave local preview usable', async ({ page }) => {
  await page.route('**/api/**', route => route.abort())
  await page.goto('/#/studio')
  await page.locator('#melody-file').setInputFiles({ name: 'renamed.mid', mimeType: 'audio/midi', buffer: Buffer.alloc(40) })
  await expect(page.getByRole('alert')).toContainText('valid Standard MIDI header')
  await page.getByText('Studio readiness', { exact: false }).first().click()
  await expect(page.getByText(/The local API is not reachable/)).toBeVisible()
  await page.locator('#melody-file').setInputFiles({ name: 'local.mid', mimeType: 'audio/midi', buffer: midi })
  await expect(page.getByText('Ready for local preview')).toBeVisible()
  await expect(page.getByRole('alert')).toHaveCount(0)
})

test('live health and artifact status use the local API', async ({ page }) => {
  await page.goto('/#/studio')
  await page.locator('summary').click()
  await expect(page.getByText('Local service connected', { exact: true })).toBeVisible()
  await expect(page.getByText(/Live inference remains disabled/)).toBeVisible()
  const response = await page.request.get('/api/studio/status')
  expect(response.ok()).toBeTruthy()
  const status = await response.json()
  expect(status.dataset).toBe('taqasim_v1')
  expect(status.capabilities.generation).toBe(false)
})

for (const width of [1440, 768, 390, 320]) {
  test(`responsive pages and keyboard access at ${width}px`, async ({ page }, testInfo) => {
    await page.setViewportSize({ width, height: 1000 })
    for (const url of ['/', '/#/studio']) {
      // A query change creates a fresh document; hash-only navigation preserves focus.
      await page.goto(url === '/' ? '/?view=landing' : '/?view=studio#/studio')
      await expect(page.getByRole('heading', { level: 1 })).toBeVisible()
      await page.evaluate(() => document.fonts.ready)
      expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true)
      await page.screenshot({ path: testInfo.outputPath(url === '/' ? 'landing.png' : 'studio.png'), fullPage: true })
      await page.keyboard.press('Tab')
      await expect(page.getByRole('link', { name: 'Skip to content' })).toBeFocused()
      await page.keyboard.press('Enter')
      await expect(page.getByRole('main')).toBeFocused()
      if (url.includes('studio')) await expect(page.getByRole('heading', { level: 1 })).toContainText('A phrase.')
    }
  })
}

test('textile renders centred, symmetric and inside its viewBox; reduced motion shows it finished', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await page.goto('/')
  const svg = page.locator('svg[data-textile]')
  await expect(svg).toBeVisible()
  const geometry = await svg.evaluate(el => {
    const [, , width, height] = el.getAttribute('viewBox').split(' ').map(Number)
    const groups = [...el.querySelectorAll('[data-grid]')].map(g => {
      const box = g.getBBox() // in cell units around the centre cell
      const m = g.transform.baseVal.consolidate().matrix
      return { box: { x: box.x, y: box.y, w: box.width, h: box.height }, cx: m.e, cy: m.f, unit: m.a }
    })
    const edge = getComputedStyle(el.querySelector('.weave-edge')).transform
    return { width, height, groups, edge }
  })
  for (const { box, cx, cy, unit } of geometry.groups) {
    expect(cx).toBe(geometry.width / 2)
    expect(cy).toBe(geometry.height / 2)
    expect(box.x + box.w / 2).toBeCloseTo(0, 6) // left/right symmetric
    expect(box.y + box.h / 2).toBeCloseTo(0, 6) // top/bottom symmetric
    expect(cx + box.x * unit).toBeGreaterThanOrEqual(0)
    expect(cy + box.y * unit).toBeGreaterThanOrEqual(0)
    expect(cx + (box.x + box.w) * unit).toBeLessThanOrEqual(geometry.width)
    expect(cy + (box.y + box.h) * unit).toBeLessThanOrEqual(geometry.height)
  }
  // With reduced motion the reveal mask rests fully open: the textile is complete immediately.
  expect(geometry.edge).toMatch(/matrix\(1, 0, 0, 1, \d{4}/)
})
