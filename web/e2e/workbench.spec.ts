import { expect, test } from '@playwright/test';

test('library loads from the API and reports a live database', async ({ page }) => {
  await page.goto('/');
  await expect(page.locator('#live-text')).toContainText('数据库已连接');
  await expect(page.locator('.paper').first()).toBeVisible();
  await expect(page.locator('#lib-count')).not.toHaveText('—');
});

test('selecting a paper renders the PDF and page navigation', async ({ page }) => {
  await page.goto('/');

  await page
    .locator('.paper', { hasText: 'Attention Is All You Need' })
    .click();

  await expect(page.locator('#reader-title')).toHaveText('Attention Is All You Need');
  // The first page is lazily rendered from the PDF; a canvas with the `ready`
  // class means PDF.js, its worker and the cMap/font assets all resolved.
  await expect(page.locator('.pdf-page.ready').first()).toBeVisible({
    timeout: 45_000,
  });

  const total = Number(await page.locator('#page-total').textContent());
  expect(total).toBeGreaterThan(0);

  await expect(page.locator('#input')).toHaveAttribute(
    'placeholder',
    /就这篇论文提问/,
  );
  await expect(page.locator('#send')).toBeDisabled();
});

test('renders an answer with a table, a citation badge and LaTeX', async ({
  page,
}) => {
  // The chat stream is stubbed so this exercises the real rendering path --
  // lazy Markdown chunk, remark plugins, KaTeX and the citation badge -- with
  // no model call and no cost.
  const reply =
    'BLEU 为 **28.4**。\n\n' +
    '| 模型 | BLEU |\n|---|---|\n| Transformer (big) | 28.4 |\n\n' +
    '> [来源: Section: 5.4 Regularization, Block Index: 4]\n\n' +
    '公式 $E = mc^2$';
  const events = [
    { type: 'step', step: 1, max_steps: 8 },
    { type: 'delta', step: 1, text: 'BLEU 为 ' },
    { type: 'tool', name: 'execute_sql', arguments: 'SELECT 1' },
    { type: 'delta', step: 2, text: '**28.4**。' },
    {
      type: 'final',
      reply,
      citations: [],
      sources: [
        {
          paper_id: 4,
          title: 'Attention Is All You Need',
          evidence_path: 'Section: 5.4 Regularization, Block Index: 4',
          snippet: 'BLEU 28.4',
          tool: 'execute_sql',
        },
      ],
    },
  ];
  await page.route('**/api/chat/stream', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'text/event-stream',
      body: events
        .map((event) => `data: ${JSON.stringify(event)}\n\n`)
        .join(''),
    });
  });

  await page.goto('/');
  await page.locator('.paper', { hasText: 'Attention Is All You Need' }).click();

  await page.locator('#input').fill('BLEU 是多少？');
  await page.locator('#input').press('Enter');

  await expect(page.locator('.md table')).toBeVisible();
  await expect(page.locator('.md .cite')).toContainText(
    '§ 5.4 Regularization · B4',
  );
  await expect(page.locator('.md .katex')).toBeVisible();

  // The narration before the tool call is kept as a folded trace card.
  const thinking = page.locator('.thinking-card');
  await expect(thinking).toBeVisible();
  await expect(thinking).not.toHaveAttribute('open', '');
  await thinking.locator('summary').click();
  await expect(thinking).toContainText('BLEU 为');
  await expect(thinking).toContainText('execute_sql');

  // The tool evidence paths are presented independently of the model's text.
  const sources = page.locator('.sources-card');
  await expect(sources).toBeVisible();
  await expect(sources).not.toHaveAttribute('open', '');
  await sources.locator('summary').click();
  await expect(sources).toContainText('本次检索来源');
  await expect(sources).toContainText('§ 5.4 Regularization · B4');
});

test('dragging the splitter gives the upload area more room', async ({ page }) => {
  await page.goto('/');
  const splitter = page.locator('.side-split');
  await expect(splitter).toBeVisible();

  const upload = page.locator('.side-upload');
  const before = (await upload.boundingBox())?.height ?? 0;

  const box = (await splitter.boundingBox())!;
  const x = box.x + box.width / 2;
  const y = box.y + box.height / 2;
  await page.mouse.move(x, y);
  await page.mouse.down();
  await page.mouse.move(x, y + 120, { steps: 5 });
  await page.mouse.up();

  await expect
    .poll(async () => (await upload.boundingBox())?.height ?? 0)
    .toBeGreaterThan(before + 80);
  await expect(upload).toHaveClass(/resized/);

  // The split survives a reload instead of snapping back.
  await page.reload();
  await expect(page.locator('.side-upload')).toHaveClass(/resized/);

  // Double-click restores the content-sized default and forgets the split.
  await page.locator('.side-split').dblclick();
  await expect(page.locator('.side-upload')).not.toHaveClass(/resized/);
  await expect
    .poll(() => page.evaluate(() => localStorage.getItem('qgent.upload-split')))
    .toBeNull();
});

test('restores a queued task card after a page reload', async ({ page }) => {
  const task = {
    task_id: '22222222-2222-2222-2222-222222222222',
    kind: 'ingest',
    status: 'processing',
    stage: 'parsing',
    filename: 'restored.pdf',
    message: 'MinerU 解析 PDF…',
    log: [],
    error: null,
    paper_id: null,
    title: null,
  };
  await page.route('**/api/tasks/active', (route) =>
    route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify([task]),
    }),
  );
  await page.route('**/api/status/**', (route) =>
    route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify(task),
    }),
  );

  await page.goto('/');
  await expect(page.locator('.task-name')).toHaveText('restored.pdf');
});

test('switching scope keeps the two conversations separate', async ({ page }) => {
  await page.goto('/');

  await page.getByRole('button', { name: '多篇全局' }).click();
  await expect(page.locator('#chat-scope')).toHaveText('多篇全局 · 跨库');
  await expect(page.locator('.starter h2')).toHaveText('跨库提问');

  await page.getByRole('button', { name: '单篇精读' }).click();
  await expect(page.locator('#chat-scope')).toHaveText('未选择论文');
  await expect(page.locator('.starter h2')).toHaveText('选择一篇论文开始');
});
