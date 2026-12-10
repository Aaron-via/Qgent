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
  // The chat endpoint is stubbed so this exercises the real rendering path --
  // lazy Markdown chunk, remark plugins, KaTeX and the citation badge -- with
  // no model call and no cost.
  await page.route('**/api/chat', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        reply:
          'BLEU 为 **28.4**。\n\n' +
          '| 模型 | BLEU |\n|---|---|\n| Transformer (big) | 28.4 |\n\n' +
          '> [来源: Section: 5.4 Regularization, Block Index: 4]\n\n' +
          '公式 $E = mc^2$',
        citations: [],
      }),
    });
  });

  await page.goto('/');
  await page.locator('.paper', { hasText: 'Attention Is All You Need' }).click();

  await page.locator('#input').fill('BLEU 是多少？');
  await page.locator('#input').press('Enter');

  await expect(page.locator('.md table')).toBeVisible();
  await expect(page.locator('.cite')).toContainText(
    '§ 5.4 Regularization · B4',
  );
  await expect(page.locator('.md .katex')).toBeVisible();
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
