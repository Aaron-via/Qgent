import { describe, expect, it } from 'vitest';
import { citationBadgeText, parseCitation } from './citations';

describe('parseCitation', () => {
  it('parses a section and a single block', () => {
    expect(
      parseCitation('Section: 5.4 Regularization, Block Index: 4'),
    ).toEqual({
      section: '5.4 Regularization',
      block: '4',
      paperId: null,
      paper: null,
    });
  });

  it('parses the multi-paper form with title and paper id', () => {
    expect(
      parseCitation(
        '《Attention Is All You Need》, paper_id: 4, Section: 3.2',
      ),
    ).toEqual({
      section: '3.2',
      block: null,
      paperId: 4,
      paper: 'Attention Is All You Need',
    });
  });

  it('accepts a section without the colon', () => {
    expect(parseCitation('Section 5.4').section).toBe('5.4');
  });

  it('normalises several block ids', () => {
    expect(
      parseCitation('Section: 3.5 Positional Encoding, Block Index: 0 & 2')
        .block,
    ).toBe('0, 2');
  });

  it('keeps a comma inside a section title', () => {
    expect(
      parseCitation('Section: Training Data, Details, Block Index: 7'),
    ).toMatchObject({ section: 'Training Data, Details', block: '7' });
  });

  it('drops a tool name prefixed to the section', () => {
    expect(parseCitation('execute_sql, Section: 3. Results')).toMatchObject({
      section: '3. Results',
      block: null,
    });
  });

  it('accepts full-width colons', () => {
    expect(
      parseCitation('Section：5.4 Regularization, Block Index：4'),
    ).toMatchObject({ section: '5.4 Regularization', block: '4' });
  });
});

describe('citationBadgeText', () => {
  it('labels a multi-paper citation with the paper title', () => {
    const { label } = citationBadgeText({
      section: '3.2',
      block: null,
      paperId: 4,
      paper: 'Attention Is All You Need',
    });
    expect(label).toBe('Attention Is All You Need · § 3.2');
  });

  it('falls back to the id when only the id is known', () => {
    const { label } = citationBadgeText({
      section: '3.2',
      block: '1',
      paperId: 4,
      paper: null,
    });
    expect(label).toBe('paper 4 · § 3.2 · B1');
  });
});
