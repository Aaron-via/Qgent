import { describe, expect, it } from 'vitest';
import { findPageInDoc, looksLikeContents, normalisePage } from './pdfSearch';

const TOC =
  '1 Introduction 1.1 Motivation 1.2 Contributions 2 Related Work ' +
  '2.1 Contrastive Learning 3 Method 3.1 Architecture 3.2 Loss ' +
  '4 Experiments 4.1 Classification Accuracy 4.2 Robustness 5 Conclusion';

function doc(pages: string[]) {
  const reads: number[] = [];
  return {
    reads,
    source: {
      numPages: pages.length,
      async text(number: number) {
        reads.push(number);
        return normalisePage(pages[number - 1] ?? '');
      },
    },
  };
}

describe('findPageInDoc', () => {
  it('normalises whitespace and case', () => {
    expect(normalisePage('  Section\n  4.1\tAccuracy ')).toBe(
      'section 4.1 accuracy',
    );
  });

  it('detects a table-of-contents page from its repeated headings', () => {
    expect(looksLikeContents(normalisePage(TOC))).toBe(true);
    expect(
      looksLikeContents(
        normalisePage('4.1 Classification Accuracy we report 96.0 on CIFAR-10.'),
      ),
    ).toBe(false);
  });

  it('finds the body page, skipping the contents page that repeats the title', async () => {
    const { source, reads } = doc([
      TOC,
      'introduction to the paper',
      '4.1 Classification Accuracy we reach 96.0 top-1 on CIFAR-10.',
    ]);
    await expect(
      findPageInDoc(source, '4.1 Classification Accuracy'),
    ).resolves.toBe(3);
    expect(reads).toEqual([1, 2, 3]);
  });

  it('prefers a verbatim snippet over the section title', async () => {
    const { source } = doc([
      TOC,
      'as shown later, our model exceeds the baseline by a wide margin.',
      'unrelated page',
      '4.1 Classification Accuracy we reach 96.0 top-1 on CIFAR-10.',
    ]);
    await expect(
      findPageInDoc(
        source,
        '4.1 Classification Accuracy',
        'our model exceeds the baseline by a wide margin',
      ),
    ).resolves.toBe(2);
  });

  it('ignores a snippet too short to be evidence and falls back to the section', async () => {
    const { source } = doc([
      TOC,
      'the model is good',
      '4.1 Classification Accuracy we reach 96.0 top-1 on CIFAR-10.',
    ]);
    await expect(
      findPageInDoc(source, '4.1 Classification Accuracy', 'the model'),
    ).resolves.toBe(3);
  });

  it('falls back to the contents page when the section title appears nowhere else', async () => {
    const { source } = doc([TOC, 'introduction to the paper']);
    await expect(
      findPageInDoc(source, '4.2 Robustness'),
    ).resolves.toBe(1);
  });

  it('returns null when neither the snippet nor the section is present', async () => {
    const { source } = doc(['introduction', 'method']);
    await expect(
      findPageInDoc(source, '9.9 Missing Section', 'not in this document either'),
    ).resolves.toBeNull();
  });

  it('abandons the search once the document it started on is gone', async () => {
    const { source, reads } = doc([TOC, 'a', 'b', 'c']);
    let current = true;
    const result = await findPageInDoc(
      source,
      '4.1 Classification Accuracy',
      '',
      () => {
        current = false;
        return current;
      },
    );
    expect(result).toBeNull();
    // Checked before the first page, so no page was read at all.
    expect(reads).toEqual([]);
  });
});
