import { fireEvent, render } from '@testing-library/react';
import { beforeEach, describe, expect, it } from 'vitest';
import { parseCitation } from '../../lib/citations';
import { useAppStore } from '../../store/useAppStore';
import { CitationBadge } from './CitationBadge';

const cite = parseCitation(
  'Section: 4.1 Classification Accuracy, Block Index: 2',
);

describe('CitationBadge', () => {
  beforeEach(() => {
    useAppStore.setState({
      mode: 'single',
      activeId: 7,
      citationTarget: null,
    });
  });

  it('asks the reader for the cited section on click', () => {
    const { container } = render(<CitationBadge cite={cite} />);

    const badge = container.querySelector('.cite');
    expect(badge).toHaveAttribute('role', 'button');
    fireEvent.click(badge as Element);

    expect(useAppStore.getState().citationTarget).toMatchObject({
      paperId: 7,
      section: '4.1 Classification Accuracy',
      block: '2',
      query: undefined,
    });
  });

  it('passes a verbatim snippet through so the page can be found by text', () => {
    const { container } = render(
      <CitationBadge
        cite={cite}
        query="we reach 96.0 top-1 accuracy on CIFAR-10"
      />,
    );

    fireEvent.click(container.querySelector('.cite') as Element);
    expect(useAppStore.getState().citationTarget?.query).toBe(
      'we reach 96.0 top-1 accuracy on CIFAR-10',
    );
  });

  it('opens the cited paper in multi mode', () => {
    useAppStore.setState({ mode: 'multi', activeId: 3 });
    const multi = parseCitation(
      '《Supervised Contrastive Learning》, paper_id: 9, Section: 4.1 Classification Accuracy',
    );
    const { container } = render(<CitationBadge cite={multi} />);

    fireEvent.click(container.querySelector('.cite') as Element);

    expect(useAppStore.getState().activeId).toBe(9);
    expect(useAppStore.getState().citationTarget?.paperId).toBe(9);
  });

  it('is not clickable in multi mode without a paper_id', () => {
    useAppStore.setState({ mode: 'multi', activeId: 3 });
    const { container } = render(<CitationBadge cite={cite} />);

    const badge = container.querySelector('.cite');
    expect(badge).not.toHaveAttribute('role');
    fireEvent.click(badge as Element);

    expect(useAppStore.getState().citationTarget).toBeNull();
    expect(useAppStore.getState().activeId).toBe(3);
  });
});
