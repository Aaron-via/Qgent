import { fireEvent, render, screen } from '@testing-library/react';
import { beforeEach, describe, expect, it } from 'vitest';
import { parseCitation } from '../../lib/citations';
import { useAppStore } from '../../store/useAppStore';
import { CitationBadge } from './CitationBadge';

describe('CitationBadge', () => {
  beforeEach(() => {
    useAppStore.setState({ activeId: null });
  });

  it('renders the section and block', () => {
    render(
      <CitationBadge
        cite={parseCitation('Section: 5.4 Regularization, Block Index: 4')}
      />,
    );
    expect(
      screen.getByText('§ 5.4 Regularization · B4'),
    ).toBeInTheDocument();
  });

  it('opens the cited paper when clicked', () => {
    render(
      <CitationBadge
        cite={parseCitation(
          '《Attention Is All You Need》, paper_id: 4, Section: 3.2',
        )}
      />,
    );
    fireEvent.click(screen.getByText(/Attention Is All You Need/));
    expect(useAppStore.getState().activeId).toBe(4);
  });
});
