import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import { Markdown } from './Markdown';

describe('Markdown', () => {
  it('renders a [来源: ...] citation as a badge', () => {
    render(
      <Markdown text="结果如下。\n\n> [来源: Section: 5.4 Regularization, Block Index: 4]" />,
    );
    expect(
      screen.getByText('§ 5.4 Regularization · B4'),
    ).toBeInTheDocument();
  });

  it('leaves ordinary links alone', () => {
    render(<Markdown text="[源码](https://example.com/code)" />);
    expect(screen.getByRole('link', { name: '源码' })).toHaveAttribute(
      'href',
      'https://example.com/code',
    );
  });

  it('renders a tool-prefixed citation and ignores the tool name', () => {
    render(<Markdown text="[来源: execute_sql, Section: 3. Results]" />);
    expect(screen.getByText('§ 3. Results')).toBeInTheDocument();
  });

  it('renders a citation written with full-width colons', () => {
    render(<Markdown text="[来源：Section：5.4 Regularization，Block Index：4]" />);
    expect(
      screen.getByText('§ 5.4 Regularization · B4'),
    ).toBeInTheDocument();
  });

  it('renders a table inside the scroll wrapper', () => {
    const { container } = render(
      <Markdown text={'| a | b |\n|---|---|\n| 1 | 2 |'} />,
    );
    expect(container.querySelector('.table-wrap table')).not.toBeNull();
  });
});
