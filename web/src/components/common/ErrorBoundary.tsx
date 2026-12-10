import { Component, type ErrorInfo, type ReactNode } from 'react';

interface Props {
  children: ReactNode;
}

interface State {
  error: Error | null;
}

/** Keeps a render error in one pane from blanking the whole workbench. */
export class ErrorBoundary extends Component<Props, State> {
  state: State = { error: null };

  static getDerivedStateFromError(error: Error): State {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error('Qgent UI error', error, info);
  }

  render(): ReactNode {
    if (this.state.error) {
      return (
        <div className="pane-empty" style={{ height: '100vh' }}>
          <div className="big">界面渲染失败</div>
          <div className="small">{this.state.error.message}</div>
          <button
            type="button"
            style={{ marginTop: 12 }}
            onClick={() => this.setState({ error: null })}
          >
            重试
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}
