import { Component, type ErrorInfo, type ReactNode } from "react";

interface ErrorBoundaryProps {
  children: ReactNode;
}

interface ErrorBoundaryState {
  error: Error | null;
}

/**
 * Last-resort backstop: if any render throws, show a recoverable message
 * instead of a blank white screen. The underlying causes are guarded against
 * separately — this only catches the unexpected.
 */
export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = { error: null };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    // Surface for debugging; the UI offers a way to recover.
    console.error("Render error caught by ErrorBoundary:", error, info);
  }

  private handleDismiss = (): void => {
    this.setState({ error: null });
  };

  render(): ReactNode {
    const { error } = this.state;
    if (error) {
      return (
        <div className="error-screen" role="alert">
          <div className="error-screen-card">
            <h2>Something went wrong</h2>
            <p>{error.message || "An unexpected error occurred while rendering."}</p>
            <div className="error-screen-actions">
              <button type="button" className="btn" onClick={this.handleDismiss}>
                Dismiss
              </button>
              <button
                type="button"
                className="btn primary"
                onClick={() => window.location.reload()}
              >
                Reload
              </button>
            </div>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}
