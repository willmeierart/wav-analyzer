import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { PlaybackProvider } from "./playback/PlaybackContext";
import { PlayheadCursorProvider } from "./playback/PlayheadCursor";
import "./index.css";

const rootEl = document.getElementById("root");
if (!rootEl) {
  throw new Error("Root element #root not found");
}

createRoot(rootEl).render(
  <StrictMode>
    <PlaybackProvider>
      <PlayheadCursorProvider>
        <ErrorBoundary>
          <App />
        </ErrorBoundary>
      </PlayheadCursorProvider>
    </PlaybackProvider>
  </StrictMode>,
);
