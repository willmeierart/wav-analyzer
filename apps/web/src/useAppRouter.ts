import { useCallback, useEffect, useRef } from "react";

/**
 * Real-URL routing for the app's HOME ⇄ DETAIL split, so a detail view is
 * deep-linkable and refresh-safe.
 *
 * Routes:
 *   `/`               → HOME (landing: upload + library + history)
 *   `/track/:id`      → a saved analysis (history id) detail page
 *   `/reference/:id`  → a library reference detail page
 *
 * Model: the URL is the source of truth for WHICH detail is open. Forward
 * navigation (clicking a history/reference row, finishing an analysis) pushes a
 * real path; the browser Back/Forward buttons fire `popstate`, which is parsed
 * back into a {@link Route} and handed to `onRoute` so the app reconciles its
 * state WITHOUT pushing again (avoiding history loops). On first load a
 * deep-linked detail path seeds a HOME entry beneath itself so Back always
 * returns to HOME instead of leaving the app.
 *
 * `onRoute` is held in a ref so the `popstate` listener always sees the latest
 * reconcile closure without re-subscribing on every render.
 */

export type Route =
  | { kind: "home" }
  | { kind: "track"; id: string }
  | { kind: "reference"; id: string };

export function parseRoute(pathname: string): Route {
  const track = pathname.match(/^\/track\/([^/]+)\/?$/);
  if (track) return { kind: "track", id: decodeURIComponent(track[1]) };
  const ref = pathname.match(/^\/reference\/([^/]+)\/?$/);
  if (ref) return { kind: "reference", id: decodeURIComponent(ref[1]) };
  return { kind: "home" };
}

export function routePath(route: Route): string {
  if (route.kind === "track") return `/track/${encodeURIComponent(route.id)}`;
  if (route.kind === "reference") return `/reference/${encodeURIComponent(route.id)}`;
  return "/";
}

interface RouteHandlerOpts {
  /** True only for the very first reconcile (initial load / deep-link). */
  initial: boolean;
}

export function useAppRouter(
  onRoute: (route: Route, opts: RouteHandlerOpts) => void,
) {
  const onRouteRef = useRef(onRoute);
  onRouteRef.current = onRoute;
  // Guards the one-time initial reconcile + deep-link seeding so React 18
  // StrictMode's double-invoked mount effect can't run them twice.
  const initializedRef = useRef(false);

  useEffect(() => {
    const handlePopState = () => {
      onRouteRef.current(parseRoute(window.location.pathname), { initial: false });
    };
    window.addEventListener("popstate", handlePopState);

    if (!initializedRef.current) {
      initializedRef.current = true;
      const route = parseRoute(window.location.pathname);
      // Deep-link straight to a detail page: seed a HOME entry beneath it so a
      // single Back press returns to HOME rather than unloading the app.
      if (route.kind !== "home") {
        window.history.replaceState({ wavRoute: { kind: "home" } }, "", "/");
        window.history.pushState({ wavRoute: route }, "", routePath(route));
      } else {
        window.history.replaceState({ wavRoute: route }, "", routePath(route));
      }
      onRouteRef.current(route, { initial: true });
    }

    return () => window.removeEventListener("popstate", handlePopState);
  }, []);

  // Forward navigation: push a real path (no-op if we're already there). Does
  // NOT fire popstate, so the caller loads the target itself.
  const push = useCallback((route: Route) => {
    const path = routePath(route);
    if (window.location.pathname !== path) {
      window.history.pushState({ wavRoute: route }, "", path);
    }
  }, []);

  // Swap the current entry's path in place (e.g. stamp a fresh upload's
  // `/track/:id` once its saved id is known) without adding a Back step.
  const replace = useCallback((route: Route) => {
    window.history.replaceState({ wavRoute: route }, "", routePath(route));
  }, []);

  // In-app "← Back": let the browser pop the entry we pushed, which fires
  // popstate → reconcile. Works for deep-links too (we seeded HOME beneath).
  const goBack = useCallback(() => {
    window.history.back();
  }, []);

  return { push, replace, goBack };
}
