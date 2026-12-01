export const AHREFS_ANALYTICS_KEY =
  process.env.NEXT_PUBLIC_AHREFS_ANALYTICS_KEY ?? 'wKLTl9FWANH6WPU/gE0/Ww';

export type AnalyticsEventName =
  | 'tool_compute'
  | 'tool_export'
  | 'code_copy'
  | 'tool_share'
  | 'cta_click';

export type AnalyticsProps = Record<string, string | number | boolean>;

declare global {
  interface Window {
    AhrefsAnalytics?: {
      sendEvent?: (eventName: string, options?: { props?: AnalyticsProps }) => void;
    };
  }
}

export function trackEvent(eventName: AnalyticsEventName, props?: AnalyticsProps): void {
  if (typeof window === 'undefined') return;
  const sanitized: AnalyticsProps = {};
  if (props) {
    for (const [key, value] of Object.entries(props)) {
      if (typeof value === 'string' || typeof value === 'number' || typeof value === 'boolean') {
        sanitized[key] = typeof value === 'string' ? value.slice(0, 120) : value;
      }
    }
  }
  if (!sanitized.path && typeof window.location?.pathname === 'string') {
    sanitized.path = window.location.pathname;
  }
  try {
    window.AhrefsAnalytics?.sendEvent?.(eventName, { props: sanitized });
  } catch {
    // Analytics should never interrupt interactive tool execution.
  }
  try {
    window.dispatchEvent(
      new CustomEvent('ml-analytics-event', { detail: { event: eventName, props: sanitized } }),
    );
  } catch {
    // Ignore CustomEvent dispatch failures in restricted environments.
  }
}
