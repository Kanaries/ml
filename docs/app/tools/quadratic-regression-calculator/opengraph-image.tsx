import { ImageResponse } from 'next/og';

export const alt = 'Quadratic Regression Calculator — Equation, Vertex & R²';
export const size = { width: 1200, height: 630 };
export const contentType = 'image/png';

export default function QuadraticRegressionOpenGraphImage() {
  return new ImageResponse(
    <div style={{ width: '100%', height: '100%', display: 'flex', background: '#faf8f1', color: '#1c1a16', padding: 66, border: '18px solid #1d3f72', gap: 52, alignItems: 'center' }}>
      <div style={{ display: 'flex', flexDirection: 'column', flex: 1, gap: 20 }}>
        <div style={{ display: 'flex', color: '#1d3f72', fontSize: 24, fontWeight: 700 }}>FREE · DEGREE 2 PARABOLA · CSV IN-BROWSER</div>
        <div style={{ display: 'flex', fontSize: 60, lineHeight: 1.03, fontWeight: 760, letterSpacing: '-0.04em' }}>Quadratic Regression Calculator</div>
        <div style={{ display: 'flex', fontSize: 27, color: '#5d574c' }}>y = ax² + bx + c · Vertex · R² · Holdout RMSE · Residuals</div>
      </div>
      <div style={{ display: 'flex', width: 320, height: 320, border: '2px solid #1c1a16', background: '#fffdf8', padding: 24, alignItems: 'center', justifyContent: 'center' }}>
        <svg width="268" height="268" viewBox="0 0 268 268">
          <line x1="20" y1="244" x2="248" y2="244" stroke="#9b9387" strokeWidth="3" />
          <line x1="20" y1="20" x2="20" y2="244" stroke="#9b9387" strokeWidth="3" />
          <path d="M 28 228 Q 134 240 240 36" fill="none" stroke="#1d3f72" strokeWidth="6" />
          <circle cx="44" cy="222" r="7" fill="#1d3f72" />
          <circle cx="92" cy="204" r="7" fill="#1d3f72" />
          <circle cx="140" cy="168" r="7" fill="#1d3f72" />
          <circle cx="188" cy="116" r="7" fill="#1d3f72" />
          <circle cx="232" cy="48" r="7" fill="#1d3f72" />
        </svg>
      </div>
    </div>,
    size,
  );
}
