import { ImageResponse } from 'next/og';

export const alt = 'Cross-validation split visualizer with five rotating test folds';
export const size = { width: 1200, height: 630 };
export const contentType = 'image/png';

export default function CrossValidationOpenGraphImage() {
  return new ImageResponse(
    <div style={{ width: '100%', height: '100%', display: 'flex', background: '#faf8f1', color: '#1c1a16', padding: 66, border: '18px solid #1d3f72', gap: 52, alignItems: 'center' }}>
      <div style={{ display: 'flex', flexDirection: 'column', flex: 1, gap: 20 }}>
        <div style={{ display: 'flex', color: '#1d3f72', fontSize: 24, fontWeight: 700 }}>FREE · MODEL SELECTION · IN-BROWSER</div>
        <div style={{ display: 'flex', fontSize: 64, lineHeight: 1.03, fontWeight: 760, letterSpacing: '-0.04em' }}>Cross-Validation Split Visualizer</div>
        <div style={{ display: 'flex', fontSize: 27, color: '#5d574c' }}>Class balance · Entity overlap · Time ordering</div>
      </div>
      <div style={{ display: 'flex', width: 320, height: 320, border: '2px solid #1c1a16', background: '#fffdf8', padding: 24, alignItems: 'center', justifyContent: 'center' }}>
        <svg width="268" height="268" viewBox="0 0 268 268">
          {Array.from({ length: 5 }, (_, fold) => Array.from({ length: 15 }, (_, col) =>
            <rect key={fold * 15 + col} x={7 + col * 17} y={38 + fold * 40} width="15" height="28"
              fill={Math.floor(col / 3) === fold ? '#1d3f72' : '#adc2d6'} />))}
        </svg>
      </div>
    </div>, size,
  );
}
