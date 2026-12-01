import { ImageResponse } from 'next/og';

export const alt = 'TF-IDF & Cosine Similarity Calculator with a four-document similarity heatmap';
export const size = { width: 1200, height: 630 };
export const contentType = 'image/png';

const similarities = [[1, 0.72, 0.08, 0], [0.72, 1, 0.12, 0], [0.08, 0.12, 1, 0.56], [0, 0, 0.56, 1]];

export default function TfidfOpenGraphImage() {
  return new ImageResponse(
    <div style={{ width: '100%', height: '100%', display: 'flex', background: '#faf8f1', color: '#1c1a16', padding: 66, border: '18px solid #1d3f72', gap: 58, alignItems: 'center' }}>
      <div style={{ display: 'flex', flexDirection: 'column', flex: 1, gap: 20 }}>
        <div style={{ display: 'flex', color: '#1d3f72', fontSize: 24, fontWeight: 700 }}>FREE · TEXT SEARCH · IN-BROWSER</div>
        <div style={{ display: 'flex', fontSize: 66, lineHeight: 1.02, fontWeight: 760, letterSpacing: '-0.04em' }}>TF-IDF &amp; Cosine Similarity Calculator</div>
        <div style={{ display: 'flex', fontSize: 27, color: '#5d574c' }}>Term weights · Document similarity · Query ranking</div>
      </div>
      <div style={{ display: 'flex', flexDirection: 'column', gap: 8, padding: 18, border: '2px solid #1c1a16', background: '#fffdf8' }}>
        {similarities.map((row, i) => (
          <div key={i} style={{ display: 'flex', gap: 8 }}>
            {row.map((value, j) => (
              <div key={j} style={{ width: 73, height: 73, display: 'flex', alignItems: 'center', justifyContent: 'center', background: value === 1 ? '#1d3f72' : value > 0.5 ? '#7195ba' : value > 0 ? '#dfe6ee' : '#f2f2ef', color: value === 1 ? '#fff' : '#1c1a16', fontSize: 25, fontWeight: 700 }}>{value.toFixed(2)}</div>
            ))}
          </div>
        ))}
      </div>
    </div>,
    size,
  );
}
