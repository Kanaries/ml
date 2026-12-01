import { ImageResponse } from 'next/og';

export const alt = 'K-Means CSV Clustering & Elbow Calculator';
export const size = { width: 1200, height: 630 };
export const contentType = 'image/png';

export default function KMeansOpenGraphImage() {
  return new ImageResponse(
    <div style={{ width: '100%', height: '100%', display: 'flex', background: '#faf8f1', color: '#1c1a16', padding: 66, border: '18px solid #1d3f72', gap: 52, alignItems: 'center' }}>
      <div style={{ display: 'flex', flexDirection: 'column', flex: 1, gap: 20 }}>
        <div style={{ display: 'flex', color: '#1d3f72', fontSize: 24, fontWeight: 700 }}>FREE · K-MEANS · CSV IN-BROWSER</div>
        <div style={{ display: 'flex', fontSize: 62, lineHeight: 1.03, fontWeight: 760, letterSpacing: '-0.04em' }}>K-Means Clustering &amp; Elbow Calculator</div>
        <div style={{ display: 'flex', fontSize: 27, color: '#5d574c' }}>CSV · Cluster profiles · Silhouette scores</div>
      </div>
      <div style={{ display: 'flex', width: 320, height: 320, border: '2px solid #1c1a16', background: '#fffdf8', padding: 24, alignItems: 'center', justifyContent: 'center' }}>
        <svg width="268" height="268" viewBox="0 0 268 268">
          <line x1="20" y1="244" x2="248" y2="244" stroke="#9b9387" strokeWidth="3" />
          <line x1="20" y1="20" x2="20" y2="244" stroke="#9b9387" strokeWidth="3" />
          {[
            { x: 68, y: 174, color: '#1d3f72' },
            { x: 147, y: 73, color: '#28836a' },
            { x: 206, y: 165, color: '#bd521e' },
          ].map(({ x, y, color }) => (
            <g key={x}>
              {[[-18, 3], [-9, -14], [7, -19], [20, -3], [12, 16], [-12, 17]].map(([dx, dy]) => (
                <circle key={dx} cx={x + dx} cy={y + dy} r="6" fill={color} />
              ))}
              <path d={`M${x - 7} ${y}h14M${x} ${y - 7}v14`} stroke="#1c1a16" strokeWidth="3" />
            </g>
          ))}
        </svg>
      </div>
    </div>,
    size,
  );
}
