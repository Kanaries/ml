import type { Metadata } from 'next';
import Link from 'next/link';
import { AlgorithmDemo } from '@/components/demo/AlgorithmDemo';
import { ToolPageLayout, type ToolFaq } from '@/components/tools/ToolPageLayout';
import { PLAYGROUND_OG_IMAGE, SITE_URL } from '@/lib/seo';

const pathname = '/playground/dbscan';
const title = 'DBSCAN Visualization: Step Through Density Clustering';
const description = 'Replay DBSCAN one point at a time. Change eps and minSamples, see core, border and noise points, and compare the clusters with K-Means and HDBSCAN.';

export const metadata: Metadata = {
  title: { absolute: title },
  description,
  alternates: { canonical: `${SITE_URL}${pathname}` },
  openGraph: { type: 'website', siteName: '@kanaries/ml', title, description, url: `${SITE_URL}${pathname}`, images: [PLAYGROUND_OG_IMAGE] },
  twitter: { card: 'summary_large_image', title, description, images: [PLAYGROUND_OG_IMAGE.url] },
};

const faq: ToolFaq[] = [
  { question: 'What is the difference between a core point and a border point?', answer: 'A core point has at least minSamples points within the distance eps, counting itself. A border point has fewer, but lies within eps of a core point and takes the label of its cluster. Clusters grow only from core points.' },
  { question: 'How do I choose eps for DBSCAN?', answer: 'Fix minSamples first. Then find, for each point, the smallest radius that contains minSamples points, the point itself included, and sort these radii. Start with eps near the place where the sorted curve begins to rise steeply, and check the clusters for values around it.' },
  { question: 'Why does DBSCAN put everything into one cluster or call everything noise?', answer: 'If eps is too large, core points of separate groups reach each other and the groups merge. If eps is too small or minSamples too high, few or no points qualify as core points and the rest is noise. Features on very different scales can cause both, so scale them first.' },
  { question: 'Does the order of the rows change the result?', answer: 'It can change the cluster numbers, and it can change the cluster of a border point that lies within eps of core points from two clusters. The grouping of the core points and the set of noise points do not depend on the order.' },
  { question: 'Can DBSCAN label new points?', answer: 'There is no predict method, in this library or in scikit-learn, because a new point can turn others into core points and join clusters. Cluster all points again, or give a new point the label of its nearest core point if that lies within eps.' },
];

const code = `import { Clusters } from '@kanaries/ml';

const X = [
  [1, 1], [1.2, 1], [1, 1.2], [1.4, 1.2], [1.9, 1.2],
  [5, 5], [5.1, 5], [5, 5.2],
  [9, 1],
];
const model = new Clusters.DBScan({ eps: 0.6, minSamples: 3 });
const labels = model.fitPredict(X);
console.log(labels); // [0, 0, 0, 0, 0, 1, 1, 1, -1]`;

export default function DbscanPage() {
  return (
    <ToolPageLayout
      name="DBSCAN visualization"
      description={description}
      pathname={pathname}
      sectionName="Playground"
      sectionPath="/playground"
      eyebrow="Clustering in JavaScript"
      activityLabel="Live DBSCAN model"
      featureList={['Replay DBSCAN one neighborhood search at a time', 'Tell core, border and noise points apart', 'Choose eps with a k-distance plot', 'Compare DBSCAN, K-Means and HDBSCAN with the adjusted Rand index']}
      compact
      tool={<AlgorithmDemo id="dbscan" />}
      faq={faq}
      related={[
        { href: '/docs/apis/clusters/dbscan', title: 'DBSCAN JavaScript API', description: 'Constructor options, distance metrics and labels of the DBScan class.' },
        { href: '/docs/apis/clusters/hdbscan', title: 'HDBSCAN JavaScript API', description: 'Density clustering without eps, for groups of different density.' },
        { href: '/docs/apis/neighbors/nearestNeighbors', title: 'Nearest neighbors API', description: 'Neighbor distances for the k-distance plot of your own data.' },
        { href: '/playground/kmeans', title: 'K-Means visualization', description: 'Watch centers move and assignments change step by step.' },
      ]}
    >
      <h2>Clusters as crowded regions</h2>
      <p>Suppose you have the places where a delivery van stopped during a month. Stops at a depot pile up in one spot, stops along a busy street form a long band, and a few stops belong to nothing. You do not know how many places there are, and a street is not round. DBSCAN fits this problem because it defines a cluster as a region where points are crowded, whatever its outline, and it may leave a point without a cluster.</p>
      <p>Crowded needs a definition, and that is what the two parameters give. Draw a circle of radius <code>eps</code> around a point and count the points inside, the point itself included. If there are at least <code>minSamples</code>, it is a core point. Core points within <code>eps</code> of each other belong to the same cluster, so a cluster can follow a curve as a chain of overlapping circles. A border point has too few points in its circle, but a core point is among them. All other points are noise and get the label -1.</p>

      <h2>Watch one cluster grow</h2>
      <p>The demo opens with the finished result on two moons: 180 points in two arcs and 12 background points. A filled circle is a core point, a diamond is a border point and a cross is noise. Move the mouse over any point to see its circle and its count.</p>
      <p>Now press Play, or drag the slider for the neighborhood searches. The first search looks at the point at (1.40, -0.65). Its circle holds only 3 points, itself included, so it is marked as noise. The second search finds a core point and starts cluster 1. From there the cluster spreads: every point in the circle of a core point joins, and is searched in turn. When no point is left to search, the algorithm goes to the next unvisited point in the data.</p>
      <p>Drag the slider to search 92. This is where the other moon starts, and the first point changes from noise to border, because it lies in the circle of the new core point. A noise label is final only at the end. The library returns labels but no history, so the demo computes these steps itself and reports for how many points they end with the labels of <code>DBScan.fitPredict</code>.</p>

      <h2>Choose minSamples, then eps</h2>
      <p>Start with <code>minSamples</code>. Common starting values are the number of features plus one, or twice the number of features. Raise it when the data is noisy. A high value has a cost: keep <code>eps</code> at 0.44 and set <code>minSamples</code> to 12, and the moons fall apart into 6 clusters with 42 noise points. At 15 there is no core point left.</p>
      <p>For <code>eps</code>, use the k-distance plot. It asks how far each point must reach to find <code>minSamples</code> points and sorts the answers. Where the curve lies at or below the line for <code>eps</code>, the points are core points, 175 of 192 in the opening state. The curve stays flat for points inside the moons and rises steeply for the background. The bend between the two parts is a first guess, and the button below the plot sets it. It can mislead: with <code>minSamples</code> at 3 the button chooses 0.30, and the two moons become 6 clusters.</p>
      <p>So try values around the guess. With <code>minSamples</code> at 5, every slider position from 0.38 to 0.68 finds the two moons. At 0.30 they break into 9 clusters, and at 0.70 they merge into one. A wide range with the same answer is a better sign than one value that happens to look right.</p>

      <h2>Compare the result with K-Means</h2>
      <p>The table compares each set of labels with the groups used to generate the data. The adjusted Rand index is 1 for a perfect match and about 0 for random labels. A group point left as noise counts as a cluster of one, so missing points cost score. On the moons DBSCAN scores 1.00 and K-Means 0.22, although K-Means is told that there are two clusters. Choose KMeans under Labels from to see why: it gives every point to the nearer of two centers, which cuts both arcs. On the rings K-Means scores 0.00, since both rings have the same center.</p>
      <p>The three round groups turn this around. K-Means scores 1.00 there, while DBSCAN with the opening settings scores 0.93, because it leaves some outer members of the groups as noise. At an <code>eps</code> of 0.70 it reaches 1.00 too. If your groups are compact and you know how many to expect, K-Means is a sound choice. These scores need known groups. On real data you have to judge clusters by whether they are stable and useful.</p>

      <h2>When DBSCAN fails</h2>
      <p>One <code>eps</code> has to suit all clusters. Select Uneven density, which has two dense groups and a sparse one. At 0.44 the dense pair has already merged, while 17 of the 70 points of the sparse group are still noise. At 0.42 the pair separates, but the same number is left out, and smaller radii lose more. The best combination of the two sliders scores 0.88 on this data. HDBSCAN examines a range of distances instead of one radius. It finds the three groups and scores at least 0.97 at every <code>minSamples</code> setting of the slider.</p>
      <p>Bridges are another weakness. Return to the moons, reset the sliders to 0.44 and 5, and enter three points with first feature 1.5 and second feature -0.8, -1 and -1.2. They fill the gap between the arcs, and two clusters become one. HDBSCAN suffers as well: its score drops from 1.00 to about 0.3. A higher <code>minSamples</code> gives such a thin bridge less weight: at 6, both methods separate the moons again and score 0.97 or more.</p>
      <p>Distances also carry the units of the features. If one column is in meters and another in years, a circle means little, so scale the columns first, for example with a <Link href="/docs/apis/utils/preprocessing">StandardScaler</Link>. With many features, distances between points become similar and a useful <code>eps</code> gets hard to find.</p>

      <h2>Use DBSCAN in JavaScript</h2>
      <p>The call below groups nine points. The fifth has only one other point within reach, so it is a border point, and the last one is noise.</p>
      <pre style={{ overflowX: 'auto' }}><code style={{ display: 'block', width: 'max-content', minWidth: '100%', padding: '0.9rem 1rem' }}>{code}</code></pre>
      <p>In scikit-learn the same model is <code>DBSCAN(eps=0.6, min_samples=3)</code> with <code>fit_predict</code>. Both libraries count the point itself, start with an <code>eps</code> of 0.5 and a minimum of 5, and mark noise with -1. In version 1.2 the option for the metric is called <code>distanceType</code>. <code>Clusters.DBSCAN</code> is another name for the same class. There is no counterpart to <code>core_sample_indices_</code> or to sample weights. You can find the core points with a radius search from the <Link href="/docs/apis/neighbors/nearestNeighbors">nearest neighbors API</Link>.</p>
      <p>Each search compares a point with all others, so twice as many points need four times as many distances. For thousands of points, run the model in a Web Worker, as this page does. The <Link href="/docs/apis/clusters/dbscan">DBSCAN API guide</Link> lists the options, and the <Link href="/docs/apis/clusters/hdbscan">HDBSCAN guide</Link> covers data of mixed density.</p>
    </ToolPageLayout>
  );
}
