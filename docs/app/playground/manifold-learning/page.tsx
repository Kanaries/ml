import type { Metadata } from 'next';
import Link from 'next/link';
import { AlgorithmDemo } from '@/components/demo/AlgorithmDemo';
import { ToolPageLayout, type ToolFaq } from '@/components/tools/ToolPageLayout';
import { PLAYGROUND_OG_IMAGE, SITE_URL } from '@/lib/seo';

const pathname = '/playground/manifold-learning';
const title = 'Manifold Learning Visualization: Swiss Roll, Isomap, t-SNE';
const description = 'Compare PCA, MDS, Isomap, LLE, spectral embedding and t-SNE on a 3D Swiss roll in your browser, and score which neighborhoods and distances each map keeps.';

export const metadata: Metadata = {
  title: { absolute: title },
  description,
  alternates: { canonical: `${SITE_URL}${pathname}` },
  openGraph: { type: 'website', siteName: '@kanaries/ml', title, description, url: `${SITE_URL}${pathname}`, images: [PLAYGROUND_OG_IMAGE] },
  twitter: { card: 'summary_large_image', title, description, images: [PLAYGROUND_OG_IMAGE.url] },
};

const faq: ToolFaq[] = [
  { question: 'What is manifold learning in simple terms?', answer: 'It is a family of methods for data that has many columns but only a few ways to vary. The samples lie near a curved surface inside the larger space. The methods look for coordinates on that surface, so that the data can be drawn or processed in two or three dimensions.' },
  { question: 'Why is the Swiss roll used to test these methods?', answer: 'Its answer is known. The roll is a flat sheet that has been rolled up, so a map can be compared with the sheet. It is also hard for a clear reason: two samples on neighboring layers are close in space but far apart along the sheet.' },
  { question: 'Can I read distances between clusters in a t-SNE plot?', answer: 'Not reliably. The t-SNE objective is about which samples are close to each other. The gaps between clusters and the widths of clusters depend on the perplexity and the random start. Use the original data to measure how far apart two clusters are.' },
  { question: 'Is Isomap better than t-SNE?', answer: 'They answer different questions. Isomap tries to keep the distance along the surface between every pair of samples, and it needs a neighbor graph without shortcuts. t-SNE tries to keep close samples close and is mostly used to look for groups. In this demo Isomap keeps the distances of the roll at 4 to 6 neighbors and loses them at 7.' },
  { question: 'Can I place new samples on an existing map?', answer: 'In @kanaries/ml, PCA, Isomap and LocallyLinearEmbedding have a transform method for new samples. MDS, SpectralEmbedding and TSNE only return the map of the samples they were fitted on, so a new sample needs a new fit.' },
];

// Run with @kanaries/ml 1.2.0; the comments are its output.
const code = `import { Decomposition, Manifold } from '@kanaries/ml';

const X = [];
for (let turn = 0; turn < 30; turn++) {
  for (let row = 0; row < 5; row++) {
    const angle = 5 + turn * 0.3;
    X.push([angle * Math.cos(angle), 2 * row, angle * Math.sin(angle)]);
  }
}
// Samples 0 and 145 are the two ends of the roll. Along the sheet they are 81.8 apart.
const ends = map => Math.hypot(map[0][0] - map[145][0], map[0][1] - map[145][1]).toFixed(1);

const pca = new Decomposition.PCA({ nComponents: 2 });
console.log(ends(pca.fitTransform(X))); // 17.8

for (const nNeighbors of [6, 7]) {
  const isomap = new Manifold.Isomap({ nNeighbors, nComponents: 2 });
  console.log(nNeighbors, ends(isomap.fitTransform(X))); // 6 82.3, then 7 20.1
}`;

export default function ManifoldLearningPage() {
  return (
    <ToolPageLayout
      name="Manifold learning visualization"
      description="Flatten a Swiss roll, an S-curve, linked rings or separate groups with six methods. Put two maps next to each other, change the neighborhood size, and read how much of the data each map keeps."
      pathname={pathname}
      sectionName="Playground"
      sectionPath="/playground"
      eyebrow="Dimensionality reduction in JavaScript"
      activityLabel="Live embeddings"
      featureList={['Four 3D datasets that you can turn', 'Two maps next to each other from six methods', 'Neighbor graph with the edges that jump between layers', 'Neighborhood and distance scores for every method']}
      compact
      tool={<AlgorithmDemo id="manifold-learning-comparison" />}
      faq={faq}
      related={[
        { href: '/docs/apis/manifold/isomap', title: 'Isomap JavaScript API', description: 'Options and methods, with a demo of the neighbor graph under noise.' },
        { href: '/docs/apis/manifold/tsne', title: 't-SNE JavaScript API', description: 'Watch a t-SNE map form step by step and compare group sizes with the data.' },
        { href: '/docs/apis/manifold/lle', title: 'Locally Linear Embedding API', description: 'Follow one sample and its neighbors, and change the regularization.' },
        { href: '/playground/pca', title: 'PCA visualization', description: 'See principal directions and the variance they explain.' },
      ]}
    >
      <h2>What a manifold is</h2>
      <p>Draw a grid on a sheet of paper and roll the sheet up. Every point now has three coordinates, but two numbers still say where it is: how far along the sheet, and how far up. The rolled sheet is a two-dimensional manifold in three-dimensional space. Seen from close by it looks flat. Seen as a whole it is curved.</p>
      <p>Measured data can have the same form. Photos of one object from many angles contain thousands of pixel values, but only the angle changes. Manifold learning tries to recover such hidden coordinates from the samples alone. The Swiss roll is the usual test, because the right answer, the flat sheet, is known.</p>

      <h2>What each method tries to keep</h2>
      <ul>
        <li><strong>PCA</strong> projects the samples onto the two directions with the most variance. It can turn the roll, but it cannot unroll it.</li>
        <li><strong>Classical MDS</strong> keeps straight-line distances between all pairs. With this kind of distance it gives the PCA map, and the demo shows equal scores for both.</li>
        <li><strong>Isomap</strong> joins each sample to its nearest neighbors, measures the shortest paths through that graph, and passes those distances to MDS.</li>
        <li><strong>LLE</strong> writes each sample as a weighted mix of its neighbors and looks for a map where the same weights still work.</li>
        <li><strong>Spectral embedding</strong> uses the same kind of graph and places connected samples close together.</li>
        <li><strong>t-SNE</strong> turns distances into neighbor probabilities and moves the points on the map until their probabilities are similar.</li>
      </ul>

      <h2>What the Swiss roll shows</h2>
      <p>The first view has 140 samples. PCA looks at the roll from its open end. The spiral stays, and the height of the sheet is gone. The table compares map distances with distances along the sheet: their correlation is 0.26 for PCA. Isomap with 5 neighbors reaches 1.00, rounded, and its map is close to the flat sheet.</p>
      <p>LLE and spectral embedding find the order from one end to the other, but they squeeze the sheet into a thin curve. Their distance score is about 0.85, and fewer than half of the five nearest neighbors stay the same. A method can recover the main coordinate and still lose the second one.</p>

      <h2>How to choose the number of neighbors</h2>
      <p>Move Neighbors from 6 to 7. Of 545 edges in the graph, three now cross the gap between two layers. The shortest paths use them, and the distance score of Isomap falls from 1.00 to 0.55. A handful of wrong edges is enough, because so many paths run through them.</p>
      <p>With too few neighbors the graph breaks into pieces, and no path connects them. So the useful range lies between a graph in one piece and the first shortcut. Its size depends on how densely the surface is sampled compared with the gap between layers. The S-curve has wider gaps, and its first two shortcuts appear only at 20 neighbors.</p>
      <p>On real data nobody marks the shortcuts for you. Start with a small value that keeps the graph connected, increase it, and compare the maps. A sudden change of shape between two neighboring values is a warning. More samples or less noise widen the safe range.</p>

      <h2>How to read a t-SNE visualization</h2>
      <p>Choose t-SNE for one of the maps. At perplexity 10 it keeps 86% of the five nearest neighbors of the roll, about as many as Isomap. The distance score is 0.75. At perplexity 30 it still keeps 75% of the neighbors, but the map is curled like the roll and the distance score drops to 0.29.</p>
      <p>The four groups show the usual trap. In 3D, group 3 is 2.8 times as wide as group 1, and group 4 is 4.3 times as far from group 1 as group 2 is. In the map at perplexity 10, groups 1 and 3 have about the same width, and group 4 is closer to group 1 than group 2 is. These habits help:</p>
      <ul>
        <li>Read which samples are neighbors. Do not read the size of a cluster, the space between clusters, or the axes.</li>
        <li>Make maps with several perplexities and seeds. We fitted the roll with six seeds at perplexity 5. Trustworthiness stayed between 0.991 and 0.993, while the distance score went from 0.37 to 0.88.</li>
        <li>Check every pattern in the original columns. A cluster on the map is a question to ask of the data.</li>
      </ul>
      <p>t-SNE can also get distances right. On the S-curve at perplexity 30 its distance score is 1.00. The map alone does not tell you which case you have.</p>

      <h2>When PCA is enough</h2>
      <p>Try PCA first. It is fast, has no neighborhood setting, gives the same result each time, and its axes are weighted sums of your columns. On the four groups its distance score is 1.00, better than every graph method here. If your question is about large differences between groups, that may be all you need.</p>
      <p>The share of explained variance does not tell you whether the data is curved. The two PCA axes hold about 90% of the variance of the roll, and the roll is still rolled up. A comparison with an Isomap map says more. One score alone can mislead as well: a trustworthiness of 0.958 for PCA looks high until you see 0.998 for Isomap. PCA is also a common first step to remove noise from wide tables before t-SNE.</p>

      <h2>Limits</h2>
      <p>All of these methods start from distances or variances in the input, so put the columns on comparable scales first. The graph methods assume one connected surface. The groups break that rule, and so do the linked rings up to 13 neighbors: Isomap has to add bridges between the pieces, and spectral embedding collapses each piece of the groups to one spot. Apart from PCA, the fits in this library work with full tables of pairs, so time and memory grow quickly. About 300 samples are comfortable in a browser. With 800, Isomap and spectral embedding already take many seconds.</p>
      <p>Trustworthiness needs only the input and the map, so you can compute it for your own data. scikit-learn has a function for it, and this library does not yet. The distance score needs the true sheet, which real data does not come with.</p>

      <h2>Manifold learning in JavaScript and scikit-learn</h2>
      <p>This example builds a small roll and measures the distance between its two ends on each map.</p>
      <pre style={{ overflowX: 'auto' }}><code style={{ display: 'block', width: 'max-content', minWidth: '100%', padding: '0.9rem 1rem' }}>{code}</code></pre>
      <p>The class names match scikit-learn, and options are written in camel case, such as <code>nNeighbors</code> for <code>n_neighbors</code>. Three differences matter. <code>MDS</code> here is the classical version, which scikit-learn calls <code>ClassicalMDS</code>. <code>TSNE</code> starts from random positions, while scikit-learn starts from PCA, and it defaults to 250 iterations instead of 1000. The demo uses 400 iterations and a learning rate of 50. The third is the solver of <code>LocallyLinearEmbedding</code>. In version 1.2.0, with the default <code>reg</code> of 0.001, it can stop before the map has settled. The demo uses 0.01. There the shape of the map matches scikit-learn on the roll and the S-curve, but the map can be rotated or mirrored.</p>
      <p>Each method has its own page with options and a demo, starting from the <Link href="/docs/apis/manifold">manifold module overview</Link>. For a curved alternative to PCA that needs no graph, see <Link href="/docs/apis/decomposition/kernelPCA">kernel PCA</Link>.</p>
    </ToolPageLayout>
  );
}
