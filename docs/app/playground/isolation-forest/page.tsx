import type { Metadata } from 'next';
import Link from 'next/link';
import { AlgorithmDemo } from '@/components/demo/AlgorithmDemo';
import { ToolPageLayout, type ToolFaq } from '@/components/tools/ToolPageLayout';
import { PLAYGROUND_OG_IMAGE, SITE_URL } from '@/lib/seo';

const pathname = '/playground/isolation-forest';
const title = 'Isolation Forest Visualization: Random Cuts and Scores';
const description = 'Step through the random cuts that isolate an outlier or a typical point, then see how tree count and contamination change an isolation forest in your browser.';

export const metadata: Metadata = {
  title: { absolute: title },
  description,
  alternates: { canonical: `${SITE_URL}${pathname}` },
  openGraph: { type: 'website', siteName: '@kanaries/ml', title, description, url: `${SITE_URL}${pathname}`, images: [PLAYGROUND_OG_IMAGE] },
  twitter: { card: 'summary_large_image', title, description, images: [PLAYGROUND_OG_IMAGE.url] },
};

const code = `import { Ensemble } from '@kanaries/ml';

// 200 ordinary readings of temperature and load, then an unusual one
const rows = Array.from({ length: 200 }, (_, i) => [20 + (i % 10) * 0.3, 50 + (i % 7) * 0.8]);
rows.push([31, 40]);

const forest = new Ensemble.IsolationForest({ tree_num: 200, contamination: 0.01, random_state: 7 });
forest.fit(rows);

forest.anomalyScore([31, 40]);                // 0.91
forest.anomalyScore([21.2, 52.4]);            // 0.44
forest.predict([[31, 40], [21.2, 52.4]]);     // [1, 0] in version 1.2: 1 is an outlier`;

const faq: ToolFaq[] = [
  { question: 'How does an isolation forest detect anomalies?', answer: 'It splits the data at random, one feature at a time, until observations are separated from each other. A point far from the others is usually alone after a few splits. The forest averages the number of splits over many trees and turns a short average into a high anomaly score.' },
  { question: 'What does an anomaly score of 0.5 mean?', answer: 'It means that the point needed the average number of splits expected for a random search tree of the same size. Scores well above 0.5 mark points that were easier to isolate, and scores below it mark points that were harder to isolate. The score is not a probability.' },
  { question: 'How many trees does an isolation forest need?', answer: 'Enough that the scores stop depending on the random seed. The default of 100 trees is a common starting point. Fit the forest with several seeds and compare the ranking near your threshold. If it changes from seed to seed, add trees.' },
  { question: 'Does an isolation forest need feature scaling?', answer: 'Multiplying a feature by a positive constant or adding a constant does not change how points are separated, because each split is drawn between the minimum and the maximum of that feature. A nonlinear change such as a logarithm does change them, since it moves the gaps between the values.' },
  { question: 'What is the difference between an isolation forest and a random forest?', answer: 'A random forest learns from labels and searches for splits that predict them. An isolation forest has no labels and draws its splits at random. It uses the depth at which a point is separated, not a prediction stored in the leaf.' },
];

export default function IsolationForestPage() {
  return (
    <ToolPageLayout
      name="Isolation forest visualization"
      description="Pick a point and watch random cuts separate it from the rest of the data. Compare the number of cuts for an outlier and a typical point, then see how the forest turns that number into a score."
      pathname={pathname}
      sectionName="Playground"
      sectionPath="/playground"
      eyebrow="Anomaly detection in JavaScript"
      activityLabel="Live isolation forest"
      featureList={['Step through the random cuts of a tree', 'Compare the path of an outlier and a typical point', 'Map the anomaly score of every position', 'Compare score stability from 1 to 200 trees']}
      compact
      tool={<AlgorithmDemo id="isolation-forest-paths" />}
      faq={faq}
      related={[
        { href: '/docs/apis/ensemble/iforest', title: 'Isolation Forest JavaScript API', description: 'Constructor options, methods, and label conventions of Ensemble.IsolationForest.' },
        { href: '/docs/guides/isolation-forest', title: 'Isolation Forest guide', description: 'Prepare features, choose a threshold, and evaluate the alerts of a detector.' },
        { href: '/docs/apis/neighbors/localOutlierFactor', title: 'Local Outlier Factor', description: 'Compare each point with the density around its neighbors, with a live demo.' },
        { href: '/playground/random-forest', title: 'Random Forest visualization', description: 'See how trees that learn from labels combine their votes.' },
      ]}
    >
      <h2>Finding outliers without describing what is normal</h2>
      <p>Suppose you collect two readings from every machine in a plant and want to know which machines deserve a look. Nobody has labeled the faulty ones. Many detectors begin with a model of normal behavior, such as an average with a spread or a density, and report whatever fits it badly. An isolation forest skips that model. It asks how much work it takes to separate one observation from all the others.</p>
      <p>To separate a point, draw a random cut and keep only the side that contains it. Repeat until the point is alone. If the point sits in empty space, a random cut is likely to fall in the gap between it and the crowd. If it sits inside the crowd, almost every cut leaves many neighbors on its side. The number of cuts therefore measures how unusual the position is.</p>

      <h2>Watch two points in the same random tree</h2>
      <p>The demo opens with 100 observations, five of them planted far from a cluster and named A to E. The two upper plots show the same tree from two points of view. Outlier A is alone after 3 cuts. The typical inlier, which is the ordinary observation with the median score, needs at least three times as many. Press <em>Play the cuts</em> to see both boxes shrink. The first two cuts are the same line in both plots, and the second one puts the two points on different sides.</p>
      <p>Now press <em>New random tree</em>. In the next tree Outlier A needs 8 cuts, because the first ones left several other observations on its side. One tree is weak evidence. The table below the plots averages 300 such trees, and there the difference is clear: about 3.1 cuts for Outlier A and close to 11 for the typical inlier. Click any other observation, or choose it from the list, to make the same comparison. Points at the rim of the cluster fall between the two.</p>

      <h2>From path length to anomaly score</h2>
      <p>The average path length depends on how many observations a tree received, so the algorithm divides it by a reference: the average depth of an unsuccessful search in a random binary search tree of the same size. For 100 observations the reference is about 8.4. The score is 2 raised to the power of minus that ratio. A path equal to the reference gives 0.5, and shorter paths move the score toward 1.</p>
      <p>The library also stops its trees early. With 100 observations it ends a branch after 7 cuts and adds the expected remaining depth for the observations that are still together. This saves time where precision is not needed, since a point that is easy to isolate is usually alone before the limit. The table shows that these path lengths stay close to the full counts of the illustrated trees.</p>
      <p>The score map applies the same calculation to every position in the plane. Beyond the edge of the data its bands run straight along the axes, because every cut is parallel to one of them. The map also shows a limit: no cut can fall beyond the outermost observations, so the score stops changing there. A reading slightly outside the data and a reading a hundred times farther out in the same direction can receive the same score.</p>

      <h2>Choose the number of trees and the contamination</h2>
      <p>More trees do not make the forest more complex. They make the average more reliable. The last chart fits eight forests for each tree count, changing only the seed. With a single tree, the score of Outlier A ranges from about 0.7 to 0.9. With 200 trees every forest puts it between 0.76 and 0.78. The default of 100 is a reasonable start. Raise it if observations near your threshold change sides when you change the seed.</p>
      <p>Contamination is the share of the training data that you want to call outliers. Move its slider and watch what stays still. The colors, the scores and the path lengths do not change, only the boundary line, the labels and the two counts do. At 5% the forest flags the five planted points. At 20% it flags 20 observations, so 15 ordinary ones join them. The model cannot discover the right share for you. Base it on how many cases you can review or on examples you have already checked.</p>
      <p>If you leave the setting at <code>auto</code>, every score above 0.5 becomes an outlier. On this small cluster that rule would flag 19 of 100 observations, so look at the scores before you rely on it.</p>

      <h2>When an isolation forest misses outliers</h2>
      <p>Select the ring dataset. Points A, B and C lie in its empty center, which looks unusual to us. At 5% contamination the forest finds D and E outside the ring and misses all three. Each of their coordinates also occurs on the ring, so cuts parallel to the axes need several steps to clear away the points around them. <Link href="/docs/apis/neighbors/localOutlierFactor">Local Outlier Factor</Link> compares each point with the density near its neighbors. With 10 neighbors and the same contamination, it flags all five planted points in this dataset.</p>
      <p>The two diagonal clusters show a milder form of the problem. A and B sit in the empty corners, but each of their coordinates is common in one of the clusters. They score between 0.65 and 0.67, while E, outside both ranges, scores about 0.76.</p>
      <p>Outliers that form their own group hide each other. We replaced the five planted points with a tight clump and averaged the scores of its members over eight forests. A clump of 3 scored about 0.7. A clump of 30 scored about 0.52, below many ordinary points. A smaller subsample per tree can help, because fewer members of the clump end up in the same tree: with 32 rows per tree, a clump of 10 rose from 0.60 to 0.66.</p>
      <p>Irrelevant features do harm as well, since each cut picks its feature at random. We added columns of uniform noise to the cluster data and averaged ten forests of 200 trees. At 5% contamination they found between three and four of the five planted outliers with 8 noise columns, and only about one with 48. Remove columns that carry no information about the anomalies you care about.</p>

      <h2>Use it in JavaScript</h2>
      <p>The same estimator runs in the browser and in Node.js:</p>
      <pre style={{ overflowX: 'auto' }}><code style={{ display: 'block', width: 'max-content', minWidth: '100%', padding: '0.9rem 1rem' }}>{code}</code></pre>
      <p>If you know scikit-learn, <code>tree_num</code> corresponds to <code>n_estimators</code> and <code>subsampling_size</code> to <code>max_samples</code>. Both limit the default subsample to 256 rows. The scores follow the same formula: <code>anomalyScore</code> takes one row and returns the value that scikit-learn negates in <code>score_samples</code>. Labels need care. In version 1.2 <code>predict</code> returns 1 for an outlier and 0 for an inlier, while scikit-learn returns -1 and 1. The two libraries use different random number generators, so equal seeds give similar scores, not identical ones.</p>
      <p>The <Link href="/docs/apis/ensemble/iforest">Isolation Forest API reference</Link> lists all options, and the <Link href="/docs/guides/isolation-forest">anomaly detection guide</Link> covers evaluation and monitoring in more depth.</p>
    </ToolPageLayout>
  );
}
