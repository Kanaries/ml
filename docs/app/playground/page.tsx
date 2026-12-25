import type { Metadata } from 'next';
import Link from 'next/link';
import styles from '@/components/tools/toolPage.module.css';
import { PLAYGROUND_OG_IMAGE, SITE_URL, buildCollectionLd, safeJsonLd } from '@/lib/seo';

const siteUrl = SITE_URL;

export const metadata: Metadata = {
  title: { absolute: 'Interactive ML Playgrounds in JavaScript — @kanaries/ml' },
  description: 'Explore neural networks, gradient boosting, SVM, DBSCAN, K-Means, PCA, manifold learning, KNN, decision trees, and more in JavaScript.',
  alternates: { canonical: `${siteUrl}/playground` },
  openGraph: {
    type: 'website',
    siteName: '@kanaries/ml',
    title: 'Interactive ML Playgrounds in JavaScript — @kanaries/ml',
    description: 'Learn machine learning by changing data and watching algorithms respond in your browser.',
    url: `${siteUrl}/playground`,
    images: [PLAYGROUND_OG_IMAGE],
  },
  twitter: {
    card: 'summary_large_image',
    title: 'Interactive ML Playgrounds in JavaScript — @kanaries/ml',
    description: 'Learn machine learning by changing data and watching algorithms respond in your browser.',
    images: [PLAYGROUND_OG_IMAGE.url],
  },
};

const playgrounds = [
  { href: '/playground/pca', title: 'PCA visualization', description: 'Paste multidimensional data, inspect explained variance, and rotate a valid 2D loading basis.' },
  { href: '/playground/knn', title: 'KNN visualization', description: 'Draw labeled points, move a query, and compare k, distance metrics, and weighted voting.' },
  { href: '/playground/gradient-descent', title: 'Gradient descent visualization', description: 'Compare SGD, Momentum, and Adam trajectories on convex and non-convex objectives.' },
  { href: '/playground/kmeans', title: 'K-Means visualization', description: 'Step through assignment and centroid updates on blobs, moons, and uneven clusters.' },
  { href: '/playground/classifier-boundaries', title: 'Classifier decision boundaries', description: 'Fit more than twenty classifiers to the same points and inspect where their predictions change.' },
  { href: '/playground/decision-tree', title: 'Decision tree visualization', description: 'Tune a classifier and connect its decision regions to the fitted rule hierarchy.' },
  { href: '/playground/random-forest', title: 'Random Forest visualization', description: 'Compare a single tree with a bootstrap-aggregated forest on noisy data.' },
  { href: '/playground/neural-network', title: 'Neural network playground', description: 'Train a small network on 2D points, change its layers and neurons, and watch the boundary, the loss curve and the weights respond.' },
  { href: '/playground/gradient-boosting', title: 'Gradient boosting and XGBoost visualization', description: 'Add one tree at a time, see the residuals it is fitted to, and find the round where the holdout error is lowest.' },
  { href: '/playground/svm', title: 'SVM visualization', description: 'Change the kernel, C and gamma, and see the margin and the support vectors that alone decide the boundary.' },
  { href: '/playground/dbscan', title: 'DBSCAN visualization', description: 'Replay DBSCAN one neighborhood at a time, choose eps from a k-distance plot, and compare the clusters with K-Means and HDBSCAN.' },
  { href: '/playground/isolation-forest', title: 'Isolation Forest visualization', description: 'Step through the random cuts that isolate an outlier or a typical point, and see how trees and contamination change the scores.' },
  { href: '/playground/manifold-learning', title: 'Manifold learning visualization', description: 'Unroll a swiss roll with Isomap, LLE, t-SNE, MDS and spectral embedding, and measure which neighborhoods survive.' },
  { href: '/playground/cross-validation', title: 'Cross-validation split visualizer', description: 'Compare KFold, StratifiedKFold, GroupKFold, StratifiedGroupKFold, GroupShuffleSplit, and TimeSeriesSplit to spot class drift and leakage.' },
];

export default function PlaygroundIndexPage() {
  const collectionLd = buildCollectionLd({
    name: 'Interactive Machine Learning Playgrounds',
    description:
      'Explore classification boundaries, dimensionality reduction, optimization, clustering, and cross-validation with interactive JavaScript models.',
    pathname: '/playground',
    items: playgrounds.map((item) => ({
      name: item.title,
      description: item.description,
      path: item.href,
    })),
    breadcrumbs: [
      { name: '@kanaries/ml', path: '/' },
      { name: 'Playground', path: '/playground' },
    ],
  });

  return (
    <main className={styles.page}>
      <script type="application/ld+json" dangerouslySetInnerHTML={{ __html: safeJsonLd(collectionLd) }} />
      <div className={styles.shell}>
        <nav className={styles.breadcrumb} aria-label="Breadcrumb">
          <Link href="/">@kanaries/ml</Link><span aria-hidden="true">/</span><span aria-current="page">Playground</span>
        </nav>
        <header className={styles.hero}>
          <div className={styles.eyebrow}>Learn by changing the model</div>
          <h1 className={styles.title}>Interactive machine learning playgrounds</h1>
          <p className={styles.description}>Move points, change parameters, and see the algorithm update immediately. Every playground runs locally with JavaScript and links the visualization back to a reusable API.</p>
          <div className={styles.trustRow}><span>No setup</span><span>Runs in your browser</span><span>Built for teaching and exploration</span></div>
        </header>
        <section className={styles.related} aria-label="Available algorithm playgrounds">
          <div className={styles.relatedGrid}>
            {playgrounds.map((item) => (
              <Link className={styles.relatedCard} href={item.href} key={item.href}>
                <strong>{item.title}</strong><span>{item.description}</span>
              </Link>
            ))}
          </div>
        </section>
        <article className={styles.article}>
          <h2>Browser-native algorithm visualizations</h2>
          <p>These playgrounds turn the JavaScript implementations in <code>@kanaries/ml</code> into inspectable learning tools. They are designed for students, teachers, frontend developers, and data practitioners who want to test an intuition without opening a notebook or sending data to a server.</p>
          <p>Start with PCA to understand dimensionality reduction, KNN to see local voting, gradient descent to compare optimizers, or K-Means to follow assignment and centroid updates. Continue to the <Link href="/tools">ML calculators</Link> when you need a numerical result rather than an algorithm demonstration.</p>
        </article>
      </div>
    </main>
  );
}
