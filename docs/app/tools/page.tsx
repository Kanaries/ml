import type { Metadata } from 'next';
import Link from 'next/link';
import styles from '@/components/tools/toolPage.module.css';
import { SITE_URL, TOOLS_OG_IMAGE, buildCollectionLd, safeJsonLd } from '@/lib/seo';

const siteUrl = SITE_URL;

export const metadata: Metadata = {
  title: { absolute: 'Free Machine Learning Calculators & Tools — @kanaries/ml' },
  description:
    'Use free, private machine learning calculators in your browser. Analyze CSV outliers, fit regression, score confusion matrices, and export JS or Python code.',
  alternates: { canonical: `${siteUrl}/tools` },
  openGraph: {
    type: 'website',
    siteName: '@kanaries/ml',
    title: 'Free Machine Learning Calculators & Tools — @kanaries/ml',
    description: 'Interactive, browser-native ML calculators powered by @kanaries/ml.',
    url: `${siteUrl}/tools`,
    images: [TOOLS_OG_IMAGE],
  },
  twitter: {
    card: 'summary_large_image',
    title: 'Free Machine Learning Calculators & Tools — @kanaries/ml',
    description: 'Interactive, browser-native ML calculators powered by @kanaries/ml.',
    images: [TOOLS_OG_IMAGE.url],
  },
};

const tools = [
  {"href": "/tools/outlier-calculator", "title": "Outlier Calculator", "description": "Flag CSV or number-list outliers with IQR, Z-score, Modified Z-score, Grubbs’ test, or multivariate Isolation Forest."},
  {"href": "/tools/quadratic-regression-calculator", "title": "Quadratic Regression Calculator", "description": "Fit an exact parabola y = ax² + bx + c on CSV data, find the vertex, inspect residuals, and validate holdout RMSE."},
  {"href": "/tools/polynomial-regression-calculator", "title": "Polynomial Regression Calculator", "description": "Fit a degree 1–6 polynomial curve, compare held-out error, and inspect residuals."},
  {"href": "/tools/customer-segmentation", "title": "Customer Segmentation Tool", "description": "Turn customer features or transactions into explainable group profiles."},

  {
    href: '/tools/confusion-matrix-calculator',
    title: 'Confusion Matrix & F1 Calculator',
    description: 'Calculate accuracy, precision, recall, specificity, macro/micro/weighted F1, MCC, and Cohen’s kappa for binary or multiclass predictions.',
  },
  {
    href: '/tools/roc-auc-calculator',
    title: 'ROC-AUC & PR Curve Calculator',
    description: 'Plot ROC and Precision-Recall curves from y_true and y_score CSV data, tune thresholds, find Youden’s J & Best F1, and export PNG/CSV/code.',
  },
  {
    href: '/tools/linear-regression-calculator',
    title: 'Linear & Ridge Regression Calculator',
    description: 'Fit OLS or L2 Ridge regression on single or multi-feature CSV data, inspect R², RMSE, standardized coefficients, and residual plots.',
  },
  {
    href: '/tools/kmeans-clustering-calculator',
    title: 'K-Means CSV Clustering & Elbow Calculator',
    description: 'Cluster multi-feature CSV data in your browser, sweep k with inertia & silhouette elbow curves, inspect PCA projections, and export labeled CSV.',
  },
  {
    href: '/tools/tfidf-calculator',
    title: 'TF-IDF & Cosine Similarity Calculator',
    description: 'Compute a TF-IDF text matrix in your browser, visualize pairwise cosine similarity heatmaps, rank live search queries, and export term weights.',
  },
  {
    href: '/tools/logistic-regression-calculator',
    title: 'Logistic Regression Calculator',
    description: 'Fit pasted CSV data, inspect coefficients and odds ratios, visualize a sigmoid or decision boundary, and predict new samples.',
  },
];

export default function ToolsIndexPage() {
  const collectionLd = buildCollectionLd({
    name: 'Free Machine Learning Calculators & Tools',
    description:
      'Use free, private machine learning calculators in your browser. Analyze CSV outliers, fit regression, score confusion matrices, and export JS or Python code.',
    pathname: '/tools',
    items: tools.map((tool) => ({
      name: tool.title,
      description: tool.description,
      path: tool.href,
    })),
    breadcrumbs: [
      { name: '@kanaries/ml', path: '/' },
      { name: 'Tools', path: '/tools' },
    ],
  });

  return (
    <main className={styles.page}>
      <script type="application/ld+json" dangerouslySetInnerHTML={{ __html: safeJsonLd(collectionLd) }} />
      <div className={styles.shell}>
        <nav className={styles.breadcrumb} aria-label="Breadcrumb">
          <Link href="/">@kanaries/ml</Link><span aria-hidden="true">/</span><span aria-current="page">Tools</span>
        </nav>
        <header className={styles.hero}>
          <div className={styles.eyebrow}>Browser-native machine learning</div>
          <h1 className={styles.title}>Free ML calculators and interactive tools</h1>
          <p className={styles.description}>
            Paste data, calculate results instantly, and see how the model works. Everything runs locally in your browser,
            with reproducible JavaScript and Python examples for the next step.
          </p>
          <div className={styles.trustRow}>
            <span>No account</span><span>No server upload</span><span>Open-source calculation engine</span>
          </div>
        </header>
        <section className={styles.related} aria-label="Available machine learning tools">
          <div className={styles.relatedGrid}>
            {tools.map((tool) => (
              <Link className={styles.relatedCard} href={tool.href} key={tool.href}>
                <strong>{tool.title}</strong>
                <span>{tool.description}</span>
              </Link>
            ))}
          </div>
        </section>
        <article className={styles.article}>
          <h2>Machine learning tools that work where JavaScript works</h2>
          <p>
            These calculators are interactive examples of <code>@kanaries/ml</code>, a scikit-learn-style machine learning
            library for JavaScript and TypeScript. Unlike a form that sends your dataset to a calculation server, each tool
            parses data, fits models, evaluates metrics, and draws its visualization in the current browser tab.
          </p>
          <p>
            Start with the confusion matrix calculator when you already have model predictions. Use the logistic regression
            calculator when you have labeled rows and want to fit an interpretable binary classifier. Each page includes a
            practical guide, metric explanations, downloadable results, and code that maps the browser calculation to
            <Link href="/docs"> @kanaries/ml documentation</Link> and familiar scikit-learn calls.
          </p>
        </article>
      </div>
    </main>
  );
}
