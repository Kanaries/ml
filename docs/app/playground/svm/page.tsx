import type { Metadata } from 'next';
import Link from 'next/link';
import { AlgorithmDemo } from '@/components/demo/AlgorithmDemo';
import { ToolPageLayout, type ToolFaq } from '@/components/tools/ToolPageLayout';
import { PLAYGROUND_OG_IMAGE, SITE_URL } from '@/lib/seo';

const pathname = '/playground/svm';
const title = 'SVM Visualization: Support Vectors, Margin and Kernels';
const description = 'Interactive SVM visualization: add points, change the kernel, C and gamma, and see the decision line, the margin and the support vectors of a fitted SVC.';

export const metadata: Metadata = {
  title: { absolute: title },
  description,
  alternates: { canonical: `${SITE_URL}${pathname}` },
  openGraph: { type: 'website', siteName: '@kanaries/ml', title, description, url: `${SITE_URL}${pathname}`, images: [PLAYGROUND_OG_IMAGE] },
  twitter: { card: 'summary_large_image', title, description, images: [PLAYGROUND_OG_IMAGE.url] },
};

const faq: ToolFaq[] = [
  { question: 'What is a support vector?', answer: 'A training point with a nonzero weight in the fitted model. Support vectors lie on a margin line, between the margin lines, or on the wrong side of the decision line. All other training points have weight zero and do not appear in the decision function.' },
  { question: 'What do the three lines in the plot mean?', answer: 'The solid line is where the decision function is 0, so the predicted class changes there. The dashed lines are where it is -1 and +1. With the linear kernel the distance between the dashed lines is 2 divided by the length of the weight vector w.' },
  { question: 'What is the difference between C and gamma?', answer: 'C is the price of a training point that lies inside the margin or on the wrong side. It exists for every kernel. Gamma belongs to the kernel: for rbf it sets how fast the similarity of two points falls with their distance. The linear kernel has no gamma.' },
  { question: 'Can I delete the points that are not support vectors?', answer: 'After the fit, yes. A new fit on the support vectors with the same kernel, C and numeric gamma gives the same decision function up to the tolerance of the solver. The exception is a fit where no support vector fixes the intercept: then the line can shift, usually only a little. Do not delete points before you have chosen C and gamma, because other settings need other support vectors.' },
  { question: 'Does the SVC in @kanaries/ml return probabilities?', answer: 'No. For two classes decisionFunction returns a signed score, positive for the class with the larger label. With the linear kernel it is proportional to the distance from the line. It is not a probability. CalibratedClassifierCV in the same library can wrap an SVC and learn to convert its scores to probabilities.' },
];

// Run with @kanaries/ml 1.2.0; the comments are its output.
const code = `import { SVM } from '@kanaries/ml';

const X = [[1, 1], [2, 1], [1, 2], [4, 4], [5, 4], [4, 5]];
const y = [0, 0, 0, 1, 1, 1];

const model = new SVM.SVC({ kernel: 'linear', C: 1 });
model.fit(X, y);
const support = model.getSupportVectors();
console.log(support); // [ 1, 2, 3 ]

const refit = new SVM.SVC({ kernel: 'linear', C: 1 });
refit.fit(support.map(i => X[i]), support.map(i => y[i]));
console.log(model.decisionFunction([[3, 3]])[0].toFixed(2)); // 0.20
console.log(refit.decisionFunction([[3, 3]])[0].toFixed(2)); // 0.20`;

export default function SvmPage() {
  return (
    <ToolPageLayout
      name="SVM visualization"
      description="Fit a support vector machine to points in the plane and see what holds its boundary in place. Add points, change the kernel, C and gamma, or remove every point that is not a support vector."
      pathname={pathname}
      sectionName="Playground"
      sectionPath="/playground"
      eyebrow="Classification in JavaScript"
      activityLabel="Live SVC classifier"
      featureList={['Decision line and margin lines of a fitted SVC', 'Support vectors marked on the plot', 'Linear, RBF and polynomial kernels', 'Refit without the points that are not support vectors']}
      compact
      tool={<AlgorithmDemo id="support-vector-machine" />}
      faq={faq}
      related={[
        { href: '/docs/apis/svm/SVC', title: 'SVC JavaScript API', description: 'Constructor options, methods and defaults of the classifier in this demo.' },
        { href: '/docs/apis/svm/LinearSVC', title: 'LinearSVC JavaScript API', description: 'A linear support vector classifier that works without a kernel matrix.' },
        { href: '/docs/apis/svm/NuSVC', title: 'NuSVC JavaScript API', description: 'Replace C by nu, a lower bound on the share of support vectors.' },
        { href: '/playground/classifier-boundaries', title: 'Classifier decision boundaries', description: 'Compare SVC with other classifiers on the same points.' },
      ]}
    >
      <h2>The problem an SVM solves</h2>
      <p>Two groups of points that can be separated by a line can usually be separated by many lines. Some of them pass very close to a training point, and a new observation next to it may fall on the wrong side. A support vector machine picks the line with the largest possible distance to the nearest points of both classes. The empty strip around the line is called the margin.</p>
      <p>Real data rarely leaves a clean strip. The usual version lets some points lie inside the margin, or even on the wrong side, and charges a price for each. The setting <code>C</code> is that price. The fitted line is a compromise between a wide strip and few violations.</p>

      <h2>How to read the plot</h2>
      <p>The demo fits <code>SVM.SVC</code> to 80 training points each time you change something. The solid line is the decision line, where the decision function is zero. The dashed lines mark the values -1 and +1. All three are contours of the fitted function, so a kernel can bend them. A ring marks each support vector.</p>
      <p>In the first view the linear kernel needs 5 of the 80 points. One point of class 0 sits close to the other class. It is one of the two violations, and the strip is 1.64 units wide.</p>

      <h2>Only support vectors hold the boundary</h2>
      <p>Press the button that removes the points that are not support vectors. The demo fits a second model on the 5 points left and draws the earlier decision line as a wide band below the new one. The new line runs along the middle of that band. No part of the plot changes class, and the decision function between the margin lines changes by less than 0.0001.</p>
      <p>Now remove the support vectors instead. Different points take over, the margin grows to 2.09 units and the line moves. Then put all points back, open Enter coordinates and add a point of class 0 at (-3, -2), deep in its own region. Nothing moves. Add one at (0.5, 0.5), on the far side of the line, and it becomes a support vector: the strip widens to 1.89 units and about 1.9% of the plot changes class.</p>
      <p>There is one exception. Undo the added points, set <code>C</code> to 0.3 and repeat the removal. The decision function shifts by about 0.007. A small range of intercepts is equally good here, the solver takes the middle, and the removed points had limited that range. The line keeps its direction.</p>

      <h2>What C does to the margin</h2>
      <p>Put all points back and move <code>C</code> with the linear kernel. At 0.01 violations are cheap. The strip is 3.88 units wide, 38 points lie inside it, and 40 points are support vectors. At 1000 violations are so expensive that the model accepts none. The strip shrinks to 0.07 units and three points decide everything, one of them the odd point near the other class. Accuracy on 400 new points falls from 100% at <code>C</code> = 1 to 98.8%, because the line has turned to fit one observation.</p>
      <p>So a small <code>C</code> gives a model that averages over many points, and a large <code>C</code> one that follows a few. With noisy labels the second is risky.</p>

      <h2>Kernels and the reach of a point</h2>
      <p>Choose the ring dataset and keep the linear kernel. No line can separate a cluster from the ring around it, and holdout accuracy is about 67%. Switch to <code>rbf</code> and it rises to about 98%. The model is still a weighted sum over support vectors, but each one now contributes a bump that fades with distance instead of a linear term. The sum of these bumps can form a closed curve.</p>
      <p>Gamma sets the width of the bump. The similarity of two points falls to 37% at the distance 1 / √gamma, which the demo shows as the reach of a point. Take the two overlapping clusters with <code>C</code> = 1. At gamma 0.1 the reach is 3.16 units, 28 points are support vectors, and accuracy on new points is 97.3%. At gamma 30 the reach is only 0.18 units. Each point speaks for its own neighborhood, 77 of 80 points are support vectors, and accuracy drops to 85.0%. Small islands around single points and rings on nearly every mark show that gamma is too large.</p>
      <p>The <code>poly</code> kernel gives curves of a fixed degree. The demo uses degree 3 and <code>coef0</code> = 1. Its values grow quickly away from the data, so check the edges of the plot. For this kernel the sliders end at <code>C</code> = 30 and gamma = 0.3, because larger values can make the solver very slow.</p>

      <h2>How to choose the settings</h2>
      <ol>
        <li>Scale the features first. Distances and dot products depend on units, and a feature with a large range dominates the others. Fit the scaler on the training data only.</li>
        <li>Start with a linear kernel. If it is about as accurate as a curved one, keep it: it is easier to explain.</li>
        <li>For <code>rbf</code>, search <code>C</code> and gamma together on a logarithmic grid, for example 0.01, 0.1, 1, 10. A larger gamma often goes with a smaller <code>C</code>, so tuning one after the other can miss good pairs.</li>
        <li>Compare candidates by cross-validation, not by training accuracy. A narrow bump can fit every training point.</li>
        <li>Look at the number of support vectors. If almost all points are needed, the model memorizes single points, is too simple for the data, or has a very small <code>C</code>.</li>
      </ol>
      <p>The <Link href="/docs/apis/utils/modelSelection">model selection utilities</Link> contain a grid search and cross-validation, and the <Link href="/docs/apis/utils/preprocessing">preprocessing utilities</Link> contain a standard scaler.</p>

      <h2>When an SVM is a poor choice</h2>
      <p>A kernel SVM compares pairs of training points, so its training time grows faster than the number of rows. Each prediction adds up one term per support vector, which makes a model with thousands of them slow and large. For big tables a linear model or boosted trees are more practical. It is also a poor fit if many features are irrelevant: they add noise to every distance, and the <code>rbf</code> kernel cannot ignore them. Its output is a score, so probabilities need an extra <Link href="/docs/apis/calibration">calibration</Link> step.</p>

      <h2>SVC in JavaScript and scikit-learn</h2>
      <p>The options <code>C</code>, <code>kernel</code>, <code>gamma</code>, <code>degree</code>, <code>coef0</code> and <code>tol</code> have the same names and defaults as in scikit-learn, and <code>decisionFunction</code> uses the same sign. For the demo data, both libraries chose the same support vectors at every setting of the sliders. This example repeats the removal test on six points.</p>
      <pre style={{ overflowX: 'auto' }}><code style={{ display: 'block', width: 'max-content', minWidth: '100%', padding: '0.9rem 1rem' }}>{code}</code></pre>
      <p>Some details differ. <code>support_</code> becomes the method <code>getSupportVectors</code>, which returns row indices and not coordinates. <code>decisionFunction</code> accepts two classes only, while <code>predict</code> handles more by letting one model per pair of classes vote. There is no <code>class_weight</code> option and no <code>predict_proba</code>. If you repeat the removal test on your own data with <code>rbf</code>, pass a number for gamma: the default <code>{"'scale'"}</code> is computed from the training data, so it changes when you remove points. The <Link href="/docs/apis/svm/SVC">SVC API page</Link> lists all options, and <Link href="/docs/apis/svm/NuSVC">NuSVC</Link> replaces <code>C</code> with a lower bound on the share of support vectors.</p>
    </ToolPageLayout>
  );
}
