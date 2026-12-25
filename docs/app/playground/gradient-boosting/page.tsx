import type { Metadata } from 'next';
import Link from 'next/link';
import { AlgorithmDemo } from '@/components/demo/AlgorithmDemo';
import { CodeTabs } from '@/components/tools/CodeTabs';
import { ToolPageLayout, type ToolFaq } from '@/components/tools/ToolPageLayout';
import { PLAYGROUND_OG_IMAGE, SITE_URL } from '@/lib/seo';

const pathname = '/playground/gradient-boosting';
const title = 'XGBoost and Gradient Boosting Visualization in JavaScript';
const description = 'Step through gradient boosting one tree at a time. See the residuals, the new tree and the ensemble, change the XGBoost lambda, and watch overfitting start.';

export const metadata: Metadata = {
  title: { absolute: title },
  description,
  alternates: { canonical: `${SITE_URL}${pathname}` },
  openGraph: { type: 'website', siteName: '@kanaries/ml', title, description, url: `${SITE_URL}${pathname}`, images: [PLAYGROUND_OG_IMAGE] },
  twitter: { card: 'summary_large_image', title, description, images: [PLAYGROUND_OG_IMAGE.url] },
};

const javascript = `import { Ensemble } from '@kanaries/ml';

const rmse = (y, p) =>
  Math.sqrt(y.reduce((sum, v, i) => sum + (v - p[i]) ** 2, 0) / y.length);

let best = { rounds: 0, error: Infinity };
for (let rounds = 1; rounds <= 100; rounds++) {
  const model = new Ensemble.GradientBoostingRegressor({
    nEstimators: rounds,
    learningRate: 0.3,
    maxDepth: 3,
    randomState: 7,
  });
  model.fit(XTrain, yTrain);
  const error = rmse(yHoldout, model.predict(XHoldout));
  if (error < best.error) best = { rounds, error };
}
console.log(best);`;

const python = `import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

model = GradientBoostingRegressor(
    n_estimators=100,
    learning_rate=0.3,
    max_depth=3,
    random_state=7,
)
model.fit(X_train, y_train)
errors = [
    np.sqrt(np.mean((y_holdout - p) ** 2))
    for p in model.staged_predict(X_holdout)
]
print(int(np.argmin(errors)) + 1, min(errors))`;

const faq: ToolFaq[] = [
  { question: 'Are the trees and errors on this page computed live?', answer: 'Yes. For every setting your browser fits @kanaries/ml models with 1 to 100 trees on the visible training points. Both models repeat the same earlier trees when they get one more round, so the tree added in round r is the difference between the predictions of rounds r and r - 1, divided by the learning rate.' },
  { question: 'What is the difference between gradient boosting and XGBoost?', answer: 'Both add trees that correct the current ensemble. XGBoost puts a penalty on the leaf values into the objective that chooses the splits. For squared error a leaf is the sum of its residuals divided by the number of points plus lambda, where GradientBoostingRegressor uses the plain mean. XGBoost also offers gamma, the least gain a split must bring.' },
  { question: 'Does gradient boosting overfit when I add more trees?', answer: 'It can. In the default state of the demo the holdout RMSE falls to 0.56 after 8 trees and rises to 0.71 after 100, while the training RMSE keeps falling to 0.01. More trees do not have this effect in a random forest, because its trees are averaged and do not correct each other.' },
  { question: 'Which learning rate should I use?', answer: 'Start between 0.05 and 0.3 and let a validation set choose the number of trees. Halving the learning rate roughly doubles the number of trees you need, so always tune the two together.' },
  { question: 'Does @kanaries/ml stop early on its own?', answer: 'No. GradientBoostingRegressor and XGBoostRegressor always train exactly nEstimators rounds. To stop at the best round, fit models of different sizes and compare their error on data that was not used for fitting, as in the code on this page.' },
];

export default function GradientBoostingPage() {
  return (
    <ToolPageLayout
      name="Gradient boosting visualization"
      description="Boosting builds a prediction from many small trees, each fitted to the errors that are left. Step through the rounds of a gradient boosting or XGBoost regressor and find the point where another tree stops helping."
      pathname={pathname}
      sectionName="Playground"
      sectionPath="/playground"
      eyebrow="Regression in JavaScript"
      activityLabel="Live boosting rounds"
      featureList={['Step through 100 boosting rounds', 'See the residuals and the tree fitted to them', 'Compare GradientBoostingRegressor and XGBoostRegressor', 'Find the round with the lowest holdout error']}
      compact
      tool={<AlgorithmDemo id="gradient-boosting" />}
      faq={faq}
      related={[
        { href: '/docs/apis/ensemble/gradientBoostingRegressor', title: 'GradientBoostingRegressor API', description: 'Parameters, row and feature sampling, and the exact update rule.' },
        { href: '/docs/apis/ensemble/xgboostRegressor', title: 'XGBoostRegressor API', description: 'Lambda, gamma, child weight, and the regularized split gain.' },
        { href: '/docs/apis/ensemble/histGradientBoosting', title: 'Histogram gradient boosting API', description: 'Boosting on binned features, with support for missing values.' },
      ]}
    >
      <h2>What one boosting round does</h2>
      <p>A shallow regression tree can only answer with a few constant values. That is too coarse for a curve, and a tree deep enough to follow the curve also follows the noise. Boosting takes another way. It keeps the trees small and adds many of them, and every tree has one job: to predict what the trees before it got wrong.</p>
      <p>Drag the round slider to 0 and you see the start. The model predicts 3.08 everywhere, the mean of the 50 training targets. The residual plot shows the targets minus this prediction. Press Next round. A tree of depth 3 splits the x axis into eight intervals and predicts the mean residual in each of them. The ensemble does not take the whole tree. With a learning rate of 0.3 it adds the dashed line, 30 percent of the tree. The largest value in this tree is 2.21, so the prediction there moves by 0.66.</p>
      <p>Then the cycle repeats with new residuals. Keep pressing and watch the points in the residual plot. Its axis stays fixed, so you can see them shrink. After three rounds the training error has dropped from 1.47 to 0.75, and the residual points lie closer to the zero line. The ensemble now has more steps than any single tree in it.</p>

      <h2>Why it is called gradient boosting</h2>
      <p>For squared error, the residual is the negative gradient of the loss with respect to the prediction, up to a constant factor. Fitting a tree to the residuals is therefore a step of gradient descent, taken on the predictions and not on a list of coefficients. The learning rate has the same role as the step size there. This view explains how boosting handles other losses. A classifier fits its trees to the negative gradient of the log loss, then rescales each leaf value with the second derivative. The loop around the trees stays the same.</p>

      <h2>Watch overfitting begin</h2>
      <p>The error plot compares the training points with 150 holdout points that no tree has seen. Press Go to the best round. With the default settings it is round 8, where the holdout error is 0.56. The data contain noise with a standard deviation of 0.5, so little is left to gain. Now move to round 100. The training error is 0.01 and looks perfect, yet the holdout error has risen to 0.71.</p>
      <p>The leftmost training point shows what happened in between. Its target is 0.49, far below the true curve, which is close to 2 at that place. After 8 rounds the prediction at the left edge is 1.01. After 20 rounds it is 0.54, and the ensemble has copied the noise of this one observation. Later rounds keep finding residuals like that and remove a part of them. New sample draws other points, and the best round moves. Its error is also slightly optimistic, because the same holdout points chose the round. Keep a separate test set for the final score, and use <Link href="/playground/cross-validation">cross-validation</Link> when your data set is small.</p>

      <h2>Choose the learning rate, the depth and the number of trees</h2>
      <p>The learning rate and the number of trees belong together. Set the rate to 0.1 and the best round moves from 8 to 30, with almost the same holdout error of 0.55. Set it to 1 and each tree is added in full. The best round is now 4, but its error is 0.64. Each leaf removes the whole mean residual of its points at once, noise included. Pick a rate that your time budget allows, often between 0.05 and 0.3, and then search for the number of trees.</p>
      <p>Depth decides how much one round may do. Trees of depth 1 have a single split and need 78 rounds here, but they reach 0.54, and the curve is nearly flat after that. Trees of depth 6 isolate single points from the first round. Their best error is 0.66. With several features, depth has a second meaning: a tree of depth 1 uses one feature, so the ensemble cannot model an interaction between two. Depths from 2 to 6 are a reasonable range to search.</p>

      <h2>What lambda changes in XGBoost</h2>
      <p>Switch the model to XGBoostRegressor. Its leaf value is the sum of the residuals divided by the number of points plus lambda. With a lambda of 1, a leaf with a single point corrects only half of its residual, while a leaf with 20 points keeps 95 percent of the correction. The learning rate then applies to both. Small leaves carry most of the noise, and they are the ones that shrink. Lambda also enters the score of a split, so it can change where the tree cuts.</p>
      <p>Compare round 100 for two settings. With lambda at 0 the holdout error is 0.71. With lambda at 20 it is 0.58, and the best round moves from 9 to 29. The lowest errors, 0.58 and 0.56, are close together. In this example lambda mainly makes a wrong number of trees less costly. You will also notice a different start. This model begins at its <code>baseScore</code> of 0.5, not at the mean, and spends the first rounds on lifting the whole curve.</p>

      <h2>Where boosted trees fail</h2>
      <p>Look at the shaded area to the right of 10, where there are no data. The true curve falls to about 2 there, but the prediction stays at the value of the last leaf, 4.22 after 8 rounds. More rounds do not help. A sum of trees is constant outside the range of the training data, so a trend that continues needs a linear term or a feature that removes the trend first.</p>
      <p>Outliers are the second weakness. Squared error gives a large residual a large influence, and round after round returns to it. The third is cost: rounds depend on each other and cannot be trained in parallel. A <Link href="/playground/random-forest">random forest</Link> needs less tuning and gives a useful baseline to compare with.</p>

      <h2>Boosting in JavaScript and scikit-learn</h2>
      <p>The class names, the defaults of 100 trees, a learning rate of 0.1 and depth 3, and the update rule of <Link href="/docs/apis/ensemble/gradientBoostingRegressor">GradientBoostingRegressor</Link> follow scikit-learn. The constructor takes an object, and it accepts <code>nEstimators</code> as well as <code>n_estimators</code>. One difference matters for this page. Scikit-learn has <code>staged_predict</code>, which returns the prediction after every round of one fit. The JavaScript models have no such method, so the code below fits one model for each size, exactly as the demo does. On the default data of the demo it finds 8 rounds.</p>
      <CodeTabs javascript={javascript} python={python} />
      <p>For larger data, try a short list such as 25, 50, 100 and 200 trees. The defaults of <Link href="/docs/apis/ensemble/xgboostRegressor">XGBoostRegressor</Link> are 100 trees, a learning rate of 0.3, depth 6 and a lambda of 1, as in the Python package. The starting value is a difference: recent versions of the Python package estimate it from the targets, while here you set <code>baseScore</code> yourself, for example to their mean. This class rejects missing values. If your table has gaps, use <Link href="/docs/apis/ensemble/histGradientBoosting">histogram gradient boosting</Link>, which accepts them. For class labels, both models have a classifier with the same parameters.</p>
    </ToolPageLayout>
  );
}
