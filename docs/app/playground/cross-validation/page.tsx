import type { Metadata } from 'next';
import { CrossValidationPlayground } from '@/components/playground/CrossValidationPlayground';
import { ToolPageLayout, type ToolFaq } from '@/components/tools/ToolPageLayout';
import { SITE_URL } from '@/lib/seo';

const siteUrl = SITE_URL;
const pathname = '/playground/cross-validation';
const title = 'Cross-Validation Split Visualizer — K-Fold, Stratified & Group';
const description = 'Compare six cross-validation splitters in JavaScript. Inspect train and test indices, class balance, entity overlap, and time leakage in every fold.';
const image = { url: `${siteUrl}${pathname}/opengraph-image`, width: 1200, height: 630, alt: 'Five folds with rotating validation blocks' };

export const metadata: Metadata = {
  title: { absolute: title }, description,
  alternates: { canonical: `${siteUrl}${pathname}` },
  openGraph: { type: 'website', siteName: '@kanaries/ml', title, description, url: `${siteUrl}${pathname}`, images: [image] },
  twitter: { card: 'summary_large_image', title, description, images: [image] },
};

const faq: ToolFaq[] = [
  { question: 'Which splitter should I use for repeated patients?', answer: 'To estimate performance on new patients, use patient ID as the group and hold out entire patients with GroupKFold. StratifiedGroupKFold also tries to distribute diagnoses across folds.' },
  { question: 'Why can a stratified split still leak?', answer: 'StratifiedKFold uses labels to allocate rows. Two visits from the same person can have the same diagnosis and land on opposite sides of a fold.' },
  { question: 'Why are some cells unused?', answer: 'TimeSeriesSplit leaves later observations outside the current training and testing windows. The GroupShuffleSplit example explicitly reserves one unused group per draw through its train and test sizes.' },
  { question: 'What does class drift in percentage points mean?', answer: 'If 30% of all rows are positive and one test fold has 45% positives, that fold has 15 percentage points of drift. The dashboard reports the largest absolute difference.' },
  { question: 'Can the same row appear in multiple test sets?', answer: 'Yes for GroupShuffleSplit, which makes repeated draws of groups. In KFold, GroupKFold and their stratified counterparts, every row is tested exactly once per complete run.' },
  { question: 'How do I reproduce a split outside the browser?', answer: 'Copy the JavaScript example for the current settings or download the fold indices. Keep your data in the same row order. Use the exported indices for identical assignments across languages.' },
];

export default function CrossValidationPage() {
  return <ToolPageLayout name="Cross-validation split visualizer" description={description} pathname={pathname}
    sectionName="Playground" sectionPath="/playground" eyebrow="Interactive validation playground" activityLabel="Live CV split audit"
    tool={<CrossValidationPlayground />} faq={faq} related={[
      { href: '/docs/apis/utils/modelSelection', title: 'Model selection in JavaScript', description: 'Fit and score estimators across folds.' },
      { href: '/docs/apis/utils/groupSplitters', title: 'Group-aware splitters', description: 'Choose a strategy for repeated entities.' },
      { href: '/docs/apis/pipeline', title: 'Pipeline API', description: 'Fit transformations and estimators together.' },
      { href: '/docs/apis/utils/sampling', title: 'Sampling utilities', description: 'Explore sampling methods for training data.' },
    ]}>
    <h2>What will the next prediction look like?</h2>
    <p>Imagine evaluating a subscription renewal model with twelve weeks of activity per customer. Your product team might care about two different predictions. One is next week’s renewal for someone with an established account. The other is renewal for someone who signed up yesterday. Both use the same outcome column, yet each calls for a different test set. The first evaluation needs a cutoff in time. The second needs customers whose records were absent during training. Decide which question a score should answer before choosing a splitter.</p>
    <p>Read the diagram one column at a time. A column represents an observation at a particular time step. Its first two cells give the binary outcome and entity number. Follow the column downward to see when that observation enters training or validation. Moving across a single fold instead shows everything one fitted model gets to learn from. Change only the splitter on your first pass so the rows, labels and entity histories stay the same.</p>

    <h2>Why a single train/test split gives a noisy score</h2>
    <p>Suppose a test set contains ten renewals and your model catches seven. That gives a recall of 70 percent. Just one additional correct prediction moves recall by ten percentage points. A lucky draw of straightforward cases can make that change happen even when the training procedure stays identical. Training composition matters too. With a small dataset, moving a handful of unusual accounts into the test set can remove nearly every example of their behavior from training.</p>
    <p>KFold divides the rows into disjoint test blocks. Each block takes its turn in validation while the remaining blocks supply training examples. Across the complete run every row receives one out-of-fold prediction. Inspecting the spread of scores reveals how much results vary with the particular cases held out. The training sets overlap, so five fold scores do not constitute five independent experiments. Keep an untouched final evaluation set if you repeatedly consult cross-validation to choose features or tune a model.</p>

    <h2>KFold and StratifiedKFold on rare outcomes</h2>
    <p>Set the ordering to grouped, turn shuffle off and lower the positive rate. Examine the class strip above each dark test block. Entities here have different tendencies to produce positive outcomes, so adjacent rows can contain long runs of one label. KFold respects the supplied row order by default. A validation block may capture a pocket of renewals while another contains mostly cancellations. The maximum fold class drift measures the largest gap between a block’s positive fraction and the fraction in the entire dataset.</p>
    <p>Switch to StratifiedKFold with the same controls. Class labels guide the allocation so that each test fold receives roughly its share of each outcome. Whole observations impose a rounding limit. Seven positives distributed across five folds cannot give every fold the same positive count. Balancing labels helps when comparing models on rare outcomes, particularly for recall, which needs positive examples in the denominator. Check the entity strip as well. Similar test percentages alone tell you little about whether the validation customers were previously seen.</p>

    <h2>Hold out the unit that must generalize</h2>
    <p>A patient’s measurements across visits often resemble one another. A classifier may recognize a stable baseline, a device calibration or a clinic-specific measurement pattern even after a patient identifier is removed from the features. When visits from one patient appear on both sides of a split, recognizing that patient can improve validation performance. The apparent gain may disappear on the first visit from a new patient. The same reasoning applies to clicks from one user or overlapping recording windows from one session.</p>
    <p>Use interleaved ordering to bring this effect into view. In a KFold row, find any underlined test cell and read its entity number. Follow the strip sideways to find an underlined training cell for that same entity. The table counts the entity once in that fold even if it contributed many visits. If it crosses the boundary again in the next fold, that contributes another fold/group pair. The underline shows an opportunity for leakage. Measuring the size of the score inflation requires fitting and evaluating a model.</p>
    <p>GroupKFold keeps all observations from an entity together and distributes the groups across validation folds. StratifiedGroupKFold additionally considers class counts when assigning groups. Try six groups and six folds. Each test set must hold an entire group, so the splitter has little freedom to correct a group with an unusually high positive rate. Additional independent groups give it more choices. GroupShuffleSplit answers a related question by drawing held-out groups repeatedly. A difficult patient can appear in several draws, and another patient may never enter a test set.</p>

    <h2>Walk forward for a forecast</h2>
    <p>For a forecast, reconstruct what could have been known at the moment of prediction. Turning off shuffle in KFold leaves observations in sequence, but look at its first fold. The test block comes first and the training rows lie later on the timeline. The audit counts each training row later than the earliest test time once per fold. That quantity matters if the task requires learning exclusively from prior events. For an exchangeable collection of independently sampled items, column order may have no such interpretation.</p>
    <p>TimeSeriesSplit starts with an initial training window and tests on the following block. Move down one strip and the training window expands into observations that have now become historical. Future blocks stay unused until their turn. Here the displayed column position defines synthetic time for either ordering. With production data, sort by the actual event time before splitting. Also check when the target becomes available. A seven-day outcome for an event immediately before the cutoff may still be unknown at training time. Leave an appropriate gap for that delay.</p>

    <h2>Fit preprocessing inside each fold</h2>
    <p>Once the indices look sensible, apply them to the entire learning procedure. Consider filling missing purchase amounts with a median. Computing that median on the full table allows held-out purchases to influence a training decision. Put the imputer, scaler and estimator into a Pipeline and fit a fresh pipeline on the training indices of each fold. During validation, use the median and scale learned from those training rows. Apply the same discipline to supervised feature selection, where consulting validation labels can have an even larger effect.</p>
    <p>Save the fold indices alongside a stable dataset version when comparing two pipelines. Both candidates then face the same held-out cases, and a difference in recall can be traced to specific positive observations. Before reporting an average, inspect each fold’s test size, class fraction and distinct entities. A large fold with common outcomes and a small fold with rare outcomes may contribute very different evidence. Document the prediction population and time horizon with the score so the next reader knows where that evidence applies.</p>
  </ToolPageLayout>;
}
