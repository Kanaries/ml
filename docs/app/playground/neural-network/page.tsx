import type { Metadata } from 'next';
import Link from 'next/link';
import { AlgorithmDemo } from '@/components/demo/AlgorithmDemo';
import { ToolPageLayout, type ToolFaq } from '@/components/tools/ToolPageLayout';
import { PLAYGROUND_OG_IMAGE, SITE_URL } from '@/lib/seo';

const pathname = '/playground/neural-network';
const title = 'Neural Network Playground: Train an MLP in Your Browser';
const description = 'Train a small neural network on 2D points. Change layers, neurons, activation and L2, then watch the decision boundary, loss curve and weights respond.';

export const metadata: Metadata = {
  title: { absolute: title },
  description,
  alternates: { canonical: `${SITE_URL}${pathname}` },
  openGraph: { type: 'website', siteName: '@kanaries/ml', title, description, url: `${SITE_URL}${pathname}`, images: [PLAYGROUND_OG_IMAGE] },
  twitter: { card: 'summary_large_image', title, description, images: [PLAYGROUND_OG_IMAGE.url] },
};

const code = `import { makePipeline, NeuralNetwork, utils } from '@kanaries/ml';

// The four corners of XOR: no straight line separates the classes.
const X = [[-1, -1], [1, 1], [-1, 1], [1, -1]];
const y = [0, 0, 1, 1];

const network = new NeuralNetwork.MLPClassifier({
  hiddenLayerSizes: [8],
  activation: 'tanh',
  learningRateInit: 0.05,
  maxIter: 200,
  randomState: 1,
});
const model = makePipeline(new utils.Preprocessing.StandardScaler(), network);
model.fit(X, y);

model.predict(X);                   // [0, 0, 1, 1]
model.predictProba([[0.9, 0.8]]);   // about [[0.996, 0.004]]: class 0, class 1`;

const faq: ToolFaq[] = [
  { question: 'Is a real neural network trained here?', answer: 'Yes. Every change of a control fits a NeuralNetwork.MLPClassifier from @kanaries/ml in your browser. The map, the loss curve, the accuracies and the weights in the diagram all come from that fitted model, and no data is sent to a server.' },
  { question: 'How many hidden layers and neurons should I use?', answer: 'Start with one hidden layer of about 8 to 32 neurons for a small table of numbers, and compare it with logistic regression on data that neither model was trained on. Add neurons or a second layer while the holdout or cross-validated score improves. Two layers of 8 are enough for the spirals on this page.' },
  { question: 'Why does the result change with new starting weights?', answer: 'Training begins at random weights and walks downhill from there. Different starts can end in different solutions, and small networks are the most sensitive. Set randomState to make a run repeatable, and compare several seeds before you credit a change of settings with an improvement.' },
  { question: 'What does each step of the training playback show?', answer: 'Each step is a separate fit from the same starting weights with a larger number of epochs. Because the seed also fixes the order of the training batches, a fit of 50 epochs is exactly the state that the 200 epoch fit passes through at epoch 50.' },
  { question: 'Why do the training and holdout accuracy differ?', answer: 'The weights were adjusted to the training points, including noise that will not repeat, so training accuracy is usually the higher one. Chance can reverse the order in a small sample: without a hidden layer the default data gives about 82% on 120 training points and 86.5% on 400 holdout points. A gap that widens while the training loss keeps falling is a sign of overfitting.' },
];

export default function NeuralNetworkPage() {
  return (
    <ToolPageLayout
      name="Neural network playground"
      description={description}
      pathname={pathname}
      sectionName="Playground"
      sectionPath="/playground"
      eyebrow="Neural networks in JavaScript"
      activityLabel="Live training"
      featureList={['Train a multi-layer perceptron in the browser', 'Set hidden layers, neurons, activation and L2 penalty', 'Play the training from the first epoch, with pause', 'See the decision surface, loss curve and fitted weights', 'Compare training and holdout accuracy']}
      compact
      tool={<AlgorithmDemo id="neural-network" />}
      faq={faq}
      related={[
        { href: '/docs/apis/neural_network/mlpClassifier', title: 'MLPClassifier in JavaScript', description: 'Constructor options, methods and differences from scikit-learn.' },
        { href: '/docs/apis/linear/logisticRegression', title: 'Logistic regression in JavaScript', description: 'The linear baseline that a neural network has to beat.' },
        { href: '/docs/apis/svm/SVC', title: 'Support vector classification', description: 'Another way to bend a boundary, with a kernel in place of hidden layers.' },
        { href: '/playground/classifier-boundaries', title: 'Classifier decision boundaries', description: 'Fit trees, discriminants and support vector machines to similar points.' },
      ]}
    >
      <h2>What a hidden layer adds</h2>
      <p>Suppose you must separate two groups of points and are allowed one weighted sum of the two features. All you can do is choose the weights and a threshold, and the points where the sum meets the threshold form a straight line. Logistic regression works this way, and so does a neural network without a hidden layer.</p>
      <p>A hidden layer puts several such sums in between. Each neuron computes its own weighted sum and passes it through a curved or bent function, the activation. The output then combines the neurons. One neuron contributes a slope in one direction. Several of them, facing different ways, add up to a surface with ridges and valleys, and the decision boundary is a level line on that surface.</p>
      <p>Press “No hidden layer” above the map, then “One hidden layer”. The points are the same two noisy moons. The line gets about 86.5% of the 400 holdout points right. Eight tanh neurons bend the boundary around both tips and reach about 93.5%. The dotted line stays on the map as a reference, so you can see where the bend pays off.</p>

      <h2>How to read the map and the diagram</h2>
      <p>The background shows the predicted probability of class 1 in ten steps. Pale cells are places where the network is undecided, and the solid line marks a probability of 0.5. A circle around a point means the network puts it in the wrong class. Switch the map to the holdout points to see the mistakes on data that played no part in training.</p>
      <p>In the diagram, each line is one fitted weight. Width shows its size, and a dashed line is negative. Try one neuron with any curved activation: the boundary is straight again, because a single neuron can only react to one direction. The numbers under the map also count the weights and biases. The default network has 33 of them for 120 training points.</p>

      <h2>Watch the boundary form during training</h2>
      <p>Return to “One hidden layer” and press “Train from the start”. After about 10 epochs, where one epoch is one pass over the training points, the boundary is nearly a straight line and the holdout accuracy matches the linear model. The loss curve has a shelf there, near 0.37. Only later do the neurons take on different roles. By epoch 100 the curve is in place, and further training mostly sharpens it.</p>
      <p>That shelf is a practical warning. If you had stopped at 25 epochs, you could have decided that the network was no better than a line. A loss that has flattened for a while has not always finished falling.</p>

      <h2>Width, depth and unlucky starts</h2>
      <p>Choose the XOR quadrants, one hidden layer and two neurons, then press “New starting weights” a few times. Two neurons can solve this pattern, but some starts get stuck near 70% on the holdout points while others pass 90%. Use four neurons and the starts agree much better. Spare neurons make it more likely that some of them begin in a useful direction.</p>
      <p>The two spirals show what a second layer can do. With one layer of eight neurons and the default settings, holdout accuracy is about 78%. A second layer of eight takes it to about 95.5% in the same number of epochs, because its neurons combine bends that the first layer has already made. A single layer also improves if you train it for 400 epochs, so depth is one way to get there and not the only one.</p>

      <h2>Too many weights for too little data</h2>
      <p>Press “Overfit 30 points”. The two blobs overlap, and a straight line is close to the right answer: it gets 95% of the holdout points. The network has three layers of twelve neurons, which means 361 weights and biases for 30 points. The line misses two training points that landed on the wrong side. The network classifies all 30 correctly, and to do so it pushes a strip of class 1 deep into the area of class 0. On the holdout set it falls to about 88.5%.</p>
      <p>The accuracy hides part of the damage. The holdout log loss, which punishes confident mistakes, is about 0.46 at this setting. Now move L2 alpha to 0.1. The penalty keeps the weights small, the strip disappears, the two stray points count as errors again and the log loss drops to about 0.16. You can also lower the epochs to 50 or raise the number of training points to 200. Each remedy works on a different cause: the size of the weights, the time spent fitting noise, or the lack of evidence.</p>

      <h2>Choose the settings for your own data</h2>
      <p>Scale the features first. When we multiplied x1 of the default moons by 1000 and changed nothing else, holdout accuracy dropped from about 93.5% to about 72%. Then fit a linear model as a baseline, followed by one hidden layer. Tune alpha in factors of ten and judge it with <Link href="/docs/apis/utils/modelSelection">cross-validation</Link>, not with the training loss.</p>
      <p>For the activation, <code>relu</code> is the library default and <code>tanh</code> gives smooth boundaries on small problems like these. The <code>logistic</code> activation often needs more epochs: on the default moons it is still close to a line after 200. The <code>identity</code> activation keeps the boundary straight however many layers you stack, since a sum of sums is just another sum.</p>
      <p>Watch the number of updates too. This demo uses batches of 16 points and a learning rate of 0.01. The library defaults, taken from scikit-learn, use batches of up to 200 points and a rate of 0.001. With 120 rows that means one small step per epoch, and 200 epochs can end long before the network has settled: on the default moons these settings reach about 89%, and about 94.5% with <code>maxIter</code> at 2000.</p>
      <p>A neural network is often the wrong first choice for a few dozen rows, for columns that are mostly categories, or when you must explain each prediction. It also gives firm probabilities far from any training point. Look at the lower right corner of the default map: strong color, no data.</p>

      <h2>The same network in JavaScript</h2>
      <p>The class behind this page is <code>NeuralNetwork.MLPClassifier</code>. It follows the scikit-learn class of the same name, with camel case options such as <code>hiddenLayerSizes</code>, <code>learningRateInit</code> and <code>maxIter</code>.</p>
      <pre style={{ overflowX: 'auto' }}><code style={{ display: 'block', width: 'max-content', minWidth: '100%', padding: '0.9rem 1rem' }}>{code}</code></pre>
      <p>There are differences to know about. Only the Adam and SGD solvers exist, so there is no <code>lbfgs</code>, which scikit-learn users often pick for small data. There is no warm start. At least one hidden layer is required, so for zero layers the demo fits a single <code>identity</code> unit, which draws the same kind of line. Seeds do not reproduce scikit-learn’s random numbers, so expect similar results, not identical weights. The <Link href="/docs/apis/neural_network/mlpClassifier">MLPClassifier guide</Link> lists every option. For longer training in a web page, <Link href="/docs/apis/utils/asyncMode">async mode</Link> moves the work off the main thread.</p>
    </ToolPageLayout>
  );
}
