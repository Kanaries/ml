import type { Metadata } from 'next';
import Link from 'next/link';
import { ToolPageLayout, type ToolFaq } from '@/components/tools/ToolPageLayout';
import { WorkflowCalculator } from '@/components/tools/WorkflowCalculator';
import { SITE_URL } from '@/lib/seo';

const siteUrl = SITE_URL;
const title = 'Quadratic Regression Calculator';
const seoTitle = 'Quadratic Regression Calculator — Equation, Vertex & R², Free';
const description =
    'Fit a quadratic parabola y = ax² + bx + c to CSV data in your browser. Get exact coefficients a, b, c, vertex (h, k), R², holdout RMSE, residuals, and JS/Python code.';
const ogImage = {
    url: `${siteUrl}/tools/quadratic-regression-calculator/opengraph-image`,
    width: 1200,
    height: 630,
    alt: 'Quadratic Regression Calculator — Equation, Vertex & R²',
};

export const metadata: Metadata = {
    title: { absolute: seoTitle },
    description,
    alternates: { canonical: `${siteUrl}/tools/quadratic-regression-calculator` },
    openGraph: {
        type: 'website',
        siteName: '@kanaries/ml',
        title: seoTitle,
        description,
        url: `${siteUrl}/tools/quadratic-regression-calculator`,
        images: [ogImage],
    },
    twitter: {
        card: 'summary_large_image',
        title: seoTitle,
        description,
        images: [ogImage.url],
    },
};

const faq: ToolFaq[] = [
    {
        question: 'How does quadratic regression find a, b, and c?',
        answer: 'Quadratic regression solves ordinary least squares for the degree-2 model y = ax² + bx + c by minimizing the sum of squared vertical residuals Σ(yᵢ − ŷᵢ)². Internally, this calculator centers and scales X before fitting in @kanaries/ml for numerical stability, then algebraically converts the fitted curve back into exact standard coefficients a, b, and c.',
    },
    {
        question: 'How is the vertex (h, k) calculated from the quadratic equation?',
        answer: 'For any parabola y = ax² + bx + c with a ≠ 0, the turning point (minimum if a > 0, maximum if a < 0) occurs at h = −b / (2a) and k = a·h² + b·h + c. The calculator displays (h, k) automatically in the summary cards.',
    },
    {
        question: 'How do I know if quadratic regression is better than linear regression?',
        answer: 'Compare both the residual plot and holdout RMSE. If a linear fit leaves a clear U-shaped or arch-shaped residual pattern and the degree-2 model lowers holdout RMSE meaningfully while flattening residuals around zero, a quadratic term captures genuine curvature.',
    },
    {
        question: 'Can I predict Y for a new X value?',
        answer: 'Yes. After running the fit, enter any numeric X in the Predict Y at X box to compute ŷ immediately. Keep in mind that quadratic curves grow or bend sharply outside the observed X interval, so extrapolation far beyond your sample range should be treated cautiously.',
    },
    {
        question: 'When should I switch to higher-degree polynomial regression?',
        answer: 'Stick to quadratic regression when your curve has a single bend or turning point (such as projectile motion, diminishing returns, or U-shaped cost curves). If residuals still show an S-shape or multiple inflection points, open the Polynomial Regression Calculator to compare degrees 1 through 6 on holdout error.',
    },
];

const related = [
    {
        href: '/tools/polynomial-regression-calculator',
        title: 'Polynomial Regression Calculator (Degrees 1–6)',
        description: 'Compare linear, quadratic, cubic, and higher-degree curves using holdout RMSE and residual plots.',
    },
    {
        href: '/tools/linear-regression-calculator',
        title: 'Linear & Ridge Regression Calculator',
        description: 'Check whether a straight-line OLS or L2-regularized Ridge model already explains your CSV data.',
    },
    {
        href: '/docs/guides/choose-polynomial-degree',
        title: 'How to Choose a Polynomial Degree Without Overfitting',
        description: 'Learn how to balance curvature against variance with holdout error instead of training R² alone.',
    },
    {
        href: '/docs/apis/linear/polynomialRegression',
        title: 'PolynomialRegression in JavaScript (@kanaries/ml)',
        description: 'Use Linear.PolynomialRegression directly in browser or Node.js TypeScript apps.',
    },
];

export default function Page() {
    return (
        <ToolPageLayout
            compact
            name={title}
            description={description}
            pathname="/tools/quadratic-regression-calculator"
            tool={<WorkflowCalculator kind="quadratic" />}
            faq={faq}
            related={related}
        >
            <h2>Fit an exact parabola y = ax² + bx + c directly in your browser</h2>
            <p>
                Quadratic regression models a curved relationship between an input variable <code>x</code> and a
                continuous target <code>y</code> using a second-degree polynomial equation{' '}
                <code>y = ax² + bx + c</code>. It is the natural next step whenever a scatter plot curves upward or
                downward with a single bend—common in physics trajectories, dose–response experiments, pricing
                elasticity, manufacturing tolerances, and diminishing-returns curves.
            </p>
            <p>
                Paste two-column or multi-column CSV data above, pick your <strong>X</strong> and <strong>Y</strong>{' '}
                columns, and click <strong>Calculate results</strong>. Everything runs client-side with{' '}
                <code>@kanaries/ml</code> without uploading your spreadsheet: you immediately receive the exact standard
                equation (<code>a</code>, <code>b</code>, and <code>c</code>), parabola vertex <code>(h, k)</code>,
                full-data <strong>R²</strong> and <strong>RMSE</strong>, an 80/20 <strong>Holdout RMSE</strong> sanity
                check, fitted curve and residual plots, an instant single-point predictor, and reproducible JavaScript
                and Python code.
            </p>

            <h2>How quadratic least-squares fitting works under the hood</h2>
            <p>
                Naive quadratic calculators form raw normal equations directly in <code>x</code> and <code>x²</code>.
                When <code>x</code> values are large (for example calendar years like 2015–2026 or timestamps), squaring{' '}
                <code>x</code> creates poorly conditioned matrices that lose floating-point precision. To prevent
                numerical drift, this tool follows the exact standardized pipeline recommended in scientific computing:
            </p>
            <ol>
                <li>
                    <strong>Standardize the predictor:</strong> Compute the mean <code>μ</code> and population standard
                    deviation <code>σ</code> of <code>x</code>, then transform to <code>z = (x − μ) / σ</code>.
                </li>
                <li>
                    <strong>Solve least squares in standardized space:</strong> Expand features <code>[z, z²]</code>{' '}
                    and fit ordinary least squares via <code>Linear.LinearRegression</code> in <code>@kanaries/ml</code>{' '}
                    to obtain well-conditioned coefficients <code>c₀ + c₁z + c₂z²</code>.
                </li>
                <li>
                    <strong>Recover exact standard coefficients:</strong> Expand algebraically back to original units so{' '}
                    <code>a = c₂ / σ²</code>, <code>b = c₁ / σ − 2c₂μ / σ²</code>, and{' '}
                    <code>c = c₀ − c₁μ / σ + c₂μ² / σ²</code>.
                </li>
                <li>
                    <strong>Locate the vertex:</strong> Whenever <code>a ≠ 0</code>, compute the exact extremum{' '}
                    <code>h = −b / (2a)</code> and <code>k = ah² + bh + c</code>. Positive <code>a</code> means the
                    parabola opens upward (minimum at the vertex); negative <code>a</code> means it opens downward
                    (maximum at the vertex).
                </li>
            </ol>

            <h2>Worked example with the default dataset</h2>
            <p>
                The default sample contains 15 rows following <code>y = 2x² + 3x + 5</code> for <code>x = 0, 1, …, 14</code>.
                Running the calculator recovers <code>a = 2</code>, <code>b = 3</code>, and <code>c = 5</code> with{' '}
                <code>R² = 1</code>, <code>RMSE = 0</code>, <code>Holdout RMSE = 0</code>, and vertex{' '}
                <code>(−0.75, 3.875)</code>. Evaluating at <code>x = 3.5</code> predicts{' '}
                <code>2(3.5)² + 3(3.5) + 5 = 40</code>. Try perturbing one or two rows to see how noise appears in the
                residual chart and widens the gap between training RMSE and holdout RMSE.
            </p>

            <h2>Reading R², holdout RMSE, and residual plots</h2>
            <p>
                Adding a squared term <code>x²</code> can never decrease training <code>R²</code>—even when the true
                relationship is purely linear plus random noise. That is why this calculator pairs every fit with two
                diagnostic checks that static calculators omit:
            </p>
            <ul>
                <li>
                    <strong>Residual plot (observed − predicted):</strong> A healthy quadratic fit scatters residuals
                    randomly around zero across the full range of <code>x</code>. A leftover S-curve suggests a cubic
                    model or nonlinear transform; a single huge residual spike suggests checking your data in the{' '}
                    <Link href="/tools/outlier-calculator">Outlier Calculator</Link>.
                </li>
                <li>
                    <strong>Fixed 80/20 Holdout RMSE:</strong> Every fifth row (rows 1, 6, 11, …) is held out while a
                    separate quadratic model fits scaling and coefficients on the remaining 80% of rows. Compare this
                    holdout RMSE against degree 1 (linear) and degree 3 (cubic) in the{' '}
                    <Link href="/tools/polynomial-regression-calculator">Polynomial Regression Calculator</Link> to
                    verify that curvature improves out-of-sample accuracy rather than memorizing noise.
                </li>
            </ul>

            <h2>Cautions on extrapolation and time series</h2>
            <p>
                Parabolas accelerate quadratically outside the observed domain of <code>x</code>. Even a tight fit with{' '}
                <code>R² = 0.99</code> inside <code>x ∈ [0, 14]</code> can diverge unrealistically at <code>x = 30</code>{' '}
                if the underlying physical or business process saturates or follows an exponential growth curve. For
                chronological forecasting, always validate on a forward time split rather than interleaved holdout rows.
            </p>

            <h2>Comparing linear, quadratic, and cubic regression models</h2>
            <p>
                Students and analysts often wonder whether a dataset truly warrants a quadratic curve instead of a
                straight line or a higher-order cubic fit. A practical workflow is to test all three degrees on the exact
                same holdout split and inspect both error reduction and residual structure:
            </p>
            <table>
                <thead>
                    <tr>
                        <th>Model</th>
                        <th>Equation</th>
                        <th>Shape &amp; turning points</th>
                        <th>When to prefer it</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td>Linear (degree 1)</td>
                        <td><code>y = mx + b</code></td>
                        <td>Constant slope, zero bends</td>
                        <td>Residuals are flat and quadratic holdout RMSE does not improve meaningfully</td>
                    </tr>
                    <tr>
                        <td>Quadratic (degree 2)</td>
                        <td><code>y = ax² + bx + c</code></td>
                        <td>Single symmetric bend with vertex <code>(h, k)</code></td>
                        <td>Clear arch or U-shape, diminishing returns, projectile/acceleration laws</td>
                    </tr>
                    <tr>
                        <td>Cubic (degree 3)</td>
                        <td><code>y = ax³ + bx² + cx + d</code></td>
                        <td>Up to two bends and one inflection point</td>
                        <td>S-shaped curves where quadratic residuals still oscillate systematically</td>
                    </tr>
                </tbody>
            </table>

            <h2>Interpreting the quadratic equation parameters in practice</h2>
            <p>
                Each coefficient in <code>y = ax² + bx + c</code> carries a concrete geometric meaning that helps you
                sanity-check your fit before publishing charts or embedding predictions in an application:
            </p>
            <ul>
                <li>
                    <strong>Curvature coefficient <code>a</code>:</strong> Controls both the direction and steepness of
                    the bend. If <code>a</code> is very close to zero compared with the scale of <code>y</code>, the
                    quadratic term may be fitting noise and a simpler linear model in the{' '}
                    <Link href="/tools/linear-regression-calculator">Linear &amp; Ridge Regression Calculator</Link> will
                    generalize better.
                </li>
                <li>
                    <strong>Linear slope at origin <code>b</code> and intercept <code>c</code>:</strong> Together with{' '}
                    <code>a</code>, <code>b</code> shifts the horizontal location of the vertex{' '}
                    <code>h = −b / (2a)</code>, while <code>c</code> is the fitted value at <code>x = 0</code>. When{' '}
                    <code>x = 0</code> lies far outside your measured range (such as years or temperatures in Kelvin),
                    avoid over-interpreting <code>c</code> on its own—focus on fitted predictions inside the observed
                    domain.
                </li>
                <li>
                    <strong>Exporting full precision for production code:</strong> Displayed summary stats round to six
                    significant figures for readability. Whenever you embed the curve in a browser app, Edge function, or
                    research notebook, copy the generated JavaScript or Python code or download the analysis JSON so you
                    preserve full floating-point precision and standardization parameters.
                </li>
            </ul>

            <h2>Reproduce the fit in JavaScript or Python</h2>
            <p>
                Expand the code panel below the results table to copy a self-contained script embedding your dataset—in
                TypeScript/JavaScript using <code>@kanaries/ml</code> or in Python using{' '}
                <code>scikit-learn</code> (<code>StandardScaler</code> + <code>PolynomialFeatures(2)</code> +{' '}
                <code>LinearRegression</code>). Read{' '}
                <Link href="/docs/guides/choose-polynomial-degree">
                    How to Choose a Polynomial Degree Without Overfitting
                </Link>{' '}
                or explore the{' '}
                <Link href="/docs/apis/linear/polynomialRegression">PolynomialRegression API reference</Link> to wire
                quadratic modeling directly into browser dashboards or Node.js services.
            </p>
        </ToolPageLayout>
    );
}
