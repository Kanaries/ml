import type { Metadata } from 'next';
import Link from 'next/link';
import { ToolPageLayout, type ToolFaq } from '@/components/tools/ToolPageLayout';
import { WorkflowCalculator } from '@/components/tools/WorkflowCalculator';
import { SITE_URL, TOOLS_OG_IMAGE } from '@/lib/seo';

const siteUrl = SITE_URL;
const title = 'Outlier Calculator';
const seoTitle = 'Outlier Calculator — IQR, Z-Score, Grubbs & Isolation Forest';
const description =
    'Find outliers in CSV or number lists with IQR (1.5× Tukey fences), Z-score, Modified Z-score, Grubbs’ test, and multivariate Isolation Forest in your browser.';

export const metadata: Metadata = {
    title: { absolute: seoTitle },
    description,
    alternates: { canonical: `${siteUrl}/tools/outlier-calculator` },
    openGraph: {
        type: 'website',
        siteName: '@kanaries/ml',
        title: seoTitle,
        description,
        url: `${siteUrl}/tools/outlier-calculator`,
        images: [TOOLS_OG_IMAGE],
    },
    twitter: {
        card: 'summary_large_image',
        title: seoTitle,
        description,
        images: [TOOLS_OG_IMAGE.url],
    },
};

const faq: ToolFaq[] = [
    {
        question: 'How do you calculate an outlier with the 1.5 × IQR rule?',
        answer: 'Sort the observations, find the first quartile (Q1, 25th percentile) and third quartile (Q3, 75th percentile) using linear interpolation, compute IQR = Q3 − Q1, and flag any value strictly below Q1 − 1.5 × IQR or strictly above Q3 + 1.5 × IQR.',
    },
    {
        question: 'Which outlier detection rules are available in this calculator?',
        answer: 'You can compare five rules on the same dataset: IQR (1.5 × interquartile range), standard Z-score (|z| > 3 using population SD), Modified Z-score (|z| > 3.5 using MAD), two-sided Grubbs’ test (α = 0.05), and multivariate Isolation Forest powered by @kanaries/ml.',
    },
    {
        question: 'When should I use Grubbs’ test instead of IQR or Z-score?',
        answer: 'Use Grubbs’ test when you want a formal hypothesis test (G statistic vs critical value at α = 0.05) for a single most extreme outlier in an approximately normal sample. Use IQR or Modified Z-score for skewed distributions or multiple outliers, and Isolation Forest for multi-column CSV anomalies.',
    },
    {
        question: 'Why does a standard Z-score sometimes miss an obvious outlier?',
        answer: 'In small samples, one extreme value inflates both the sample mean and standard deviation—a phenomenon called masking. For example, in [10, 11, 12, 12, 13, 14, 15, 16, 17, 80], the value 80 has a population Z-score below 3, while IQR, Modified Z-score, and Grubbs’ test all flag it.',
    },
    {
        question: 'Can this tool detect multivariate outliers across multiple CSV columns?',
        answer: 'Yes. Select Isolation Forest in CSV mode and the calculator runs @kanaries/ml’s Ensemble.IsolationForest across all numeric columns (automatically excluding ID columns), surfacing rows whose joint feature combination is isolated quickly even when individual columns look normal.',
    },
    {
        question: 'Is my CSV uploaded to a server, and are flagged rows automatically deleted?',
        answer: 'No. Parsing, statistical tests, Isolation Forest training, and chart rendering run locally in your browser tab. Original rows are always preserved with an appended analysis_outlier boolean column so you can inspect data quality before deciding whether to keep, correct, or exclude a record.',
    },
];

const related = [
    {
        href: '/docs/guides/find-outliers-csv',
        title: 'How to Find Outliers in a CSV File Without Python',
        description:
            'Walk through CSV outlier detection with IQR, Z-score, and Modified Z-score while keeping original IDs intact.',
    },
    {
        href: '/docs/guides/outlier-methods',
        title: 'IQR vs Z-Score vs Isolation Forest: Compare the Same Dataset',
        description:
            'See why Tukey fences, mean-based Z-scores, and multivariate Isolation Forest disagree on real tabular data.',
    },
    {
        href: '/docs/apis/ensemble/iforest',
        title: 'Isolation Forest in JavaScript (@kanaries/ml API)',
        description:
            'Run client-side or Node.js multivariate anomaly detection with Ensemble.IsolationForest and reproducible seeds.',
    },
    {
        href: '/tools/linear-regression-calculator',
        title: 'Linear & Ridge Regression Calculator',
        description:
            'Check how extreme observations affect regression slopes, R², and residual plots on your CSV.',
    },
];

export default function Page() {
    return (
        <ToolPageLayout
            compact
            name={title}
            description={description}
            pathname="/tools/outlier-calculator"
            tool={<WorkflowCalculator kind="outlier" />}
            faq={faq}
            related={related}
        >
            <h2>Compare five outlier detection methods on the same dataset</h2>
            <p>
                An outlier is an observation that sits far away from the bulk of your sample—either because of a
                measurement or unit error, a rare legitimate event, or a mix of distinct populations. No single formula
                works for every dataset, so this browser-native outlier calculator lets you paste a raw number list or
                CSV table and switch immediately between five complementary methods: <strong>Tukey’s 1.5 × IQR rule</strong>,{' '}
                <strong>standard Z-score</strong>, <strong>Modified Z-score (MAD)</strong>,{' '}
                <strong>two-sided Grubbs’ test (α = 0.05)</strong>, and{' '}
                <strong>multivariate Isolation Forest</strong> powered by <code>@kanaries/ml</code>.
            </p>
            <p>
                Because every calculation runs locally inside your browser tab, you can audit sensitive financial,
                telemetry, laboratory, or survey CSV files without uploading a single row. Text identifiers, timestamps,
                and category columns stay attached to every observation, and exported CSV or JSON files append an explicit{' '}
                <code>analysis_outlier</code> flag instead of silently dropping records.
            </p>

            <h2>How each outlier formula works—and when to choose it</h2>
            <p>
                Choosing the right outlier rule depends on sample size, distribution symmetry, whether multiple extreme
                values may coexist, and whether anomalies live in one column or across interactions between columns:
            </p>
            <ul>
                <li>
                    <strong>IQR (Tukey’s fences, 1.5 × IQR):</strong> Computes the 25th percentile (Q1) and 75th
                    percentile (Q3) with linear interpolation, matching NumPy’s default quantile method. Any point below{' '}
                    <code>Q1 − 1.5 × (Q3 − Q1)</code> or above <code>Q3 + 1.5 × (Q3 − Q1)</code> is flagged. Because
                    quartiles ignore extreme tails, IQR is the safest general-purpose default for skewed metrics,
                    latencies, and small-to-medium CSV columns.
                </li>
                <li>
                    <strong>Z-score (|z| &gt; 3):</strong> Measures how many standard deviations each observation sits
                    from the arithmetic mean. Z-scores work well on large, roughly Gaussian samples, but in small samples
                    a single huge spike inflates both the mean and standard deviation and can mask itself.
                </li>
                <li>
                    <strong>Modified Z-score (|z| &gt; 3.5 using MAD):</strong> Replaces the mean with the median and
                    standard deviation with the median absolute deviation scaled by <code>0.6745</code> (Iglewicz &amp;
                    Hoaglin). It resists masking even when several outliers appear in the same column, though it becomes
                    undefined when more than half of the values are identical (MAD = 0).
                </li>
                <li>
                    <strong>Grubbs’ test (ESD test, two-sided α = 0.05):</strong> Computes{' '}
                    <code>G = max |xᵢ − x̄| / s</code> using the sample standard deviation (<code>ddof = 1</code>) and
                    compares it against the exact Student-t critical value{' '}
                    <code>G_crit = ((n − 1) / √n) · √(t² / (n − 2 + t²))</code> at significance level{' '}
                    <code>α / (2n)</code>. Grubbs’ test is the classic scientific and laboratory standard for checking
                    whether the single most extreme observation in an approximately normal sample is statistically
                    significant.
                </li>
                <li>
                    <strong>Isolation Forest (multivariate ML via @kanaries/ml):</strong> Builds an ensemble of random
                    partition trees across all numeric columns in your CSV (automatically ignoring ID columns). Anomalous
                    rows require fewer random splits to isolate than dense normal points, letting you catch unusual
                    combinations—such as a normal order count paired with an impossible total spend—that pass every
                    single-column rule.
                </li>
            </ul>

            <h2>Worked example: why methods disagree on the default dataset</h2>
            <p>
                Load the built-in sample of ten observations: nine routine values from 10 through 17 plus one extreme
                spike at 80. The linear-interpolated quartiles are <code>Q1 = 12</code> and <code>Q3 = 15.75</code>,
                giving <code>IQR = 3.75</code>, a lower fence of <code>6.375</code>, and an upper fence of{' '}
                <code>21.375</code>. IQR immediately flags <code>80</code>. Modified Z-score also flags <code>80</code>{' '}
                because the median (13.5) and MAD (2.0) stay anchored on the main cluster.
            </p>
            <p>
                Now switch to two-sided Grubbs’ test: the sample mean jumps to <code>20.0</code> and the sample standard
                deviation jumps to <code>21.20</code>, yielding <code>G = 2.8305</code> against the critical value{' '}
                <code>G_crit = 2.2900</code> for <code>n = 10</code> at <code>α = 0.05</code>—confirming <code>80</code>{' '}
                as a statistically significant outlier. By contrast, a strict population Z-score threshold of{' '}
                <code>|z| &gt; 3</code> misses <code>80</code> completely because in a 10-point sample the maximum
                achievable population Z-score is bounded by <code>√(n − 1) = 3.0</code>. Comparing multiple rules side by
                side prevents this classic masking trap.
            </p>

            <h2>How to review flagged rows responsibly</h2>
            <p>
                A statistical outlier flag is an invitation to investigate, never an automatic instruction to delete
                data. Start by exporting the full CSV with the <code>analysis_outlier</code> column and sorting flagged
                records to the top. Check for unit mismatches (grams entered as kilograms, cents entered as dollars),
                broken sensors, duplicate joins, or genuinely distinct subpopulations that belong in separate segments.
                If an extreme observation is valid and you are fitting a predictive model, inspect its leverage in the{' '}
                <Link href="/docs/guides/outliers-regression">How Outliers Change a Regression Line</Link> guide or switch
                to a robust estimator such as Huber or RANSAC regression in <code>@kanaries/ml</code>.
            </p>

            <h2>Quick decision table: picking the right outlier rule</h2>
            <p>
                When analysts ask which chart or rule is best for identifying outliers, the answer depends on both the
                shape of your column and how many features define normal behavior. Use the reference matrix below to
                match your dataset to the most reliable rule before exporting results:
            </p>
            <table>
                <thead>
                    <tr>
                        <th>Method</th>
                        <th>Best dataset profile</th>
                        <th>Handles skew &amp; multiple outliers</th>
                        <th>Main caveat</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td>IQR (1.5 × Tukey fences)</td>
                        <td>General CSV columns, skewed metrics, box plots</td>
                        <td>Yes — quartiles resist up to 25% tail contamination</td>
                        <td>Single column only; insensitive to joint multi-column anomalies</td>
                    </tr>
                    <tr>
                        <td>Z-score (|z| &gt; 3)</td>
                        <td>Large, symmetric, roughly normal samples</td>
                        <td>No — extreme values inflate mean and SD (masking)</td>
                        <td>Can miss obvious spikes when n ≤ 10 because |z| ≤ √(n − 1)</td>
                    </tr>
                    <tr>
                        <td>Modified Z-score (|z| &gt; 3.5)</td>
                        <td>Small-to-medium noisy series with several spikes</td>
                        <td>Yes — anchored on median and MAD</td>
                        <td>Undefined when MAD = 0 (more than half of rows identical)</td>
                    </tr>
                    <tr>
                        <td>Grubbs’ test (α = 0.05)</td>
                        <td>Lab, QA, and scientific samples testing one extreme value</td>
                        <td>No — formally tests only the single farthest observation</td>
                        <td>Assumes approximate normality; do not iterate blindly</td>
                    </tr>
                    <tr>
                        <td>Isolation Forest (ML)</td>
                        <td>Multi-column numeric CSVs (telemetry, orders, sensor logs)</td>
                        <td>Yes — isolates sparse combinations without Gaussian assumptions</td>
                        <td>Requires choosing a contamination budget; review scores before acting</td>
                    </tr>
                </tbody>
            </table>

            <h2>Common edge cases and how this calculator handles them</h2>
            <p>
                Real spreadsheets are rarely clean textbook arrays. To keep audits trustworthy, this browser tool guards
                against four silent failure modes that break simpler online calculators:
            </p>
            <ul>
                <li>
                    <strong>Missing values are never coerced to zero:</strong> Blank cells, text placeholders such as{' '}
                    <code>N/A</code>, or non-finite values raise a row-and-column error so missing measurements cannot
                    masquerade as genuine zeros or distort quartiles and standard deviations.
                </li>
                <li>
                    <strong>Zero dispersion is reported explicitly:</strong> If every row has the same value, IQR flags
                    no outliers, whereas Z-score and Grubbs’ test clearly report that standard deviation is zero instead
                    of dividing by zero. Likewise, Modified Z-score explains when MAD equals zero and recommends
                    switching to IQR.
                </li>
                <li>
                    <strong>Text identifiers stay intact:</strong> Leading-zero IDs such as <code>001</code>, quoted
                    descriptions containing commas, and formula-like strings are preserved safely on CSV export with
                    spreadsheet formula-injection protection.
                </li>
                <li>
                    <strong>Chart vs multivariate visibility:</strong> In Isolation Forest mode, the calculator trains
                    across every numeric feature column (excluding ID columns), while plotting the selected value column
                    so you can visually trace which records were isolated by their joint feature profile.
                </li>
            </ul>

            <h2>Reproduce the results in JavaScript or Python</h2>
            <p>
                Every run generates ready-to-copy JavaScript and Python code embedding your active data and rule—from
                dependency-free IQR and SciPy Grubbs’ test snippets to full{' '}
                <code>Ensemble.IsolationForest</code> (<code>@kanaries/ml</code>) and{' '}
                <code>sklearn.ensemble.IsolationForest</code> pipelines. Continue with{' '}
                <Link href="/docs/guides/find-outliers-csv">How to Find Outliers in a CSV File Without Python</Link> or{' '}
                <Link href="/docs/guides/outlier-methods">
                    IQR vs Z-Score vs Isolation Forest: Compare the Same Dataset
                </Link>{' '}
                for deeper production guidance.
            </p>
        </ToolPageLayout>
    );
}
