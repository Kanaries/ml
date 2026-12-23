import { runEstimatorConformance } from '../../__test__/conformance/harness';
import { LogisticRegression } from '../../linear/logisticRegression';
import { OneVsRestClassifier } from '../oneVsRest';
import { OneVsOneClassifier } from '../oneVsOne';

runEstimatorConformance([
    {
        name: 'OneVsRestClassifier',
        kind: 'classifier',
        dataset: 'multiclass',
        create: () => new OneVsRestClassifier({ estimator: new LogisticRegression() }),
    },
    {
        name: 'OneVsOneClassifier',
        kind: 'classifier',
        dataset: 'multiclass',
        create: () => new OneVsOneClassifier({ estimator: new LogisticRegression() }),
    },
]);
