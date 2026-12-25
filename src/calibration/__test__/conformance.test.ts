import { runEstimatorConformance } from '../../__test__/conformance/harness';
import { CalibratedClassifierCV } from '../calibratedClassifierCV';
import { GaussianNB } from '../../bayes';


runEstimatorConformance([
    {
        name: 'CalibratedClassifierCV',
        kind: 'classifier',
        dataset: 'multiclass',
        // GaussianNB is deterministic; StratifiedKFold without shuffle is too.
        create: () => new CalibratedClassifierCV({ estimator: new GaussianNB(), cv: 3 }),
    },
]);
