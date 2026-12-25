import { ExtraTreeClassifier } from '../extraTreeClassifier';
import fs from 'fs';
import path from 'path';

test('compare with sklearn', () => {
    const p = path.join(__dirname, '../../../test_data/extra_tree_classifier.json');
    const data = JSON.parse(fs.readFileSync(p, 'utf8'));
    // One random tree agrees with the fixture on 20% to 90% of the 10 rows. Over
    // 200 seeds the average is 0.70, here and for sklearn's own trees.
    let agreement = 0;
    for (let randomState = 0; randomState < 200; randomState++) {
        const clf = new ExtraTreeClassifier({ randomState });
        clf.fit(data.trainX, data.trainY);
        const pred = clf.predict(data.testX);
        agreement += pred.filter((label, i) => label === data.expected[i]).length / pred.length / 200;
    }
    expect(Math.abs(agreement - 0.7)).toBeLessThan(0.05);
});
