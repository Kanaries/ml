import { DecisionTreeClassifier } from './decisionTreeClassifier';
import { DecisionTreeRegressor } from './decisionTreeRegressor';
import { ExtraTreeRegressor } from './extraTreeRegressor';
import { ExtraTreeClassifier } from './extraTreeClassifier';
export type { DecisionTreeProps } from './decisionTreeClassifier';
export type { DecisionTreeRegressorProps } from './decisionTreeRegressor';
export type { ExtraTreeProps } from './extraTreeClassifier';
export type { ExtraTreeRegressorProps } from './extraTreeRegressor';

export { DecisionTreeClassifier, DecisionTreeRegressor, ExtraTreeClassifier, ExtraTreeRegressor };
export { treeImportances, normalizedTreeImportances, averageImportances, weightedImportances } from './featureImportances';
