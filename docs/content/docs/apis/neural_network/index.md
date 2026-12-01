---
title: Neural Network Models in JavaScript
description: Train MLPClassifier, MLPRegressor, and BernoulliRBM neural models in JavaScript and TypeScript with @kanaries/ml for browser, Node.js, and edge pipelines.
---

# Neural Network Models in JavaScript

## Module overview

The Neural Network module in `@kanaries/ml` provides lightweight, zero-dependency feedforward networks and representation learners designed for classical tabular datasets. Rather than pulling in a heavy GPU tensor stack for small-to-medium numeric tables, you can train multi-layer perceptrons (`MLPClassifier`, `MLPRegressor`) or binary feature learners (`BernoulliRBM`) directly inside your JavaScript application.

This module is a strong fit when:

- Your tabular features exhibit nonlinear interactions that linear models struggle to capture.
- You need a portable neural classifier or regressor that serializes to JSON (`toJSON()` / `loadModel()`) and runs in browser tabs, Node.js APIs, or edge functions.
- You want unsupervised binary latent feature extraction with `BernoulliRBM` ahead of a downstream linear model.

## JavaScript implementation

`@kanaries/ml` implements `MLPClassifier`, `MLPRegressor`, and `BernoulliRBM` in pure TypeScript under the `NeuralNetwork` namespace. Both MLP estimators follow scikit-learn's stochastic optimization path (`adam` and `sgd` solvers, `relu` / `tanh` / `logistic` / `identity` activations, L2 regularization `alpha`, and optional early stopping) and work seamlessly inside [`Pipeline`](/docs/apis/pipeline) and [`ColumnTransformer`](/docs/apis/pipeline/column-transformer).

If you need GPU-accelerated CNNs, vision transformers, or large embedding models, use TensorFlow.js or ONNX Runtime Web and pair their embeddings with `@kanaries/ml` for fast downstream tabular modeling.

## Quick navigation

- [MLPClassifier](mlpClassifier): binary and multiclass feedforward neural classifier with `predictProba()` and Adam/SGD solvers.
- [MLPRegressor](mlpRegressor): nonlinear feedforward neural regressor with squared loss and validation R² early stopping.
- [Bernoulli RBM](bernoulliRBM): unsupervised latent binary feature extractor trained with contrastive divergence.

## Detailed module guide

### How to choose an estimator

1. Start with [MLPClassifier](mlpClassifier) for nonlinear binary or multiclass classification on scaled tabular inputs.
2. Choose [MLPRegressor](mlpRegressor) when continuous targets depend nonlinearly on multiple numeric features.
3. Use [Bernoulli RBM](bernoulliRBM) when your inputs are binary or binarized and you want compact latent features before a downstream classifier.

### JavaScript deployment notes

- Always pair `MLPClassifier` and `MLPRegressor` with `utils.Preprocessing.StandardScaler` inside a [`Pipeline`](/docs/apis/pipeline) so gradients converge cleanly.
- Set `randomState` for deterministic training and benchmark against simpler baselines like `Linear.LogisticRegression`, `Linear.RidgeRegression`, or `Ensemble.HistGradientBoostingClassifier`.
- Offload larger browser training loops with [`utils.asyncMode`](/docs/apis/utils/asyncMode) to keep UI rendering smooth.
