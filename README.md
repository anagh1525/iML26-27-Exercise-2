# iML Exercise 2 · Feature effects from underfit to overfit

Does the explanation of a prediction change when the model learns too little or memorizes a small sample? We train three neural network regressors on each of two datasets. We compare their predictions on unseen observations, then examine whether the models agree on the **direction and size** of a feature effect.

## Datasets

| Dataset | Prediction target | Features examined in the plots |
|---|---|---|
| [Bike Sharing Demand, OpenML 42712](https://www.openml.org/d/42712) | Number of bikes rented in an hour | Hour of day, temperature and humidity |
| [Palmer Penguins](https://allisonhorst.github.io/palmerpenguins/) | Penguin body mass in grams | Flipper length, bill length and bill depth, all in millimetres |

Hourly bike demand gives us a practical question about when to supply bikes. The penguin measurements let us ask whether models agree on how body mass varies with flipper length. Training uses the available bike predictors and includes species, sex and island alongside the three penguin measurements. The penguin loader drops incomplete records for the selected variables. Both loaders encode categorical predictors numerically.

## Experiment design

For each dataset we use the same random 75% training and 25% test split for all three models (seed 0). Each model is a scikit-learn MLPRegressor with standardized inputs and target.

| Model | Training setup | Purpose |
|---|---|---|
| mlp_underfit | One hidden neuron | Check which patterns a low-capacity model misses. |
| mlp_fit | Two hidden layers of 64 neurons each, with early stopping | Learn nonlinear patterns and check how well they generalize. |
| mlp_overfit | Two hidden layers of 256 neurons each, no weight regularization, trained on 20 sampled training rows | Check how memorizing a small sample affects explanations. |

We evaluate predictive fit using R². A score of 1 means perfect predictions. A score of 0 matches the squared error of predicting the evaluation set’s mean. The overfit model’s training score uses the 20 examples it saw. All three test scores use the same held-out rows within each dataset.

## Output

![Centered effects of hour, temperature and humidity on predicted hourly rentals](results/effects_bike_sharing.png)

![Centered effects of flipper length, bill length and bill depth on predicted body mass](results/effects_palmer_penguins.png)

## Interpretation

On both datasets, the one-neuron model has the lowest training score. The 64-neuron-per-layer model achieves the best test score. The largest network fits its 20 training examples almost perfectly, yet loses substantial accuracy on unseen data. Both sample size and network capacity change in this comparison, so their individual contributions cannot be isolated.

### How to read the graphs

Each panel is a centered partial dependence plot (PDP). For each value on the horizontal axis, we set that feature to the same value for every test observation, keep the other inputs as recorded, and average the predictions. We subtract each curve’s mean over its grid. The vertical axis therefore shows a deviation in rentals or grams. Subtracting two points on the same curve gives the predicted change between those feature values.

### Bike Sharing

From 18:00 to 21:00, the well-fit model predicts about **210 fewer rentals**, while the underfit and overfit models predict increases of about **21** and **13**. A bike operator using either rising curve could schedule extra bikes after the predicted evening peak. The output also reports roughness, the mean absolute change between adjacent slopes after scaling both axes by their ranges. For hour, the overfit curve has lower roughness (0.021) than the well-fit curve (2.430). A smooth curve can miss a peak that matters for planning.

### Palmer Penguins

From 215 to approximately 225 mm of flipper length, predicted mass rises by about **65 g** for the underfit model and **125 g** for the well-fit model. It falls by about **95 g** for the overfit model. Someone interpreting the last curve could infer a reversal among long-flippered penguins. That conclusion changes with the training setup. PDPs describe model predictions, and varying one measurement while holding species and other measurements fixed can produce uncommon combinations. These curves alone cannot establish a biological cause.

## Reproduce the results

From the repository root, with a Python 3.10+ virtual environment active, run:

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
python -m scripts.run_experiment
```

The first run downloads the datasets into the local data cache. The script saves the files below and displays both figures with Matplotlib when a graphical backend is available.

| File in results/ | Contents |
|---|---|
| scores.csv | 18 rows covering two datasets, three models and three features per dataset. Model-level train and test R² repeat across features. Roughness is calculated per curve. |
| curves.csv | Feature grid values and centered predicted effects for every plotted line. |
| effects_bike_sharing.png | Three panels showing predicted hourly rentals. |
| effects_palmer_penguins.png | Three panels showing predicted body mass. |


