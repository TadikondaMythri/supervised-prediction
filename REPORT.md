# Delivery times and wine cultivars

## How the comparison works

With seed 42, each dataset reserves 20% of its rows before model fitting. Wine uses stratification to preserve class proportions. All candidates for a dataset use identical development folds. Each row serves as validation data once. The tables show the unweighted mean and range of fold scores. Only the selected model is refitted on the full development set and scored on reserved rows.

## How far off are the delivery estimates?

The 20 hand-written pairs in [compare.py](compare.py) give distance in kilometres and elapsed minutes. The mean predictor ignores distance. Linear regression adds a constant number of minutes per kilometre. The quadratic pipeline also uses distance squared, allowing the slope to change.

**16 development rows · 4 folds · 4 held-out rows**

| Predictor | Mean absolute error (min) ↓ | Fold range (min) |
|---|---:|---:|
| Training mean | 11.927 | 10.875–13.250 |
| **Linear regression** | **1.617** | 0.711–2.430 |
| Quadratic regression | 1.705 | 1.460–2.078 |

Linear regression reduced validation error by 10.31 minutes against the mean. Its lead over the quadratic model was only 0.088 minutes, about five seconds. The quadratic model had a narrower range across folds. With four validation rows per fold, the small lead is weak evidence of a lasting advantage.

The selected linear model had a **held-out MAE of 2.202 minutes**. The largest miss was the 2 km trip. The model predicted 11.31 minutes for a trip that took 15, an underestimate of 3.69 minutes. The development distances started at 3 km. Both the 1 km and 2 km predictions therefore extended beyond the observed training range.

## Which cultivar does a wine belong to?

The built-in Wine data contain 178 observations. The 13 inputs are alcohol, malic acid, ash, alkalinity of ash, magnesium, total phenols, flavanoids, nonflavanoid phenols, proanthocyanins, colour intensity, hue, the OD280/OD315 ratio and proline. The target is cultivar 0, 1 or 2.

**142 development rows · 5 stratified folds · 36 held-out rows**

| Predictor | Mean macro F1 ↑ | Fold range |
|---|---:|---:|
| Majority class | 0.1909 | 0.1880–0.1951 |
| Logistic regression | 0.9796 | 0.9316–1.0000 |
| KNN, k = 5 | 0.9512 | 0.8936–1.0000 |
| KNN, k = 3 | 0.9387 | 0.8936–0.9666 |
| **RBF SVM** | **0.9865** | 0.9633–1.0000 |

Macro F1 averages the class F1 scores equally. The majority rule gives a baseline. Logistic regression uses linear boundaries, KNN uses local votes and the RBF SVM allows curved boundaries. Each learned classifier fits its scaler inside each training fold, so validation rows cannot influence feature scaling.

Changing only the neighbour count from 5 to 3 reduced mean macro F1 by 0.0125. The SVM led logistic regression by 0.0068. Their fold ranges overlap, so the ranking could change with another split.

The SVM achieved **0.9710 held-out macro F1 and 97.22% accuracy**. Its single error was row 130, a cultivar 2 wine labelled as 1. The data do not explain the cause of this error.

## Evidence

Row IDs are zero-based positions within each dataset. The score column in [validation.csv](outputs/validation.csv) contains MAE for Delivery and macro F1 for Wine. Compare validation IDs within a fold to verify equal inputs. The [prediction log](outputs/predictions.csv) contains the actual and predicted values. The kilometre field is blank for Wine.

The [checks](outputs/test_report.csv) include single inputs and empty batches. Both selected estimators returned a one-element array for one row and raised ValueError for an empty batch. The separate [walkthrough](walkthrough/results.txt) illustrates the APIs on other inputs. Its test scores played no role in selection.
