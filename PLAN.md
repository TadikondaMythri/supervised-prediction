# Comparison plan

Use the 13 chemical measurements in scikit-learn's Wine data to predict cultivar. Use 20 invented trips to estimate minutes from distance in kilometres. Python, NumPy and scikit-learn suffice.

1. Run the supplied Iris, diabetes and straight-line examples separately. Preserve their output.
2. Reserve 20% of each dataset with seed 42. Stratify Wine by cultivar. Save the first development run with mean and majority baselines before adding candidates.
3. Use four shuffled folds for 16 trips and five stratified shuffled folds for Wine. Reuse the same folds within each dataset. Compare linear and degree-two regression against the mean. Compare scaled logistic regression, KNN (5 then 3 neighbours) and RBF SVM against the majority label.
4. Choose the lowest mean absolute error in minutes and highest mean macro F1. Resolve exact ties by list order. Refit each winner on its full development set and evaluate only the winners on held-out rows.
5. Save fold scores, predictions and a test report. Check split integrity, prediction shapes, labels, metrics and invalid inputs. Inspect the largest time error.
