# Model Card

For additional information see the Model Card paper: https://arxiv.org/pdf/1810.03993.pdf

## Model Details

The model is a scikit-learn `RandomForestClassifier` (scikit-learn 1.7.2, Python 3.13) with 200 trees, a maximum depth of 16, at least two samples per leaf and `random_state=42`. It was trained in December 2026 for the Udacity Machine Learning DevOps Engineer Nanodegree. The eight categorical features are one-hot encoded with an `OneHotEncoder` (`handle_unknown="ignore"`). The six numeric features are passed through unchanged. The label is binarized with a `LabelBinarizer`. The model, encoder and label binarizer are stored in `model/model.pkl`, `model/encoder.pkl` and `model/lb.pkl`.

## Intended Use

The model predicts whether a person's yearly income is above $50K (`>50K`) or not (`<=50K`) from 14 demographic and employment attributes. It is meant for teaching: it demonstrates training, slice-based evaluation, testing, CI/CD and serving through a FastAPI REST API. It must not be used for real decisions about individuals, such as hiring, credit, insurance or benefits.

## Training Data

The data is the UCI Census Income ("Adult") dataset (https://archive.ics.uci.edu/dataset/2/adult), extracted from the 1994 US Census database. It has 32,561 rows with 14 features and the `salary` label. 24,720 rows (75.9 %) are `<=50K` and 7,841 rows (24.1 %) are `>50K`. Every field in the raw file had a leading space. These spaces were removed with `starter/clean_data.py`, and the column names were kept unchanged. Missing values appear as `?` in `workclass`, `occupation` and `native-country`. They are kept as their own category. A stratified 80/20 split (`random_state=42`) gave 26,048 training rows.

## Evaluation Data

The evaluation data is the remaining 20 % of the stratified split: 6,513 rows with the same class balance as the full dataset. It is processed with the encoder and label binarizer fitted on the training data.

## Metrics

The model was evaluated with precision, recall and F1 for the positive class (`>50K`). On the 6,513 test rows the model achieves:

| Metric    | Value  |
|-----------|--------|
| Precision | 0.7928 |
| Recall    | 0.5880 |
| F1        | 0.6752 |

The same metrics were computed on slices of the test data, one slice for each value of every categorical feature. All results are in `slice_output.txt`. Some examples are F1 0.6531 for women and 0.6789 for men, F1 0.6405 for the `Black` slice and 0.6792 for the `White` slice, and F1 0.8730 for `Masters` but 0.3653 for `HS-grad`. If a slice has no positive labels or no positive predictions, the metric functions use `zero_division=1`. This is why some small slices report precision or recall of exactly 1.0, and those values should not be read as good performance.

## Ethical Considerations

The data contains sensitive attributes (race, sex, native country, marital status and relationship), and the model uses them directly as features. Its performance differs between groups. Recall is 0.5224 for women and 0.6002 for men, so the model misses more high-income women than men. Recall is 0.3333 for the small `Amer-Indian-Eskimo` slice (73 rows). The data is from 1994 and reflects income gaps and sampling choices from that time. Predictions could reinforce existing bias if they were used to make decisions about people.

## Caveats and Recommendations

The model has a precision of about 0.79 but finds only about 59 % of the people earning more than $50K. If missing a high earner is costly, lower the decision threshold or use class weighting. Many slices are small (for example `Preschool` has 9 rows and `race = Other` has 45 rows), so their metrics are unreliable. The $50K threshold has not been adjusted for inflation since 1994. Before any real use, retrain on current data, run a fairness audit (for example with Aequitas), consider removing or constraining the protected attributes, and re-check the slice metrics after every retraining.
