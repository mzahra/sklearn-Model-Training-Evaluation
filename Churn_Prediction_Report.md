# Customer Churn Prediction: Analysis Report

## Summary of Approach

This analysis used the Telco Customer Churn dataset (7,043 customers, 21 features) to build a K-Nearest Neighbors (KNN) model predicting whether a customer will churn.

**Preprocessing:** `TotalCharges` was converted from text to numeric (11 blank values were dropped), `customerID` was removed as a non-predictive identifier, binary categorical columns (gender, Partner, Dependents, PhoneService, PaperlessBilling) were mapped to 0/1, and multi-category columns (Contract, InternetService, PaymentMethod, and the add-on service columns) were one-hot encoded. The target (`Churn`) was converted to binary.

**Modeling:** Data was split 80/20 into train and test sets, stratified on the target with `random_state=42` to preserve the churn ratio in both sets. Because KNN relies on distance calculations, features were standardized with `StandardScaler` (fit on the training set only). A KNN classifier was trained and evaluated at K=5 as a baseline, then tuned by testing K values from 1 to 30 and using the elbow method (error rate vs. K) alongside precision/recall to select a final K.

## Model Performance Metrics

| Metric | Baseline (K=5) | Tuned (K=20-28) |
|---|---|---|
| Accuracy | 75.4% | ~78.3% |
| Precision | 53.7% | 58-61% |
| Recall | 53.7% | 51-57% |

**Confusion matrix (K=5, test set of 1,407 customers):**

| | Predicted: Stay | Predicted: Churn |
|---|---|---|
| **Actual: Stay** | 860 (TN) | 173 (FP) |
| **Actual: Churn** | 172 (FN) | 202 (TP) |

The model accuracy is about 78.25% for (20 < k < 28), but recall stays in 51-57% across the various K values, meaning the model still misses actual churners. Accuracy shows how useful the model is but recall is the metric that matters more for the business problem.

## Key Findings About Customer Churn

It seems the contract type is one of the strongest features, it shows the churn rate of 42.7% for the customers with contract type of month-to-month versus 11.3% for one-year and just 2.8% for two-year customers. Tenure is also close: churners average 18 months versus 38 months for loyal customers. Internet service type is also important, fiber customers churn at 41.9% versus 19% for DSL. The additional services such as online security, online backup, device protection and tech support are also important metrics to convince the customers to stay.

## Business Recommendations

The results suggest that the company should encourage month-to-month customers to switch to annual contracts by offering a discount, since this is likely to have the biggest impact on reducing churn. It should also focus on retaining customers during their first year, when the risk of churn is highest. Offering bundled or discounted Online Security and Tech Support to customers who are more likely to leave could also help improve retention. Finally, the company should review the pricing and service quality of its fiber optic plan, as customers using this service have a higher churn rate.

## Limitations and Future Improvements

**Limitations:**

This model still has some limitations. It correctly identifies only about 55% of customers who actually churn, so many at-risk customers may not receive retention offers. KNN does not provide feature importance, so the key churn factors were identified through manual analysis rather than the model itself. The model also becomes less reliable and slower with around 30 features after encoding, especially as the number of customers grows. In addition, the dataset is imbalanced (73% stay vs. 27% churn), and no techniques such as SMOTE or class weighting were used, which likely reduced the recall. The evaluation was based on a single train/test split without cross-validation, so the results may change with a different split. Finally, customer behavior can change over time because of factors like pricing or competition, so the model should be retrained regularly to maintain its performance.

**Future improvements:**
- Apply SMOTE or class weighting to address the class imbalance and improve recall.
- Compare KNN against models with built-in interpretability, such as Logistic Regression or Random Forest.
- Use k-fold cross-validation for a more robust performance estimate.
- Explore feature selection or dimensionality reduction (e.g., PCA) to reduce the curse-of-dimensionality effect.
- Tune the classification threshold or apply cost-sensitive learning to explicitly weigh the business cost of missed churners against false alarms.
- Incorporate additional data if available (e.g., support tickets, satisfaction surveys) to strengthen predictive signal.
- Establish a periodic retraining pipeline to keep the model current as customer behavior evolves.
