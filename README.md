# Diabetes prediction with few patients

Predicts whether a patient has diabetes from eight measurements, using a dataset of only 768 patients.

Balancing the training data with SMOTE raised the share of diabetic patients found from **69% to 76%**.

![Diabetic patients found by each model](images/recall.png)

## Why recall matters here

Missing a diabetic patient is worse than sending a healthy one for another test. So the models are compared on recall for the diabetic class, not on accuracy alone.

## Results

154 test patients, 55 of them diabetic.

| Model | Accuracy | Recall (diabetic) | Precision (diabetic) |
| --- | --- | --- | --- |
| SVM | 73.4% | 0.60 | 0.63 |
| Random forest | 76.0% | 0.69 | 0.66 |
| **Random forest with SMOTE** | **76.6%** | **0.76** | 0.65 |

## How it works

1. **Hidden missing values:** glucose, blood pressure, skin thickness, insulin and BMI contain zeros that no living patient can have. They are replaced with the median of the column.
2. **Split:** 80% for training, 20% for testing.
3. **Outliers:** extreme values are capped with the IQR rule, using limits from the training data.
4. **Scaling:** a `StandardScaler` fitted on the training data only.
5. **Balancing:** SMOTE creates extra diabetic examples, in the training data only.

The notebook ends with a function that takes one patient's measurements and returns a prediction.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook Project2.ipynb
```

## Known limitations

- With 55 diabetic patients in the test set, a single patient moves recall by almost two points. Cross-validation would give a steadier number.
- The medians were computed before the split and include the zeros they replace. Both should be fixed in a next version.
- The data covers one group only, women of Pima heritage aged 21 and over, so it says little about anyone else.
- A learning project. It must not be used for diagnosis.

The dataset is the Pima Indians Diabetes Database. This was the second project of the Machine Learning Track at Genius Technology Center, September 2025.

## Author

Tarek Magdy, Computer Science student at El Shorouk Academy, Cairo

[Portfolio](https://tarek-magdy.vercel.app) | [LinkedIn](https://www.linkedin.com/in/tarekk05) | [Email](mailto:tarikkmagdy@gmail.com)
