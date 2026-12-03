# ames-price-anomaly
# 🏠 Ames Price Anomaly Radar

**Real Estate Price Anomaly Detection through Predictive Modelling and Market Segmentation**

A data mining project that answers one question: *is a high price suspicious, or is it just a big, new, high-quality house?*
Instead of flagging expensive homes, the system predicts what each house **should** cost, groups similar houses into **market segments**, and flags sales that are unusual **compared with comparable homes**.

🔗 **Live app:** https://ames-price-radar.streamlit.app/

---

## 👥 Team
BITS Pilani, Dubai Campus, Department of Computer Science

- Rakshit Maheshwari
- Nikunj Malu
- Tanay Sinha
- Abifazal Babukhanwala
- Vipul Dubey

---

## 📌 Project Overview

| Item | Detail |
|---|---|
| Dataset | Ames Housing (De Cock, 2011): 2,930 home sales in Ames, Iowa, 2006 to 2010, 80 variables |
| Source | https://jse.amstat.org/v19n3/decock/AmesHousing.txt |
| Methodology | CRISP-DM |
| Language | Python |
| Target | `SalePrice`, modelled as ln(1 + price) |

### Research questions
1. **RQ1:** How accurately can linear and tree-based models predict sale price, and which features drive it?
2. **RQ2:** Can informative and stable market segments be found with clustering?
3. **RQ3:** How do flags from global residuals, segment residuals and Isolation Forest overlap and differ?
4. **RQ4:** Does segment-based assessment reduce false alarms and make flags easier to interpret?

---

## 🧰 Data Mining Techniques Used

| Stage | Techniques |
|---|---|
| Data preprocessing | Duplicate and error checks, missing-value handling (domain recoding, median / mode / group imputation), outlier detection (IQR, Z-score) |
| Transformation | Feature engineering, ordinal and one-hot encoding, log transform, scaling, binning, rare-category grouping |
| Feature selection and reduction | Variance filter, correlation filter, mutual information, Lasso, PCA |
| Regression | OLS, Ridge, Lasso, ElasticNet, Random Forest, Gradient Boosting, XGBoost; cross-validation; hyper-parameter tuning |
| Interpretation | Permutation importance, SHAP |
| Classification | Logistic Regression, Decision Tree, KNN, Naive Bayes, Random Forest (price tier) |
| Clustering | K-Means, Ward hierarchical, Gaussian Mixture, DBSCAN; elbow and silhouette; bootstrap stability |
| Anomaly detection | Robust residual z-score (global and per segment, median / MAD), Isolation Forest, Local Outlier Factor |
| Association rules | Apriori (support, confidence, lift) |
| Evaluation | MAE, RMSE, R², silhouette, Jaccard overlap, Spearman correlation, sensitivity analysis, injected-anomaly test |

---

## ⚙️ How It Works

1. **Clean and engineer features.** "NA" often means the amenity does not exist (no garage, no pool), so it is recoded, not imputed. New features include house age, total floor area, total bathrooms and amenity flags. Price is never used as a predictor.
2. **Predict price.** Models sit inside scikit-learn pipelines. All imputers, scalers and encoders are fitted on training data only, to avoid data leakage.
3. **Segment the market.** K-Means groups houses using property characteristics only. Sale price is excluded. The number of segments is chosen by silhouette score.
4. **Detect anomalies.** Each sale gets four signals:
   - global residual z-score
   - segment-relative residual z-score
   - Isolation Forest score
   - Local Outlier Factor score

   The residual is `r = ln(1 + actual) − ln(1 + predicted)` and `z = (r − median(r)) / (1.4826 × MAD(r))`. A sale is flagged when |z| > 3 (adjustable in the app).
5. **Explain.** Every flagged sale is shown beside its closest comparable sales in the same segment.

> **Sale Condition** (Normal, Abnormal, Family, Partial) is deliberately **not** used as a predictor. It is kept as an independent check on whether flags are meaningful.

---

## 🖥️ Streamlit App

| Tab | What it shows |
|---|---|
| 📊 Overview | Key metrics, actual vs expected price, flags per method, flag rate by neighbourhood |
| 🔎 Anomaly Explorer | Global vs segment z-score view, flagged-sales table, CSV download |
| 🧾 Sale Inspector | Gauge, comparable sales and explanation for any individual sale |
| 🧩 Market Segments | Segment profiles, radar chart, PCA view, price by segment |
| 🧮 Price Checker | Enter property details and an asking price to get an expected price and a verdict |
| 🧠 Model & Methods | Model performance, feature importance, overlap between detection methods |

The sidebar filters by neighbourhood, segment, price, sale condition, flag status and direction, and lets you change the flag threshold.

---

## 📁 Repository Structure

```
ames-price-anomaly/
├── app.py                                  # Streamlit application
├── requirements.txt                        # Python dependencies
├── AmesHousing.txt                         # Dataset
├── Real_Estate_Anomaly_Detection.ipynb     # Full analysis notebook
├── README.md
└── .streamlit/
    └── config.toml                         # Theme settings
```

---

## 🚀 Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/YOUR-USERNAME/ames-price-anomaly.git
cd ames-price-anomaly

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start the app
streamlit run app.py
```

The first launch takes about a minute while the models train. After that, results are cached.

### Run the notebook
```bash
pip install jupyter xgboost shap mlxtend ipywidgets
jupyter notebook Real_Estate_Anomaly_Detection.ipynb
```
Then choose **Kernel → Restart & Run All**. Set `FAST_MODE = True` in the setup cell for a quicker run.

---

## ☁️ Deployment

The app is deployed on **Streamlit Community Cloud**:
1. Push this repository to GitHub (public).
2. Go to https://share.streamlit.io and choose **Create app**.
3. Select the repository, branch `main`, and main file `app.py`.
4. Click **Deploy**.

---

## ⚠️ Limitations and Ethics

- Data covers **one city** and **2006 to 2010** (a housing downturn), so findings may not generalise to other places or periods.
- There are **no ground-truth anomaly labels**, so evaluation uses several kinds of evidence: comparable-sales analysis, Sale Condition checks, sensitivity analysis and injected anomalies.
- A flag can reflect a data error, a negotiated or non-arm's-length sale, a view, or renovation quality. **A flag marks a sale for review. It is not a buy or sell recommendation and not investment advice.**
- Neighbourhood is a strong predictor and reflects local characteristics. It should not be used to make decisions about individuals or communities.

---

## 📚 References

- D. De Cock, "Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project," *Journal of Statistics Education*, vol. 19, no. 3, 2011.
- F. T. Liu, K. M. Ting and Z.-H. Zhou, "Isolation Forest," *IEEE ICDM*, 2008.
- P. J. Rousseeuw, "Silhouettes: a graphical aid to the interpretation and validation of cluster analysis," *J. Comput. Appl. Math.*, 1987.
- C. Leys et al., "Detecting outliers: do not use standard deviation around the mean, use absolute deviation around the median," *J. Exp. Soc. Psychol.*, 2013.
- F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *JMLR*, 2011.

Full reference list is in the project report.

---

## 📝 License
For academic use. Dataset © its original authors.
