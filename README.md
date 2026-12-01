# Credit Portfolio Analysis and Borrower Segmentation

An end-to-end machine learning project that applies unsupervised learning and dimensionality reduction techniques to identify meaningful borrower segments and analyze historical credit portfolio patterns.

## Project Overview

This project explores borrower characteristics using unsupervised machine learning. It compares multiple clustering algorithms, evaluates cluster quality, profiles borrower segments, and presents the findings through an interactive Streamlit dashboard.

The project focuses on understanding borrower groups rather than building an individual loan-default prediction model.

## Objectives

- Understand and preprocess a large credit dataset.
- Apply dimensionality reduction techniques.
- Compare multiple clustering algorithms.
- Identify and profile borrower segments.
- Analyze historical default patterns across clusters.
- Develop segment-level business insights.
- Build an interactive dashboard for visual exploration.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn |
| Dimensionality Reduction | PCA, t-SNE, UMAP |
| Clustering | K-Means, Hierarchical Clustering, DBSCAN |
| Dashboard | Streamlit |
| Model Persistence | Joblib |
| Version Control | Git, GitHub |

## Project Structure

```text
Credit_Portfolio_Analysis/
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_dimensionality_reduction.ipynb
│   └── 04_clustering.ipynb
│
├── outputs/
│
├── reports/
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Machine Learning Workflow

### 1. Data Understanding

- Explored the credit dataset containing approximately 1.35 million records.
- Examined feature distributions, missing values, duplicates and target distribution.
- Identified numerical and categorical variables.

### 2. Data Cleaning and Preprocessing

- Removed unnecessary columns.
- Handled invalid and missing values.
- Applied feature transformations.
- Encoded categorical variables.
- Scaled numerical features.
- Separated the historical default variable from clustering inputs.

### 3. Dimensionality Reduction

Implemented three techniques:

- **PCA:** Reduced dimensionality while retaining important variance.
- **t-SNE:** Explored local patterns in lower-dimensional space.
- **UMAP:** Visualized borrower relationships and potential group structures.

### 4. Clustering Algorithms

Compared three unsupervised algorithms:

- K-Means
- Hierarchical Agglomerative Clustering
- DBSCAN

Evaluated clustering performance using:

- Silhouette Score
- Davies-Bouldin Index
- Calinski-Harabasz Index

K-Means was selected for practical borrower segmentation based on the overall cluster structure and segment sizes.

### 5. Borrower Profiling

Analyzed the resulting clusters using:

- Average revenue
- Debt-to-income ratio
- Loan amount
- FICO score
- Employment length
- Loan purpose
- Home ownership
- Geographical distribution
- Historical default rates

### 6. Business Insights

Developed exploratory segment-level recommendations based on the observed borrower characteristics and historical patterns.

## Key Findings

The final K-Means segmentation identified three borrower clusters from a reproducible sample of 50,000 borrowers.

| Metric | Cluster 0 | Cluster 1 | Cluster 2 |
|---|---:|---:|---:|
| Borrowers | 14,018 | 18,567 | 17,415 |
| Portfolio Share | 28.04% | 37.13% | 34.83% |
| Average Revenue | 123,648 | 59,883 | 59,272 |
| Average DTI | 17.28 | 19.59 | 17.74 |
| Average Loan | 24,756 | 10,841 | 10,042 |
| Average FICO | 710.46 | 694.90 | 691.82 |
| Historical Default Rate | 19.01% | 19.55% | 20.83% |

### Segment Interpretation

- **Cluster 0 – Established Mortgage-Holding Borrowers:** Higher average revenue, loan amounts and FICO scores, with the lowest historical default rate.
- **Cluster 1 – Mixed-Housing Borrowers:** The largest borrower segment, with moderate revenue and the highest average DTI.
- **Cluster 2 – Rent-Oriented Borrowers:** A higher proportion of renters and the highest historical default rate.

These interpretations describe patterns in the analyzed sample and should not be treated as causal conclusions.

## Interactive Dashboard

The Streamlit dashboard provides five sections:

1. Portfolio Overview
2. Cluster Comparison
3. Borrower Profiles
4. Historical Default Analysis
5. Business Insights

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/Shahanaa-0212/Credit_Portfolio_Analysis.git
cd Credit_Portfolio_Analysis
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the dataset and generated artifacts

The raw dataset and generated model artifacts are excluded from Git through `.gitignore`.

Place the original dataset at:

```text
data/raw/loans_granting_model_dataset.csv
```

Run the notebooks in sequence to generate the required processed data and model artifacts.

### 5. Launch the dashboard

```bash
streamlit run dashboard/app.py
```

## Limitations

- The clustering models perform unsupervised segmentation, not individual default prediction.
- The observed cluster separation is relatively weak.
- The final K-Means segmentation is based on a 50,000-record sample.
- Historical default patterns do not establish causation.
- The dataset represents historical lending activity and may not reflect current borrower populations.
- Segment-level insights should not be used as standalone individual credit decisions.

## Future Enhancements

- Deploy the Streamlit dashboard online.
- Improve cluster separation through additional feature engineering.
- Explore alternative clustering techniques.
- Add interactive borrower-level exploration.
- Develop more extensive model evaluation and monitoring.

## Author

**Shahana Anver Sadiq**

GitHub: [Shahanaa-0212](https://github.com/Shahanaa-0212)

---

*This project was developed as an applied machine learning and data analytics project focused on credit portfolio exploration and borrower segmentation.*