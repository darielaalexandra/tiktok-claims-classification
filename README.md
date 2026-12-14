# TikTok Claims Classification

Machine learning model that classifies TikTok videos as **claims** or **opinions** so that content moderators can prioritize which reported videos to review first.

> Portfolio project built for the **Google Advanced Data Analytics Professional Certificate** (Coursera). The dataset is synthetic and was provided by the course. It is also available on [Kaggle](https://www.kaggle.com/datasets/yakhyojon/tiktok).

![Feature importance](images/feature_importance.png)

## Business problem

TikTok receives a large volume of user reports, and not every reported video can be reviewed by a human moderator. Videos that make a **claim** are more likely to break the platform's terms of service than videos that share an **opinion**. A model that flags claims helps reduce the review backlog and focus moderators where it matters.

Content moderation at scale is a prioritization problem: when review capacity is limited, what gets surfaced first shapes how quickly potentially misleading claims are addressed, and unchecked claims can feed broader narratives. An automated triage layer helps focus that limited capacity on higher-risk content.

## Data

- 19,382 videos, 12 variables: claim status, video duration, transcription text, account verification status, author ban status and engagement counts (views, likes, shares, downloads, comments).
- 298 rows with missing values (1.5%) were dropped, leaving 19,084 records. No duplicates.
- Classes are balanced: 50.3% claims and 49.7% opinions.

## Approach

The project follows the **PACE** framework (Plan, Analyze, Construct, Execute):

| Step | What I did | Tools |
|---|---|---|
| 1. Data inspection | Structure, data types, missing values, class balance | pandas |
| 2. EDA | Distributions, outliers, engagement by claim, ban and verification status | matplotlib, seaborn |
| 3. Hypothesis testing | Welch's t-test (views by verified status) and chi-square test (claim vs. ban status) | SciPy |
| 4. Logistic regression | Predicting verified status: multicollinearity checks, class balancing, coefficient interpretation | scikit-learn |
| 5. Classification models | Random Forest vs. XGBoost with GridSearchCV, tuned for **recall**, plus text features from transcriptions | scikit-learn, XGBoost |

**Why recall?** Classifying a claim as an opinion lets a potentially harmful video skip the review queue, so false negatives are the costliest error.

## Key results

- **Engagement:** claim videos get a median of 501,555 views, compared with 4,953 for opinions (about 100 times more). Claims also get more likes and shares per view.
- **Author status:** 15% of claim videos come from banned authors, compared with 2% of opinions. 83% of the videos from verified accounts are opinions.
- **Hypothesis tests:** unverified accounts average 265,664 views per video vs. 91,439 for verified accounts (Welch's t-test, p < 0.001). Claim status and author ban status are not independent (χ² = 1,902.6, p < 0.001).
- **Logistic regression:** limited predictive power (verified recall 81%, precision 11%), but opinion videos have about 5 times the odds of coming from a verified account.
- **Champion model: Random Forest**, with a test recall of 0.996 and precision of 1.00. It misclassified only 7 of 3,817 videos.
- **Top predictors:** engagement variables. View count alone accounts for about 44% of feature importance.

![Confusion matrix](images/champion_confusion_matrix.png)

## Recommendations and limitations

- **Use the model for triage, not as an automatic decision.** It caught 99.6% of claims on unseen data, which makes it suitable for ranking reported videos for human review. Final decisions should remain with moderators.
- **Timing matters.** The model depends on engagement accumulated after publication. A newly reported video may not yet have the engagement that makes it easy to classify.
- **Validate on real data.** The dataset is synthetic, so results should be confirmed on real reports before deployment.
- **Next steps:** test a version that uses only information available at report time (text, duration, account status), add richer text features (TF-IDF or language-model embeddings), monitor engagement distributions to detect drift, and audit errors by account type and topic to make sure the triage layer does not systematically over- or under-review certain groups of creators.

## Repository structure

```
├── notebooks/
│   └── tiktok_claims_classification.ipynb   # full analysis
├── data/
│   └── tiktok_dataset.csv                   # dataset from the course
├── images/                                  # charts exported by the notebook
├── reports/                                 # executive summaries (PDF)
└── requirements.txt
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/tiktok_claims_classification.ipynb
```

## Author

**Dariela Rodriguez**: political scientist (UBA) working in data analytics and AI, focused on social and political data.
[LinkedIn](https://www.linkedin.com/in/darielarodriguezfortin)
