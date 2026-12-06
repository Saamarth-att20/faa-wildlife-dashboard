CS/STAT 3654 Term Project - FAA National Wildlife Strike Database (2000-2024)
Front end: Saamarth Attray (dashboard, static figures, Docker / GCP deployment)
Back end:  Zareena Yussouff (data cleaning, analytics, models)

PUBLIC DASHBOARD URL: <paste the Cloud Run URL here after deploying>

REQUIREMENTS
  Python 3.12 (3.11 also works). From the project folder:
      pip install -r requirements-backend.txt
  (requirements.txt alone is enough to run the dashboard.)

HOW TO RUN (in PyCharm or a terminal, from the project root)
  1. Dashboard (reads the files already in data/processed/):
         python app.py
     then open http://127.0.0.1:8050
  2. Static figures and tables for the report (writes figures/*.png, figures/tables.txt, figures/observations.md):
         python static_figures.py
  3. Rebuild everything from the raw FAA data (optional, ~2 minutes; the processed files are already included):
         python prepare_data.py            # cleans the raw table -> data/processed/strikes_clean.parquet
         python -m backend.pipeline        # model_results.json (random forest, PCA, normality tests, clustering)
         python -m backend.extra_pipeline  # extra_results.json (KNN, tree, Naive Bayes, LDA, cross-validation, ROC, k-means vs GMM / EM)
         python -m backend.validate_outputs  # checks the files the dashboard reads
     (run the commands with the project root as the working directory)

FILES
  app.py                      Dash app: navbar, global year slider, 12 tabs
  dashboard/tabs/*.py         one module per tab (overview, trends, risk, databias, statistics, timeseries,
                              hypothesis, regression, decomp, classify, clustering, modeling)
  dashboard/components.py     shared dash-bootstrap-components widgets (all numbers shown with 2 decimals)
  backend/analytics.py        statistics used live by the dashboard: covariance / correlation / distances, ACF,
                              t-test, F-test, ANOVA, Ridge / Lasso / Elastic net, VIF, SVD, outliers, split bias
  backend/pipeline.py, extra_pipeline.py, build_dataset.py, contract.py, validate_outputs.py
  static_figures.py           all static plots and PrettyTable summary tables
  data/processed/             cleaned data (285,875 strikes) and model results
  Dockerfile, deploy/deploy_cloud_run.sh    container and Google Cloud Run deployment

DATASET
  FAA National Wildlife Strike Database, 2000-2024, 285,875 rows x 33 columns after cleaning.
  Target: STRIKE_CAUSED_DAMAGE (1 = damage, 0 = none; unknown outcomes are left missing, not guessed).
