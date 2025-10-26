# CSCI461 Assignment 1 – Data Analysis Pipeline

Team members:

Mohamed Moamen

Mohamed Salama

Ziad Ahmed

Abdallah Eissa

This project implements a comprehensive data analysis pipeline for the UCI Adult Income dataset. The pipeline includes data ingestion, preprocessing, feature importance analysis, analytics, visualization, and clustering.

## Pipeline Components

### 1. Data Ingestion (`ingest.py`)
- Takes a dataset URL as an argument
- Reads the data with appropriate column headers
- Handles missing values marked as " ?"
- Saves the raw data as `data_raw.csv`

Example:
```bash
python ingest.py https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data
```

### 2. Feature Importance Analysis (`feature_importance.py`)
- Reads the raw dataset
- Performs initial cleaning and encoding
- Uses Random Forest Classifier to determine feature importance
- Saves rankings to `feature_importance.txt`

### 3. Data Preprocessing (`preprocess.py`)
Main operations:
- Handles missing values (? → NaN, drop nulls and duplicates)
- Encodes categorical features (LabelEncoder)
- Scales numeric features (StandardScaler)
- Selects features with importance > 0.02
- Applies PCA (retaining 95% variance)
- Discretizes age into 5 bins
- Keeps target column 'income'
- Outputs: `data_preprocessed.csv`

### 4. Analytics (`analytics.py`)
Generates three key insights:
- Basic statistics of numeric columns
- Missing values summary
- Highest correlation pairs among numeric columns
- Creates individual insight files
- Triggers visualization pipeline

### 5. Visualization (`visualization.py`)
Creates four visualization plots:
- Correlation heatmap
- 2D histogram of age vs hours-per-week
- Histogram of fnlwgt distribution
- Boxplot of age distribution by income
- Triggers clustering analysis

Output files:
- `summary_plot.png`
- `age_hours_hist2d.png`
- `fnlwgt_histogram.png`
- `age_income_boxplot.png`

### 6. Clustering (`cluster.py`)
- Performs K-means clustering (K=7)
- Uses PCA components for clustering
- Creates cluster visualization
- Saves cluster information

Output files:
- `clusters.txt`
- `clusters_plot.png`

## Complete Pipeline Workflow

```bash
# 1. Ingest the data
python ingest.py https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data

# 2. Generate feature importance
python feature_importance.py

# 3. Preprocess the data
python preprocess.py

# 4. Run analytics (this will trigger visualization and clustering)
python analytics.py data_preprocessed.csv
```

## Output Files Summary

| File | Description |
|------|-------------|
| `data_raw.csv` | Original dataset from ingestion |
| `feature_importance.txt` | Feature importance rankings |
| `data_preprocessed.csv` | Processed dataset after PCA and binning |
| `insight1.txt`, `insight2.txt`, `insight3.txt` | Analytics insights |
| `summary_plot.png` | Correlation heatmap visualization |
| `age_hours_hist2d.png` | Age vs Hours worked visualization |
| `fnlwgt_histogram.png` | Distribution of final weight |
| `age_income_boxplot.png` | Age distribution by income |
| `clusters.txt` | Clustering results summary |
| `clusters_plot.png` | Visualization of clusters using PCA components |

## Dependencies
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn

## Example Console Output

```
Original shape: (32561, 15)
After cleaning: (30162, 15)
Selected top 9 features based on importance.
PCA reduced features to 7 components (explained variance = 0.95)
Feature-importance-based preprocessing complete!
[analytics] Wrote insight1.txt
[analytics] Wrote insight2.txt
[analytics] Wrote insight3.txt
[visualize] Saved visualization plots
[cluster] Wrote clusters.txt and clusters_plot.png
```
