#!/bin/bash

# Exit on any error
set -e

echo "Starting Data Analysis Pipeline..."

# 1. Data Ingestion
echo "Step 1: Ingesting data..."
python ingest.py https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data
if [ ! -f "data_raw.csv" ]; then
    echo "Error: data_raw.csv was not created!"
    exit 1
fi
echo "✓ Data ingestion complete"

# 2. Feature Importance Analysis
echo "Step 2: Calculating feature importance..."
python feature_importance.py
if [ ! -f "feature_importance.txt" ]; then
    echo "Error: feature_importance.txt was not created!"
    exit 1
fi
echo "✓ Feature importance analysis complete"

# 3. Data Preprocessing
echo "Step 3: Preprocessing data..."
python preprocess.py
if [ ! -f "data_preprocessed.csv" ]; then
    echo "Error: data_preprocessed.csv was not created!"
    exit 1
fi
echo "✓ Data preprocessing complete"

# 4. Analytics and Visualization (this will trigger visualization.py and cluster.py)
echo "Step 4: Running analytics, visualization, and clustering..."
python analytics.py data_preprocessed.csv

# Check for output files
echo "Verifying output files..."
required_files=(
    "insight1.txt"
    "insight2.txt"
    "insight3.txt"
    "summary_plot.png"
    "age_hours_hist2d.png"
    "fnlwgt_histogram.png"
    "age_income_boxplot.png"
    "clusters.txt"
    "clusters_plot.png"
)

for file in "${required_files[@]}"; do
    if [ ! -f "$file" ]; then
        echo "Error: $file was not created!"
        exit 1
    fi
done

echo "✓ All required output files were created successfully"
echo "Pipeline execution completed successfully!"