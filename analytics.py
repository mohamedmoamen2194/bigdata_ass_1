import sys
import pandas as pd
import numpy as np
import subprocess

def generate_insights(df):
    insights = []
    
    # Insight 1: Income Distribution and Feature Analysis
    insight1 = []
    if 'income' in df.columns:
        income_dist = df['income'].value_counts(normalize=True) * 100
        insight1.append("Income Distribution Analysis:")
        for income_level, percentage in income_dist.items():
            insight1.append(f"- {income_level}: {percentage:.1f}% of the population")
        
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if 'income' in num_cols:
            num_cols.remove('income')
        
        if num_cols:
            insight1.append("\nKey Numeric Features by Income Level:")
            for feature in num_cols[:3]:  # Top 3 numeric features
                high_mean = df[df['income'] == '>50K'][feature].mean()
                low_mean = df[df['income'] == '<=50K'][feature].mean()
                diff_pct = ((high_mean - low_mean) / low_mean) * 100
                insight1.append(f"- {feature}: {abs(diff_pct):.1f}% difference between income groups")
    
    insights.append("\n".join(insight1))

    # Insight 2: Age and Education Analysis
    insight2 = []
    insight2.append("Age and Education Analysis:")
    
    if 'age_binned' in df.columns:
        age_income = df.groupby('age_binned')['income'].value_counts(normalize=True).unstack()
        if '>50K' in age_income.columns:
            max_age_group = age_income['>50K'].idxmax()
            insight2.append(f"- Highest proportion of high income (>50K) in age group {max_age_group}")
    
    if 'education-num' in df.columns:
        avg_edu = df.groupby('income')['education-num'].mean()
        edu_diff = avg_edu['>50K'] - avg_edu['<=50K'] if '>50K' in avg_edu.index else 0
        insight2.append(f"- Higher income group averages {edu_diff:.1f} more years of education")
    
    insights.append("\n".join(insight2))

    # Insight 3: Feature Correlations and Relationships
    insight3 = []
    insight3.append("Feature Correlations and Relationships:")
    
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(num_cols) >= 2:
        corr = df[num_cols].corr().abs()
        corr_mask = corr.where(~np.eye(corr.shape[0], dtype=bool))
        top_correlations = corr_mask.unstack().sort_values(ascending=False)[:3]
        
        insight3.append("Top Feature Correlations:")
        for (feat1, feat2), corr_val in top_correlations.items():
            insight3.append(f"- {feat1} vs {feat2}: {corr_val:.3f} correlation")
            
        # Add PCA components explanation if available
        pca_cols = [col for col in df.columns if col.startswith('PCA_')]
        if pca_cols:
            insight3.append(f"\nDimensionality Reduction:")
            insight3.append(f"- Data reduced to {len(pca_cols)} principal components")
            if 'income' in df.columns:
                pca1_high = df[df['income'] == '>50K']['PCA_1'].mean()
                pca1_low = df[df['income'] == '<=50K']['PCA_1'].mean()
                insight3.append(f"- First principal component shows {abs(pca1_high - pca1_low):.3f} difference between income groups")
    
    insights.append("\n".join(insight3))

    return insights

def main():
    if len(sys.argv) < 2:
        print("Usage: python analytics.py <preprocessed_csv>")
        sys.exit(1)

    path = sys.argv[1]
    df = pd.read_csv(path)
    insights = generate_insights(df)
    for i, insight in enumerate(insights, start=1):
        fname = f"insight{i}.txt"
        with open(fname, "w") as f:
            f.write(insight + "\n")
        print(f"[analytics] Wrote {fname}")

    subprocess.run(["python", "visualization.py", path], check=True)

if __name__ == "__main__":
    main()
