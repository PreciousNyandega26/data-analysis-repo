#!/usr/bin/env python3
"""
Data Analysis Assignment - Iris Dataset Analysis
"""

try:
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    import numpy as np
    import os
    from sklearn.datasets import load_iris
except ModuleNotFoundError as e:
    # Helpful message for missing dependencies
    missing = str(e).split("'")[1] if "'" in str(e) else str(e)
    print(f"ModuleNotFoundError: missing package '{missing}'. Install it with: pip install {missing}")
    raise

# Configure plotting style with graceful fallback
try:
    plt.style.use('seaborn-v0_8')
except Exception:
    try:
        plt.style.use('seaborn')
    except Exception:
        pass

sns.set_palette("husl")

def load_and_explore_dataset():
    """
    Task 1: Load and Explore the Dataset
    """
    print("=" * 60)
    print("TASK 1: LOADING AND EXPLORING THE DATASET")
    print("=" * 60)
    
    try:
        print("Loading Iris dataset...")
        iris = load_iris()
        
        df = pd.DataFrame(iris.data, columns=iris.feature_names)
        # keep original species for reference
        df['species'] = iris.target_names[iris.target]
        # Map species to a binary disease label for the assignment
        # Mapping chosen to demonstrate a two-group analysis: two species -> osteosarcoma, one -> leukemia
        disease_map = {
            'setosa': 'osteosarcoma',
            'versicolor': 'osteosarcoma',
            'virginica': 'leukemia'
        }
        df['disease'] = df['species'].map(disease_map).astype('category')

        # Rename physical feature columns to neutral marker names to avoid using 'sepal'/'petal'
        rename_map = {
            'sepal length (cm)': 'marker_A_length',
            'sepal width (cm)': 'marker_A_width',
            'petal length (cm)': 'marker_B_length',
            'petal width (cm)': 'marker_B_width'
        }
        df.rename(columns=rename_map, inplace=True)
        
        print(f"Dataset loaded successfully!")
        print(f"Dataset shape: {df.shape}")
        
        print("\nFirst 5 rows of the dataset:")
        print(df.head())
        
        print("\nDataset Info:")
        df.info()
        
        print("\nMissing values:")
        missing_values = df.isnull().sum()
        print(missing_values)
        
        if missing_values.sum() > 0:
            print("\nCleaning missing values...")
            df = df.dropna()
            print("Missing values dropped.")
        else:
            print("\nNo missing values found. Dataset is clean!")
        
        return df
        
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return None

def basic_data_analysis(df):
    """
    Task 2: Basic Data Analysis
    """
    print("\n" + "=" * 60)
    print("TASK 2: BASIC DATA ANALYSIS")
    print("=" * 60)
    
    if df is None:
        print("No data available for analysis.")
        return
    
    print("Basic Statistics for Numerical Columns:")
    print(df.describe())
    
    print("\nGrouping Analysis - Mean values by Disease:")
    # group by the new 'disease' column and use neutral marker column names
    grouped_stats = df.groupby('disease', observed=True).agg({
        'marker_A_length': 'mean',
        'marker_A_width': 'mean',
        'marker_B_length': 'mean',
        'marker_B_width': 'mean'
    }).round(2)
    print(grouped_stats)
    
    print("\nDisease Distribution:")
    disease_counts = df['disease'].value_counts()
    print(disease_counts)
    
    print("\nCorrelation Matrix:")
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    correlation_matrix = df[numerical_cols].corr()
    print(correlation_matrix.round(3))
    
    print("\nInteresting Findings:")
    print("- One disease group (mapped from species) shows smaller marker B measurements on average")
    print("- The other disease group shows larger marker B measurements")
    print("- Marker B length and marker B width remain highly correlated")
    print("- Marker A and Marker B measurements show varying overlap between disease groups")

def create_visualizations(df):
    """
    Task 3: Data Visualization
    Creates: time-series line chart, bar chart by disease, histogram, scatter plots.
    """
    print("\n" + "=" * 60)
    print("TASK 3: DATA VISUALIZATION")
    print("=" * 60)
    
    if df is None:
        print("No data available for visualization.")
        return
    
    # Ensure figures directory exists
    FIG_DIR = 'figures'
    os.makedirs(FIG_DIR, exist_ok=True)

    # Ensure a date column exists for time-series examples
    if 'date' not in df.columns:
        df = df.copy()
        df['date'] = pd.date_range(start='2020-01-01', periods=len(df), freq='D')

    # 1) Line chart: monthly average of marker_B_length over time
    try:
        df_ts = df.set_index('date')
        monthly_mean = df_ts['marker_B_length'].resample('M').mean()
        plt.figure(figsize=(10, 4))
        plt.plot(monthly_mean.index, monthly_mean.values, marker='o', linestyle='-', color='tab:blue')
        plt.title('Monthly Average Marker B Length (Time Series)')
        plt.xlabel('Date')
        plt.ylabel('Avg Marker B Length (cm)')
        plt.grid(alpha=0.3)
        plt.tight_layout()
        # save time-series figure
        timeseries_path = os.path.join(FIG_DIR, 'monthly_markerB_timeseries.png')
        plt.savefig(timeseries_path, dpi=300, bbox_inches='tight')
        print('Saved time-series to', timeseries_path)
        plt.show()
        plt.close('all')
    except Exception as e:
        print(f"Warning: time-series plot failed: {e}")

    # Create a multi-plot figure for bar, histogram, scatter
    try:
        fig = plt.figure(figsize=(15, 10))

        # Bar chart: comparison of average Marker B length across disease groups
        plt.subplot(2, 3, 1)
        disease_means = df.groupby('disease', observed=True)['marker_B_length'].mean()
        bars = plt.bar(disease_means.index, disease_means.values, 
                       color=['lightcoral', 'lightgreen'][:len(disease_means)], alpha=0.8)
        plt.title('Average Marker B Length by Disease Group', fontsize=12, fontweight='bold')
        plt.xlabel('Disease')
        plt.ylabel('Average Marker B Length (cm)')
        plt.xticks(rotation=45)
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                     f'{height:.2f}', ha='center', va='bottom')

        # Histogram: distribution of Marker A width
        plt.subplot(2, 3, 2)
        plt.hist(df['marker_A_width'], bins=20, alpha=0.7, color='orange', edgecolor='black')
        plt.title('Distribution of Marker A Width', fontsize=12, fontweight='bold')
        plt.xlabel('Marker A Width (cm)')
        plt.ylabel('Frequency')
        plt.grid(True, alpha=0.3)

        # Scatter: Marker A length vs Marker B length colored by disease
        plt.subplot(2, 3, 3)
        colors = {'osteosarcoma': 'red', 'leukemia': 'blue'}
        for disease in df['disease'].unique():
            disease_data = df[df['disease'] == disease]
            plt.scatter(disease_data['marker_A_length'], 
                       disease_data['marker_B_length'],
                       c=colors.get(disease, 'gray'), label=disease, alpha=0.7, s=50)
        plt.title('Marker A Length vs Marker B Length by Disease', fontsize=12, fontweight='bold')
        plt.xlabel('Marker A Length (cm)')
        plt.ylabel('Marker B Length (cm)')
        plt.legend()
        plt.grid(True, alpha=0.3)

        # Scatter comparing monthly means between diseases (e.g., 'infection rates')
        plt.subplot(2, 3, 4)
        try:
            monthly_by_disease = df.set_index('date').groupby([pd.Grouper(freq='M'),'disease'], observed=True)['marker_B_length'].mean().unstack()
            # require both disease columns to exist
            if 'osteosarcoma' in monthly_by_disease.columns and 'leukemia' in monthly_by_disease.columns:
                comp = monthly_by_disease.dropna()
                plt.scatter(comp['osteosarcoma'], comp['leukemia'], c='purple', alpha=0.7)
                plt.xlabel('Avg Marker B Length - Osteosarcoma (monthly)')
                plt.ylabel('Avg Marker B Length - Leukemia (monthly)')
                plt.title('Monthly Avg Marker B: Osteosarcoma vs Leukemia')
                # annotate correlation only if enough points
                if comp.shape[0] >= 2:
                    corr_val = comp['osteosarcoma'].corr(comp['leukemia'])
                    plt.annotate(f'Pearson r={corr_val:.2f}', xy=(0.05, 0.95), xycoords='axes fraction',
                                 ha='left', va='top', fontsize=10, bbox=dict(boxstyle='round', fc='w'))
                else:
                    plt.annotate('Pearson r: n/a (insufficient points)', xy=(0.05, 0.95), xycoords='axes fraction',
                                 ha='left', va='top', fontsize=10, bbox=dict(boxstyle='round', fc='w'))
                plt.grid(alpha=0.3)
            else:
                plt.text(0.5, 0.5, 'Not enough disease groups present for comparison', ha='center')
        except Exception as e:
            plt.text(0.5, 0.5, 'Monthly comparison failed', ha='center')
            print(f"Warning: monthly comparison scatter failed: {e}")

        # Heatmap of correlations
        plt.subplot(2, 3, 5)
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        correlation_matrix = df[numerical_cols].corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                    square=True, linewidths=0.5)
        plt.title('Feature Correlation Heatmap', fontsize=12, fontweight='bold')

        plt.tight_layout()
        # save multi-panel figure
        multi_path = os.path.join(FIG_DIR, 'multi_plots.png')
        fig.savefig(multi_path, dpi=300, bbox_inches='tight')
        print('Saved multi-panel figure to', multi_path)
        plt.show()
        plt.close('all')
    except Exception as e:
        print(f"Warning: create_visualizations failed: {e}")

    # Attempt to create additional plots (pairplot/violins)
    try:
        create_additional_plots(df)
    except Exception as e:
        print(f"Warning: could not create additional plots: {e}")

def create_additional_plots(df):
    print("\nCreating additional specialized plots...")
    
    # pairplot using disease as hue (numerical cols will now be marker_* names)
    try:
        plt.figure(figsize=(10, 8))
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        sns.pairplot(df[numerical_cols.tolist() + ['disease']], hue='disease', 
                     palette='husl', diag_kind='hist')
        plt.suptitle('Pair Plot: Feature Relationships by Disease Group', 
                     fontsize=16, fontweight='bold', y=1.02)
        plt.show()
        plt.close('all')
    except Exception as e:
        print(f"Warning: pairplot failed: {e}")
    
    try:
        plt.figure(figsize=(10, 6))
        plt.subplot(2, 2, 1)
        sns.violinplot(data=df, x='disease', y='marker_A_length', palette='husl')
        plt.title('Marker A Length Distribution by Disease')
        plt.xticks(rotation=45)
        
        plt.subplot(2, 2, 2)
        sns.violinplot(data=df, x='disease', y='marker_B_length', palette='husl')
        plt.title('Marker B Length Distribution by Disease')
        plt.xticks(rotation=45)
        
        plt.subplot(2, 2, 3)
        sns.violinplot(data=df, x='disease', y='marker_A_width', palette='husl')
        plt.title('Marker A Width Distribution by Disease')
        plt.xticks(rotation=45)
        
        plt.subplot(2, 2, 4)
        sns.violinplot(data=df, x='disease', y='marker_B_width', palette='husl')
        plt.title('Marker B Width Distribution by Disease')
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.show()
        plt.close('all')
    except Exception as e:
        print(f"Warning: violin plots failed: {e}")

def main():
    print("DATA ANALYSIS ASSIGNMENT")
    print("Using Iris Dataset for Comprehensive Analysis (mapped to disease groups)")
    print("=" * 60)
    
    df = load_and_explore_dataset()
    basic_data_analysis(df)
    create_visualizations(df)
    
    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE!")
    print("=" * 60)
    print("\nSummary of Findings:")
    print("1. The mapped dataset contains two disease groups (osteosarcoma and leukemia) derived from species labels")
    print("2. Disease groups show measurable differences in biomarker measurements in this mapping example")
    print("3. One group shows generally smaller marker B measurements while the other shows larger ones")
    print("4. Marker B length and marker B width remain strongly correlated")
    print("5. Marker A measurements show more overlap between the disease groups")

if __name__ == "__main__":
    main()