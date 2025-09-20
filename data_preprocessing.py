import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold
from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE
from imblearn.under_sampling import RandomUnderSampler, TomekLinks
from imblearn.combine import SMOTEENN, SMOTETomek
import os
import json

def load_data():
    """Load all three datasets"""
    microbiome = pd.read_csv('microbiome.csv')
    serum_lipo = pd.read_csv('serum_lipo.csv')
    metadata = pd.read_csv('metadata.csv')
    return microbiome, serum_lipo, metadata

def verify_numeric_data(df, dataset_name, exclude_columns=None):
    """
    Verify that all columns in the dataframe are numeric (except excluded ones)

    Parameters:
    -----------
    df : pandas DataFrame
        Input dataframe to verify
    dataset_name : str
        Name of the dataset for reporting
    exclude_columns : list
        List of column names to exclude from numeric verification

    Returns:
    --------
    bool : True if all columns are numeric, False otherwise
    """
    if exclude_columns is None:
        exclude_columns = []

    # Get columns to check
    columns_to_check = [col for col in df.columns if col not in exclude_columns]

    print(f"\n=== {dataset_name} Data Type Verification ===")
    print(f"Total columns: {len(df.columns)}")
    print(f"Columns to verify as numeric: {len(columns_to_check)}")

    all_numeric = True
    non_numeric_columns = []
    numeric_types = {}

    for col in columns_to_check:
        if not pd.api.types.is_numeric_dtype(df[col]):
            all_numeric = False
            non_numeric_columns.append(col)
            print(f"ERROR: {col} is {df[col].dtype} (not numeric)")
        else:
            # Count numeric types
            dtype_str = str(df[col].dtype)
            if dtype_str in numeric_types:
                numeric_types[dtype_str] += 1
            else:
                numeric_types[dtype_str] = 1

    # Print summary of numeric types
    if numeric_types:
        print("Numeric data types found:")
        for dtype, count in numeric_types.items():
            print(f"  {dtype}: {count} columns")

    if all_numeric:
        print(f"SUCCESS: All {len(columns_to_check)} columns in {dataset_name} are numeric!")
    else:
        print(f"ERROR: {len(non_numeric_columns)} columns in {dataset_name} are not numeric")

    return all_numeric

def handle_missing_values(df, method='knn', n_neighbors=5):
    """
    Handle missing values using either KNN or mean imputation for numerical columns
    and mode imputation for categorical columns
    
    Parameters:
    -----------
    df : pandas DataFrame
        Input dataframe with missing values
    method : str
        'knn' or 'mean' for numerical imputation method
    n_neighbors : int
        Number of neighbors for KNN imputation
        
    Returns:
    --------
    pandas DataFrame with imputed values
    """
    df_imputed = df.copy()
    
    # Handle numerical columns
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    if len(numerical_cols) > 0:
        if method == 'knn':
            imputer = KNNImputer(n_neighbors=n_neighbors)
        else:
            imputer = SimpleImputer(strategy='mean')
        
        df_imputed[numerical_cols] = imputer.fit_transform(df[numerical_cols])
    
    # Handle categorical columns
    categorical_cols = df.select_dtypes(include=['object']).columns
    if len(categorical_cols) > 0:
        categorical_imputer = SimpleImputer(strategy='most_frequent')
        df_imputed[categorical_cols] = categorical_imputer.fit_transform(df[categorical_cols])
    
    return df_imputed

def analyze_outliers(df, columns=None, n_std=3):
    """
    Analyze outliers in the dataset without removing them
    
    Parameters:
    -----------
    df : pandas DataFrame
        Input dataframe
    columns : list
        List of columns to check for outliers
    n_std : float
        Number of standard deviations to use as threshold
        
    Returns:
    --------
    dict with outlier statistics
    """
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns
    
    outlier_stats = {
        'total_rows': len(df),
        'columns_analyzed': len(columns),
        'outlier_counts': {},
        'rows_with_outliers': set(),
        'severe_outliers': set()
    }
    
    for col in columns:
        mean = df[col].mean()
        std = df[col].std()
        
        # Find outliers
        outliers = abs(df[col] - mean) > (n_std * std)
        outlier_indices = df[outliers].index.tolist()
        
        outlier_stats['outlier_counts'][col] = {
            'count': len(outlier_indices),
            'percentage': len(outlier_indices) / len(df) * 100,
            'indices': outlier_indices
        }
        
        # Track rows with outliers
        outlier_stats['rows_with_outliers'].update(outlier_indices)
        
        # Track severe outliers (beyond 5 std)
        severe_outliers = abs(df[col] - mean) > (5 * std)
        severe_indices = df[severe_outliers].index.tolist()
        outlier_stats['severe_outliers'].update(severe_indices)
    
    outlier_stats['rows_with_outliers'] = list(outlier_stats['rows_with_outliers'])
    outlier_stats['severe_outliers'] = list(outlier_stats['severe_outliers'])
    outlier_stats['total_rows_with_outliers'] = len(outlier_stats['rows_with_outliers'])
    outlier_stats['total_severe_outliers'] = len(outlier_stats['severe_outliers'])
    
    return outlier_stats

def remove_outliers_smart(df, columns=None, n_std=3, max_outlier_percentage=5):
    """
    Smart outlier removal that considers the impact on data loss
    
    Parameters:
    -----------
    df : pandas DataFrame
        Input dataframe
    columns : list
        List of columns to check for outliers
    n_std : float
        Number of standard deviations to use as threshold
    max_outlier_percentage : float
        Maximum percentage of rows that can be removed due to outliers
        
    Returns:
    --------
    pandas DataFrame with outliers removed (if within acceptable limits)
    """
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns
    
    outlier_stats = analyze_outliers(df, columns, n_std)
    
    print(f"\n=== Outlier Analysis ===")
    print(f"Total rows: {outlier_stats['total_rows']}")
    print(f"Columns analyzed: {outlier_stats['columns_analyzed']}")
    print(f"Rows with any outliers: {outlier_stats['total_rows_with_outliers']} ({outlier_stats['total_rows_with_outliers']/outlier_stats['total_rows']*100:.1f}%)")
    print(f"Rows with severe outliers (>5 std): {outlier_stats['total_severe_outliers']} ({outlier_stats['total_severe_outliers']/outlier_stats['total_rows']*100:.1f}%)")
    
    # Check if outlier removal would remove too much data
    outlier_percentage = outlier_stats['total_rows_with_outliers'] / outlier_stats['total_rows'] * 100
    
    if outlier_percentage > max_outlier_percentage:
        print(f"WARNING: Outlier removal would remove {outlier_percentage:.1f}% of data, which exceeds the {max_outlier_percentage}% threshold.")
        print("Skipping outlier removal to preserve data.")
        return df
    
    # If we proceed with outlier removal, only remove rows with severe outliers
    if outlier_stats['total_severe_outliers'] > 0:
        print(f"Removing {outlier_stats['total_severe_outliers']} rows with severe outliers (>5 std)")
        df_clean = df.drop(index=outlier_stats['severe_outliers'])
        print(f"Data shape after outlier removal: {df_clean.shape}")
        return df_clean
    else:
        print("No severe outliers found. Keeping all data.")
        return df

def clr_transform(df):
    """
    Apply Centered Log Ratio transformation
    
    Parameters:
    -----------
    df : pandas DataFrame
        Input dataframe with compositional data
        
    Returns:
    --------
    pandas DataFrame with CLR transformed data
    """
    # Add small constant to avoid log(0)
    df = df + 1e-10
    
    # Calculate geometric mean
    geometric_mean = np.exp(np.mean(np.log(df), axis=1))
    
    # Apply CLR transformation
    clr_data = np.log(df.div(geometric_mean, axis=0))
    
    return pd.DataFrame(clr_data, columns=df.columns, index=df.index)

def encode_metadata(metadata):
    """
    Encode metadata using one-hot encoding for country (CENTER_C) and keep gender, SMOKE, and pa_work_2cl binary.
    Other columns are kept as is.

    Parameters:
    -----------
    metadata : pandas DataFrame
        Input metadata dataframe

    Returns:
    --------
    pandas DataFrame with encoded metadata
    """
    result = metadata.copy()

    # Create one-hot encoder for country column
    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

    # Get the country column and reshape it for encoding
    country_data = metadata[['CENTER_C']].fillna('Unknown')
    encoded_countries = encoder.fit_transform(country_data)

    # Create column names for the encoded countries
    country_columns = [f'country_{country}' for country in encoder.categories_[0]]

    # Create a DataFrame with the encoded countries
    encoded_df = pd.DataFrame(encoded_countries,
                            columns=country_columns,
                            index=metadata.index)

    # Drop the original country column and add the encoded columns
    result = result.drop(columns=['CENTER_C'])
    result = pd.concat([result, encoded_df], axis=1)

    # Ensure binary variables are properly encoded
    binary_columns = ['GENDER', 'SMOKE', 'pa_work_2cl']
    for col in binary_columns:
        if col in result.columns:
            # Fill missing values with mode
            result[col] = result[col].fillna(result[col].mode()[0])
            # Convert to integer
            result[col] = result[col].astype(int)

    return result

def balance_data(X, y, method='undersample', healthy_ratio=0.9):
    """
    Balance the dataset using different methods to achieve desired healthy/sick ratio
    
    Parameters:
    -----------
    X : pandas DataFrame
        Features
    y : pandas Series
        Target variable (0 for healthy, 1 for sick)
    method : str
        'undersample', 'oversample', 'smoteenn', 'adasyn', 'borderline_smote', 
        'tomek_links', 'smote_tomek', 'class_weights'
    healthy_ratio : float
        Desired ratio of healthy samples (default: 0.9)
        
    Returns:
    --------
    X_balanced, y_balanced, class_weights (if method is 'class_weights')
    """
    n_samples = len(y)
    n_healthy = (y == 0).sum()
    n_sick = (y == 1).sum()
    
    if method == 'class_weights':
        # Calculate class weights to achieve desired ratio
        total_samples = len(y)
        weight_healthy = (total_samples * healthy_ratio) / n_healthy
        weight_sick = (total_samples * (1 - healthy_ratio)) / n_sick
        
        class_weights = {
            0: float(weight_healthy),  
            1: float(weight_sick)     
        }
        
        return X, y, class_weights
    
    elif method == 'undersample':
        target_n_sick = int(n_healthy / healthy_ratio * (1 - healthy_ratio))
        target_n_sick = min(target_n_sick, n_sick)  # Don't exceed available samples
        
        sampling_strategy = {
            0: n_healthy,        
            1: target_n_sick    
        }
        
        rus = RandomUnderSampler(sampling_strategy=sampling_strategy, random_state=42)
        X_balanced, y_balanced = rus.fit_resample(X, y)
        
    elif method == 'oversample':
        target_n_healthy = int(n_sick / (1 - healthy_ratio) * healthy_ratio)
        target_n_healthy = max(target_n_healthy, n_healthy) 
        
        sampling_strategy = {
            0: target_n_healthy,  
            1: n_sick            
        }
        
        smote = SMOTE(sampling_strategy=sampling_strategy, random_state=42)
        X_balanced, y_balanced = smote.fit_resample(X, y)
        
    elif method == 'adasyn':
        sampling_strategy = {
            0: int(n_sick / (1 - healthy_ratio) * healthy_ratio), 
            1: n_sick 
        }
        adasyn = ADASYN(sampling_strategy=sampling_strategy, random_state=42)
        X_balanced, y_balanced = adasyn.fit_resample(X, y)
        
    elif method == 'borderline_smote':
        sampling_strategy = {
            0: int(n_sick / (1 - healthy_ratio) * healthy_ratio),  
            1: n_sick  
        }
        borderline_smote = BorderlineSMOTE(sampling_strategy=sampling_strategy, random_state=42)
        X_balanced, y_balanced = borderline_smote.fit_resample(X, y)
        
    elif method == 'tomek_links':
        sampling_strategy = {
            0: int(n_sick / (1 - healthy_ratio) * healthy_ratio), 
            1: n_sick 
        }
        smote = SMOTE(sampling_strategy=sampling_strategy, random_state=42)
        X_temp, y_temp = smote.fit_resample(X, y)
        
        tomek = TomekLinks()
        X_balanced, y_balanced = tomek.fit_resample(X_temp, y_temp)
        
    elif method == 'smote_tomek':
        sampling_strategy = {
            0: int(n_sick / (1 - healthy_ratio) * healthy_ratio), 
            1: n_sick  
        }
        smote_tomek = SMOTETomek(sampling_strategy=sampling_strategy, random_state=42)
        X_balanced, y_balanced = smote_tomek.fit_resample(X, y)
        
    elif method == 'smoteenn':
        sampling_strategy = {
            0: int(n_sick / (1 - healthy_ratio) * healthy_ratio),  
            1: n_sick  
        }
        smoteenn = SMOTEENN(sampling_strategy=sampling_strategy, random_state=42)
        X_balanced, y_balanced = smoteenn.fit_resample(X, y)
        
    else:
        raise ValueError("Method must be one of: 'undersample', 'oversample', 'smoteenn', 'adasyn', 'borderline_smote', 'tomek_links', 'smote_tomek', 'class_weights'")
    
    return X_balanced, y_balanced

if __name__ == "__main__":
    microbiome, serum_lipo, metadata = load_data()    
    if 'SampleID' in microbiome.columns:
        microbiome_ids = microbiome['SampleID']
        microbiome_ids.index = microbiome['SampleID']
    else:
        microbiome_ids = None
    if 'SampleID' in serum_lipo.columns:
        serum_lipo_ids = serum_lipo['SampleID']
        serum_lipo_ids.index = serum_lipo['SampleID']
    else:
        serum_lipo_ids = None

    # Convert microbiome data to numeric, replacing any non-numeric values with NaN (except SampleID)
    microbiome_numeric = microbiome.drop(columns=['SampleID']) if 'SampleID' in microbiome.columns else microbiome
    microbiome_numeric = microbiome_numeric.apply(pd.to_numeric, errors='coerce')

    # Convert serum_lipo data to numeric, replacing any non-numeric values with NaN (except SampleID)
    serum_lipo_numeric = serum_lipo.drop(columns=['SampleID']) if 'SampleID' in serum_lipo.columns else serum_lipo
    serum_lipo_numeric = serum_lipo_numeric.apply(pd.to_numeric, errors='coerce')

    # Verify that all columns are numeric (except SampleID)
    verify_numeric_data(microbiome_numeric, "Microbiome", exclude_columns=[])
    verify_numeric_data(serum_lipo_numeric, "Serum Lipid", exclude_columns=[])


    print("\nMissing values in each dataset:")
    print("\nMicrobiome data (numeric only):")
    print(microbiome_numeric.isnull().sum().sum())
    print("\nSerum lipo data (numeric only):")
    print(serum_lipo_numeric.isnull().sum().sum())
    print("\nMetadata:")
    print(metadata.isnull().sum().sum())
    
    print("\nMetadata columns:")
    print(metadata.columns.tolist())
    
    # Step 1: Handle missing values
    print("\nStep 1: Handling missing values...")
    metadata_imputed = handle_missing_values(metadata, method='knn', n_neighbors=5)
    print("Missing values after imputation:", metadata_imputed.isnull().sum().sum())
    
    # Step 2: Smart outlier removal
    print("\nStep 2: Smart outlier removal...")
    microbiome_clean = remove_outliers_smart(microbiome_numeric, n_std=3, max_outlier_percentage=10)
    serum_lipo_clean = remove_outliers_smart(serum_lipo_numeric, n_std=3, max_outlier_percentage=10)
    print(f"Microbiome shape after outlier removal: {microbiome_clean.shape}")
    print(f"Serum lipo shape after outlier removal: {serum_lipo_clean.shape}")
    
    # Step 3: Apply CLR transformation to microbiome data
    print("\nStep 3: Applying CLR transformation to microbiome data...")
    microbiome_clr = clr_transform(microbiome_clean)
    
    # Step 4: Encode metadata
    print("\nStep 4: Metadata preprocessing...")
    metadata_encoded = encode_metadata(metadata_imputed)
    
    # Step 5: Create binary target variable (0 for healthy - group 8, 1 for sick - other groups)
    print("\nStep 5: Creating binary target variable...")
    # Map group 8 to 0 (healthy) and all other groups to 1 (sick)
    y = metadata_encoded.set_index('SampleID')['PATGROUPFINAL_C'].map(lambda x: 0 if x == '8' else 1)
    
    # Print class distribution
    print("\nClass distribution:")
    print("Healthy (0):", (y == 0).sum())
    print("Sick (1):", (y == 1).sum())
    
    # Print group distribution
    print("\nGroup distribution:")
    print(metadata_encoded['PATGROUPFINAL_C'].value_counts())
    
    # Step 6: Prepare features with proper SampleID-based merging
    print("\nStep 6: Preparing features with SampleID-based merging...")
    
    # Handle missing values in metadata features
    print("Handling missing values in metadata features...")
    metadata_features = metadata_encoded.drop(columns=['PATGROUPFINAL_C'])
    metadata_features_imputed = handle_missing_values(metadata_features, method='knn', n_neighbors=5)

    # Ensure all DataFrames have SampleID as index for proper merging
    print("Setting SampleID as index for all datasets...")


    if microbiome_ids is not None:
        microbiome_clr_with_id = microbiome_clr.copy()
        try:
            ids_for_clean = microbiome['SampleID'].reindex(microbiome_clean.index).values
            if pd.isna(ids_for_clean).any():
                raise KeyError("Reindexed IDs contained NaN; falling back to positional selection")
        except Exception:
            ids_for_clean = microbiome['SampleID'].to_numpy()[microbiome_clean.index]
        microbiome_clr_with_id.insert(0, 'SampleID', ids_for_clean)
        microbiome_clr_indexed = microbiome_clr_with_id.set_index('SampleID')
    else:
        microbiome_clr_indexed = microbiome_clr.copy()

    if serum_lipo_ids is not None:
        serum_lipo_with_id = serum_lipo_clean.copy()
        try:
            ids_for_clean = serum_lipo['SampleID'].reindex(serum_lipo_clean.index).values
            if pd.isna(ids_for_clean).any():
                raise KeyError("Reindexed IDs contained NaN; falling back to positional selection")
        except Exception:
            ids_for_clean = serum_lipo['SampleID'].to_numpy()[serum_lipo_clean.index]
        serum_lipo_with_id.insert(0, 'SampleID', ids_for_clean)
        serum_lipo_indexed = serum_lipo_with_id.set_index('SampleID')
    else:
        serum_lipo_indexed = serum_lipo_clean.copy()

    if 'SampleID' in metadata_features_imputed.columns:
        metadata_indexed = metadata_features_imputed.set_index('SampleID')
    else:
        metadata_indexed = metadata_features_imputed.copy()

    common_ids = [sid for sid in microbiome_clr_indexed.index
                if sid in serum_lipo_indexed.index and sid in metadata_indexed.index]



    print(f"Found {len(common_ids)} common samples across all datasets")
    
    # Filter all datasets to only include common samples
    microbiome_clr_filtered = microbiome_clr_indexed.loc[list(common_ids)]
    serum_lipo_filtered = serum_lipo_indexed.loc[list(common_ids)]
    metadata_filtered = metadata_indexed.loc[list(common_ids)]
    
    # Verify alignment
    print(f"After filtering - Microbiome: {microbiome_clr_filtered.shape}, Serum lipo: {serum_lipo_filtered.shape}, Metadata: {metadata_filtered.shape}")
    print(f"SampleID alignment check - All indices match: {microbiome_clr_filtered.index.equals(serum_lipo_filtered.index) and serum_lipo_filtered.index.equals(metadata_filtered.index)}")

    # Combine all features using proper SampleID-based merge
    print("Combining features using SampleID-based merge...")
    X = pd.concat([
        microbiome_clr_filtered,
        serum_lipo_filtered,
        metadata_filtered
    ], axis=1)
    

    X = X.reset_index(drop=True)
    
    if 'SampleID' in X.columns:
        print("Removing SampleID column from features...")
        X = X.drop(columns=['SampleID'])

    y_aligned = y.loc[list(common_ids)].reset_index(drop=True)

    print("Checking for non-numeric data...")
    non_numeric_cols = []
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            non_numeric_cols.append(col)
            print(f"Found non-numeric column: {col} with dtype: {X[col].dtype}")
            X[col] = pd.to_numeric(X[col], errors='coerce')
    
    if non_numeric_cols:
        print(f"Converted {len(non_numeric_cols)} non-numeric columns to numeric")
    
    imputer = SimpleImputer(strategy='mean')
    X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

    print("\nFeature information:")
    print(f"Total number of features: {X.shape[1]}")
    print(f"Microbiome features: {len(microbiome_clr_filtered.columns)}")
    print(f"Serum lipo features: {len(serum_lipo_filtered.columns)}")
    print(f"Metadata features: {len(metadata_filtered.columns)}")
    print(f"Number of samples after alignment: {X.shape[0]}")
    print(f"Number of NaNs in X: {X.isnull().sum().sum()}")
    
    print("\nSaving processed datasets before train-test split...")
    processed_dir = 'processed_data_intermediate'
    if not os.path.exists(processed_dir):
        os.makedirs(processed_dir)

    print("Saving CLR-transformed microbiome data...")
    microbiome_clr_filtered.reset_index().to_csv(f'{processed_dir}/microbiome_clr_transformed.csv', index=False)

    print("Saving cleaned serum lipid data...")
    serum_lipo_filtered.reset_index().to_csv(f'{processed_dir}/serum_lipo_cleaned.csv', index=False)

    print("Saving encoded metadata...")
    metadata_encoded.to_csv(f'{processed_dir}/metadata_encoded.csv', index=False)

    print("Saving combined features with target...")


    combined_data = pd.concat([X.reset_index(drop=True), pd.Series(y_aligned.reset_index(drop=True), name='target')], axis=1)
    combined_data.to_csv(f'{processed_dir}/combined_features_with_target.csv', index=False)


    print("Saving feature information...")
    feature_info = {
        'total_features': int(X.shape[1]),
        'microbiome_features': int(len(microbiome_clr_filtered.columns)),
        'serum_lipo_features': int(len(serum_lipo_filtered.columns)),
        'metadata_features': int(len(metadata_filtered.columns)),
        'total_samples': int(X.shape[0]),
        'healthy_samples': int((y_aligned == 0).sum()),
        'sick_samples': int((y_aligned == 1).sum())
    }

    with open(f'{processed_dir}/feature_info.json', 'w') as f:
        json.dump(feature_info, f, indent=2)

    print(f"All processed datasets saved in '{processed_dir}' directory")

    # Step 7: Split data into train and test sets
    print("\nStep 7: Splitting data into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_aligned, test_size=0.2, random_state=42, stratify=y_aligned
    )
    
    # Step 8: Balance the training data using different methods and ratios
    print("\nStep 8: Balancing training data...")

    balancing_methods = [
        'undersample', 
        'oversample', 
        'smoteenn',
        'adasyn',
        'borderline_smote',
        'tomek_links',
        'smote_tomek',
        'class_weights'
    ]

    
    # Define healthy ratios
    healthy_ratios = [0.90]
    
    for ratio in healthy_ratios:
        print(f"\nProcessing with {ratio*100}% healthy ratio...")
        
        for method in balancing_methods:
            print(f"\nBalancing using {method} with {ratio*100}% healthy ratio...")
            
            if method == 'class_weights':
                X_train_balanced, y_train_balanced, class_weights = balance_data(
                    X_train, y_train, method=method, healthy_ratio=ratio
                )
                
                balanced_dir = f'processed_data/balanced_{method}_{int(ratio*100)}'
                if not os.path.exists(balanced_dir):
                    os.makedirs(balanced_dir)
                
                pd.concat([X_train_balanced, pd.Series(y_train_balanced, name='target')], axis=1).to_csv(
                    f'{balanced_dir}/train_balanced.csv', index=False
                )
                
                pd.concat([X_test, pd.Series(y_test, name='target')], axis=1).to_csv(
                    f'{balanced_dir}/test.csv', index=False
                )
                
                with open(f'{balanced_dir}/class_weights.json', 'w') as f:
                    json.dump(class_weights, f)
                
                print(f"Balanced data saved in {balanced_dir}")
                print(f"Training set shape: {X_train_balanced.shape}")
                print(f"Class weights: {class_weights}")
                
            else:
                X_train_balanced, y_train_balanced = balance_data(
                    X_train, y_train, method=method, healthy_ratio=ratio
                )
                
                balanced_dir = f'processed_data/balanced_{method}_{int(ratio*100)}'
                if not os.path.exists(balanced_dir):
                    os.makedirs(balanced_dir)
                
                pd.concat([X_train_balanced, pd.Series(y_train_balanced, name='target')], axis=1).to_csv(
                    f'{balanced_dir}/train_balanced.csv', index=False
                )
                
                pd.concat([X_test, pd.Series(y_test, name='target')], axis=1).to_csv(
                    f'{balanced_dir}/test.csv', index=False
                )
                
                print(f"Balanced data saved in {balanced_dir}")
                print(f"Training set shape: {X_train_balanced.shape}")
                print(f"Healthy samples in training: {(y_train_balanced == 0).sum()}")
                print(f"Sick samples in training: {(y_train_balanced == 1).sum()}")
    
    print("\nAll processed and balanced datasets have been saved in the 'processed_data' directory") 