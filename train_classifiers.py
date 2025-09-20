import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, precision_recall_curve, auc
import json
import os
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns


def load_balanced_data(method, ratio):
    """Load balanced dataset for a specific method and ratio"""
    data_dir = 'processed_data'
    filename = f'balanced_{method}_{int(ratio*100)}'

    # Special handling for naive baseline: use the original unbalanced split saved under class_weights folder
    if method == 'naive':
        filename = f'balanced_class_weights_{int(ratio*100)}'
    
    train_path = os.path.join(data_dir, filename, 'train_balanced.csv')
    test_path = os.path.join(data_dir, filename, 'test.csv')

    train_df = pd.read_csv(train_path)   
    test_df = pd.read_csv(test_path)

    X_train = train_df.drop(columns=['target'])
    y_train = train_df['target']

    X_test = test_df.drop(columns=['target'])
    y_test = test_df['target']

    
    try:
        if method == 'naive':
            raise StopIteration
        class_counts = y_test.value_counts()
        if 0 in class_counts.index and 1 in class_counts.index:
            n_healthy = int(class_counts[0])
            n_sick = int(class_counts[1])

            target_healthy = int(np.ceil((ratio / (1.0 - ratio)) * n_sick))
            additional_needed = max(0, target_healthy - n_healthy)

            if additional_needed > 0:
                rng = np.random.default_rng(42)
                healthy_indices = y_test[y_test == 0].index.to_numpy()
                sampled_indices = rng.choice(healthy_indices, size=additional_needed, replace=True)

                assert np.all(y_test.loc[sampled_indices] == 0), "Oversampling picked non-healthy samples"
                sick_count_before = int((y_test == 1).sum())

                X_test_extra = X_test.loc[sampled_indices]
                y_test_extra = y_test.loc[sampled_indices]

                X_test = pd.concat([X_test, X_test_extra], axis=0)
                y_test = pd.concat([y_test, y_test_extra], axis=0)

                sick_count_after = int((y_test == 1).sum())
                assert sick_count_after == sick_count_before, "Sick sample count changed during test oversampling"

                # Shuffle to avoid ordering artifacts
                shuffled_order = rng.permutation(X_test.index.to_numpy())
                X_test = X_test.loc[shuffled_order]
                y_test = y_test.loc[shuffled_order]
    except StopIteration:
        pass
    except Exception as e:
        print(f"Warning: failed to balance test set by oversampling healthy class: {e}")

    # Load class weights if they exist
    class_weights = None
    if method == 'class_weights':
        with open(os.path.join(data_dir, filename, 'class_weights.json'), 'r') as f:
            weights_dict = json.load(f)
            class_weights = {int(k): float(v) for k, v in weights_dict.items()}
    
    return X_train, y_train, X_test, y_test, class_weights


def compute_metrics_from_proba(y_true, y_pred_proba, threshold=0.5):
    """Compute metrics from probabilities with AUPR as PR-AUC."""
    precision_points, recall_points, _ = precision_recall_curve(y_true, y_pred_proba)
    aupr_value = auc(recall_points, precision_points)
    y_pred = (y_pred_proba >= threshold).astype(int)
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred),
        'recall': recall_score(y_true, y_pred),
        'f1': f1_score(y_true, y_pred),
        'roc_auc': roc_auc_score(y_true, y_pred_proba),
        'aupr': aupr_value,
        'confusion_matrix': confusion_matrix(y_true, y_pred).tolist()
    }
    return metrics

def create_comparison_plots(results, ratio, results_dir):
    """Create comparison plots for different metrics across methods and classifiers"""
    sns.set_theme(style="whitegrid")
    
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    fig.suptitle(f'AUPR Comparison Across Balancing Methods ({int(ratio*100)}% Healthy Test Ratio)', fontsize=16, y=0.95)
    
    methods = list(results.keys())
    classifiers = list(results[methods[0]].keys())
    
    data = []
    for method in methods:
        for clf in classifiers:
            try:
                score = results[method][clf]['aupr']
            except Exception:
                continue
            data.append({
                'Method': method,
                'Classifier': clf,
                'AUPR': score
            })
    
    df = pd.DataFrame(data)
    
    sns.barplot(data=df, y='Method', x='AUPR', hue='Classifier', ax=ax, palette='viridis')
    ax.set_xlim(0, 1)
    ax.set_xlabel('AUPR Score')
    ax.set_ylabel('Balancing Method')
    ax.legend(title='Classifier', bbox_to_anchor=(1.05, 1), loc='upper left')
    
    for container in ax.containers:
        ax.bar_label(container, fmt='%.3f', padding=5)
    
    plt.tight_layout(rect=[0, 0, 0.85, 0.95])
    
    plot_filename = f'performance_comparison_{int(ratio*100)}healthy_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png'
    plt.savefig(os.path.join(results_dir, plot_filename), bbox_inches='tight', dpi=300)
    plt.close()

def save_results(results, ratio):
    """Save results to a JSON file and create comparison plots"""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_dir = 'classification_results'
    os.makedirs(results_dir, exist_ok=True)
    
    json_file = os.path.join(results_dir, f'classification_results_{int(ratio*100)}healthy_{timestamp}.json')
    plot_file = os.path.join(results_dir, f'performance_comparison_{int(ratio*100)}healthy_{timestamp}.png')
    
    # Remove existing files with the same ratio if they exist
    for file in os.listdir(results_dir):
        if file.startswith(f'classification_results_{int(ratio*100)}healthy_') or \
           file.startswith(f'performance_comparison_{int(ratio*100)}healthy_'):
            os.remove(os.path.join(results_dir, file))
    
    # Save JSON results
    with open(json_file, 'w') as f:
        json.dump(results, f, indent=4)
    
    # Create and save comparison plots
    create_comparison_plots(results, ratio, results_dir)

def regenerate_all_performance_plots():
    """
    Regenerate performance comparison plots for all existing results in classification_results/.
    """
    results_dir = 'classification_results'
    if not os.path.exists(results_dir):
        print(f"Directory '{results_dir}' does not exist.")
        return

    json_files = [f for f in os.listdir(results_dir) if f.endswith('.json') and f.startswith('classification_results_')]
    print(f"Found {len(json_files)} JSON files in '{results_dir}': {json_files}")


    pattern = re.compile(r'classification_results_(\d+)healthy_.*\.json')

    for json_file in json_files:
        print(f"Processing file: {json_file}")
        match = pattern.match(json_file)
        if not match:
            print(f"Filename {json_file} did not match pattern.")
            continue
        ratio_percent = int(match.group(1))
        ratio = ratio_percent / 100.0

        json_path = os.path.join(results_dir, json_file)
        print(f"Loading results from: {json_path}")
        with open(json_path, 'r') as f:
            results = json.load(f)

        print(f"Regenerating plot for {ratio_percent}% healthy ratio...")
        create_comparison_plots(results, ratio, results_dir)
    print("All plots regenerated.")

def main():
    # Define balancing methods and ratios

    balancing_methods = [
        'naive',
        'undersample', 
        'oversample', 
        'smoteenn',
        'adasyn',
        'borderline_smote',
        'tomek_links',
        'smote_tomek',
        'class_weights'
    ]


    healthy_ratios = [0.90]
    
    # Define classifiers
    classifiers = {
        'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42)
    }
    
    # Process each ratio
    for ratio in healthy_ratios:
        print(f"\nProcessing {int(ratio*100)}% healthy ratio...")
        results = {}
        method_probs = {}
        # Load a common test set for ensemble evaluation (original unbalanced test)
        common_test_data = load_balanced_data('naive', ratio)
        X_test_common, y_test_common = common_test_data[2], common_test_data[3]
        
        # Balance the common test set to 90% healthy by oversampling
        try:
            class_counts = y_test_common.value_counts()
            if 0 in class_counts.index and 1 in class_counts.index:
                n_healthy = int(class_counts[0])
                n_sick = int(class_counts[1])
                
                # Target healthy count so that healthy / (healthy + sick) = ratio
                target_healthy = int(np.ceil((ratio / (1.0 - ratio)) * n_sick))
                additional_needed = max(0, target_healthy - n_healthy)
                
                if additional_needed > 0:
                    rng = np.random.default_rng(42)
                    healthy_indices = y_test_common[y_test_common == 0].index.to_numpy()
                    sampled_indices = rng.choice(healthy_indices, size=additional_needed, replace=True)
                    
                    # Safety checks: ensure we only duplicate healthy and sick count is preserved
                    assert np.all(y_test_common.loc[sampled_indices] == 0), "Oversampling picked non-healthy samples"
                    sick_count_before = int((y_test_common == 1).sum())
                    
                    X_test_extra = X_test_common.loc[sampled_indices]
                    y_test_extra = y_test_common.loc[sampled_indices]
                    
                    X_test_common = pd.concat([X_test_common, X_test_extra], axis=0)
                    y_test_common = pd.concat([y_test_common, y_test_extra], axis=0)
                    
                    sick_count_after = int((y_test_common == 1).sum())
                    assert sick_count_after == sick_count_before, "Sick sample count changed during test oversampling"
                    
                    # Shuffle to avoid ordering artifacts
                    shuffled_order = rng.permutation(X_test_common.index.to_numpy())
                    X_test_common = X_test_common.loc[shuffled_order]
                    y_test_common = y_test_common.loc[shuffled_order]
        except Exception as e:
            print(f"Warning: failed to balance common test set by oversampling healthy class: {e}")
        undersample_cache = None
        
        for method in balancing_methods:
            print(f"\nTraining on {method} balanced data...")
            try:
                # Load balanced data
                X_train, y_train, X_test, y_test, class_weights = load_balanced_data(method, ratio)
                
                method_results = {}
                for name, clf in classifiers.items():
                    print(f"Training {name}...")
                    
                    # Set class weights if available
                    if class_weights is not None and method == 'class_weights':
                        clf.set_params(class_weight=class_weights)
                    
                    # Train the model
                    clf.fit(X_train, y_train.values.ravel())
                    
                    # Evaluate the model on the common balanced test set
                    y_pred_proba = clf.predict_proba(X_test_common)[:, 1]
                    metrics = compute_metrics_from_proba(y_test_common, y_pred_proba)
                    method_results[name] = metrics
                    method_probs[method] = y_pred_proba
                    
                    print(f"{name} Results:")
                    print(f"AUPR: {metrics['aupr']:.3f}")
                
                results[method] = method_results

                # Cache undersample data for bootstrapping
                if method == 'undersample':
                    undersample_cache = (X_train.copy(), y_train.copy(), X_test_common.copy(), y_test_common.copy())
                
            except Exception as e:
                print(f"Error processing {method}: {str(e)}")
                continue
        
        # Ensemble across methods: average probabilities on common test set, compute AUPR
        try:
            if len(method_probs) > 0:
                stacked = np.column_stack(list(method_probs.values()))
                avg_proba = stacked.mean(axis=1)
                ensemble_metrics = compute_metrics_from_proba(y_test_common, avg_proba)
                results['ensemble_methods'] = {
                    'RandomForest': ensemble_metrics
                }
                print("\nEnsemble across methods Results:")
                print(f"AUPR: {ensemble_metrics['aupr']:.3f}")
        except Exception as e:
            print(f"Warning: failed to compute ensemble across methods: {e}")

        # Bootstrapped undersampling: 50 bootstrap resamples of undersample train, average probabilities
        try:
            if undersample_cache is not None:
                X_train_u, y_train_u, X_test_u, y_test_u = undersample_cache
                rng = np.random.default_rng(123)
                proba_list = []
                # Pre-compute class indices
                healthy_idx = np.where(y_train_u.values.ravel() == 0)[0]
                sick_idx = np.where(y_train_u.values.ravel() == 1)[0]
                n_healthy = len(healthy_idx)
                n_sick = len(sick_idx)
                if n_healthy == 0 or n_sick == 0:
                    raise ValueError("Cannot bootstrap-undersample: one of the classes has zero samples in undersample set.")
                target_n = min(n_healthy, n_sick)
                for b in range(50):
                    # Bootstrap the minority and undersample the majority to target_n
                    if n_healthy <= n_sick:
                        # Healthy is minority: bootstrap healthy, undersample sick
                        sel_healthy = rng.choice(healthy_idx, size=target_n, replace=True)
                        sel_sick = rng.choice(sick_idx, size=target_n, replace=False)
                    else:
                        # Sick is minority: bootstrap sick, undersample healthy
                        sel_sick = rng.choice(sick_idx, size=target_n, replace=True)
                        sel_healthy = rng.choice(healthy_idx, size=target_n, replace=False)

                    sel_indices = np.concatenate([sel_healthy, sel_sick])
                    # Shuffle selected indices to mix classes
                    sel_indices = rng.permutation(sel_indices)
                    X_boot = X_train_u.iloc[sel_indices]
                    y_boot = y_train_u.iloc[sel_indices]

                    clf = RandomForestClassifier(n_estimators=100, random_state=42)
                    clf.fit(X_boot, y_boot.values.ravel())
                    proba_list.append(clf.predict_proba(X_test_u)[:, 1])
                avg_boot_proba = np.mean(np.column_stack(proba_list), axis=1)
                bootstrap_metrics = compute_metrics_from_proba(y_test_u, avg_boot_proba)
                results['bootstrap_undersample'] = {
                    'RandomForest': bootstrap_metrics
                }
                print("\nBootstrapped undersampling Results (50 runs):")
                print(f"AUPR: {bootstrap_metrics['aupr']:.3f}")
        except Exception as e:
            print(f"Warning: failed to compute bootstrapped undersampling: {e}")

        # Save results for this ratio
        save_results(results, ratio)
        print(f"\nResults for {int(ratio*100)}% healthy ratio saved.")

if __name__ == "__main__":
    main() 
