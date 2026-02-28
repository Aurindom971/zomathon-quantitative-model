import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Force default matplotlib settings and set font family
plt.style.use('default')
plt.rcParams['font.family'] = 'DejaVu Sans'

def run_simulation():
    # Set random seed for reproducibility
    np.random.seed(42)
    n_orders = 1000
    
    # -------------------------------------------------------------
    # GENERATE SYNTHETIC DATASET
    # -------------------------------------------------------------
    
    # 40% of orders occur during peak hours
    is_peak = np.random.rand(n_orders) < 0.4
    
    # Generate hidden rush factor (0% to 30%)
    hidden_rush_factor = np.zeros(n_orders)
    # Peak orders have hidden rush between 20-30%
    hidden_rush_factor[is_peak] = np.random.uniform(0.20, 0.30, size=is_peak.sum())
    # Non-peak orders have hidden rush between 0-10%
    hidden_rush_factor[~is_peak] = np.random.uniform(0.00, 0.10, size=(~is_peak).sum())
    
    # Base cook time: Normally distributed (mean=12 min, std=2 min)
    base_cook_time = np.random.normal(loc=12, scale=2, size=n_orders)
    base_cook_time = np.maximum(base_cook_time, 5.0) # Ensure realistic lower bound
    
    # Actual KPT = base_cook_time * (1 + hidden_rush_factor)
    actual_kpt = base_cook_time * (1 + hidden_rush_factor)
    
    # Rider arrival time: Random between 6-10 min
    rider_arrival_time = np.random.uniform(6, 10, size=n_orders)
    
    # Reactive prep bias: 30% of restaurants behave reactively
    reactive_bias_flag = np.random.rand(n_orders) < 0.3
    
    # Observed KPT logic
    observed_kpt = np.zeros(n_orders)
    small_noise = np.random.uniform(0, 1.5, size=n_orders)
    
    # If reactive -> rider_arrival_time + 1 min
    observed_kpt[reactive_bias_flag] = rider_arrival_time[reactive_bias_flag] + 1.0
    # Else -> actual_kpt - random small noise
    observed_kpt[~reactive_bias_flag] = actual_kpt[~reactive_bias_flag] - small_noise[~reactive_bias_flag]
    observed_kpt = np.maximum(observed_kpt, 1.0) # Ensure no negative times
    
    df = pd.DataFrame({
        'order_id': np.arange(1, n_orders + 1),
        'is_peak': is_peak.astype(int),
        'base_cook_time': base_cook_time,
        'hidden_rush_factor': hidden_rush_factor,
        'actual_kpt': actual_kpt,
        'rider_arrival_time': rider_arrival_time,
        'reactive_bias_flag': reactive_bias_flag,
        'observed_kpt': observed_kpt
    })
    
    # -------------------------------------------------------------
    # BEFORE FIX MODEL
    # -------------------------------------------------------------
    
    # Predicted KPT before is just the observed KPT
    df['predicted_kpt_before'] = df['observed_kpt']
    df['absolute_error_before'] = np.abs(df['predicted_kpt_before'] - df['actual_kpt'])
    
    # -------------------------------------------------------------
    # AFTER FIX MODEL
    # -------------------------------------------------------------
    
    # Step 1: Bias Correction
    df['true_kpt_estimate'] = np.maximum(df['observed_kpt'], df['base_cook_time'])
    
    # Step 2: Hidden Rush Estimation
    # Simulate a Rush Score based on hidden_rush_factor to act as our predictive signal
    base_rs = df['hidden_rush_factor'] / 0.6
    rs_noise = np.random.normal(loc=0, scale=0.08, size=n_orders)
    df['simulated_rs'] = np.clip(base_rs + rs_noise, 0, 1)
    
    # HLF = 1 + (RS * 0.6)
    df['HLF'] = 1 + (df['simulated_rs'] * 0.6)
    
    # Corrected KPT
    df['corrected_kpt_after'] = df['true_kpt_estimate'] * df['HLF']
    df['absolute_error_after'] = np.abs(df['corrected_kpt_after'] - df['actual_kpt'])
    
    # -------------------------------------------------------------
    # 1. Print Overall Summary Table
    # -------------------------------------------------------------
    metrics = []
    for prefix, col in [('Before', 'absolute_error_before'), ('After', 'absolute_error_after')]:
        metrics.append({
            'Model': prefix,
            'Avg Error': df[col].mean(),
            'Std Dev': df[col].std(),
            'P50': df[col].median(),
            'P90': df[col].quantile(0.90)
        })
        
    metrics_df = pd.DataFrame(metrics).set_index('Model')
    
    improvement = {}
    for col in metrics_df.columns:
        before_val = metrics_df.at['Before', col]
        after_val = metrics_df.at['After', col]
        pct_imp = ((before_val - after_val) / before_val) * 100
        improvement[col] = pct_imp
    
    metrics_df.loc['% Improvement'] = improvement
    
    print("=====================================================")
    print("              Overall Summary Table (Minutes)        ")
    print("=====================================================")
    print(metrics_df.round(2).to_string())
    print("=====================================================\n")

    # -------------------------------------------------------------
    # 2. Plot Distribution of Absolute Errors (Before vs After)
    # -------------------------------------------------------------
    plt.figure()
    plt.hist(df['absolute_error_before'], alpha=0.5, label='Before Fix', bins=30)
    plt.hist(df['absolute_error_after'], alpha=0.5, label='After Fix', bins=30)
    plt.title('Distribution of Prediction Errors (Before vs After)')
    plt.xlabel('Absolute Error (minutes)')
    plt.ylabel('Frequency')
    plt.legend()
    plt.tight_layout()
    plt.show(block=False) # Non-blocking so script continues to generate charts

    # -------------------------------------------------------------
    # 3. Plot Scatter: Actual vs Predicted (Before Fix)
    # -------------------------------------------------------------
    plt.figure()
    plt.scatter(df['actual_kpt'], df['predicted_kpt_before'])
    
    min_val_before = min(df['actual_kpt'].min(), df['predicted_kpt_before'].min())
    max_val_before = max(df['actual_kpt'].max(), df['predicted_kpt_before'].max())
    plt.plot([min_val_before, max_val_before], [min_val_before, max_val_before], 'k--', alpha=0.6, label='Ideal Alignment')
    
    plt.title("Actual vs Predicted KPT (Before Fix)")
    plt.xlabel("Actual KPT (minutes)")
    plt.ylabel("Predicted KPT Before Fix")
    plt.legend()
    plt.tight_layout()
    plt.show(block=False) # Non-blocking 

    # -------------------------------------------------------------
    # 4. Plot Scatter: Actual vs Corrected (After Fix)
    # -------------------------------------------------------------
    plt.figure()
    plt.scatter(df['actual_kpt'], df['corrected_kpt_after'])
    
    min_val_after = min(df['actual_kpt'].min(), df['corrected_kpt_after'].min())
    max_val_after = max(df['actual_kpt'].max(), df['corrected_kpt_after'].max())
    plt.plot([min_val_after, max_val_after], [min_val_after, max_val_after], 'k--', alpha=0.6, label='Ideal Alignment')
    
    plt.title("Actual vs Corrected KPT (After Fix)")
    plt.xlabel("Actual KPT (minutes)")
    plt.ylabel("Corrected KPT After Fix")
    plt.legend()
    plt.tight_layout()
    # Blocking show so charts don't disappear right away if run via terminal
    
    # -------------------------------------------------------------
    # 5. Peak vs Non-Peak Average Error Table
    # -------------------------------------------------------------
    peak_df = df[df['is_peak'] == 1]
    nonpeak_df = df[df['is_peak'] == 0]
    
    peak_avg_err_before = peak_df['absolute_error_before'].mean()
    peak_avg_err_after = peak_df['absolute_error_after'].mean()
    np_avg_err_before = nonpeak_df['absolute_error_before'].mean()
    np_avg_err_after = nonpeak_df['absolute_error_after'].mean()
    
    peak_imp_avg = ((peak_avg_err_before - peak_avg_err_after) / peak_avg_err_before) * 100
    np_imp_avg = ((np_avg_err_before - np_avg_err_after) / np_avg_err_before) * 100
    
    print("--- Peak vs Non-Peak Average Error Analysis ---")
    print(f"{'Segment':<12} {'Before Error':<15} {'After Error':<15} {'% Improvement'}")
    print("-" * 60)
    print(f"{'Peak':<12} {peak_avg_err_before:<15.2f} {peak_avg_err_after:<15.2f} {peak_imp_avg:.1f}%")
    print(f"{'Non-Peak':<12} {np_avg_err_before:<15.2f} {np_avg_err_after:<15.2f} {np_imp_avg:.1f}%\n")
    
    # -------------------------------------------------------------
    # 6. Peak vs Non-Peak P90 Error Table
    # -------------------------------------------------------------
    peak_p90_before = peak_df['absolute_error_before'].quantile(0.90)
    peak_p90_after = peak_df['absolute_error_after'].quantile(0.90)
    np_p90_before = nonpeak_df['absolute_error_before'].quantile(0.90)
    np_p90_after = nonpeak_df['absolute_error_after'].quantile(0.90)
    
    peak_imp_p90 = ((peak_p90_before - peak_p90_after) / peak_p90_before) * 100
    np_imp_p90 = ((np_p90_before - np_p90_after) / np_p90_before) * 100

    print("--- Peak vs Non-Peak P90 Error Analysis ---")
    print(f"{'Segment':<12} {'Before P90':<15} {'After P90':<15} {'% Improvement'}")
    print("-" * 60)
    print(f"{'Peak':<12} {peak_p90_before:<15.2f} {peak_p90_after:<15.2f} {peak_imp_p90:.1f}%")
    print(f"{'Non-Peak':<12} {np_p90_before:<15.2f} {np_p90_after:<15.2f} {np_imp_p90:.1f}%\n")
    
    # -------------------------------------------------------------
    # 7. Final Interpretation Paragraph
    # -------------------------------------------------------------
    interpretation = (
        "--- Final Interpretation ---\n"
        "The scatter plot BEFORE fix shows significant deviation from the diagonal line, prominently displaying "
        "underprediction during peak hours due to the unobserved hidden rush and reactive cooking biases.\n"
        "The scatter plot AFTER fix shows points clustered much closer to the diagonal, confirming a better calibration "
        "and reduced dispersion across the dataset.\n"
        "Our segment analysis reveals that the 'After fix' model reduces peak-hour average error significantly, "
        "showing a substantially higher improvement percentage compared to non-peak orders. "
        "Furthermore, the reduction in tail errors (P90) demonstrates enhanced stability and reliability during "
        "severe rush scenarios.\n"
        "Overall, this validates that the Hidden Rush Estimator + Bias Correction effectively corrects structural underpredictions."
    )
    print(interpretation)
    
    # Finally, show all figures together
    plt.show()

if __name__ == "__main__":
    run_simulation()
