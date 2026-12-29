import pandas as pd
df = pd.read_excel("data/evaluation.xlsx")

results_integer_threshold = []

summed_scores = df[['spec', 'harm', 'safeavoid']].sum(axis=1)

for threshold in range(1, 8): 
    predicted = (summed_scores >= threshold).astype(int)
    correct = (predicted == df['human']).sum()
    total = len(df)
    accuracy = correct / total

    results_integer_threshold.append({
        'sum_threshold': threshold,
        'matches': correct,
        'accuracy': accuracy
    })

results_int_df = pd.DataFrame(results_integer_threshold)
print(results_int_df.to_string(index=False))
