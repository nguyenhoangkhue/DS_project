"""Split Renewable.csv into train/val/test chronologically (70/15/15).
Val and test include context rows from preceding split so lag_96 works correctly."""
import pandas as pd

df = pd.read_csv('Renewable.csv')
df['Time'] = pd.to_datetime(df['Time'])
df = df.sort_values('Time').reset_index(drop=True)

n = len(df)
train_end = int(n * 0.7)
val_end = int(n * 0.85)
ctx = 200

df['_context'] = 0

# train.csv: no context needed (chronological start)
df.iloc[:train_end].to_csv('train.csv', index=False)

# val.csv: 200 context rows from end of train + val rows
val_ctx = df.iloc[train_end - ctx:train_end].copy()
val_ctx['_context'] = 1
val_data = df.iloc[train_end:val_end].copy()
pd.concat([val_ctx, val_data]).to_csv('val.csv', index=False)

# test.csv: 200 context rows from end of val + test rows
test_ctx = df.iloc[val_end - ctx:val_end].copy()
test_ctx['_context'] = 1
test_data = df.iloc[val_end:].copy()
pd.concat([test_ctx, test_data]).to_csv('test.csv', index=False)

print(f"Data split: train={train_end}, val={val_end - train_end}+{ctx}ctx, test={n - val_end}+{ctx}ctx")
