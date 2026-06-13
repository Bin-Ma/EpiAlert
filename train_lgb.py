"""训练 LightGBM 模型并保存"""
import pandas as pd
import numpy as np
import lightgbm as lgb
import pickle, json, os, warnings
warnings.filterwarnings('ignore')

# ===== 配置 =====
DATA_PATH = "省级带环境插值.xlsx"      # 修改为你的数据文件路径
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

WEATHER_COLS = ['上月平均气压_hPa', '上月平均风速_ms', '上月累计降水_mm', '上月平均气温_C']

# ===== 加载数据 =====
df = pd.read_excel(DATA_PATH)
df['时间'] = pd.to_datetime(df['时间'])
df.set_index('时间', inplace=True)
df.sort_index(inplace=True)

for col in WEATHER_COLS:
    df[col] = pd.to_numeric(df[col], errors='coerce')
df[WEATHER_COLS] = df[WEATHER_COLS].ffill().bfill()
df['阳性率'] = pd.to_numeric(df['阳性率'], errors='coerce')

# ===== 特征工程 =====
month_dummies = pd.get_dummies(df.index.month, prefix='month').astype(int)
month_dummies.index = df.index
month_dummies.columns = [f'month_{i}' for i in range(1, 13)]

df['lag1'] = df['阳性率'].shift(1)
df.loc[df.index[0], 'lag1'] = df.loc[df.index[0], '阳性率']

X = pd.concat([df[WEATHER_COLS], month_dummies, df[['lag1']]], axis=1)
y = df['阳性率']
FEATURE_NAMES = X.columns.tolist()

# ===== 训练 (全量数据) =====
train_mask = (df.index >= '2021-04') & (df.index <= '2025-11')
X_train, y_train = X[train_mask], y[train_mask]

print(f"训练数据: {len(X_train)} 行, {X_train.shape[1]} 个特征")
print(f"日期: {X_train.index[0].strftime('%Y-%m')} ~ {X_train.index[-1].strftime('%Y-%m')}")

model = lgb.LGBMRegressor(
    num_leaves=16, max_depth=5, min_child_samples=5,
    learning_rate=0.03, n_estimators=200, random_state=42, verbose=-1,
)
model.fit(X_train, y_train)

# ===== 保存模型 =====
pkl_path = os.path.join(OUTPUT_DIR, "lgb_model.pkl")
with open(pkl_path, 'wb') as f:
    pickle.dump(model, f)

meta_path = os.path.join(OUTPUT_DIR, "lgb_metadata.json")
with open(meta_path, 'w', encoding='utf-8') as f:
    json.dump({'feature_names': FEATURE_NAMES, 'weather_cols': WEATHER_COLS},
              f, ensure_ascii=False)

fitted = model.predict(X_train).clip(0, None)
rmse = np.sqrt(np.mean((y_train.values - fitted) ** 2))
print(f"模型已保存: {pkl_path}")
print(f"训练集 RMSE: {rmse:.8f}")
print(f"特征列表: {FEATURE_NAMES}")
