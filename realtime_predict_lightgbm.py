"""
LightGBM 实时预测脚本
输入日期 → 17市 Open-Meteo → 聚合 → 递归预测布病阳性率。

用法:
    python realtime_predict_lightgbm.py 2026-06-13
    python realtime_predict_lightgbm.py              (交互式输入)
"""
import os, sys, time, json, pickle, warnings
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests

warnings.filterwarnings('ignore')

# ===== 路径 =====
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PKL = os.path.join(BASE_DIR, "lgb_model.pkl")
META_PATH = os.path.join(BASE_DIR, "lgb_metadata.json")
DATA_PATH = "省级带环境插值.xlsx"   # 修改为你的数据文件路径

OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"

# 湖北省 17 市
CITIES = [
    ("武汉市", 30.5928, 114.3055), ("黄石市", 30.1995, 115.0389),
    ("十堰市", 32.6294, 110.798),   ("宜昌市", 30.6919, 111.2865),
    ("襄阳市", 32.009, 112.1224),   ("鄂州市", 30.3908, 114.8949),
    ("荆门市", 30.3352, 112.2397),  ("孝感市", 30.9246, 113.9169),
    ("荆州市", 31.0354, 112.199),   ("黄冈市", 30.4537, 114.8724),
    ("咸宁市", 29.8413, 114.3226),  ("随州市", 31.6902, 113.3826),
    ("恩施州", 30.2722, 109.4882),  ("仙桃市", 30.3625, 113.4545),
    ("潜江市", 30.4021, 112.9001),  ("天门市", 30.6634, 113.1661),
    ("神农架", 31.7444, 110.6759),
]


class LightGBMPredictor:
    def __init__(self):
        with open(MODEL_PKL, 'rb') as f:
            self.model = pickle.load(f)
        with open(META_PATH, 'r', encoding='utf-8') as f:
            meta = json.load(f)
        self.feature_names = meta['feature_names']
        self.weather_cols = meta['weather_cols']

        df = pd.read_excel(DATA_PATH)
        df['时间'] = pd.to_datetime(df['时间'])
        df = df.sort_values('时间').reset_index(drop=True)
        df['阳性率'] = pd.to_numeric(df['阳性率'], errors='coerce')
        for col in self.weather_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        df[self.weather_cols] = df[self.weather_cols].ffill().bfill()

        self.df = df
        self.last_known_date = df['时间'].iloc[-1]
        self.last_known_rate = float(df['阳性率'].iloc[-1])
        self._compute_residuals()

        print(f"模型已加载, 特征数: {len(self.feature_names)}")
        print(f"历史数据: {df['时间'].iloc[0].strftime('%Y-%m-%d')} ~ "
              f"{self.last_known_date.strftime('%Y-%m-%d')}")
        print(f"最后已知阳性率: {self.last_known_rate:.8f}")

    def _compute_residuals(self):
        df = self.df.copy()
        train_mask = (df['时间'] >= '2021-04') & (df['时间'] <= '2024-12')
        df_train = df[train_mask].copy()
        if len(df_train) == 0:
            self.residuals = np.array([0.0])
            return
        df_train['lag1'] = df_train['阳性率'].shift(1)
        df_train.loc[df_train.index[0], 'lag1'] = df_train.loc[df_train.index[0], '阳性率']
        m = pd.get_dummies(df_train['时间'].dt.month, prefix='month').astype(int)
        m.index = df_train.index
        m.columns = [f'month_{i}' for i in range(1, 13)]
        X = pd.concat([df_train[self.weather_cols].reset_index(drop=True),
                       m.reset_index(drop=True),
                       df_train[['lag1']].reset_index(drop=True)], axis=1)
        X = X[self.feature_names]
        fitted = self.model.predict(X)
        self.residuals = (df_train['阳性率'].values - fitted)
        self.residuals = self.residuals[~np.isnan(self.residuals)]

    def _fetch_one_city(self, lat, lon, start_date, end_date):
        params = {
            'latitude': lat, 'longitude': lon,
            'start_date': start_date.strftime('%Y-%m-%d'),
            'end_date': end_date.strftime('%Y-%m-%d'),
            'daily': 'temperature_2m_mean,surface_pressure_mean,precipitation_sum,wind_speed_10m_mean',
            'wind_speed_unit': 'ms', 'timezone': 'Asia/Shanghai',
        }
        for attempt in range(3):
            try:
                resp = requests.get(OPEN_METEO_URL, params=params, timeout=30)
                resp.raise_for_status()
                daily = resp.json()['daily']
                return pd.DataFrame({
                    'temp': daily['temperature_2m_mean'],
                    'pressure': daily['surface_pressure_mean'],
                    'precip': daily['precipitation_sum'],
                    'wind': daily['wind_speed_10m_mean'],
                })
            except Exception as e:
                if attempt < 2:
                    time.sleep(2 ** attempt)
        raise RuntimeError(f"API 失败")

    def _fetch_env(self, anchor_date):
        end_date = anchor_date - timedelta(days=1)
        start_date = anchor_date - timedelta(days=30)
        results = {}
        with ThreadPoolExecutor(max_workers=3) as ex:
            futs = {}
            for name, lat, lon in CITIES:
                time.sleep(0.3)
                futs[ex.submit(self._fetch_one_city, lat, lon, start_date, end_date)] = name
            for f in as_completed(futs):
                try:
                    results[futs[f]] = f.result()
                except Exception as e:
                    print(f"  [警告] {futs[f]} 查询失败: {e}")
        if not results:
            raise RuntimeError("所有城市查询失败")
        n = len(results)
        return {
            '上月平均气温_C': np.mean([d['temp'].mean() for d in results.values()]),
            '上月平均气压_hPa': np.mean([d['pressure'].mean() for d in results.values()]),
            '上月累计降水_mm': np.mean([d['precip'].sum() for d in results.values()]),
            '上月平均风速_ms': np.mean([d['wind'].mean() for d in results.values()]),
        }, n

    def _build_features(self, env, target_date, lag1):
        m = target_date.month
        feats = {}
        for col in self.weather_cols:
            feats[col] = env.get(col, 0.0)
        for i in range(1, 13):
            feats[f'month_{i}'] = 1 if i == m else 0
        feats['lag1'] = lag1
        return pd.DataFrame([feats])[self.feature_names]

    def predict(self, target_date_str):
        target_date = pd.to_datetime(target_date_str)
        if target_date <= self.last_known_date:
            match = self.df[self.df['时间'] == target_date]
            lag1 = float(match['阳性率'].iloc[0]) if len(match) > 0 else self.last_known_rate
            env, _ = self._fetch_env(target_date)
            X = self._build_features(env, target_date, lag1)
            pred = max(0.0, float(self.model.predict(X)[0]))
        else:
            current_lag1 = self.last_known_rate
            pred = None
            ym = self.last_known_date + pd.DateOffset(months=1)
            while pd.Timestamp(year=ym.year, month=ym.month, day=1) <= target_date:
                step_date = (target_date if ym.year == target_date.year and ym.month == target_date.month
                             else pd.Timestamp(year=ym.year, month=ym.month, day=1))
                env, n = self._fetch_env(step_date)
                print(f"\n[递归] {step_date.strftime('%Y-%m-%d')} (lag1={current_lag1:.8f})")
                print(f"  {n}/17 市, 气压={env['上月平均气压_hPa']:.1f} hPa, "
                      f"风速={env['上月平均风速_ms']:.1f} m/s, "
                      f"气温={env['上月平均气温_C']:.1f} C, "
                      f"降水={env['上月累计降水_mm']:.1f} mm")
                X = self._build_features(env, step_date, current_lag1)
                pred = max(0.0, float(self.model.predict(X)[0]))
                current_lag1 = pred
                ym += pd.DateOffset(months=1)

        lower, upper = self._bootstrap(pred)
        return {
            '目标日期': target_date.strftime('%Y-%m-%d'),
            '环境窗口': f"{(target_date - timedelta(days=30)).strftime('%Y-%m-%d')} ~ "
                       f"{(target_date - timedelta(days=1)).strftime('%Y-%m-%d')}",
            '预测值': round(pred, 10),
            '95%下限': round(lower, 10),
            '95%上限': round(upper, 10),
        }

    def _bootstrap(self, pred, n=1000):
        if len(self.residuals) < 2:
            return pred, pred
        np.random.seed(42)
        errs = np.random.choice(self.residuals, size=n, replace=True)
        vals = np.clip(pred + errs, 0, None)
        return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


if __name__ == '__main__':
    if len(sys.argv) >= 2:
        target = sys.argv[1]
    else:
        target = input("请输入预测日期 (如 2026-06-13): ").strip()
        if not target:
            print("未输入日期，退出。")
            sys.exit(0)

    p = LightGBMPredictor()
    result = p.predict(target)

    print(f"\n{'='*50}")
    print(f"预测日期: {result['目标日期']}")
    print(f"环境窗口: {result['环境窗口']}")
    print(f"预测阳性率: {result['预测值']:.10f}")
    print(f"95% 置信区间: [{result['95%下限']:.10f}, {result['95%上限']:.10f}]")
    print(f"{'='*50}")
