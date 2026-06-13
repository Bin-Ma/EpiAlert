# 布病阳性率实时预测系统

基于 LightGBM + Open-Meteo 实时天气数据的湖北省布病阳性率链式递归预测。

## 核心能力

- **实时天气**: 自动拉取 Open-Meteo API 17 市天气数据，省级聚合
- **链式递归预测**: 未来月份使用上期预测值作为自回归特征 (lag1)
- **任意日期**: 输入目标日期，输出阳性率点预测

## 文件说明

| 文件 | 说明 |
|------|------|
| `train_lgb.py` | 训练脚本 (需要 Excel 天气数据) |
| `realtime_predict_lightgbm.py` | 实时预测脚本 (Open-Meteo API) |
| `demo_realtime.py` | 演示脚本 (回测 + 未来预测 + 可视化) |
| `lgb_model.pkl` | 训练好的 LightGBM 模型 |
| `lgb_metadata.json` | 模型特征元数据 |

## 环境

```bash
pip install lightgbm pandas numpy scipy matplotlib requests openpyxl
```

## 使用

```bash
# 实时预测指定日期
python realtime_predict_lightgbm.py 2026-06-13

# 演示 (回测 + 未来预测 + 出图)
python demo_realtime.py
```

## 特征

4 气象特征 (上月气温/气压/降水/风速) + 12 月份哑变量 + 1 自回归项 (lag1) = 17 特征

## 模型

LightGBM Regressor: num_leaves=16, max_depth=5, learning_rate=0.03, n_estimators=200
