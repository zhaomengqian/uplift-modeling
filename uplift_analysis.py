# -*- coding: utf-8 -*-
"""软件销售激励的增量效果分析（Uplift / 异质性处理效应）
数据：微软 Multi-investment Attribution 公开样本，2000 个客户
问题：技术支持、折扣这两种激励，分别对哪类客户更能拉动采购额
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from sklearn.ensemble import RandomForestRegressor

df = pd.read_csv("multi_attribution_sample.csv")
print("=" * 60)
print("1. 数据检查")
print("=" * 60)
print("样本量:", len(df), " 字段数:", df.shape[1])
print("缺失值合计:", int(df.isnull().sum().sum()))
print("重复行数:", int(df.duplicated().sum()))
print("列名:", list(df.columns))

# 两个干预变量: Tech Support, Discount; 结果: Revenue
# 协变量: 其余字段
controls = ["Global Flag", "Major Flag", "SMC Flag", "Commercial Flag",
            "IT Spend", "Employee Count", "PC Count", "Size"]

print()
print("=" * 60)
print("2. 两组的朴素对比（未控制其它因素）")
print("=" * 60)
for t in ["Tech Support", "Discount"]:
    g = df.groupby(t)["Revenue"].agg(["count", "mean"])
    diff = g.loc[1, "mean"] - g.loc[0, "mean"]
    print("\n干预:", t)
    print("  未给(n=%d): 平均采购额 %.0f" % (g.loc[0, "count"], g.loc[0, "mean"]))
    print("  给了(n=%d): 平均采购额 %.0f" % (g.loc[1, "count"], g.loc[1, "mean"]))
    print("  朴素差值: %.0f" % diff)

print()
print("=" * 60)
print("3. 协变量调整后的平均增量效果（OLS 回归，控制客户特征）")
print("=" * 60)
for t in ["Tech Support", "Discount"]:
    formula = 'Q("Revenue") ~ Q("%s") + ' % t + " + ".join('Q("%s")' % c for c in controls)
    model = smf.ols(formula, data=df).fit()
    key = [i for i in model.params.index if t in i][0]
    coef = model.params[key]
    lo, hi = model.conf_int().loc[key]
    print("\n干预:", t)
    print("  调整后平均增量 ATE: %.0f 美元" % coef)
    print("  95%% 置信区间: (%.0f, %.0f)" % (lo, hi))
    print("  p 值: %.4g" % model.pvalues[key])

# ---------- 异质性：按客户规模(Size)分层看增量 ----------
print()
print("=" * 60)
print("4. 异质性分析：不同规模客户对折扣的增量反应")
print("=" * 60)
df["size_group"] = pd.qcut(df["Size"], 3, labels=["Small", "Medium", "Large"])
rows = []
for grp, sub in df.groupby("size_group", observed=True):
    for t in ["Tech Support", "Discount"]:
        m0 = sub[sub[t] == 0]["Revenue"].mean()
        m1 = sub[sub[t] == 1]["Revenue"].mean()
        rows.append({"规模": grp, "干预": t, "增量": m1 - m0})
hetero = pd.DataFrame(rows)
print(hetero.to_string(index=False))

pivot_en = pivot = hetero.copy()
pivot_en["干预"] = pivot_en["干预"].replace({"Tech Support": "TechSupport", "Discount": "Discount"})
pivot_en = pivot_en.pivot(index="规模", columns="干预", values="增量")
pivot_en = pivot_en.rename(index={"小规模": "Small", "中规模": "Medium", "大规模": "Large"})
pivot_en.columns = ["Discount", "TechSupport"]
pivot_en.index.name = "Size"
pivot_en.columns.name = ""
pivot_en.plot(kind="bar")
plt.title("Incremental effect by customer size")
plt.xlabel("Customer size")
plt.ylabel("Revenue uplift (USD)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("hetero_effect.png", dpi=150)
print("\n图已保存: hetero_effect.png")

# ---------- T-Learner: 估计每个客户的增量, 做增益排序 ----------
print()
print("=" * 60)
print("5. T-Learner 增益排序（折扣）")
print("=" * 60)
features = ["IT Spend", "Employee Count", "PC Count", "Size"] + \
           ["Global Flag", "Major Flag", "SMC Flag", "Commercial Flag"]
X = df[features]
t = df["Discount"]
y = df["Revenue"]

m1 = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
m0 = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
m1.fit(X[t == 1], y[t == 1])
m0.fit(X[t == 0], y[t == 0])
uplift = m1.predict(X) - m0.predict(X)
df["uplift"] = uplift

ranked = df.sort_values("uplift", ascending=False).reset_index(drop=True)
n = len(ranked)
for pct in [0.1, 0.2, 0.3]:
    top = ranked.iloc[:int(n * pct)]
    print("  优先投放前 %2d%% 客户: 平均预测增量 %.0f 美元" % (pct * 100, top["uplift"].mean()))
print("  全体客户平均预测增量: %.0f 美元" % uplift.mean())

print()
print("全部完成。生成文件: hetero_effect.png")
