# -*- coding: utf-8 -*-
"""用真实增量建模数据生成交互式看板（plotly）和静态截图（matplotlib）。"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "multi_attribution_sample.csv"))

df["size_group"] = pd.qcut(df["Size"], 3, labels=["Small", "Medium", "Large"])

# 真实的分组均值
g = df.groupby(["size_group", "Discount"])["Revenue"].mean().unstack()
disc_uplift = (g[1] - g[0]).round(0)
gt = df.groupby(["size_group", "Tech Support"])["Revenue"].mean().unstack()
tech_uplift = (gt[1] - gt[0]).round(0)
avg_rev = df["Revenue"].mean()
n = len(df)

# T-Learner 个体增量，用于排序视图
features = ["IT Spend", "Employee Count", "PC Count", "Size"] + \
           ["Global Flag", "Major Flag", "SMC Flag", "Commercial Flag"]
X = df[features]
t, y = df["Discount"], df["Revenue"]
m1 = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
m0 = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
m1.fit(X[t == 1], y[t == 1]); m0.fit(X[t == 0], y[t == 0])
df["uplift"] = m1.predict(X) - m0.predict(X)
ranked = df.sort_values("uplift", ascending=False)
top_pct = [0.1, 0.2, 0.3]
top_vals = [round(ranked.iloc[:int(n * p)]["uplift"].mean()) for p in top_pct]
all_val = round(df["uplift"].mean())

# ---------- 交互式 HTML 看板 ----------
fig = make_subplots(
    rows=2, cols=2,
    subplot_titles=("Average revenue by customer size",
                    "Discount uplift by customer size",
                    "Tech support uplift by customer size",
                    "Targeting value: top-percent customers"),
    specs=[[{"type": "bar"}, {"type": "bar"}], [{"type": "bar"}, {"type": "bar"}]],
    vertical_spacing=0.18, horizontal_spacing=0.12)

fig.add_trace(go.Bar(x=g.index.tolist(), y=g[[0, 1]].mean(axis=1).round(0).tolist(),
                     marker_color="#4C78A8", name="Avg revenue",
                     text=g[[0, 1]].mean(axis=1).round(0).tolist(), textposition="outside"),
              row=1, col=1)
fig.add_trace(go.Bar(x=disc_uplift.index.tolist(), y=disc_uplift.tolist(),
                     marker_color="#E45756", name="Discount uplift",
                     text=disc_uplift.tolist(), textposition="outside"),
              row=1, col=2)
fig.add_trace(go.Bar(x=tech_uplift.index.tolist(), y=tech_uplift.tolist(),
                     marker_color="#54A24B", name="Tech support uplift",
                     text=tech_uplift.tolist(), textposition="outside"),
              row=2, col=1)
fig.add_trace(go.Bar(x=["Top 10%", "Top 20%", "Top 30%", "All"],
                     y=top_vals + [all_val],
                     marker_color=["#F2A900", "#F2A900", "#F2A900", "#9C9C9C"],
                     name="Predicted uplift",
                     text=top_vals + [all_val], textposition="outside"),
              row=2, col=2)

fig.update_layout(
    title=dict(text="Software Sales Incentive - Uplift Dashboard", x=0.5, font=dict(size=20)),
    showlegend=False, height=800, margin=dict(t=90, b=60),
    annotations=[
        dict(x=0.01, y=1.06, xref="paper", yref="paper", showarrow=False,
             text="Customers: %d  |  Avg revenue: $%s  |  Data: EconML public sample" % (n, format(int(avg_rev), ",")),
             font=dict(size=13)),
        dict(x=0.01, y=-0.02, xref="paper", yref="paper", showarrow=False,
             text="Uplift = mean(treated) - mean(control) within each segment; targeting values from T-Learner ranking.",
             font=dict(size=11)),
    ])
fig.update_yaxes(title_text="USD", row=1, col=1)
fig.update_yaxes(title_text="USD", row=1, col=2)
fig.update_yaxes(title_text="USD", row=2, col=1)
fig.update_yaxes(title_text="USD", row=2, col=2)

html_path = os.path.join(HERE, "dashboard.html")
fig.write_html(html_path, include_plotlyjs=True, full_html=True)
print("HTML saved:", html_path, os.path.getsize(html_path), "bytes")

# ---------- 静态截图（作品集用）----------
plt.rcParams["axes.unicode_minus"] = False
fig2, ax = plt.subplots(2, 2, figsize=(13, 8))
fig2.suptitle("Software Sales Incentive - Uplift Dashboard", fontsize=16, fontweight="bold")
ax[0, 0].bar(g.index.tolist(), g[[0, 1]].mean(axis=1).values, color="#4C78A8")
ax[0, 0].set_title("Average revenue by customer size")
ax[0, 1].bar(disc_uplift.index.tolist(), disc_uplift.values, color="#E45756")
ax[0, 1].set_title("Discount uplift by customer size")
ax[1, 0].bar(tech_uplift.index.tolist(), tech_uplift.values, color="#54A24B")
ax[1, 0].set_title("Tech support uplift by customer size")
ax[1, 1].bar(["Top 10%", "Top 20%", "Top 30%", "All"], top_vals + [all_val],
             color=["#F2A900", "#F2A900", "#F2A900", "#9C9C9C"])
ax[1, 1].set_title("Targeting value: top-percent customers")
for a in ax.ravel():
    a.set_ylabel("USD")
    a.grid(axis="y", alpha=0.3)
fig2.text(0.01, 0.01, "Customers: %d | Avg revenue: $%s" % (n, format(int(avg_rev), ",")),
          transform=fig2.transFigure, fontsize=10)
fig2.tight_layout(rect=[0, 0.03, 1, 0.95])
png_path = os.path.join(HERE, "dashboard.png")
fig2.savefig(png_path, dpi=130)
print("PNG saved:", png_path, os.path.getsize(png_path), "bytes")

print("Segment discount uplift:", disc_uplift.to_dict())
print("Segment tech uplift:", tech_uplift.to_dict())
print("Targeting values:", top_vals, "all:", all_val)
