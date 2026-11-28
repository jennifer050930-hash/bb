"""
06 關聯分析（Association Rule）

目的：用「規則」的形式，找出哪些國家條件常和「下個月死亡下降／上升」一起出現。
例：{接種率高, 歐洲} → {下月死亡下降}

作法：
  1. 以「每國每月」為一筆交易（transaction），把連續數值切成類別（項目 item）：
       接種率：低（<20%）、中（20–50%）、高（≥50%）
       接種速度：本月接種率增加量 ≥ 當月各國中位數 → 快，否則慢
       本月死亡：≥ 當月各國中位數 → 高，否則低（和同月份的國家比，排除時間趨勢）
       洲別：亞洲、歐洲、非洲、北美洲、南美洲、大洋洲
       下月死亡：下降／上升（結果項目，只放在規則右邊）
  2. 用 Apriori 的想法列舉左邊 1～3 個條件的組合（同一個欄位只取一個值），
     右邊固定為「下月死亡下降」或「下月死亡上升」
  3. 計算三個指標：
       支持度 support = 規則左右兩邊同時出現的比例（這種情況常不常見）
       信賴度 confidence = 左邊成立時，右邊也成立的比例（條件機率）
       提升度 lift = 信賴度 ÷ 右邊本來的比例；> 1 代表「比隨便猜更常一起出現」
  4. 門檻：support ≥ 0.05、confidence ≥ 0.6、lift > 1

注意：規則只代表「常一起出現（有關聯）」，不代表因果。

輸出：results/association_rules.csv、results/association_summary.txt、figures/fig14_association_rules.png
"""
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import PROCESSED, FIG, RESULTS, setup_font

setup_font()
MIN_SUPPORT = 0.05
MIN_CONF = 0.60
MAX_LEFT = 3

cm = pd.read_csv(PROCESSED / "country_month.csv")
df = cm.dropna(subset=["deaths_pm_next", "vacc_rate_change"]).copy()

# ---------- 1. 數值轉成類別 ----------
df["接種率"] = pd.cut(df["vacc_rate"], [-np.inf, 20, 50, np.inf], right=False, labels=["低", "中", "高"]).astype(str)
speed_med = df.groupby("month")["vacc_rate_change"].transform("median")
df["接種速度"] = np.where(df["vacc_rate_change"] >= speed_med, "快", "慢")
death_med = df.groupby("month")["deaths_pm"].transform("median")
df["本月死亡"] = np.where(df["deaths_pm"] >= death_med, "高", "低")
df["洲別"] = df["continent"]
df["下月死亡"] = np.where(df["deaths_pm_next"] < df["deaths_pm"], "下降", "上升")

LEFT_COLS = ["接種率", "接種速度", "本月死亡", "洲別"]
items = pd.DataFrame({f"{c}={v}": (df[c] == v) for c in LEFT_COLS for v in sorted(df[c].unique())})
targets = {f"下月死亡={v}": (df["下月死亡"] == v) for v in ["下降", "上升"]}
n = len(df)

# ---------- 2. 列舉規則（Apriori：支持度不夠的組合不再往下擴充） ----------
frequent = {(): np.ones(n, dtype=bool)}
rules = []
level = [()]
for k in range(1, MAX_LEFT + 1):
    nxt = []
    for base in level:
        used = {i.split("=")[0] for i in base}
        start = items.columns.get_loc(base[-1]) + 1 if base else 0
        for col in items.columns[start:]:
            if col.split("=")[0] in used:
                continue
            mask = frequent[base] & items[col].values
            if mask.mean() < MIN_SUPPORT:
                continue
            key = base + (col,)
            frequent[key] = mask
            nxt.append(key)
            for t_name, t_mask in targets.items():
                both = (mask & t_mask.values).mean()
                if both < MIN_SUPPORT:
                    continue
                conf = both / mask.mean()
                lift = conf / t_mask.mean()
                if conf >= MIN_CONF and lift > 1:
                    rules.append({"左邊條件": "、".join(key), "右邊結果": t_name, "條件數": k,
                                  "筆數": int((mask & t_mask.values).sum()),
                                  "支持度": both, "信賴度": conf, "提升度": lift})
    level = nxt

rules = pd.DataFrame(rules).sort_values(["右邊結果", "提升度", "信賴度"], ascending=[True, False, False])
rules.round(3).to_csv(RESULTS / "association_rules.csv", index=False, encoding="utf-8-sig")

# ---------- 3. 摘要 ----------
base_rate = {t: m.mean() for t, m in targets.items()}
out = [f"關聯分析：{n} 筆（國家 × 月份），{df['iso_code'].nunique()} 國；"
       f"門檻 support ≥ {MIN_SUPPORT}、confidence ≥ {MIN_CONF}、lift > 1",
       "結果本來的比例：" + "、".join(f"{t} {v:.1%}" for t, v in base_rate.items()),
       f"共找到 {len(rules)} 條規則（下降 {sum(rules['右邊結果'] == '下月死亡=下降')} 條、"
       f"上升 {sum(rules['右邊結果'] == '下月死亡=上升')} 條）"]
for t in targets:
    sub = rules[rules["右邊結果"] == t].head(5)
    out.append(f"\n提升度最高的 5 條（→ {t}）：")
    for r in sub.itertuples():
        out.append(f"  {{{r.左邊條件}}} → {{{t}}}  support={r.支持度:.3f}  confidence={r.信賴度:.2f}  lift={r.提升度:.2f}  （{r.筆數} 筆）")
(RESULTS / "association_summary.txt").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))

# ---------- 4. 圖：各規則的支持度 vs 信賴度，點的大小＝提升度 ----------
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1.25]})
colors = {"下月死亡=下降": "#2E5B88", "下月死亡=上升": "#B04A24"}
ax = axes[0]
for t, g in rules.groupby("右邊結果"):
    ax.scatter(g["支持度"], g["信賴度"], s=(g["提升度"] - 0.9) * 300, alpha=0.6, color=colors[t], label=t.replace("下月死亡=", "下月死亡"))
ax.set_xlabel("支持度（這種情況佔全部的比例）")
ax.set_ylabel("信賴度（條件成立時，結果也發生的比例）")
ax.set_title("所有規則：點越大，提升度越高")
ax.legend(frameon=False)

ax = axes[1]
top = pd.concat([rules[rules["右邊結果"] == t].head(5) for t in targets]).iloc[::-1]
labels = [f"{{{a}}} → {b.replace('下月死亡=', '')}" for a, b in zip(top["左邊條件"], top["右邊結果"])]
ax.barh(range(len(top)), top["提升度"], color=[colors[t] for t in top["右邊結果"]])
ax.axvline(1, color="#888", lw=1, ls="--")
ax.set_yticks(range(len(top)))
ax.set_yticklabels(labels, fontsize=9)
ax.set_xlabel("提升度（> 1 代表比隨便猜更常一起出現）")
ax.set_title("提升度最高的規則（下降、上升各 5 條）")
for i, (l, c) in enumerate(zip(top["提升度"], top["信賴度"])):
    ax.text(l + 0.01, i, f"{l:.2f}（信賴度 {c:.0%}）", va="center", fontsize=8)
ax.set_xlim(0.9, top["提升度"].max() * 1.25)
fig.suptitle("圖 14　關聯分析：哪些條件常和下月死亡下降／上升一起出現", fontsize=13)
fig.tight_layout()
fig.savefig(FIG / "fig14_association_rules.png", bbox_inches="tight")
plt.close(fig)
print("已輸出 fig14_association_rules.png、association_rules.csv")
