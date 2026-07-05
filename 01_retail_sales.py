import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

np.random.seed(42)

# ---------- Generate synthetic retail sales data ----------
regions = ["Lagos", "Abuja", "Port Harcourt", "Ibadan", "Kano"]
categories = ["Electronics", "Groceries", "Fashion", "Home & Living", "Beauty"]
channels = ["In-Store", "Online"]

dates = pd.date_range("2024-01-01", "2025-12-31", freq="D")
rows = []
for d in dates:
    n_tx = np.random.poisson(14)
    for _ in range(n_tx):
        region = np.random.choice(regions, p=[0.32,0.22,0.18,0.16,0.12])
        cat = np.random.choice(categories, p=[0.24,0.30,0.20,0.14,0.12])
        channel = np.random.choice(channels, p=[0.62,0.38])
        base_price = {"Electronics":85000,"Groceries":9000,"Fashion":18000,
                       "Home & Living":25000,"Beauty":12000}[cat]
        seasonal = 1 + 0.25*np.sin(2*np.pi*(d.dayofyear/365)) 
        holiday_boost = 1.4 if d.month == 12 else (1.15 if d.month in [8,9] else 1.0)
        units = np.random.randint(1,5)
        price = base_price * seasonal * holiday_boost * np.random.uniform(0.85,1.15)
        cost_ratio = np.random.uniform(0.55,0.72)
        revenue = round(price*units,2)
        profit = round(revenue*(1-cost_ratio),2)
        rows.append([d.date(), region, cat, channel, units, revenue, profit])

df = pd.DataFrame(rows, columns=["date","region","category","channel","units","revenue","profit"])
df.to_csv("/home/claude/portfolio/data/retail_sales.csv", index=False)
print("Rows:", len(df))

# ---------- Analysis ----------
df["date"] = pd.to_datetime(df["date"])
df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()

monthly = df.groupby("month").agg(revenue=("revenue","sum"), profit=("profit","sum")).reset_index()
yoy = df.groupby(df["date"].dt.year)["revenue"].sum()
region_perf = df.groupby("region").agg(revenue=("revenue","sum"), profit=("profit","sum")).sort_values("revenue", ascending=False)
cat_perf = df.groupby("category")["revenue"].sum().sort_values(ascending=False)
channel_perf = df.groupby("channel")["revenue"].sum()

print("\n--- Monthly revenue (first/last) ---")
print(monthly.head(2), monthly.tail(2))
print("\n--- YoY revenue ---")
print(yoy)
print("\n--- Region performance ---")
print(region_perf)
print("\n--- Category revenue ---")
print(cat_perf)
print("\n--- Channel split ---")
print(channel_perf, channel_perf/channel_perf.sum())
print("\nOverall margin:", (df["profit"].sum()/df["revenue"].sum()))

# ---------- Chart 1: Monthly revenue trend ----------
fig, ax = plt.subplots(figsize=(9,4.2), dpi=160)
ax.plot(monthly["month"], monthly["revenue"]/1e6, color="#E8A33D", linewidth=2.4, marker="o", markersize=3.5)
ax.fill_between(monthly["month"], monthly["revenue"]/1e6, color="#E8A33D", alpha=0.12)
ax.set_title("Monthly Revenue Trend (₦ Million)", color="#E8E6E0", fontsize=12, fontweight="bold", loc="left")
ax.set_facecolor("#171A21")
fig.patch.set_facecolor("#171A21")
ax.tick_params(colors="#9CA3AF", labelsize=8.5)
for spine in ["top","right"]:
    ax.spines[spine].set_visible(False)
for spine in ["left","bottom"]:
    ax.spines[spine].set_color("#333844")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
ax.grid(axis="y", color="#333844", linewidth=0.5, alpha=0.6)
plt.tight_layout()
plt.savefig("/home/claude/portfolio/charts/retail_monthly_trend.png", facecolor=fig.get_facecolor())
plt.close()

# ---------- Chart 2: Region x Category heat-ish bar ----------
region_cat = df.groupby(["region","category"])["revenue"].sum().unstack()/1e6
fig, ax = plt.subplots(figsize=(9,4.6), dpi=160)
region_cat.loc[region_perf.index].plot(kind="barh", stacked=True, ax=ax,
    color=["#E8A33D","#4FB3A9","#8B7FD6","#D9705B","#6B7280"], width=0.68)
ax.set_title("Revenue by Region & Category (₦ Million)", color="#E8E6E0", fontsize=12, fontweight="bold", loc="left")
ax.set_facecolor("#171A21"); fig.patch.set_facecolor("#171A21")
ax.tick_params(colors="#9CA3AF", labelsize=8.5)
for spine in ["top","right"]:
    ax.spines[spine].set_visible(False)
for spine in ["left","bottom"]:
    ax.spines[spine].set_color("#333844")
ax.grid(axis="x", color="#333844", linewidth=0.5, alpha=0.6)
leg = ax.legend(loc="lower right", frameon=False, fontsize=7.5, labelcolor="#E8E6E0")
plt.tight_layout()
plt.savefig("/home/claude/portfolio/charts/retail_region_category.png", facecolor=fig.get_facecolor())
plt.close()

print("\nDone.")
