import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(7)
n = 4200

plans = ["Prepaid Basic","Prepaid Plus","Postpaid Standard","Postpaid Premium"]
plan_p = [0.38,0.27,0.22,0.13]

tenure = np.random.exponential(scale=18, size=n).clip(0,72).round().astype(int)
plan = np.random.choice(plans, size=n, p=plan_p)
monthly_spend = np.round(np.random.normal(
    {"Prepaid Basic":3200,"Prepaid Plus":5400,"Postpaid Standard":8800,"Postpaid Premium":15600}[p]
    if False else 0, 1),2)

monthly_spend = []
support_calls = []
contract = []
for p, t in zip(plan, tenure):
    base = {"Prepaid Basic":3200,"Prepaid Plus":5400,"Postpaid Standard":8800,"Postpaid Premium":15600}[p]
    monthly_spend.append(round(max(500, np.random.normal(base, base*0.22)),2))
    calls = np.random.poisson(1.1 if "Postpaid" in p else 0.6)
    support_calls.append(calls)
    contract.append("Month-to-Month" if "Prepaid" in p else np.random.choice(["1-Year","2-Year"], p=[0.55,0.45]))

df = pd.DataFrame({
    "customer_id": [f"CUS{10000+i}" for i in range(n)],
    "plan": plan,
    "contract_type": contract,
    "tenure_months": tenure,
    "monthly_spend": monthly_spend,
    "support_calls_last_90d": support_calls,
})

# churn probability model (synthetic, logistic-ish)
logit = (
    -1.1
    - 0.045*df["tenure_months"]
    + 0.32*df["support_calls_last_90d"]
    + np.where(df["contract_type"]=="Month-to-Month", 0.9, 0)
    + np.where(df["plan"]=="Prepaid Basic", 0.35, 0)
    - 0.00004*(df["monthly_spend"]-6000)
)
prob = 1/(1+np.exp(-logit))
df["churn"] = (np.random.rand(n) < prob).astype(int)

df.to_csv("/home/claude/portfolio/data/telecom_churn.csv", index=False)
print("Rows:", len(df), "Churn rate:", df["churn"].mean())

# ---------- Analysis ----------
overall_churn = df["churn"].mean()
by_contract = df.groupby("contract_type")["churn"].mean().sort_values(ascending=False)
by_plan = df.groupby("plan")["churn"].mean().sort_values(ascending=False)

df["tenure_bucket"] = pd.cut(df["tenure_months"], bins=[-1,6,12,24,48,100],
                              labels=["0-6mo","7-12mo","13-24mo","25-48mo","49mo+"])
by_tenure = df.groupby("tenure_bucket")["churn"].mean()

df["calls_bucket"] = pd.cut(df["support_calls_last_90d"], bins=[-1,0,1,2,20],
                             labels=["0 calls","1 call","2 calls","3+ calls"])
by_calls = df.groupby("calls_bucket")["churn"].mean()

print("\nOverall churn:", overall_churn)
print("\nBy contract:\n", by_contract)
print("\nBy plan:\n", by_plan)
print("\nBy tenure bucket:\n", by_tenure)
print("\nBy support calls:\n", by_calls)

revenue_at_risk = df.loc[df["churn"]==1, "monthly_spend"].sum()
print("\nMonthly revenue at risk (₦):", revenue_at_risk)

# ---------- Chart 1: Churn rate by contract type & plan ----------
fig, axes = plt.subplots(1,2, figsize=(9.5,4.2), dpi=160)
for ax in axes:
    ax.set_facecolor("#171A21")
fig.patch.set_facecolor("#171A21")

axes[0].bar(by_contract.index, by_contract.values*100, color="#4FB3A9", width=0.55)
axes[0].set_title("Churn Rate by Contract Type", color="#E8E6E0", fontsize=10.5, fontweight="bold", loc="left")
axes[1].barh(by_plan.index[::-1], by_plan.values[::-1]*100, color="#E8A33D", height=0.55)
axes[1].set_title("Churn Rate by Plan", color="#E8E6E0", fontsize=10.5, fontweight="bold", loc="left")

for ax in axes:
    ax.tick_params(colors="#9CA3AF", labelsize=8)
    for spine in ["top","right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left","bottom"]:
        ax.spines[spine].set_color("#333844")
    ax.grid(axis="x" if ax is axes[1] else "y", color="#333844", linewidth=0.5, alpha=0.6)
plt.tight_layout()
plt.savefig("/home/claude/portfolio/charts/churn_contract_plan.png", facecolor=fig.get_facecolor())
plt.close()

# ---------- Chart 2: Churn by tenure & support calls ----------
fig, axes = plt.subplots(1,2, figsize=(9.5,4.2), dpi=160)
for ax in axes:
    ax.set_facecolor("#171A21")
fig.patch.set_facecolor("#171A21")

axes[0].plot(by_tenure.index.astype(str), by_tenure.values*100, color="#D9705B", marker="o", linewidth=2.2)
axes[0].set_title("Churn Rate by Tenure", color="#E8E6E0", fontsize=10.5, fontweight="bold", loc="left")
axes[1].bar(by_calls.index.astype(str), by_calls.values*100, color="#8B7FD6", width=0.55)
axes[1].set_title("Churn Rate by Support Calls (90d)", color="#E8E6E0", fontsize=10.5, fontweight="bold", loc="left")

for ax in axes:
    ax.tick_params(colors="#9CA3AF", labelsize=8)
    for spine in ["top","right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left","bottom"]:
        ax.spines[spine].set_color("#333844")
    ax.grid(axis="y", color="#333844", linewidth=0.5, alpha=0.6)
plt.tight_layout()
plt.savefig("/home/claude/portfolio/charts/churn_tenure_calls.png", facecolor=fig.get_facecolor())
plt.close()

print("\nDone.")
