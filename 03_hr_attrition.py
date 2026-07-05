import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(21)
n = 1500

depts = ["Sales","Engineering","Customer Support","Operations","Finance","HR"]
dept_p = [0.24,0.22,0.20,0.16,0.11,0.07]

dept = np.random.choice(depts, size=n, p=dept_p)
age = np.random.normal(31,6,n).clip(20,58).round().astype(int)
tenure_years = (np.random.exponential(2.6,n)).clip(0,20).round(1)
satisfaction = np.random.randint(1,6,n)  # 1-5 survey score
overtime = np.random.choice(["Yes","No"], size=n, p=[0.31,0.69])
salary_band = []
base_pay = []
for d in dept:
    band = np.random.choice(["Junior","Mid","Senior"], p=[0.42,0.38,0.20])
    salary_band.append(band)
    base = {"Sales":280000,"Engineering":420000,"Customer Support":220000,
            "Operations":260000,"Finance":320000,"HR":250000}[d]
    mult = {"Junior":0.8,"Mid":1.0,"Senior":1.45}[band]
    base_pay.append(round(base*mult*np.random.uniform(0.9,1.1)))

df = pd.DataFrame({
    "employee_id": [f"EMP{2000+i}" for i in range(n)],
    "department": dept,
    "age": age,
    "tenure_years": tenure_years,
    "salary_band": salary_band,
    "monthly_salary": base_pay,
    "satisfaction_score": satisfaction,
    "overtime": overtime,
})

logit = (
    -1.6
    - 0.28*(df["satisfaction_score"]-3)
    - 0.10*df["tenure_years"]
    + np.where(df["overtime"]=="Yes", 0.75, 0)
    + np.where(df["salary_band"]=="Junior", 0.4, 0)
    - 0.0000012*(df["monthly_salary"]-300000)
)
prob = 1/(1+np.exp(-logit))
df["attrited"] = (np.random.rand(n) < prob).astype(int)

df.to_csv("/home/claude/portfolio/data/hr_attrition.csv", index=False)

overall = df["attrited"].mean()
by_dept = df.groupby("department")["attrited"].mean().sort_values(ascending=False)
by_ot = df.groupby("overtime")["attrited"].mean()
by_band = df.groupby("salary_band")["attrited"].mean().reindex(["Junior","Mid","Senior"])
by_sat = df.groupby("satisfaction_score")["attrited"].mean()

print("Rows:", n, "Overall attrition:", overall)
print("\nBy dept:\n", by_dept)
print("\nBy overtime:\n", by_ot)
print("\nBy salary band:\n", by_band)
print("\nBy satisfaction:\n", by_sat)

# cost estimate: 6 months salary to replace + productivity loss (rule of thumb)
avg_salary = df["monthly_salary"].mean()
attrited_n = df["attrited"].sum()
est_cost = attrited_n * avg_salary * 4  # ~4 months cost to replace/onboard
print("\nEstimated annual attrition cost (₦):", est_cost, "for", attrited_n, "exits")

# ---------- Chart 1: Attrition by department ----------
fig, ax = plt.subplots(figsize=(9,4.2), dpi=160)
ax.barh(by_dept.index[::-1], by_dept.values[::-1]*100, color="#4FB3A9", height=0.55)
ax.set_title("Attrition Rate by Department (%)", color="#E8E6E0", fontsize=12, fontweight="bold", loc="left")
ax.set_facecolor("#171A21"); fig.patch.set_facecolor("#171A21")
ax.tick_params(colors="#9CA3AF", labelsize=8.5)
for spine in ["top","right"]:
    ax.spines[spine].set_visible(False)
for spine in ["left","bottom"]:
    ax.spines[spine].set_color("#333844")
ax.grid(axis="x", color="#333844", linewidth=0.5, alpha=0.6)
plt.tight_layout()
plt.savefig("/home/claude/portfolio/charts/hr_dept_attrition.png", facecolor=fig.get_facecolor())
plt.close()

# ---------- Chart 2: Satisfaction vs attrition + overtime/band ----------
fig, axes = plt.subplots(1,2, figsize=(9.5,4.2), dpi=160)
for ax in axes:
    ax.set_facecolor("#171A21")
fig.patch.set_facecolor("#171A21")

axes[0].plot(by_sat.index, by_sat.values*100, color="#E8A33D", marker="o", linewidth=2.2)
axes[0].set_title("Attrition by Satisfaction Score", color="#E8E6E0", fontsize=10.5, fontweight="bold", loc="left")
axes[0].set_xlabel("Satisfaction (1-5)", color="#9CA3AF", fontsize=8.5)

width=0.35
x = np.arange(len(by_band))
axes[1].bar(x, by_band.values*100, width, color="#8B7FD6")
axes[1].set_xticks(x); axes[1].set_xticklabels(by_band.index)
axes[1].set_title("Attrition by Salary Band", color="#E8E6E0", fontsize=10.5, fontweight="bold", loc="left")

for ax in axes:
    ax.tick_params(colors="#9CA3AF", labelsize=8)
    for spine in ["top","right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left","bottom"]:
        ax.spines[spine].set_color("#333844")
    ax.grid(axis="y", color="#333844", linewidth=0.5, alpha=0.6)
plt.tight_layout()
plt.savefig("/home/claude/portfolio/charts/hr_satisfaction_band.png", facecolor=fig.get_facecolor())
plt.close()

print("\nDone.")
