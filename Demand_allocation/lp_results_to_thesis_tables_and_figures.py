import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# -----------------------
# CONFIG
# -----------------------
INPUT_CSV = "LP_solution_allocations.csv"

OUT_EXCEL = "LP_Baseline_Tables_and_Figures_Data.xlsx"
OUT_TABLE_X2_CSV = "Table_X2_Baseline.csv"

# PNG output filenames (thesis figures)
FIG_WAREHOUSE_SHARE = "Figure_LP_Warehouse_Share.png"
FIG_COST_SHARE      = "Figure_LP_Cost_Share.png"
FIG_DIST_HIST       = "Figure_LP_Distance_Distribution.png"
FIG_TOP_LONG        = "Figure_LP_Top15_Longest.png"
FIG_MAX_BY_WH       = "Figure_LP_MaxDistance_ByWarehouse.png"

# -----------------------
# LOAD
# -----------------------
df = pd.read_csv(INPUT_CSV)

# Required columns expected from our LP export
required = {"WH_ID", "CityCat_Key", "Alloc_Qty", "UnitCost", "AllocCost"}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Missing columns in CSV: {missing}")

# If Distance_km not present, we can still do cost/share plots but not distance graphics
has_distance = "Distance_km" in df.columns

# -----------------------
# TABLE X.2 (Baseline KPIs)
# -----------------------
total_cost = float(df["AllocCost"].sum())
total_qty = float(df["Alloc_Qty"].sum())

if has_distance and total_qty > 0:
    avg_dist = float((df["Alloc_Qty"] * df["Distance_km"]).sum() / total_qty)
    max_dist = float(df.loc[df["Alloc_Qty"] > 0, "Distance_km"].max())
else:
    avg_dist = np.nan
    max_dist = np.nan

table_x2 = pd.DataFrame([{
    "Scenario": "Baseline (KHI, LHE, ISB)",
    "Total_Cost": total_cost,
    "Total_Allocated_Qty": total_qty,
    "Avg_Distance_km": avg_dist,
    "Max_Distance_km": max_dist
}])

# Save Table X.2
table_x2.to_csv(OUT_TABLE_X2_CSV, index=False)

# -----------------------
# Extra tables (useful in thesis)
# -----------------------
# Warehouse share (qty and cost)
wh_summary = df.groupby("WH_ID", as_index=False).agg(
    Alloc_Qty=("Alloc_Qty", "sum"),
    AllocCost=("AllocCost", "sum")
)
wh_summary["Qty_Share"]  = wh_summary["Alloc_Qty"] / total_qty if total_qty else np.nan
wh_summary["Cost_Share"] = wh_summary["AllocCost"] / total_cost if total_cost else np.nan

# Top 15 longest shipments (by distance, weighted by qty optional)
if has_distance:
    top_long = df.sort_values("Distance_km", ascending=False).head(15).copy()
else:
    top_long = pd.DataFrame()

# -----------------------
# FIGURE 1: Warehouse share of allocated quantity
# -----------------------
plt.figure()
plt.bar(wh_summary["WH_ID"], wh_summary["Alloc_Qty"])
plt.xlabel("Warehouse (WH_ID)")
plt.ylabel("Allocated Quantity (units)")
plt.title("LP Baseline: Demand Allocation Share by Warehouse")
plt.savefig(FIG_WAREHOUSE_SHARE, dpi=300, bbox_inches="tight")
plt.close()

# -----------------------
# FIGURE 2: Cost share by warehouse
# -----------------------
plt.figure()
plt.bar(wh_summary["WH_ID"], wh_summary["AllocCost"])
plt.xlabel("Warehouse (WH_ID)")
plt.ylabel("Allocated Transport Cost")
plt.title("LP Baseline: Transport Cost by Warehouse")
plt.savefig(FIG_COST_SHARE, dpi=300, bbox_inches="tight")
plt.close()

# -----------------------
# FIGURE 3: Distance distribution (weighted by quantity)
# -----------------------
if has_distance:
    # Weighted expansion is expensive; instead do a weighted histogram using weights
    plt.figure()
    plt.hist(df["Distance_km"], bins=20, weights=df["Alloc_Qty"])
    plt.xlabel("Distance (km)")
    plt.ylabel("Weighted Frequency (by allocated qty)")
    plt.title("LP Baseline: Distance Distribution of Served Demand (Weighted)")
    plt.savefig(FIG_DIST_HIST, dpi=300, bbox_inches="tight")
    plt.close()

# -----------------------
# FIGURE 4: Top 15 longest served routes (by distance)
# -----------------------
if has_distance and not top_long.empty:
    # Create labels that are readable
    top_long["Label"] = top_long["WH_ID"].astype(str) + " → " + top_long["CityCat_Key"].astype(str)

    plt.figure(figsize=(10, 6))
    plt.barh(top_long["Label"][::-1], top_long["Distance_km"][::-1])
    plt.xlabel("Distance (km)")
    plt.title("LP Baseline: Top 15 Longest Served City-Category Links")
    plt.savefig(FIG_TOP_LONG, dpi=300, bbox_inches="tight")
    plt.close()

# -----------------------
# FIGURE 5: Max distance by warehouse
# -----------------------
if has_distance:
    max_by_wh = df.groupby("WH_ID", as_index=False).agg(MaxDistance_km=("Distance_km", "max"))

    plt.figure()
    plt.bar(max_by_wh["WH_ID"], max_by_wh["MaxDistance_km"])
    plt.xlabel("Warehouse (WH_ID)")
    plt.ylabel("Max Distance (km)")
    plt.title("LP Baseline: Maximum Service Distance by Warehouse")
    plt.savefig(FIG_MAX_BY_WH, dpi=300, bbox_inches="tight")
    plt.close()

# -----------------------
# EXPORT EVERYTHING TO ONE EXCEL FILE
# -----------------------
with pd.ExcelWriter(OUT_EXCEL, engine="openpyxl") as writer:
    table_x2.to_excel(writer, sheet_name="Table_X2_Baseline", index=False)
    wh_summary.to_excel(writer, sheet_name="Warehouse_Summary", index=False)
    if has_distance and not top_long.empty:
        top_long.to_excel(writer, sheet_name="Top15_Longest", index=False)

print("✅ Done!")
print(f"- Saved: {OUT_TABLE_X2_CSV}")
print(f"- Saved: {OUT_EXCEL}")
print("- Figures saved:")
print(f"  {FIG_WAREHOUSE_SHARE}")
print(f"  {FIG_COST_SHARE}")
if has_distance:
    print(f"  {FIG_DIST_HIST}")
    print(f"  {FIG_TOP_LONG}")
    print(f"  {FIG_MAX_BY_WH}")
else:
    print("  (Distance_km not found in CSV, distance figures skipped.)")
