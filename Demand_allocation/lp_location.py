import pandas as pd
import numpy as np
import pulp
from pathlib import Path

# ----------------------------
# CONFIG
# ----------------------------
# Build an absolute path to the Excel file based on this script's location,
# so it works no matter where you run Python from.
EXCEL_PATH = Path(__file__).resolve().with_name(
    "Pakistan_Demand_Allocation_Solver_MultiWH_with_Imports_UPDATED_v4.xlsx"
)

# Existing warehouses (always open) – adjust if your IDs differ
EXISTING_WH_IDS = ["KHI", "LHE", "ISB"]

# If you want to ignore capacity, set very large capacities
DEFAULT_BIG_CAPACITY = 10**15

# ----------------------------
# LOAD DATA
# ----------------------------
def load_inputs(path):
    path = str(path)  # ensure pathlib.Path works with pandas
    # Demand (City × Category)
    dem = pd.read_excel(path, sheet_name="CityCat_Demand", header=2)
    dem = dem[dem["Include"].fillna(0).astype(int) == 1].copy()

    # Try to standardize column names
    # Required: CityCat key and demand
    if "Key" not in dem.columns:
        raise ValueError("CityCat_Demand sheet must have a 'Key' column.")
    if "DemandUnits" not in dem.columns:
        raise ValueError("CityCat_Demand sheet must have 'DemandUnits' column.")
    dem = dem[["Key", "DemandUnits"]].dropna()

    # Model arcs (Warehouse × City × Category)
    arcs = pd.read_excel(path, sheet_name="Model_MultiWH", header=7)
    arcs = arcs[arcs["Include"].fillna(0).astype(int) == 1].copy()

    required_cols = ["CityCat_Key", "WH_ID", "UnitCost", "Distance_km"]
    for c in required_cols:
        if c not in arcs.columns:
            raise ValueError(f"Model_MultiWH missing required column: {c}")

    keep_cols = ["CityCat_Key", "WH_ID", "Warehouse", "City_ID", "City", "Category", "UnitCost", "Distance_km"]
    keep_cols = [c for c in keep_cols if c in arcs.columns]
    arcs = arcs[keep_cols].dropna(subset=["CityCat_Key", "WH_ID", "UnitCost"])

    # Warehouses capacities
    wh = pd.read_excel(path, sheet_name="Warehouses", header=2)
    if "WH_ID" not in wh.columns:
        raise ValueError("Warehouses sheet must contain WH_ID.")
    wh = wh.copy()

    # Detect capacity column (common possibilities)
    cap_col = None
    for cand in ["Capacity", "CapacityUnits", "Cap", "K_i", "WarehouseCapacity"]:
        if cand in wh.columns:
            cap_col = cand
            break

    if cap_col is None:
        # If not available, create big capacities
        wh["Capacity"] = DEFAULT_BIG_CAPACITY
        cap_col = "Capacity"
    else:
        wh[cap_col] = pd.to_numeric(wh[cap_col], errors="coerce").fillna(DEFAULT_BIG_CAPACITY)

    wh = wh[["WH_ID", cap_col]].rename(columns={cap_col: "Capacity"})

    return dem, arcs, wh

# ----------------------------
# LP SOLVER
# ----------------------------
def solve_lp(dem: pd.DataFrame, arcs: pd.DataFrame, wh: pd.DataFrame, existing_wh_ids):
    # Keep only existing warehouses arcs
    arcs = arcs[arcs["WH_ID"].isin(existing_wh_ids)].copy()

    # Merge demand onto arcs
    arcs = arcs.merge(dem, left_on="CityCat_Key", right_on="Key", how="left")
    arcs = arcs.dropna(subset=["DemandUnits"])
    arcs["DemandUnits"] = arcs["DemandUnits"].astype(float)

    # Build sets
    citycat_keys = sorted(arcs["CityCat_Key"].unique().tolist())
    wh_ids = sorted(arcs["WH_ID"].unique().tolist())

    # Capacity map
    cap_map = wh.set_index("WH_ID")["Capacity"].to_dict()
    for w in wh_ids:
        cap_map.setdefault(w, DEFAULT_BIG_CAPACITY)

    # Cost map for each arc
    # Use tuple index (w, key)
    arc_index = [(row["WH_ID"], row["CityCat_Key"]) for _, row in arcs.iterrows()]
    cost = {(row["WH_ID"], row["CityCat_Key"]): float(row["UnitCost"]) for _, row in arcs.iterrows()}

    # Model
    prob = pulp.LpProblem("Transportation_LP", pulp.LpMinimize)

    x = pulp.LpVariable.dicts("x", arc_index, lowBound=0, cat=pulp.LpContinuous)

    # Objective
    prob += pulp.lpSum(cost[a] * x[a] for a in arc_index)

    # Demand constraints: sum over warehouses = demand for each CityCat_Key
    demand_map = arcs.groupby("CityCat_Key")["DemandUnits"].first().to_dict()
    for key in citycat_keys:
        prob += pulp.lpSum(x[(w, key)] for w in wh_ids if (w, key) in x) == float(demand_map[key]), f"Demand_{key}"

    # Capacity constraints: sum over all keys <= capacity
    for w in wh_ids:
        prob += pulp.lpSum(x[(w, key)] for key in citycat_keys if (w, key) in x) <= float(cap_map[w]), f"Cap_{w}"

    # Solve
    solver = pulp.PULP_CBC_CMD(msg=False)
    status = prob.solve(solver)
    status_str = pulp.LpStatus[status]

    # Extract solution
    sol_rows = []
    for (w, key), var in x.items():
        val = var.value()
        if val is None:
            val = 0.0
        if val > 1e-9:
            sol_rows.append({"WH_ID": w, "CityCat_Key": key, "Alloc_Qty": val, "UnitCost": cost[(w, key)], "AllocCost": val * cost[(w, key)]})

    sol = pd.DataFrame(sol_rows)
    total_cost = float(sol["AllocCost"].sum()) if not sol.empty else 0.0

    # Add distance metrics (join back to arcs for distance)
    if not sol.empty and "Distance_km" in arcs.columns:
        dist_map = arcs.drop_duplicates(["WH_ID", "CityCat_Key"]).set_index(["WH_ID", "CityCat_Key"])["Distance_km"].to_dict()
        sol["Distance_km"] = sol.apply(lambda r: float(dist_map.get((r["WH_ID"], r["CityCat_Key"]), np.nan)), axis=1)
        total_qty = float(sol["Alloc_Qty"].sum())
        avg_dist = float((sol["Alloc_Qty"] * sol["Distance_km"]).sum() / total_qty) if total_qty > 0 else 0.0
        max_dist = float(sol["Distance_km"].max()) if total_qty > 0 else 0.0
    else:
        avg_dist, max_dist = 0.0, 0.0

    kpis = {"Status": status_str, "Total_Cost": total_cost, "Avg_Distance_km": avg_dist, "Max_Distance_km": max_dist}
    return sol, kpis

# ----------------------------
# RUN
# ----------------------------
if __name__ == "__main__":
    dem, arcs, wh = load_inputs(EXCEL_PATH)
    sol, kpis = solve_lp(dem, arcs, wh, EXISTING_WH_IDS)

    print("=== LP Transportation-only (A) ===")
    print(kpis)
    sol.to_csv("LP_solution_allocations.csv", index=False)
    print("Saved: LP_solution_allocations.csv")
