import pandas as pd
import numpy as np
import pulp

# ----------------------------
# CONFIG
# ----------------------------
EXCEL_PATH = "Pakistan_Demand_Allocation_Solver_MultiWH_with_Imports_UPDATED_v4.xlsx"

EXISTING_WH_IDS = ["KHI", "LHE", "ISB"]           # always open
CANDIDATE_WH_IDS = ["FSD", "MUX", "PEW", "UET"]   # choose your 4–5 candidates here

# Fixed opening cost assumption (edit if you have city-specific costs)
DEFAULT_FIXED_OPEN_COST = 8000.0

# If capacity column missing, assume big capacity
DEFAULT_BIG_CAPACITY = 10**15

# Optional: limit number of new warehouses to open (set None to disable)
MAX_NEW_WAREHOUSES = None   # e.g. 4

# ----------------------------
# LOAD DATA
# ----------------------------
def load_inputs(path: str):
    dem = pd.read_excel(path, sheet_name="CityCat_Demand", header=2)
    dem = dem[dem["Include"].fillna(0).astype(int) == 1].copy()
    if "Key" not in dem.columns or "DemandUnits" not in dem.columns:
        raise ValueError("CityCat_Demand must have Key and DemandUnits columns.")
    dem = dem[["Key", "DemandUnits"]].dropna()
    dem["DemandUnits"] = pd.to_numeric(dem["DemandUnits"], errors="coerce").fillna(0.0)

    arcs = pd.read_excel(path, sheet_name="Model_MultiWH", header=7)
    arcs = arcs[arcs["Include"].fillna(0).astype(int) == 1].copy()

    for c in ["CityCat_Key", "WH_ID", "UnitCost", "Distance_km"]:
        if c not in arcs.columns:
            raise ValueError(f"Model_MultiWH missing required column: {c}")

    keep_cols = ["CityCat_Key", "WH_ID", "Warehouse", "City_ID", "City", "Category", "UnitCost", "Distance_km"]
    keep_cols = [c for c in keep_cols if c in arcs.columns]
    arcs = arcs[keep_cols].dropna(subset=["CityCat_Key", "WH_ID", "UnitCost"])

    wh = pd.read_excel(path, sheet_name="Warehouses", header=2).copy()
    if "WH_ID" not in wh.columns:
        raise ValueError("Warehouses sheet must contain WH_ID.")

    # Capacity column detection
    cap_col = None
    for cand in ["Capacity", "CapacityUnits", "Cap", "K_i", "WarehouseCapacity"]:
        if cand in wh.columns:
            cap_col = cand
            break
    if cap_col is None:
        wh["Capacity"] = DEFAULT_BIG_CAPACITY
        cap_col = "Capacity"
    else:
        wh[cap_col] = pd.to_numeric(wh[cap_col], errors="coerce").fillna(DEFAULT_BIG_CAPACITY)

    # Fixed cost column detection (optional)
    fixed_col = None
    for cand in ["FixedCost", "OpenCost", "F_i", "Fixed_Open_Cost"]:
        if cand in wh.columns:
            fixed_col = cand
            break
    if fixed_col is None:
        wh["FixedCost"] = np.nan
        fixed_col = "FixedCost"
    else:
        wh[fixed_col] = pd.to_numeric(wh[fixed_col], errors="coerce")

    wh = wh[["WH_ID", cap_col, fixed_col]].rename(columns={cap_col: "Capacity", fixed_col: "FixedCost"})
    return dem, arcs, wh

# ----------------------------
# MILP SOLVER
# ----------------------------
def solve_milp(dem, arcs, wh, existing_ids, candidate_ids):
    # Only keep arcs for warehouses in (existing ∪ candidates)
    active_pool = set(existing_ids) | set(candidate_ids)
    arcs = arcs[arcs["WH_ID"].isin(active_pool)].copy()

    # Merge demand
    arcs = arcs.merge(dem, left_on="CityCat_Key", right_on="Key", how="left")
    arcs = arcs.dropna(subset=["DemandUnits"])
    arcs["DemandUnits"] = arcs["DemandUnits"].astype(float)

    citycat_keys = sorted(arcs["CityCat_Key"].unique().tolist())
    wh_ids = sorted(arcs["WH_ID"].unique().tolist())

    cap_map = wh.set_index("WH_ID")["Capacity"].to_dict()
    fixed_map = wh.set_index("WH_ID")["FixedCost"].to_dict()

    # fixed cost default for candidates if missing
    for w in candidate_ids:
        if fixed_map.get(w) is None or np.isnan(fixed_map.get(w, np.nan)):
            fixed_map[w] = DEFAULT_FIXED_OPEN_COST

    # existing warehouses have y=1 and fixed cost 0 for objective
    for w in existing_ids:
        fixed_map[w] = 0.0

    # Arc index
    arc_index = [(row["WH_ID"], row["CityCat_Key"]) for _, row in arcs.iterrows()]
    cost = {(row["WH_ID"], row["CityCat_Key"]): float(row["UnitCost"]) for _, row in arcs.iterrows()}

    prob = pulp.LpProblem("FacilityLocation_MILP", pulp.LpMinimize)

    # Decision variables
    x = pulp.LpVariable.dicts("x", arc_index, lowBound=0, cat=pulp.LpContinuous)
    y = pulp.LpVariable.dicts("y", candidate_ids, lowBound=0, upBound=1, cat=pulp.LpBinary)

    # Objective: transport + fixed opening costs
    prob += (
        pulp.lpSum(cost[a] * x[a] for a in arc_index)
        + pulp.lpSum(float(fixed_map[w]) * y[w] for w in candidate_ids)
    )

    # Demand constraints
    demand_map = arcs.groupby("CityCat_Key")["DemandUnits"].first().to_dict()
    for key in citycat_keys:
        prob += pulp.lpSum(x[(w, key)] for w in wh_ids if (w, key) in x) == float(demand_map[key]), f"Demand_{key}"

    # Capacity constraints
    for w in existing_ids:
        if w in wh_ids:
            prob += pulp.lpSum(x[(w, key)] for key in citycat_keys if (w, key) in x) <= float(cap_map.get(w, DEFAULT_BIG_CAPACITY)), f"Cap_exist_{w}"

    for w in candidate_ids:
        if w in wh_ids:
            prob += pulp.lpSum(x[(w, key)] for key in citycat_keys if (w, key) in x) <= float(cap_map.get(w, DEFAULT_BIG_CAPACITY)) * y[w], f"Cap_cand_{w}"

    # Optional: limit number of opens
    if MAX_NEW_WAREHOUSES is not None:
        prob += pulp.lpSum(y[w] for w in candidate_ids) <= int(MAX_NEW_WAREHOUSES), "MaxNewWH"

    # Solve
    solver = pulp.PULP_CBC_CMD(msg=False)
    status = prob.solve(solver)
    status_str = pulp.LpStatus[status]

    # Extract solution
    sol_rows = []
    for (w, key), var in x.items():
        val = var.value() or 0.0
        if val > 1e-9:
            sol_rows.append({"WH_ID": w, "CityCat_Key": key, "Alloc_Qty": val, "UnitCost": cost[(w, key)], "AllocCost": val * cost[(w, key)]})

    sol = pd.DataFrame(sol_rows)
    transport_cost = float(sol["AllocCost"].sum()) if not sol.empty else 0.0
    open_decisions = {w: int(round(y[w].value() or 0.0)) for w in candidate_ids}
    fixed_cost = float(sum(fixed_map[w] * open_decisions[w] for w in candidate_ids))
    total_cost = transport_cost + fixed_cost

    # Distances
    if not sol.empty and "Distance_km" in arcs.columns:
        dist_map = arcs.drop_duplicates(["WH_ID", "CityCat_Key"]).set_index(["WH_ID", "CityCat_Key"])["Distance_km"].to_dict()
        sol["Distance_km"] = sol.apply(lambda r: float(dist_map.get((r["WH_ID"], r["CityCat_Key"]), np.nan)), axis=1)
        total_qty = float(sol["Alloc_Qty"].sum())
        avg_dist = float((sol["Alloc_Qty"] * sol["Distance_km"]).sum() / total_qty) if total_qty > 0 else 0.0
        max_dist = float(sol["Distance_km"].max()) if total_qty > 0 else 0.0
    else:
        avg_dist, max_dist = 0.0, 0.0

    kpis = {
        "Status": status_str,
        "Transport_Cost": transport_cost,
        "Fixed_Open_Cost": fixed_cost,
        "Total_Cost": total_cost,
        "Avg_Distance_km": avg_dist,
        "Max_Distance_km": max_dist,
        "Open_Decisions": open_decisions,
    }
    return sol, kpis

# ----------------------------
# RUN
# ----------------------------
if __name__ == "__main__":
    dem, arcs, wh = load_inputs(EXCEL_PATH)
    sol, kpis = solve_milp(dem, arcs, wh, EXISTING_WH_IDS, CANDIDATE_WH_IDS)

    print("=== MILP Facility Location + Allocation (B) ===")
    print(kpis)

    sol.to_csv("MILP_solution_allocations.csv", index=False)

    # Save open decisions
    pd.DataFrame([{"WH_ID": k, "Open_y": v} for k, v in kpis["Open_Decisions"].items()]).to_csv(
        "MILP_open_decisions.csv", index=False
    )

    print("Saved: MILP_solution_allocations.csv")
    print("Saved: MILP_open_decisions.csv")
