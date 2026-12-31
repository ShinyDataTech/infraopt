"""Volume 4 power and renewable energy optimization recipes."""

from infraopt.power.recipes.bess_arbitrage import BESSDispatchResult, solve_bess_arbitrage
from infraopt.power.recipes.capacity_expansion import (
    CapacityExpansionResult,
    solve_renewable_capacity_expansion,
)
from infraopt.power.recipes.dc_opf import DCOPFResult, solve_dc_opf
from infraopt.power.recipes.economic_dispatch import (
    EconomicDispatchResult,
    solve_economic_dispatch,
)
from infraopt.power.recipes.ev_charging import EVChargingResult, solve_smart_ev_charging
from infraopt.power.recipes.grid_audit import GridAuditReport, audit_power_grid
from infraopt.power.recipes.grid_renewal import (
    GridRenewalItem,
    GridRenewalResult,
    solve_grid_asset_renewal,
)
from infraopt.power.recipes.microgrid_mpc import (
    MicrogridMPCResult,
    simulate_microgrid_mpc,
    solve_microgrid_mpc_step,
)
from infraopt.power.recipes.safe_grid_shield import GridShieldResult, project_safe_grid_dispatch
from infraopt.power.recipes.stochastic_dispatch import (
    StochasticDispatchResult,
    solve_stochastic_renewable_dispatch,
)
from infraopt.power.recipes.transmission_expansion import TEPResult, solve_transmission_expansion
from infraopt.power.recipes.unit_commitment import UnitCommitmentResult, solve_unit_commitment

__all__ = [
    "BESSDispatchResult",
    "CapacityExpansionResult",
    "DCOPFResult",
    "EVChargingResult",
    "EconomicDispatchResult",
    "GridAuditReport",
    "GridRenewalItem",
    "GridRenewalResult",
    "GridShieldResult",
    "MicrogridMPCResult",
    "StochasticDispatchResult",
    "TEPResult",
    "UnitCommitmentResult",
    "audit_power_grid",
    "project_safe_grid_dispatch",
    "simulate_microgrid_mpc",
    "solve_bess_arbitrage",
    "solve_dc_opf",
    "solve_economic_dispatch",
    "solve_grid_asset_renewal",
    "solve_microgrid_mpc_step",
    "solve_renewable_capacity_expansion",
    "solve_smart_ev_charging",
    "solve_stochastic_renewable_dispatch",
    "solve_transmission_expansion",
    "solve_unit_commitment",
]
