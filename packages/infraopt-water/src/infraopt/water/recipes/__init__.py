"""Volume 3 water and wastewater systems optimization recipes."""

from infraopt.water.recipes.detention_sizing import (
    DetentionSizingResult,
    solve_detention_basin_sizing,
)
from infraopt.water.recipes.main_renewal import (
    MainRenewalResult,
    RenewalPlanItem,
    solve_water_main_renewal,
)
from infraopt.water.recipes.network_audit import WaterAuditReport, audit_water_network
from infraopt.water.recipes.pipe_sizing_milp import (
    DiscretePipeSizingResult,
    PipeSelection,
    solve_discrete_pipe_sizing,
)
from infraopt.water.recipes.prv_placement import PRVPlacementResult, solve_prv_placement
from infraopt.water.recipes.pump_scheduling_tou import (
    PumpScheduleResult,
    solve_fixed_pump_tou_schedule,
)
from infraopt.water.recipes.safe_pressure_shield import (
    PressureShieldResult,
    project_safe_pump_flows,
)
from infraopt.water.recipes.sensor_placement import (
    SensorPlacementResult,
    solve_sensor_placement_mclp,
)
from infraopt.water.recipes.stochastic_supply import (
    StochasticSupplyResult,
    solve_stochastic_water_supply,
)
from infraopt.water.recipes.tank_mpc import TankMPCResult, simulate_tank_mpc, solve_tank_mpc_step
from infraopt.water.recipes.vsd_peak_shaving import VSDDispatchResult, solve_vsd_peak_shaving
from infraopt.water.recipes.wwtp_energy import WWTPEnergyResult, solve_wwtp_energy_dispatch

__all__ = [
    "DetentionSizingResult",
    "DiscretePipeSizingResult",
    "MainRenewalResult",
    "PRVPlacementResult",
    "PipeSelection",
    "PressureShieldResult",
    "PumpScheduleResult",
    "RenewalPlanItem",
    "SensorPlacementResult",
    "StochasticSupplyResult",
    "TankMPCResult",
    "VSDDispatchResult",
    "WWTPEnergyResult",
    "WaterAuditReport",
    "audit_water_network",
    "project_safe_pump_flows",
    "simulate_tank_mpc",
    "solve_detention_basin_sizing",
    "solve_discrete_pipe_sizing",
    "solve_fixed_pump_tou_schedule",
    "solve_prv_placement",
    "solve_sensor_placement_mclp",
    "solve_stochastic_water_supply",
    "solve_tank_mpc_step",
    "solve_vsd_peak_shaving",
    "solve_water_main_renewal",
    "solve_wwtp_energy_dispatch",
]
