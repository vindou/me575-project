"""Run one scenario with one controller and save the result.

Usage:
    python run_sim.py [scenario file] --controller {pid,lqr,mpc,mppi} [--output FOLDER]
                      [--control-config FILE] [--seed N]

Defaults: config/scenarios/nominal_matched.yaml, controller pid, output
<scenario output dir>/<controller>/. The controller settings come from the scenario's
control file unless --control-config is given. Saves run.npz, meta.json and metrics.json.
"""
import argparse
import dataclasses
import json
from pathlib import Path

from cubesat_sim import load_scenario, result_metrics, simulate
from cubesat_sim.config import ROOT, load_controllers
from cubesat_sim.controllers import CONTROLLERS
from cubesat_sim.results import to_jsonable


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenario", nargs="?", type=Path,
                        default=ROOT / "config/scenarios/nominal_matched.yaml")
    parser.add_argument("--controller", choices=sorted(CONTROLLERS), default="pid")
    parser.add_argument("--control-config", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=None, help="controller random seed")
    args = parser.parse_args()
    try:
        scenario = load_scenario(args.scenario)
        if args.control_config:
            scenario = dataclasses.replace(scenario,
                                           controllers=load_controllers(args.control_config))
        if args.seed is not None:
            scenario = dataclasses.replace(scenario,
                                           seeds={**scenario.seeds, "controller": args.seed})
        controller = scenario.controller(args.controller)
    except ValueError as exc:
        parser.error(str(exc))
    result = simulate(scenario, controller)
    metrics = result_metrics(result)
    out_dir = args.output or ROOT / scenario.output_dir / args.controller
    result.save(out_dir)
    (out_dir / "metrics.json").write_text(json.dumps(to_jsonable(metrics), indent=2))

    def show(key, scale=1.0, unit=""):
        value = metrics[key]
        return "n/a" if value != value else f"{value * scale:.4g} {unit}"

    print(f"Scenario:                {scenario.name}")
    print(f"Controller:              {args.controller} (update every {controller.interval_s} s, "
          f"{metrics['controller_evaluations']} updates)")
    print(f"Final position error:    {show('final_position_error_m', 1e3, 'mm')}")
    print(f"Steady-state RMS error:  {show('ss_rms_error_m', 1e3, 'mm')}")
    print(f"Steady-state RMS speed:  {show('ss_rms_velocity_m_s', 1e3, 'mm/s')}")
    print(f"Overshoot:               {show('overshoot_fraction', 100, '%')}")
    print(f"Settling time:           {show('settling_time_s', 1, 's')}"
          f"{'' if metrics['settled'] else ' (not settled)'}")
    print(f"Thrust impulse:          {show('impulse_N_s', 1, 'N s')}")
    print(f"Time at D = 1 / D = 0:   {metrics['time_sat_upper_s']:.2f} s / "
          f"{metrics['time_sat_lower_s']:.2f} s")
    print(f"Results saved in:        {out_dir}/")


if __name__ == "__main__":
    main()
