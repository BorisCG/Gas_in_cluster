"""Standalone test for ``Codes/Ph4_Gravity.py`` energy conservation.

Runs ``Ph4Gravity`` for 100 n-body time units (converted to years with the
simulation converter), checks that the total energy is conserved, and does not
write persistent files: ``save_snapshots=False`` is used and the temporary
output directory is automatically removed.

The final energies are captured just before ``Ph4Gravity.evolve_model`` stops
its PH4 code, because AMUSE PH4 energies cannot be read after the code is in
the STOPPED state.

Run from the repository root with::

    /home/boris/amuse/amuse.sh Codes/test/test_ph4.py
"""

import csv
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Codes"))
sys.path.insert(0, str(ROOT / "Codes" / "Bridge"))

import numpy as np
from amuse.units import nbody_system, units

from Codes.Ph4_Gravity import Ph4Gravity


def _scratch_parent():
    parent = Path("/tmp/opencode")
    try:
        parent.mkdir(parents=True, exist_ok=True)
        return str(parent)
    except OSError:
        return tempfile.gettempdir()


def _read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def _j(value):
    return float(value.value_in(units.J))


def run_ph4_test(
    t_end_nbody=100.0,
    n_stars=20,
    total_mass=100.0 | units.MSun,
    r_scale=1.0 | units.pc,
    r_stars=1.0 | units.RSun,
    seed=2025,
    energy_tolerance_percent=0.1,
):
    """Run the PH4 energy-conservation test and return a summary dictionary."""
    np.random.seed(seed)

    with tempfile.TemporaryDirectory(prefix="test_ph4_", dir=_scratch_parent()) as tmp:
        path = os.path.join(tmp, "")
        os.makedirs(path, exist_ok=True)
        code = Ph4Gravity(
            total_mass,
            r_scale,
            n_stars,
            path,
            restart=False,
            r_stars=r_stars,
        )
        code.setup(mode_nbody="cpu", n_workers_nbody=1)

        n_initial = len(code.particles)
        ek_initial = _j(code.stars_code.kinetic_energy)
        ep_initial = _j(code.stars_code.potential_energy)
        total_initial = ek_initial + ep_initial
        t_end_yr = float(code.converter.to_si(t_end_nbody | nbody_system.time).value_in(units.yr))

        captured = {}

        def record_and_stop(*args, **kwargs):
            captured["ek"] = _j(code.stars_code.kinetic_energy)
            captured["ep"] = _j(code.stars_code.potential_energy)
            captured["time_yr"] = float(code.stars_code.model_time.value_in(units.yr))
            captured["n_final"] = len(code.stars_code.particles)

        original_stop = code.stars_code.code.stop

        def stop_wrapper(*args, **kwargs):
            record_and_stop()
            return original_stop(*args, **kwargs)

        # Capture final energies while the PH4 code is still alive, immediately
        # before evolve_model stops it.
        code.stars_code.code.stop = stop_wrapper
        code.evolve_model(
            t_end=t_end_nbody | nbody_system.time,
            dt_output=10.0 | nbody_system.time,
            dt_snapshot=10.0 | nbody_system.time,
            compression_level=7,
            max_iter=200,
            conserve_escaped=True,
            save_snapshots=False,
        )

        assert "ek" in captured and "ep" in captured, (
            "Final PH4 energies were not captured before stop"
        )
        ek_final = captured["ek"]
        ep_final = captured["ep"]
        total_final = ek_final + ep_final
        time_final = captured["time_yr"]
        n_final = captured["n_final"]

        star_files = sorted(
            name for name in os.listdir(path) if name.startswith("stars_")
        )
        collision_rows = _read_csv(
            os.path.join(path, "sim_data", "collision_info.csv")
        )
        n_collisions = sum(
            1 for row in collision_rows if row.get("status") == "deleted"
        )
        loss_rows = _read_csv(
            os.path.join(path, "sim_data", "collision_energy_loss.csv")
        )
        collision_energy_change = 0.0
        for row in loss_rows:
            e_before = float(row["Ek_ini_J"]) + float(row["Ep_ini_J"])
            e_after = float(row["Ek_f_J"]) + float(row["Ep_f_J"])
            collision_energy_change += e_after - e_before

        snapshot_rows = _read_csv(
            os.path.join(path, "sim_data", "snapshot_info.csv")
        )

        # save_snapshots=False must skip every evolution HDF5 snapshot.
        assert star_files == ["stars_0"], (
            f"Expected only the setup snapshot stars_0, found {star_files}"
        )
        assert n_final == n_initial, "No particles should be removed (conserve_escaped=True)"

    assert not os.path.exists(tmp), "Temporary PH4 output directory was not removed"

    raw_change = total_final - total_initial
    unaccounted = raw_change - collision_energy_change
    raw_percent = 100.0 * abs(raw_change) / abs(total_initial)
    unaccounted_percent = 100.0 * abs(unaccounted) / abs(total_initial)
    time_error = abs(time_final - t_end_yr) / abs(t_end_yr)

    assert time_error < 1e-6, (
        f"PH4 did not reach the requested 100 nbody times: "
        f"t_final={time_final}, t_end={t_end_yr}"
    )
    assert np.all(np.isfinite([total_initial, total_final, collision_energy_change]))
    assert unaccounted_percent < energy_tolerance_percent, (
        f"Energy not conserved: residual {unaccounted_percent:.5f} % "
        f"exceeds {energy_tolerance_percent} %"
    )
    if n_collisions == 0:
        assert raw_percent < energy_tolerance_percent, (
            f"Raw energy drift {raw_percent:.5f} % exceeds {energy_tolerance_percent} %"
        )

    summary = {
        "n_initial": n_initial,
        "n_final": n_final,
        "n_collisions": n_collisions,
        "n_snapshot_rows": len(snapshot_rows),
        "star_files_present": star_files,
        "t_end_nbody": t_end_nbody,
        "t_end_yr": t_end_yr,
        "time_final_yr": time_final,
        "ek_initial_J": ek_initial,
        "ep_initial_J": ep_initial,
        "total_initial_J": total_initial,
        "ek_final_J": ek_final,
        "ep_final_J": ep_final,
        "total_final_J": total_final,
        "raw_energy_change_J": raw_change,
        "raw_energy_change_percent": raw_percent,
        "collision_energy_change_J": collision_energy_change,
        "unaccounted_energy_J": unaccounted,
        "unaccounted_energy_percent": unaccounted_percent,
        "temp_output_removed": True,
    }

    print("===== Ph4_Gravity energy-conservation test summary =====")
    print(f"Initial / final stars : {n_initial} / {n_final}")
    print(f"Collisions            : {n_collisions}")
    print(f"Requested duration    : {t_end_nbody:g} nbody times = {t_end_yr:.6f} yr")
    print(f"Time reached          : {time_final:.6f} yr")
    print(f"Energy initial        : {total_initial:.6e} J")
    print(f"Energy final          : {total_final:.6e} J")
    print(f"Raw energy change     : {raw_change:.6e} J ({raw_percent:.6f} %)")
    print(f"Logged collision loss : {collision_energy_change:.6e} J")
    print(f"Unaccounted drift     : {unaccounted:.6e} J "
          f"({unaccounted_percent:.6f} %)")
    print(f"Snapshot metadata rows: {len(snapshot_rows)} "
          f"(save_snapshots=False; HDF5 files: {star_files})")
    print("Temporary files       : removed")
    print("Result                : PASS")
    return summary


def main():
    run_ph4_test()


if __name__ == "__main__":
    main()
