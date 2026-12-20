"""Standalone test for ``Codes/Gravity.py`` sticky-sphere collisions.

Builds a compact 100-star Plummer cluster with deliberately inflated stellar
radii (50 RSun) so that several collisions occur during 100 n-body time units.
The test checks that collisions are detected, merged and logged, that total
mass is conserved, and that the total energy balance closes once the energy
changes logged for each inelastic collision are included.

Run from the repository root with::

    /home/boris/amuse/amuse.sh Codes/test/test_gravity.py

All output files are written to a temporary directory under ``/tmp/opencode``
and removed at the end.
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
from amuse.community.ph4.interface import ph4
from amuse.ic import plummer
from amuse.units import nbody_system, units

from Gravity import Gravity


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


def run_gravity_test(
    t_end_nbody=100.0,
    n_stars=100,
    total_mass=100.0 | units.MSun,
    r_scale=0.001 | units.pc,
    r_stars=50.0 | units.RSun,
    seed=2025,
):
    """Run the 100-star collision test and return a summary dictionary."""
    np.random.seed(seed)
    converter = nbody_system.nbody_to_si(total_mass, r_scale)
    t_end = converter.to_si(t_end_nbody | nbody_system.time)

    with tempfile.TemporaryDirectory(prefix="test_gravity_", dir=_scratch_parent()) as tmp:
        path = os.path.join(tmp, "")
        os.makedirs(os.path.join(path, "sim_data"), exist_ok=True)

        bodies = plummer.new_plummer_model(
            n_stars,
            convert_nbody=converter,
            do_scale=True,
            radius_cutoff=3.35,
            mass_cutoff=0.95535,
        )
        bodies.mass = total_mass / n_stars
        bodies.radius = r_stars
        bodies.index = np.arange(n_stars) + 1
        bodies.escaped = False
        bodies.move_to_center()

        code = ph4(
            converter,
            mode="cpu",
            number_of_workers=1,
            redirection="none",
            verbose=False,
        )
        code.initialize_code()
        code.parameters.epsilon_squared = (0.05 | units.RSun) ** 2
        code.parameters.force_sync = True
        code.parameters.timestep_parameter = 0.01

        gravity = Gravity(
            gravity_code=code,
            bodies=bodies,
            t_start=0 | units.yr,
            path=path,
        )
        try:
            n_initial = len(gravity.particles)
            mass_initial = float(gravity.particles.total_mass().value_in(units.MSun))
            ek_initial = _j(gravity.kinetic_energy)
            ep_initial = _j(gravity.potential_energy)
            total_initial = ek_initial + ep_initial

            gravity.evolve_model(t_end)

            n_final = len(gravity.particles)
            mass_final = float(gravity.particles.total_mass().value_in(units.MSun))
            ek_final = _j(gravity.kinetic_energy)
            ep_final = _j(gravity.potential_energy)
            total_final = ek_final + ep_final
            time_final = float(gravity.model_time.value_in(units.yr))
        finally:
            try:
                gravity.stop()
            except Exception:
                pass

        collision_rows = _read_csv(
            os.path.join(path, "sim_data", "collision_info.csv")
        )
        conserved_rows = [r for r in collision_rows if r.get("status") == "conserved"]
        deleted_rows = [r for r in collision_rows if r.get("status") == "deleted"]
        n_collisions = len(deleted_rows)

        loss_rows = _read_csv(
            os.path.join(path, "sim_data", "collision_energy_loss.csv")
        )
        collision_energy_change = 0.0
        for row in loss_rows:
            e_before = float(row["Ek_ini_J"]) + float(row["Ep_ini_J"])
            e_after = float(row["Ek_f_J"]) + float(row["Ep_f_J"])
            collision_energy_change += e_after - e_before

    mass_error = abs(mass_final - mass_initial) / max(abs(mass_initial), 1e-30)
    raw_change = total_final - total_initial
    unaccounted = raw_change - collision_energy_change
    raw_percent = 100.0 * abs(raw_change) / abs(total_initial)
    unaccounted_percent = 100.0 * abs(unaccounted) / abs(total_initial)

    assert n_collisions > 0, "The gravity test produced no collisions"
    assert n_final == n_initial - n_collisions, (
        f"Particle count mismatch: {n_initial} - {n_collisions} != {n_final}"
    )
    assert len(conserved_rows) == n_collisions, (
        "Each collision must log one conserved and one deleted particle"
    )
    assert len(loss_rows) == n_collisions, (
        "Each collision must log one collision_energy_loss row"
    )
    assert mass_error < 1e-8, f"Total mass not conserved: relative error {mass_error}"
    assert np.all(np.isfinite([total_initial, total_final, collision_energy_change]))
    assert unaccounted_percent < 0.5, (
        f"Energy balance after collision losses is off by {unaccounted_percent:.3f} %"
    )

    summary = {
        "n_initial": n_initial,
        "n_final": n_final,
        "n_collisions": n_collisions,
        "time_final_yr": time_final,
        "t_end_yr": float(t_end.value_in(units.yr)),
        "mass_initial_MSun": mass_initial,
        "mass_final_MSun": mass_final,
        "mass_relative_error": mass_error,
        "ek_initial_J": ek_initial,
        "ep_initial_J": ep_initial,
        "total_initial_J": total_initial,
        "ek_final_J": ek_final,
        "ep_final_J": ep_final,
        "total_final_J": total_final,
        "collision_energy_change_J": collision_energy_change,
        "raw_energy_change_J": raw_change,
        "raw_energy_change_percent": raw_percent,
        "unaccounted_energy_J": unaccounted,
        "unaccounted_energy_percent": unaccounted_percent,
    }

    print("===== Gravity collision test summary =====")
    print(f"Initial / final stars : {n_initial} / {n_final}")
    print(f"Collisions            : {n_collisions}")
    print(f"Time reached          : {time_final:.6f} yr "
          f"(target {summary['t_end_yr']:.6f} yr, {t_end_nbody:g} nbody times)")
    print(f"Total mass initial    : {mass_initial:.12f} MSun")
    print(f"Total mass final      : {mass_final:.12f} MSun "
          f"(relative error {mass_error:.3e})")
    print(f"Energy initial        : {total_initial:.6e} J")
    print(f"Energy final          : {total_final:.6e} J")
    print(f"Raw energy change     : {raw_change:.6e} J ({raw_percent:.4f} %)")
    print(f"Logged collision loss : {collision_energy_change:.6e} J")
    print(f"Unaccounted drift     : {unaccounted:.6e} J "
          f"({unaccounted_percent:.6f} % of |E_initial|)")
    print("Energy balance includes the logged inelastic collision changes.")
    print("Result                : PASS")
    return summary


def main():
    run_gravity_test()


if __name__ == "__main__":
    main()
