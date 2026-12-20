"""Standalone test for the coupled gas + star bridge in ``NewTiger.py``.

Runs a small ``NewBridgeGasStars`` simulation in CPU mode with a compact star
cluster (inflated stellar radii) so that sticky collisions occur inside the
coupled KDK integration. At the end the test reports and checks the number of
collisions, total mass conservation, KDK step count, and the total energy
balance (including the energy changes logged for each collision).

The total energy is decomposed into non-overlapping terms because each part
uses its own softening:

- PH4 stellar self-potential (PH4's small softening);
- Fi gas self-potential (gas ``h_smooth`` softening);
- star-gas interaction potential from ``Bridge.potential_energy``, which uses
  the coupling softening ``eps_nb`` and gas ``h_smooth``. It calls
  ``kick_f.pot_spline`` in CPU mode and ``pot_en_gpu`` in GPU mode, matching
  the kernel used by the coupled force;
- stellar/gas kinetic energies plus gas thermal energy.

``Bridge.potential_energy`` already returns the sum of the PH4 self-potential,
Fi self-potential and the interaction term; the test subtracts the two code
self-potentials to report the interaction term explicitly and then adds the
three non-overlapping potentials back together.

The final energies are captured just before ``NewTiger.evolve_model`` stops the
gas code, because AMUSE energies cannot be read after the codes are stopped.
All outputs go to a temporary directory under ``/tmp/opencode`` and are removed.

Run from the repository root with::

    /home/boris/amuse/amuse.sh Codes/test/test_bridge.py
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

from Codes.Bridge.NewTiger import NewBridgeGasStars
import Bridge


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


def _j(quantity):
    return float(quantity.value_in(units.J))


def _msun(quantity):
    return float(quantity.value_in(units.MSun))


def run_bridge_test(
    t_end_nbody=1.0,
    dt_bridge_nbody=0.1,
    n_gas=20,
    n_stars=20,
    gas_fraction=0.1,
    total_mass=100.0 | units.MSun,
    r_scale=0.001 | units.pc,
    r_stars=50.0 | units.RSun,
    eps_nb=10.0 | units.AU,
    seed=2025,
    energy_tolerance_percent=1.5,
):
    """Run the bridge test and return a summary dictionary."""
    np.random.seed(seed)

    with tempfile.TemporaryDirectory(prefix="test_bridge_", dir=_scratch_parent()) as tmp:
        path = os.path.join(tmp, "")
        code = NewBridgeGasStars(
            total_mass,
            r_scale,
            gas_fraction,
            n_gas,
            n_stars,
            path,
            restart=False,
            gamma=5.0 / 3.0,
            eps_nb=eps_nb,
            self_gravity=True,
            isothermal=False,
            r_stars=r_stars,
            mode="cpu",
            f_coup=1.0,
        )
        code.setup(mode_nbody="cpu", n_workers_nbody=1, gas_tstep_param=0)

        def energy_terms():
            ek_stars = _j(code.stars_code.kinetic_energy)
            ep_stars = _j(code.stars_code.potential_energy)
            ek_gas = _j(code.gas_code.kinetic_energy)
            e_thermal = _j(code.gas_code.thermal_energy)
            ep_gas = _j(code.gas_code.potential_energy)
            # Bridge.potential_energy sums PH4 self-potential, Fi self-potential
            # and the star-gas interaction (same kernel as the coupled force:
            # kick_f.pot_spline on CPU, pot_en_gpu on GPU).
            ep_bridge_total = _j(
                Bridge.potential_energy(
                    code.stars_code,
                    code.gas_code,
                    code.eps_nb,
                    code.converter,
                    mode=code.mode,
                )
            )
            ep_interaction = ep_bridge_total - ep_stars - ep_gas
            ep_total = ep_stars + ep_gas + ep_interaction
            return {
                "ek_stars_J": ek_stars,
                "ek_gas_J": ek_gas,
                "thermal_gas_J": e_thermal,
                "ep_stars_ph4_J": ep_stars,
                "ep_gas_fi_J": ep_gas,
                "ep_interaction_bridge_J": ep_interaction,
                "ep_total_J": ep_total,
                "total_J": ek_stars + ek_gas + e_thermal + ep_total,
            }

        n_gas_initial = len(code.gas_particles)
        n_stars_initial = len(code.stars_code.particles)
        mass_initial = _msun(
            code.gas_code.gas_particles.total_mass()
            + code.stars_code.particles.total_mass()
        )
        bridge_mode = code.mode
        initial = energy_terms()
        t_end_yr = float(
            code.converter.to_si(t_end_nbody | nbody_system.time).value_in(units.yr)
        )

        captured = {}

        def record_final_state():
            captured.update(energy_terms())
            captured["time_gas_yr"] = float(
                code.gas_code.model_time.value_in(units.yr)
            )
            captured["time_stars_yr"] = float(
                code.stars_code.model_time.value_in(units.yr)
            )
            captured["n_gas"] = len(code.gas_code.gas_particles)
            captured["n_stars"] = len(code.stars_code.particles)
            captured["mass_final_MSun"] = _msun(
                code.gas_code.gas_particles.total_mass()
                + code.stars_code.particles.total_mass()
            )

        original_gas_stop = code.gas_code.stop

        def gas_stop_wrapper(*args, **kwargs):
            record_final_state()
            return original_gas_stop(*args, **kwargs)

        # Capture final energies and particle counts before the codes stop.
        code.gas_code.stop = gas_stop_wrapper
        code.evolve_model(
            t_end=t_end_nbody | nbody_system.time,
            dt_snapshot=1.0 | nbody_system.time,
            compression_level=7,
            max_iter=10000,
            conserve_escaped=True,
            dt_bridge=dt_bridge_nbody | nbody_system.time,
            save_snapshots=False,
        )

        assert "total_J" in captured, "Final bridge energies were not captured"
        n_gas_final = captured["n_gas"]
        n_stars_final = captured["n_stars"]
        mass_final = captured["mass_final_MSun"]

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

        kdk_rows = _read_csv(os.path.join(path, "sim_data", "kdk_info.csv"))
        sync_rows = _read_csv(
            os.path.join(path, "sim_data", "synchronization.csv")
        )
        out_files = sorted(os.listdir(path))
        assert "gas_1" not in out_files and "stars_1" not in out_files, (
            "save_snapshots=False should skip evolution HDF5 snapshots"
        )

    assert not os.path.exists(tmp), "Temporary bridge output directory was not removed"

    total_initial = initial["total_J"]
    total_final = captured["total_J"]
    final_energy = {key: captured[key] for key in initial}
    raw_change = total_final - total_initial
    unaccounted = raw_change - collision_energy_change
    raw_percent = 100.0 * abs(raw_change) / abs(total_initial)
    unaccounted_percent = 100.0 * abs(unaccounted) / abs(total_initial)
    mass_error = abs(mass_final - mass_initial) / max(abs(mass_initial), 1e-30)

    assert n_collisions > 0, "The bridge test produced no collisions"
    assert n_stars_final == n_stars_initial - n_collisions, (
        f"Star count mismatch: {n_stars_initial} - {n_collisions} != {n_stars_final}"
    )
    assert n_gas_final == n_gas_initial, "Gas particle count changed unexpectedly"
    assert len(conserved_rows) == n_collisions
    assert len(loss_rows) == n_collisions
    assert mass_error < 1e-8, f"Total mass not conserved: relative error {mass_error}"
    assert np.all(np.isfinite(list(initial.values())))
    assert np.all(np.isfinite([total_initial, total_final, collision_energy_change]))
    assert unaccounted_percent < energy_tolerance_percent, (
        f"Bridge energy balance (with collision changes) is off by "
        f"{unaccounted_percent:.3f} %"
    )

    kdk_in_sync = [r.get("In_sync") for r in kdk_rows]
    summary = {
        "n_gas_initial": n_gas_initial,
        "n_gas_final": n_gas_final,
        "n_stars_initial": n_stars_initial,
        "n_stars_final": n_stars_final,
        "n_collisions": n_collisions,
        "n_kdk_steps": len(kdk_rows),
        "n_kdk_out_of_sync": sum(1 for v in kdk_in_sync if v != "True"),
        "n_sync_events": len(sync_rows),
        "t_end_nbody": t_end_nbody,
        "t_end_yr": t_end_yr,
        "time_gas_final_yr": captured["time_gas_yr"],
        "time_stars_final_yr": captured["time_stars_yr"],
        "mass_initial_MSun": mass_initial,
        "mass_final_MSun": mass_final,
        "mass_relative_error": mass_error,
        "bridge_mode": bridge_mode,
        "initial_energy": initial,
        "final_energy": final_energy,
        "total_initial_J": total_initial,
        "total_final_J": total_final,
        "raw_energy_change_J": raw_change,
        "raw_energy_change_percent": raw_percent,
        "collision_energy_change_J": collision_energy_change,
        "unaccounted_energy_J": unaccounted,
        "unaccounted_energy_percent": unaccounted_percent,
        "temp_output_removed": True,
    }

    print("===== Bridge test summary =====")
    print(f"Gas particles         : {n_gas_initial} -> {n_gas_final}")
    print(f"Star particles        : {n_stars_initial} -> {n_stars_final}")
    print(f"Collisions            : {n_collisions}")
    print(f"KDK steps             : {len(kdk_rows)} "
          f"(out-of-sync rows: {summary['n_kdk_out_of_sync']})")
    print(f"Sync events           : {len(sync_rows)}")
    print(f"Requested duration    : {t_end_nbody:g} nbody times = {t_end_yr:.6f} yr")
    print(f"Times reached         : gas {captured['time_gas_yr']:.6f} yr, "
          f"stars {captured['time_stars_yr']:.6f} yr")
    print(f"Total mass initial    : {mass_initial:.12f} MSun")
    print(f"Total mass final      : {mass_final:.12f} MSun "
          f"(relative error {mass_error:.3e})")
    print(f"Bridge mode           : {bridge_mode} "
          "(interaction potential via Bridge.potential_energy: "
          f"{'pot_en_gpu' if bridge_mode == 'gpu' else 'kick_f.pot_spline'})")
    print("Initial energy terms  :")
    for key, value in initial.items():
        print(f"  {key:24s}: {value:.6e} J")
    print("Final energy terms    :")
    for key, value in final_energy.items():
        print(f"  {key:24s}: {value:.6e} J")
    print(f"Total energy initial  : {total_initial:.6e} J")
    print(f"Total energy final    : {total_final:.6e} J")
    print(f"Raw energy change     : {raw_change:.6e} J ({raw_percent:.4f} %)")
    print(f"Logged collision change: {collision_energy_change:.6e} J")
    print(f"Unaccounted drift     : {unaccounted:.6e} J "
          f"({unaccounted_percent:.4f} %)")
    print("Temporary files       : removed")
    print("Result                : PASS")
    return summary


def main():
    run_bridge_test()


if __name__ == "__main__":
    main()
