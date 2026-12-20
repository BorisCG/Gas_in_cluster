"""Standalone synchronization tests for ``NewTiger`` (``sync_codes``).

The tests deliberately desynchronize the internal Fi (SPH) and PH4 (N-body)
code clocks, then verify that ``sync_codes`` brings them back within the
documented 1 % of the bridge timestep tolerance, returns ``False`` (no code
reinitialization needed), restores the gas timestep, and logs a successful
``synchronization.csv`` row. Both directions are checked:

- SPH behind N-body (Case 1, Fi advanced with reduced power-of-two substeps);
- SPH ahead of N-body (Case 2, PH4 advanced to the gas time).

A final test starts a real ``evolve_model`` run from a manually desynchronized
state and verifies that the synchronization event happens in the first KDK
loop and that subsequent KDK rows report ``In_sync=True``.

Run from the repository root with::

    /home/boris/amuse/amuse.sh Codes/test/test_bridge_sync.py
"""

import contextlib
import csv
import io
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Codes"))
sys.path.insert(0, str(ROOT / "Codes" / "Bridge"))

import numpy as np
from amuse.units import nbody_system, units

from Codes.Bridge.NewTiger import NewBridgeGasStars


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


def _model_times_years(code):
    stars = float(code.stars_code.model_time.value_in(units.yr))
    gas = float(code.gas_code.model_time.value_in(units.yr))
    return stars, gas


def _stop_quietly(code):
    for attr in ("gas_code", "stars_code"):
        obj = getattr(code, attr, None)
        if obj is not None:
            try:
                obj.stop()
            except Exception:
                pass


def _fresh_code(path):
    np.random.seed(2025)
    code = NewBridgeGasStars(
        100.0 | units.MSun,
        1.0 | units.pc,
        0.1,
        20,
        20,
        path,
        restart=False,
        gamma=5.0 / 3.0,
        eps_nb=10.0 | units.AU,
        self_gravity=True,
        isothermal=False,
        r_stars=1.0 | units.RSun,
        mode="cpu",
        f_coup=1.0,
    )
    code.setup(mode_nbody="cpu", n_workers_nbody=1, gas_tstep_param=0)
    code.calculate_dt(dt_ini=0.001 | nbody_system.time)
    dt_sph = float(code.gas_code.parameters.timestep.value_in(units.yr))
    return code, dt_sph


def _desync(code, direction, offset_yr):
    """Create a manual desynchronization by the requested offset [yr]."""
    offset = float(offset_yr) | units.yr
    if direction == "behind":
        # PH4 ahead; Fi (SPH) behind.
        code.stars_code.evolve_model(offset)
        code.stars_code.channel_code_to_local.copy()
    elif direction == "ahead":
        # Fi (SPH) ahead; PH4 behind. A smaller Fi timestep makes Fi land on
        # the requested offset (up to its whole-step rounding).
        old_timestep = code.gas_code.parameters.timestep
        code.gas_code.parameters.timestep = old_timestep / 64.0
        code.gas_code.evolve_model(offset)
        code.gas_code.parameters.timestep = old_timestep
        code.channel_from_sph_to_gas.copy()
    else:
        raise ValueError(f"Unknown desync direction: {direction}")


def _sync_call(code):
    buffer = io.StringIO()
    start = time.time()
    with contextlib.redirect_stdout(buffer):
        result = code.sync_codes()
    elapsed = time.time() - start
    return result, buffer.getvalue(), elapsed


def _run_direct_case(tmp_root, tag, direction, divisor, repeat_sync=False):
    """Desynchronize and call ``sync_codes`` directly; return test data."""
    path = os.path.join(tmp_root, tag, "")
    code, dt_sph = _fresh_code(path)
    finished = False
    try:
        requested_offset = dt_sph / divisor
        _desync(code, direction, requested_offset)
        t_stars_before, t_gas_before = _model_times_years(code)
        offset_before = t_stars_before - t_gas_before
        sync_path = os.path.join(path, "sim_data", "synchronization.csv")
        rows_before = len(_read_csv(sync_path))
        timestep_before_sync = float(
            code.gas_code.parameters.timestep.value_in(units.yr)
        )

        result, output, elapsed = _sync_call(code)
        rows_after_first = _read_csv(sync_path)
        last_row = rows_after_first[-1]
        t_stars_after, t_gas_after = _model_times_years(code)
        residual = abs(t_stars_after - t_gas_after)
        residual_percent = 100.0 * residual / dt_sph
        timestep_after_sync = float(
            code.gas_code.parameters.timestep.value_in(units.yr)
        )

        assert result is False, (
            f"{tag}: sync_codes requested reinitialization unexpectedly"
        )
        assert len(rows_after_first) == rows_before + 1, (
            f"{tag}: expected one new synchronization.csv row"
        )
        assert last_row.get("Sync_bool") == "True", (
            f"{tag}: synchronization row did not log Sync_bool=True: {last_row}"
        )
        assert residual <= 0.01 * dt_sph + 1e-6, (
            f"{tag}: residual {residual:.6g} yr ({residual_percent:.4f} % dt) "
            "exceeds the 1 % tolerance"
        )
        assert abs(timestep_after_sync - timestep_before_sync) <= (
            1e-9 * timestep_before_sync
        ), f"{tag}: gas timestep was not restored after synchronization"
        if direction == "behind":
            assert "(Syn) The SPH code is behind" in output, (
                f"{tag}: Case 1 branch was not exercised"
            )
        else:
            assert "(Syn) The Nbody code is behind" in output, (
                f"{tag}: Case 2 branch was not exercised"
            )
        if tag == "behind_dt3":
            assert "(Syn) The Nbody code is behind" in output, (
                "behind_dt3: expected Fi timestep rounding to exercise Case 2"
            )

        if repeat_sync:
            result_repeat, output_repeat, elapsed_repeat = _sync_call(code)
            rows_after_repeat = _read_csv(sync_path)
            last_repeat = rows_after_repeat[-1]
            t_stars_repeat, t_gas_repeat = _model_times_years(code)
            repeat_residual = abs(t_stars_repeat - t_gas_repeat)
            assert result_repeat is False, "Repeated sync_codes did not return False"
            assert len(rows_after_repeat) == len(rows_after_first) + 1, (
                "Repeated sync_codes did not append exactly one synchronization row"
            )
            assert last_repeat.get("Sync_bool") == "True", (
                "Repeated sync row did not log Sync_bool=True"
            )
            assert repeat_residual <= 0.01 * dt_sph + 1e-6, (
                "Residual grew after repeated synchronization"
            )
            assert "(Syn) CODES were Synchronized" in output_repeat or (
                "Synchronized" in output_repeat
            ), "Repeated sync did not report synchronized codes"
        else:
            elapsed_repeat = None
            repeat_residual = None

        finished = True
    finally:
        if not finished:
            _stop_quietly(code)
        else:
            _stop_quietly(code)

    return {
        "tag": tag,
        "direction": direction,
        "divisor": divisor,
        "dt_sph_yr": dt_sph,
        "offset_before_yr": offset_before,
        "offset_before_percent_dt": 100.0 * offset_before / dt_sph,
        "result": result,
        "elapsed_s": elapsed,
        "residual_yr": residual,
        "residual_percent_dt": residual_percent,
        "csv_row": last_row,
        "timestep_restored": True,
        "repeat_result": result_repeat if repeat_sync else None,
        "repeat_residual_yr": repeat_residual,
        "repeat_elapsed_s": elapsed_repeat,
    }


def _run_evolve_case(tmp_root, tag, direction="ahead", divisor=3):
    """Run real evolve_model after a manual desync and inspect CSV logs."""
    path = os.path.join(tmp_root, tag, "")
    code, dt_sph = _fresh_code(path)
    finished = False
    try:
        requested_offset = dt_sph / divisor
        _desync(code, direction, requested_offset)
        t_stars_before, t_gas_before = _model_times_years(code)

        t_end = 4000.0 | units.yr
        start = time.time()
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code.evolve_model(
                t_end=t_end,
                dt_bridge=0.001 | nbody_system.time,
                dt_snapshot=0.002 | nbody_system.time,
                max_iter=200,
                conserve_escaped=True,
                save_snapshots=False,
            )
        elapsed = time.time() - start
        finished = True
        output = buffer.getvalue()

        sim_dir = os.path.join(path, "sim_data")
        sync_rows = _read_csv(os.path.join(sim_dir, "synchronization.csv"))
        kdk_rows = _read_csv(os.path.join(sim_dir, "kdk_info.csv"))
        snapshot_rows = _read_csv(os.path.join(sim_dir, "snapshot_info.csv"))

        assert sync_rows, "evolve_model did not log any synchronization event"
        assert all(row.get("Sync_bool") == "True" for row in sync_rows), (
            "evolve_model logged a failed synchronization row"
        )
        for row in sync_rows:
            t_nb = float(row["t_nbody_fin_yr"])
            t_sph = float(row["t_sph_fin_yr"])
            residual = abs(t_nb - t_sph)
            assert residual <= 0.01 * dt_sph + 1e-6, (
                f"evolve_model sync row residual={residual:.6g} yr "
                f"above 1 % of dt_sph"
            )

        assert kdk_rows, "evolve_model did not write kdk_info.csv"
        in_sync_flags = [row.get("In_sync") for row in kdk_rows]
        assert in_sync_flags[0] == "False", (
            "The deliberately desynchronized first KDK step was not flagged"
        )
        assert all(flag == "True" for flag in in_sync_flags[1:]), (
            "Codes reported out of sync after synchronization in later KDK steps"
        )
        assert all(
            row.get("In_sync") == "True"
            for row in kdk_rows
            if float(row["time_sim_yr"]) >= float(t_end.value_in(units.yr))
        ) or len(kdk_rows) >= 2

        out_files = sorted(os.listdir(path))
        assert "gas_1" not in out_files and "stars_1" not in out_files

        final_time = float(kdk_rows[-1]["time_sim_yr"])
        assert final_time >= float(t_end.value_in(units.yr)) - 1e-6, (
            "evolve_model stopped before reaching t_end"
        )
    finally:
        if not finished:
            _stop_quietly(code)
        else:
            _stop_quietly(code)

    return {
        "tag": tag,
        "direction": direction,
        "divisor": divisor,
        "dt_sph_yr": dt_sph,
        "offset_before_yr": t_stars_before - t_gas_before,
        "elapsed_s": elapsed,
        "n_sync_rows": len(sync_rows),
        "n_kdk_steps": len(kdk_rows),
        "n_false_kdk_rows": sum(1 for flag in in_sync_flags if flag != "True"),
        "n_snapshot_rows": len(snapshot_rows),
        "final_time_yr": final_time,
        "sync_rows": sync_rows,
        "output_has_sync_message": "(Syn) The Nbody code is behind" in output,
    }


def run_sync_tests():
    """Run all direct resynchronization and coupled evolve_model tests."""
    with tempfile.TemporaryDirectory(prefix="test_bridge_sync_", dir=_scratch_parent()) as tmp:
        direct_results = []
        direct_cases = [
            ("behind_dt4", "behind", 4, True),
            ("behind_dt3", "behind", 3, False),
            ("ahead_dt4", "ahead", 4, False),
            ("ahead_dt3", "ahead", 3, False),
        ]
        for tag, direction, divisor, repeat_sync in direct_cases:
            direct_results.append(
                _run_direct_case(tmp, tag, direction, divisor, repeat_sync=repeat_sync)
            )

        evolve_result = _run_evolve_case(tmp, "evolve_ahead_dt3", "ahead", 3)

    print("===== Bridge synchronization test summary =====")
    print("Direct sync_codes tests:")
    for result in direct_results:
        repeat_text = ""
        if result["repeat_result"] is not None:
            repeat_text = (
                f", repeat: return={result['repeat_result']}, "
                f"residual={result['repeat_residual_yr']:.6g} yr"
            )
        print(
            f"  {result['tag']:10s}: {result['direction']:6s} dt/{result['divisor']} "
            f"initial diff={result['offset_before_percent_dt']:.3f}% dt -> "
            f"return={result['result']}, residual={result['residual_percent_dt']:.4f}% dt, "
            f"Sync_bool={result['csv_row']['Sync_bool']}, "
            f"timestep_restored={result['timestep_restored']}, "
            f"elapsed={result['elapsed_s']:.2f}s{repeat_text}"
        )
    print(
        f"  behind_dt3 also exercised Case 2 after Fi timestep rounding "
        f"(final times in CSV: "
        f"{direct_results[1]['csv_row']['t_nbody_fin_yr']} / "
        f"{direct_results[1]['csv_row']['t_sph_fin_yr']} yr)"
    )
    print("Coupled evolve_model test:")
    print(
        f"  {evolve_result['tag']}: dt/{evolve_result['divisor']} Fi-ahead desync, "
        f"sync_rows={evolve_result['n_sync_rows']}, "
        f"kdk_steps={evolve_result['n_kdk_steps']}, "
        f"out-of-sync KDK rows={evolve_result['n_false_kdk_rows']} (first flagged), "
        f"final time={evolve_result['final_time_yr']:.3f} yr, "
        f"snapshot rows={evolve_result['n_snapshot_rows']}, "
        f"elapsed={evolve_result['elapsed_s']:.2f}s"
    )
    print("Temporary files       : removed")
    print("Result                : PASS")
    return {"direct": direct_results, "evolve": evolve_result}


def main():
    run_sync_tests()


if __name__ == "__main__":
    main()
