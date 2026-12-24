# Analysis/tools/collisions.py

Reads the collision log produced by `Codes/Gravity.py` and derives cumulative
collision histories and per-collision mass statistics.

## Input file

`<simulation_path>/sim_data/collision_info.csv`

Each collision produces two rows with the same `Sim_time_yr`: one with
`status == 'conserved'` for the surviving particle and one with
`status == 'deleted'` for the absorbed particle. The relevant columns are
`Sim_time_yr` `[yr]`, `mass_MSun` `[MSun]`, `index`, and `status`. The
functions assume the paired rows are written consecutively and that the
conserved particle is the more massive member of the pair.

## Functions

- `get_collision_history(snapshot_reader)`
  Returns five arrays:

  1. `history_times` `[yr]`: 0, each collision time, and the final snapshot
     time.
  2. `cumulative_collision_counts`: cumulative number of collisions at each
     history time.
  3. `mmo_history_times` `[yr]`: 0, collision times involving the final most
     massive bound object (MMO), and the final snapshot time.
  4. `mmo_cumulative_collision_counts`: cumulative number of direct MMO
     collisions.
  5. `mmo_collision_tree_counts`: cumulative number of original stellar
     masses contained in the MMO after each event, using the minimum stellar
     mass as the reference. If the MMO absorbs an object that had already
     merged with other stars, the tree count increases by the number of
     original stars in that object, not just by one.

  The MMO is identified as the most massive bound star (`escaped == False`)
  in the final snapshot. The function raises `ValueError` if the log does not
  contain paired conserved/deleted rows with matching timestamps. If the log
  is empty, all five arrays have length two, counts are zero and the MMO tree
  count is one at both times.

- `get_collision_statistics(snapshot_reader)`
  Returns four arrays:

  1. `collision_numbers`: cumulative event numbers `1, 2, 3, ...`.
  2. `collision_times` `[yr]`.
  3. `conserved_masses` `[MSun]`: pre-collision masses recorded in the
     `conserved` rows.
  4. `deleted_masses` `[MSun]`: pre-collision masses recorded in the
     `deleted` rows.

  Asserts that the number of conserved and deleted rows is equal and that
  their timestamps match element by element.

## Place in the data flow

```text
sim_data/collision_info.csv
             |
             v
       tools/collisions.py
       ├── get_collision_history
       └── get_collision_statistics
             |
             v
plot_utils/mass_evolution_plotter.py
```

## Test results

Tested on `Simulation/Model_B_test/`:

```text
collision log rows: 152 (76 conserved + 76 deleted)
history lengths: [78, 78, 46, 46, 46]
final cumulative collisions: 76
final direct MMO collisions: 44
MMO collision tree count: 1.0 -> 72.0
final MMO mass: 3600 MSun (3600 / 50 = 72 initial stars)
```

No-collision temporary test with a header-only collision log returned five
length-two arrays:

```text
history_counts = [0, 0]
mmo_counts = [0, 0]
mmo_tree = [1.0, 1.0]
statistics lengths = [0, 0, 0, 0]
```

## Notes and limitations

- The collision tree count assumes equal initial stellar masses, which is the
  case for the current initial models. With unequal initial masses,
  `mass / min_stellar_mass` is a mass ratio in minimum-star units rather than
  an exact collision count.
- `collision_data` timestamps are not sorted explicitly; the function relies
  on the order in which the simulation appended events.
- `get_collision_statistics` checks timestamps with exact equality and does
  not independently validate status values other than `conserved` and
  `deleted`.
