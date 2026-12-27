# Analysis/tools/mass_scales.py

Analytical mass scales used in the black-hole formation analysis. The module
contains only the mass-scale calculations and does not read snapshots or
depend on the legacy model directory tables in
`Analysis/legacy/directories_dict.py`.

## Functions

- `compute_critical_mass(virial_radius, star_mass, star_radius,
  velocity_dispersion, target_time, gas_fraction=None, verbose=False)`
  Approximate critical mass for black-hole formation using a Safronov number,
  gravitational-focusing cross section and gas fraction. Returns an AMUSE
  quantity in `MSun`.
- `compute_critical_mass_corrected(virial_radius, star_mass, star_radius,
  target_time, gas_fraction=None, verbose=False)`
  Corrected critical mass for the collision-time criterion. It forms the
  auxiliary quantities `alpha` and `beta`, evaluates the determinant and
  combines the cube-root solutions. Returns an AMUSE quantity in `MSun`.
- `compute_relaxation_mass(virial_radius, star_mass, target_time,
  gas_fraction=None, verbose=False, k=-1)`
  Relaxation mass from two-body relaxation. Uses the selected Lambert W
  branch (`k`, default `-1`) and returns an AMUSE quantity in `MSun`.

All dimensional inputs are AMUSE quantities; `gas_fraction` is a dimensionless
fraction where `None` means zero gas. The `verbose` flag controls printed
diagnostics.

## Dependencies

AMUSE units and constants, `numpy`, and `scipy.special.lambertw`.
