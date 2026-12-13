import numpy as np
from amuse.units import units
import h5py

from tools.core_density import compute_density_center_with_velocity


def read_snapshot_hdf5(filename, include_velocities=False):
    """
    Read particle data from an HDF5 snapshot file.

    Parameters:
    ----------
    filename : str
        Path to the HDF5 file.
    include_velocities : bool, optional
        If True, also return velocity components. Default is False.

    Returns:
    -------
    tuple
        If include_velocities is False:
            (x, y, z, masses, timestamp, escaped)
        If include_velocities is True:
            (x, y, z, vx, vy, vz, masses, timestamp, escaped)
    """
    with h5py.File(filename, 'r') as f:
        x = f['data/0000000001/attributes/x'][:]
        y = f['data/0000000001/attributes/y'][:]
        z = f['data/0000000001/attributes/z'][:]
        masses = f['data/0000000001/attributes/mass'][:]
        timestamp = f['data/0000000001/'].attrs['timestamp']

        if include_velocities:
            vx = f['data/0000000001/attributes/vx'][:]
            vy = f['data/0000000001/attributes/vy'][:]
            vz = f['data/0000000001/attributes/vz'][:]

        # Check if escaped attribute exists
        if 'escaped' in f['data/0000000001/attributes/'].keys():
            escaped = f['data/0000000001/attributes/escaped'][:]
            if include_velocities:
                return x, y, z, vx, vy, vz, masses, timestamp, escaped
            else:
                return x, y, z, masses, timestamp, escaped

        # No escaped attribute
        if include_velocities:
            return x, y, z, vx, vy, vz, masses, timestamp
        else:
            return x, y, z, masses, timestamp


def load_and_center_hdf5(filename, center_positions=True, center_velocities=True,
                         use_bound_only=False, k_neighbors=7, position_unit=units.pc):
    """
    Load snapshot data from HDF5, center positions and velocities, and sort by radius.

    Parameters:
    ----------
    filename : str
        Path to the HDF5 file.
    center_positions : bool, optional
        If True, center positions at density center. Default is True.
    center_velocities : bool, optional
        If True, center velocities at density center velocity. Default is True.
    use_bound_only : bool, optional
        If True, use only bound stars (escaped=False). Default is False.
    k_neighbors : int, optional
        Number of neighbors for density center calculation. Default is 7.
    position_unit : Amuse unit, optional
        Unit for position coordinates. Default is units.pc.

    Returns:
    -------
    tuple
        (x, y, z, vx, vy, vz, masses, timestamp)
        All arrays are sorted by radius from the center.
    """
    # Load data
    x, y, z, vx, vy, vz, masses, timestamp, escaped = read_snapshot_hdf5(
        filename, include_velocities=True
    )

    # Filter bound stars if requested
    if use_bound_only:
        bound_mask = escaped == False
        x = x[bound_mask]
        y = y[bound_mask]
        z = z[bound_mask]
        vx = vx[bound_mask]
        vy = vy[bound_mask]
        vz = vz[bound_mask]
        masses = masses[bound_mask]
        escaped = escaped[bound_mask]

    # Center positions and velocities
    if center_positions:
        # Compute density center and center velocity
        density_center, center_velocity = compute_density_center_with_velocity(
            x_coords=x | position_unit,
            y_coords=y | position_unit,
            z_coords=z | position_unit,
            vx_coords=vx | (units.m / units.s),
            vy_coords=vy | (units.m / units.s),
            vz_coords=vz | (units.m / units.s),
            particle_masses=masses | units.kg,
            k_neighbors=k_neighbors,
            unit=position_unit
        )

        # Subtract center
        x -= density_center[0].value_in(position_unit)
        y -= density_center[1].value_in(position_unit)
        z -= density_center[2].value_in(position_unit)

        if center_velocities:
            vx -= center_velocity[0].value_in(units.m / units.s)
            vy -= center_velocity[1].value_in(units.m / units.s)
            vz -= center_velocity[2].value_in(units.m / units.s)

    # Sort all data by radius
    radius = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    sort_indices = np.argsort(radius)

    x = x[sort_indices]
    y = y[sort_indices]
    z = z[sort_indices]
    vx = vx[sort_indices]
    vy = vy[sort_indices]
    vz = vz[sort_indices]
    masses = masses[sort_indices]

    return x, y, z, vx, vy, vz, masses, timestamp