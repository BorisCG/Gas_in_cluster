"""Utilities for applying analysis functions to snapshot series.

The module provides the shared index normalization helper and a generic
runner that evaluates a caller-supplied function over selected snapshots,
optionally in parallel chunks, and combines the returned values and
timestamps in ascending snapshot-index order.

Inputs
------
A configured :class:`~snapshot.snapshot_reader.SnapshotReader`, a list of
snapshot indices, a callable accepting ``index`` plus optional keyword
arguments, and an optional dictionary of extra keyword arguments.

Outputs
-------
A matrix/vector of values and an array of timestamps ordered by normalized
snapshot index. The runner does not read snapshot contents itself; the
callable is responsible for loading data through the reader.

Dependencies
------------
``numpy``, ``multiprocessing`` and AMUSE quantities when returned by the
callable.

Known limitations
-----------------
The callable must return ``(values, timestamp)``. In parallel mode the
callable and all values in ``function_kwargs`` must be picklable, so nested
functions or lambdas cannot be used. If the callable needs the
``SnapshotReader``, it must be passed explicitly in ``function_kwargs``; the
runner injects only ``index``.
"""

import numpy as np
from multiprocessing import Pool, cpu_count


def _normalize_snapshot_indices(snapshot_reader, snapshot_indices):
    """Normalize snapshot indices to positive list positions.

    Parameters
    ----------
    snapshot_reader : snapshot.snapshot_reader.SnapshotReader
        Reader whose ``stars_filenames`` length defines the valid index range.
    snapshot_indices : array_like or None
        Requested indices. ``None`` selects every snapshot; negative values
        count backwards from the end of ``stars_filenames``.

    Returns
    -------
    numpy.ndarray
        One-dimensional integer array with negative indices translated to
        positive positions, duplicates removed and sorted in ascending order.
        No bounds validation is performed here.
    """
    num_snapshots = len(snapshot_reader.stars_filenames)
    if snapshot_indices is None:
        return np.arange(num_snapshots, dtype=int)

    indices = np.asarray(snapshot_indices, dtype=int)
    return np.unique(np.where(indices < 0, num_snapshots + indices, indices))


def _apply_analysis_at_index(args):
    """Evaluate one snapshot callback with ``index`` in its kwargs.

    Parameters
    ----------
    args : tuple
        ``(snapshot_index, analysis_function, function_kwargs)`` where
        ``analysis_function`` is called with a copy of ``function_kwargs``
        plus ``index=int(snapshot_index)``.

    Returns
    -------
    tuple
        The ``(values, timestamp)`` pair returned by ``analysis_function``.
    """
    snapshot_index, analysis_function, function_kwargs = args

    call_kwargs = dict(function_kwargs)
    call_kwargs['index'] = int(snapshot_index)

    return analysis_function(**call_kwargs)


def apply_function_to_snapshots(snapshot_reader, snapshot_indices,
                                analysis_function, function_kwargs=None,
                                use_parallel=False, n_workers=1,
                                chunk_size=10):
    """Apply an analysis function to a list of snapshot indices.

    Parameters
    ----------
    snapshot_reader : snapshot.snapshot_reader.SnapshotReader
        Reader used to normalize snapshot indices.
    snapshot_indices : array_like
        Snapshot indices to process. Negative indices are normalized using
        the reader's snapshot list.
    analysis_function : callable
        Function called as
        ``analysis_function(index=snapshot_index, **function_kwargs)``.
        It must return ``(values, timestamp)``. If it needs the reader, pass
        it explicitly inside ``function_kwargs``. For parallel execution it
        must be picklable (a module-level function, not a lambda or closure).
    function_kwargs : dict, optional
        Additional keyword arguments passed to every call. The ``index``
        keyword is added (and overwrites any existing ``index`` key) for each
        snapshot. Default is ``None``.
    use_parallel : bool, optional
        If ``True``, run snapshots in parallel. Default is ``False``.
    n_workers : int, optional
        Number of worker processes for parallel mode. Default is 1.
    chunk_size : int, optional
        Number of snapshots processed per chunk. Default is 10.

    Returns
    -------
    values_matrix : numpy.ndarray
        Results from all snapshots, ordered by increasing snapshot index.
        Scalar results are returned as a 1D array; array results are returned
        as columns, one column per snapshot.
    timestamps : numpy.ndarray or amuse.units.quantity.Quantity
        Timestamps returned by the analysis function, aligned with the sorted
        snapshot indices. AMUSE units are preserved when the returned
        timestamps are quantities.

    Notes
    -----
    Negative indices are normalized before sorting. The input indices are
    sorted in ascending order before processing, so both sequential and
    parallel results are returned in snapshot-index order. Parallel chunks
    are combined with ``Pool.map``, which preserves order within each chunk.
    """
    if function_kwargs is None:
        function_kwargs = {}
    else:
        function_kwargs = dict(function_kwargs)

    snapshot_indices = _normalize_snapshot_indices(
        snapshot_reader, snapshot_indices
    )

    snapshot_indices = np.sort(snapshot_indices)

    if len(snapshot_indices) == 0:
        return np.array([]), np.array([])

    results = []

    if use_parallel:
        assert n_workers > 1, "n_workers must be > 1 when use_parallel is True"
        n_workers = max(1, min(n_workers, cpu_count() - 1))

        chunks = [
            snapshot_indices[i:i + chunk_size]
            for i in range(0, len(snapshot_indices), chunk_size)
        ]

        print('Using parallel version with sequential output...')
        print(f'Number of cores: {n_workers}')
        print(f'Chunk size: {chunk_size}')
        print(f'Total chunks: {len(chunks)}')

        for chunk_num, chunk in enumerate(chunks):
            print(
                f'Processing chunk {chunk_num + 1}/{len(chunks)} '
                f'(snapshots {chunk[0]}-{chunk[-1]})...'
            )

            args_list = [
                (int(snapshot_index), analysis_function, function_kwargs)
                for snapshot_index in chunk
            ]

            with Pool(processes=n_workers) as pool:
                chunk_results = pool.map(_apply_analysis_at_index, args_list)

            results.extend(chunk_results)

    else:
        print('Using sequential version...')
        for snapshot_index in snapshot_indices:
            result = _apply_analysis_at_index((
                int(snapshot_index),
                analysis_function,
                function_kwargs
            ))
            results.append(result)

    values_list = [result[0] for result in results]
    timestamps_list = [result[1] for result in results]

    if np.ndim(values_list[0]) == 0:
        values_matrix = np.array(values_list)
    else:
        values_matrix = np.column_stack(values_list)

    if hasattr(timestamps_list[0], 'unit'):
        time_unit = timestamps_list[0].unit
        timestamps = np.array([
            timestamp.value_in(time_unit) for timestamp in timestamps_list
        ]) | time_unit
    else:
        timestamps = np.array(timestamps_list)

    return values_matrix, timestamps
