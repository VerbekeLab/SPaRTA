import numpy as np
import pandas as pd
import networkx as nx

from .utils.dates import tile_bounds
from .utils.AMLWorld import load_transactions_amlworld
from .utils.AMLSim import load_transactions_amlsim
from .utils.Tide import load_transactions_tide


def load_transactions(dataset, type_dataset=None):
    if dataset == 'AMLWorld':
        if type_dataset is None:
            return load_transactions_amlworld()
        return load_transactions_amlworld(type_dataset=type_dataset)
    if dataset == 'AMLSim':
        return load_transactions_amlsim()
    if dataset == 'Tide':
        if type_dataset is None:
            return load_transactions_tide()
        return load_transactions_tide(type_dataset=type_dataset)
    raise ValueError(f"Unknown dataset: {dataset}")


def define_ML_labels(transactions):
    transactions_from = transactions[['from_account', 'is_laundering']]
    transactions_to = transactions[['to_account', 'is_laundering']].rename(
        columns={'to_account': 'from_account'}
    )
    transactions_labels = pd.concat([transactions_from, transactions_to], axis=0)

    # observed=True so a time-windowed slice of categorical account IDs (Tide
    # Parquet) labels only the accounts actually present, not every category;
    # a no-op for object-dtype loaders.
    accounts_labelled = transactions_labels.groupby('from_account', observed=True).mean()
    # A node is positive if ANY of its in/out edges are laundering (fraction > 0), not a
    # >10% share. This '> 0' rule is intentional and authoritative (the ONE place it lives;
    # see CLAUDE.md "Node labels"); don't "fix" it to > 0.1 without a paper-level reason.
    # Callers pass the anchor's TILE slice (tile_labels), so 'any' means any laundering
    # transaction inside the anchor's own step interval.
    accounts_labelled['is_laundering'] = (accounts_labelled['is_laundering'] > 0) * 1
    accounts_labelled.index.name = 'Account'
    return accounts_labelled


def load_network(transactions, echo=False):
    edges = transactions.copy()
    edges['weight'] = edges['decay'] if echo else 1
    return nx.from_pandas_edgelist(
        edges, 'from_account', 'to_account',
        edge_attr=['weight', 'amount_trans', 'num_trans'],
        create_using=nx.DiGraph,
    )


def _feature_start(start_date, end_date, echo, days_echo):
    # The echo window ignores the grid's width: it is the last `days_echo` days before `end`.
    return end_date - pd.Timedelta(days=days_echo) if echo else start_date


def window_graph(transactions, start_date, end_date, echo=False, days_echo=3):
    """Feature graph of one snapshot: the transactions of the echo / width window
    ``[start, end)`` aggregated per (from, to) edge (``amount_trans``, ``num_trans``; plus the
    exponential time-decay ``weight`` when ``echo``). No labels, no tile — the rows and labels
    of a snapshot come from :func:`tile_labels`."""
    start_date = _feature_start(start_date, end_date, echo, days_echo)
    transactions_time_filtered = transactions[
        (transactions['timestamp'] >= start_date) &
        (transactions['timestamp'] < end_date)
    ]

    if echo:
        transactions_time_filtered = transactions_time_filtered.copy()
        # Vectorized exponential time decay: truncate the lag to whole seconds
        # (matching the old `.astype('timedelta64[s]').astype(int)`) then apply the decay.
        gamma = -np.log(0.01) / days_echo
        delta_days = ((end_date - transactions_time_filtered['timestamp']) // pd.Timedelta(seconds=1)) / (3600 * 24)
        transactions_time_filtered['decay'] = np.exp(-gamma * delta_days)
        transactions_time_filtered_agg = transactions_time_filtered.groupby(['from_account', 'to_account'], observed=True).agg({
            'decay': 'max',
            'amount': ['sum', 'count']
            }).reset_index()

        transactions_time_filtered_agg.columns = ['from_account', 'to_account', 'decay', 'amount_trans', 'num_trans']
        return load_network(transactions_time_filtered_agg, echo=True)

    transactions_time_filtered_agg = transactions_time_filtered.groupby(['from_account', 'to_account'], observed=True).agg({
        'amount': ['sum', 'count']
        }).reset_index()

    transactions_time_filtered_agg.columns = ['from_account', 'to_account', 'amount_trans', 'num_trans']
    return load_network(transactions_time_filtered_agg)


def tile_labels(transactions, end_date, time_step, time_type):
    """Labels of the snapshot ending at ``end_date``: :func:`define_ML_labels` on the anchor's
    TILE ``[end - step, end)``. The index (``Account``) is exactly the accounts with >= 1
    transaction in the tile — the snapshot's row set — and ``is_laundering`` is 1 iff the account
    sent or received a laundering transaction in the tile. Echo decay never touches labels."""
    tile_start, tile_end = tile_bounds(end_date, time_step, time_type)
    tile = transactions[
        (transactions['timestamp'] >= tile_start) &
        (transactions['timestamp'] < tile_end)
    ]
    return define_ML_labels(tile)


def check_window_contains_tile(start_date, end_date, time_step, time_type, echo=False, days_echo=3):
    """Raise ValueError unless the feature window contains the tile (``time_width >= time_step``
    in the same unit; ``days_echo`` days >= the step under echo). Only then is every tile account
    a node of the feature graph, i.e. a row of the feature table."""
    tile_start, _ = tile_bounds(end_date, time_step, time_type)
    if _feature_start(start_date, end_date, echo, days_echo) > tile_start:
        raise ValueError(
            f"The feature window must contain the anchor's tile [end - {time_step} {time_type}, end): "
            + (f"days_echo={days_echo} days is shorter than the step."
               if echo else
               f"time_width is shorter than time_step={time_step} {time_type}.")
            + " Widen the window (time_width / days_echo) or shrink time_step."
        )


def _window_network(transactions, start_date, end_date, time_step, time_type, echo=False, days_echo=3):
    """Build one snapshot (G, labels) from an already-loaded transactions frame: the feature
    graph on the echo / width window, the labels (and row set) on the anchor's tile."""
    check_window_contains_tile(start_date, end_date, time_step, time_type, echo=echo, days_echo=days_echo)
    G = window_graph(transactions, start_date, end_date, echo=echo, days_echo=days_echo)
    labels = tile_labels(transactions, end_date, time_step, time_type)
    # The window contains the tile and the loaders drop self-loops, so every tile account is
    # a node of G. A violation would mean silently mislabelled / missing feature rows.
    missing = [account for account in labels.index if account not in G]
    if missing:
        raise ValueError(f"{len(missing)} tile accounts are not nodes of the feature graph "
                         f"(first: {missing[0]!r}); the labels would not align with the features.")
    return G, labels


def construct_network_time_iter(start_dates, end_dates, time_step, time_type,
                                dataset='AMLWorld', type_dataset=None,
                                echo=False, days_echo=3, transactions=None):
    """
    Lazily yield one (G, labels) snapshot per time window.

    ``G`` is the feature graph on the echo / width window; ``labels`` come from the anchor's
    own step interval (``time_step`` ``time_type``, see :func:`tile_labels`).

    Loads the transactions ONCE up front (or reuses a caller-provided frame via
    ``transactions``) instead of re-reading the raw files for every window, and keeps
    only the current snapshot's graph alive — an eager list of all snapshots holds
    every DiGraph simultaneously, which OOMs long dynamic runs (~370 snapshots for Tide
    at daily step=1).
    """
    if transactions is None:
        transactions = load_transactions(dataset, type_dataset=type_dataset)
    for start_date, end_date in zip(start_dates, end_dates):
        # Yield without binding to a local name so the generator holds no reference
        # to the previous snapshot's graph while the caller processes it.
        yield _window_network(transactions, start_date, end_date, time_step, time_type,
                              echo=echo, days_echo=days_echo)
