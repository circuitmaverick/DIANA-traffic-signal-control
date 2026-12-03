"""
Topology tables for an n x n netgenerate grid.

The controllers were written against the paper's 3x3 network and keep its
node and edge tables as module constants. install(n) rebuilds those tables
for an n x n grid with the same naming (columns A, B, C, ... ; rows
0 .. n-1) and the same direction convention, and writes them into the
controller modules. For n = 3 it produces exactly the original tables,
which test() checks.
"""
import string


def nodes(n):
    return [f"{c}{r}" for c in string.ascii_uppercase[:n] for r in range(n)]


def adjacency(n):
    cols = string.ascii_uppercase[:n]
    adj = {}
    for ci, c in enumerate(cols):
        for r in range(n):
            nb = []
            if ci > 0:
                nb.append(f"{cols[ci - 1]}{r}")
            if r > 0:
                nb.append(f"{c}{r - 1}")
            if r < n - 1:
                nb.append(f"{c}{r + 1}")
            if ci < n - 1:
                nb.append(f"{cols[ci + 1]}{r}")
            adj[f"{c}{r}"] = sorted(nb)
    return adj


def edge_direction_map(n):
    """Same convention as the 3x3 table: row index up = "S", column up = "E"."""
    cols = string.ascii_uppercase[:n]
    m = {}
    for ci, c in enumerate(cols):
        for r in range(n):
            if r < n - 1:
                m[(f"{c}{r}", f"{c}{r + 1}")] = "S"
                m[(f"{c}{r + 1}", f"{c}{r}")] = "N"
            if ci < n - 1:
                m[(f"{c}{r}", f"{cols[ci + 1]}{r}")] = "E"
                m[(f"{cols[ci + 1]}{r}", f"{c}{r}")] = "W"
    return m


def corners(n):
    last = string.ascii_uppercase[n - 1]
    return {"A0", f"A{n - 1}", f"{last}0", f"{last}{n - 1}"}


def tls_nodes(n):
    """netgenerate --tls.guess signalises every junction except the corners."""
    return set(nodes(n)) - corners(n)


def install(n, *modules):
    """Point each controller module's topology tables at an n x n grid."""
    tables = {
        "TLS_NODES": tls_nodes(n),
        "PRIORITY_NODES": corners(n),
        "EDGE_DIRECTION_MAP": edge_direction_map(n),
        "ALL_NODES": nodes(n),
        "ADJACENCY": adjacency(n),
        "GRID_COLS": list(string.ascii_uppercase[:n]),
        "GRID_ROWS": n,
    }
    for mod in modules:
        for k, v in tables.items():
            if hasattr(mod, k):
                cur = getattr(mod, k)
                setattr(mod, k, type(cur)(v) if isinstance(cur, (set, list)) else v)
    return tables


def test():
    import os, sys
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    import diana_controller as dc
    assert dc.TLS_NODES == tls_nodes(3)
    assert dc.PRIORITY_NODES == corners(3)
    assert dc.EDGE_DIRECTION_MAP == edge_direction_map(3)
    assert dc.GRID_COLS == list("ABC") and dc.GRID_ROWS == 3
    try:
        import baseline_dgmarl as bd
        assert bd.TLS_NODES == tls_nodes(3)
        assert bd.ALL_NODES == nodes(3)
        assert {k: sorted(v) for k, v in bd.ADJACENCY.items()} == adjacency(3)
        assert bd.EDGE_DIRECTION_MAP == edge_direction_map(3)
    except ImportError:
        pass
    print("3x3 tables match the originals")


if __name__ == "__main__":
    test()
