import numpy as np

from findit_core.exploration import GridInfo, fill_speckles, find_frontiers, select_frontier

INFO = GridInfo(resolution=0.05, origin_x=0.0, origin_y=0.0)


def make_grid():
    # 100x100 grid (5 m x 5 m): left half known free, right half unknown,
    # with a wall segment along the top of the boundary.
    g = np.full((100, 100), -1, dtype=np.int8)
    g[:, :50] = 0
    g[0:20, 45:50] = 100
    return g


def test_finds_boundary_frontier():
    fr = find_frontiers(make_grid(), INFO, min_size=5, clearance_m=0.1)
    assert len(fr) == 1
    f = fr[0]
    # frontier is the free column next to unknown (col 49), x ~ 2.475 m
    assert abs(f.goal[0] - 2.475) < 0.06
    # cells near the wall are removed by the clearance filter
    assert f.cells[:, 0].min() > 20


def test_no_frontier_when_fully_known():
    g = np.zeros((50, 50), dtype=np.int8)
    assert find_frontiers(g, INFO) == []


def test_small_clusters_ignored():
    g = np.zeros((50, 50), dtype=np.int8)
    g[25, 25] = -1                      # a single unknown cell
    assert find_frontiers(g, INFO, min_size=10) == []


def test_selection_prefers_big_and_close_and_respects_blacklist():
    g = np.zeros((100, 100), dtype=np.int8)
    g[:, 90:] = -1                      # big frontier on the right (x ~ 4.5 m)
    g[10:13, 0:3] = -1                  # small frontier near the origin
    fr = find_frontiers(g, INFO, min_size=3, clearance_m=0.0)
    assert len(fr) == 2
    best = select_frontier(fr, robot_xy=(2.0, 2.5))
    assert best.size == max(f.size for f in fr)
    other = select_frontier(fr, robot_xy=(2.0, 2.5), blacklist=[best.goal])
    assert other is not None and other is not best


def test_lidar_ring_gaps_are_not_frontiers():
    # explored free area with a regular pattern of single unknown cells
    # (like the gaps between 3D LiDAR rings), surrounded by walls
    g = np.zeros((80, 80), dtype=np.int8)
    g[::4, :] = -1                       # every 4th row unknown (ring gaps)
    g[0, :] = g[-1, :] = 100
    g[:, 0] = g[:, -1] = 100
    assert find_frontiers(g, INFO, min_size=5, clearance_m=0.0, despeckle=False) != []  # raw: fake frontiers
    assert find_frontiers(g, INFO, min_size=5, clearance_m=0.0, despeckle=True) == []   # filtered: none
    filled = fill_speckles(g)
    assert np.count_nonzero(filled[1:-1, 1:-1] == -1) == 0                     # gaps filled


def test_real_unknown_region_survives_despeckle():
    g = np.zeros((100, 100), dtype=np.int8)
    g[:, 60:] = -1                       # large genuinely unexplored region
    fr = find_frontiers(g, INFO, min_size=5, clearance_m=0.0)
    assert len(fr) == 1 and fr[0].size >= 90
