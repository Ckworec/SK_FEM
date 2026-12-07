"""Refine a planar VTK mesh using meshio and scikit-fem."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import meshio
import numpy as np
from scipy.spatial import cKDTree
from skfem import MeshTri


RUN = Path(__file__).resolve().parents[1] / "run"
INPUT = RUN / "meshes" / "hole.vtk"
OUTPUT = RUN / "input_files" / "hole-refined.vtk"
CENTER = (2.0, 1.35)
RADIUS = 0.08
LEVELS = 1

NODAL_BC = {"node_fixed", "node_displacement", "node_force"}


def intersects_disk(points, cells, center, radius):
    corners = points[cells, :2] - center
    sides = np.roll(corners, -1, axis=1) - corners
    length2 = np.sum(sides**2, axis=2)
    if np.any(length2 == 0):
        raise ValueError("Mesh contains a zero-length element edge")
    signs = sides[..., 1] * corners[..., 0] - sides[..., 0] * corners[..., 1]
    inside = np.all(signs >= 0, axis=1) | np.all(signs <= 0, axis=1)
    along = np.clip(-np.sum(corners * sides, axis=2) / length2, 0, 1)
    nearest = corners + along[..., None] * sides
    return inside | np.any(np.sum(nearest**2, axis=2) <= radius**2, axis=1)


def refined_triangles(points, triangles, marked):
    original = MeshTri(np.ascontiguousarray(points[:, :2].T), np.ascontiguousarray(triangles.T))
    refined = original.refined(marked).oriented()
    children = refined.t.T
    facets = original.facets.T
    old_count = len(points)
    distances, nearest = cKDTree(points[facets, :2].mean(axis=1)).query(refined.p[:, old_count:].T)
    if np.any(distances > 1e-12 * np.max(np.abs(points))):
        raise ValueError("Refinement produced a point outside the original edge midpoints")
    endpoints = facets[nearest]

    # Each child has three original vertices as its ancestors, including the endpoints of its midpoints.
    ids = np.arange(old_count)
    sources = np.vstack((np.column_stack((ids, ids)), endpoints))
    original_ids = {tuple(sorted(cell)): i for i, cell in enumerate(triangles)}
    ancestors = sources[children].reshape(-1, 6)
    parents = np.fromiter((original_ids[tuple(sorted(set(row)))] for row in ancestors),
                          dtype=np.intp, count=len(children))
    return children, parents, endpoints


def edge_midpoints(edges, midpoints):
    return np.fromiter((midpoints.get(tuple(sorted(edge)), -1) for edge in edges),
                       dtype=np.intp, count=len(edges))


def retain_quads(quads, parents, midpoints, first_center):
    edges = np.stack((quads, np.roll(quads, -1, axis=1)), axis=-1)
    mids = edge_midpoints(edges.reshape(-1, 2), midpoints).reshape(-1, 4)
    split_count = np.count_nonzero(mids >= 0, axis=1)
    unchanged, fully_split = split_count == 0, split_count == 4
    partial = (split_count > 0) & ~fully_split
    centers = np.arange(first_center, first_center + np.count_nonzero(fully_split))
    center_ids = np.broadcast_to(centers[:, None], mids[fully_split].shape)
    children = np.stack((quads[fully_split], mids[fully_split], center_ids,
                         np.roll(mids[fully_split], 1, axis=1)), axis=-1).reshape(-1, 4)
    return (np.vstack((quads[unchanged], children)),
            np.r_[parents[unchanged], np.repeat(parents[fully_split], 4)],
            partial, quads[fully_split])


def split_lines(lines, parents, midpoints):
    mids = edge_midpoints(lines, midpoints)
    split = mids >= 0
    left = np.column_stack((lines[split, 0], mids[split]))
    right = np.column_stack((mids[split], lines[split, 1]))
    return np.vstack((lines[~split], left, right)), np.r_[parents[~split], parents[split], parents[split]]


def point_values(name, values, endpoints, centers, used):
    if name in NODAL_BC:
        added = np.zeros((len(endpoints) + len(centers), *values.shape[1:]), dtype=values.dtype)
        return np.concatenate((values, added))[used]
    if np.issubdtype(values.dtype, np.integer):
        return np.concatenate((values, values[endpoints[:, 0]], values[centers[:, 0]]))[used]
    return np.concatenate((values, values[endpoints].mean(axis=1), values[centers].mean(axis=1)))[used]


def refine(mesh, center, radius):
    points = mesh.points.astype(np.float64, copy=False)
    if (not len(points) or not np.isfinite(points).all()
            or np.max(np.abs(points[:, 2])) > 1e-12 * np.ptp(points, axis=0).max()):
        raise ValueError("Expected a nonempty finite mesh in the XY plane")
    cells = mesh.cells_dict
    unsupported = cells.keys() - {"triangle", "quad", "line", "vertex"}
    if unsupported:
        raise ValueError(f"Unsupported cell types: {sorted(unsupported)}")
    triangles = cells.get("triangle", np.empty((0, 3), dtype=int))
    quads = cells.get("quad", np.empty((0, 4), dtype=int))
    if not (len(triangles) or len(quads)):
        raise ValueError("Expected triangles or quadrilaterals")
    if len(quads):
        sides = points[np.roll(quads, -1, axis=1)] - points[quads]
        next_sides = np.roll(sides, -1, axis=1)
        turns = sides[..., 0] * next_sides[..., 1] - sides[..., 1] * next_sides[..., 0]
        if not np.all(np.all(turns > 0, axis=1) | np.all(turns < 0, axis=1)):
            raise ValueError("Refinement requires convex quadrilaterals")

    marked_quads = intersects_disk(points, quads, center, radius)
    marked = np.flatnonzero(np.r_[intersects_disk(points, triangles, center, radius), marked_quads, marked_quads])
    if not len(marked):
        return mesh
    # scikit-fem refines triangles. Use a diagonal in each input quad during that pass.
    surface = np.vstack((triangles, quads[:, (0, 1, 2)], quads[:, (0, 2, 3)]))
    children, parent_triangles, endpoints = refined_triangles(points, surface, marked)
    midpoints = {tuple(sorted(edge)): len(points) + i for i, edge in enumerate(endpoints)}

    offsets = np.r_[0, np.cumsum([len(block.data) for block in mesh.cells])]
    source_ids = {
        kind: np.concatenate([np.arange(start, end) for block, start, end in zip(mesh.cells, offsets, offsets[1:])
                              if block.type == kind])
        for kind in cells
    }
    tri_ids = source_ids.get("triangle", np.empty(0, dtype=int))
    quad_ids = source_ids.get("quad", np.empty(0, dtype=int))
    parent_ids = np.r_[tri_ids, quad_ids, quad_ids][parent_triangles]

    new_quads, quad_parents, partial, centers = retain_quads(quads, quad_ids, midpoints,
                                                            len(points) + len(endpoints))
    keep_triangles = np.ones(offsets[-1], dtype=bool)
    keep_triangles[quad_ids] = partial
    keep = keep_triangles[parent_ids]
    blocks = [("triangle", children[keep], parent_ids[keep]), ("quad", new_quads, quad_parents)]
    if "line" in cells:
        lines, line_parents = split_lines(cells["line"], source_ids["line"], midpoints)
        blocks.append(("line", lines, line_parents))
    if "vertex" in cells:
        blocks.append(("vertex", cells["vertex"], source_ids["vertex"]))
    blocks = [(kind, block, parents) for kind, block, parents in blocks if len(block)]

    new_points = np.vstack((points, points[endpoints].mean(axis=1), points[centers].mean(axis=1)))
    # Restored quads can leave unused midpoints on their temporary diagonals.
    used = np.zeros(len(new_points), dtype=bool)
    used[:len(points)] = True
    for _, block, _ in blocks:
        used[block] = True
    indices = np.cumsum(used) - 1
    cell_data = {}
    for name, arrays in mesh.cell_data.items():
        values = np.concatenate(arrays)
        cell_data[name] = [values[parents] for _, _, parents in blocks]
    return meshio.Mesh(
        new_points[used], [(kind, indices[block]) for kind, block, _ in blocks],
        point_data={name: point_values(name, values, endpoints, centers, used)
                    for name, values in mesh.point_data.items()},
        cell_data=cell_data, field_data=mesh.field_data,
    )


def main():
    center = np.asarray(CENTER)
    if center.shape != (2,) or not np.isfinite(center).all() or not np.isfinite(RADIUS) or RADIUS <= 0:
        raise ValueError("CENTER must contain two finite coordinates and RADIUS must be positive and finite")
    if LEVELS < 1:
        raise ValueError("LEVELS must be at least 1")
    if INPUT.resolve() == OUTPUT.resolve():
        raise ValueError("INPUT and OUTPUT must be different files")

    mesh = meshio.read(INPUT)
    before = sum(len(block.data) for block in mesh.cells if block.type in ("triangle", "quad"))
    for _ in range(LEVELS):
        refined = refine(mesh, center, RADIUS)
        if refined is mesh:
            break
        mesh = refined

    with NamedTemporaryFile(dir=OUTPUT.parent, suffix=".vtk", delete=False) as out:
        temporary = Path(out.name)
    try:
        meshio.vtk.write(temporary, mesh, fmt_version="4.2", binary=False)
        temporary.replace(OUTPUT)
    finally:
        temporary.unlink(missing_ok=True)
    after = sum(len(block.data) for block in mesh.cells if block.type in ("triangle", "quad"))
    print(f"{OUTPUT}: {len(mesh.points)} points, {before} -> {after} elements")


if __name__ == "__main__":
    main()
