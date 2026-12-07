"""Generate a .bdr boundary or change the sizes in an existing .bdr."""

import argparse
import json
import math
import re
import sys
import tomllib
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path
from uuid import uuid4

BOUNDARY_FILE = Path(__file__).resolve().parents[1] / "run/input_files/hole.bdr"
OUTER_SIZE = 0.05
HOLE_SIZE = 0.01


@dataclass(frozen=True)
class Edge:
    condition: int = 2
    value_x: float = 0.0
    value_y: float = 0.0
    size: float = 0.0

    def __post_init__(self):
        if type(self.condition) is not int or not -1 <= self.condition <= 4:
            raise ValueError("boundary condition must be an integer from -1 to 4")
        if not all(map(math.isfinite, (self.value_x, self.value_y, self.size))) or self.size < 0:
            raise ValueError("boundary values must be finite and the size nonnegative")
        if self.condition in (0, 3, 4) and (self.value_x or self.value_y):
            raise ValueError("nonzero values require a displacement or traction condition")


@dataclass
class Contour:
    points: list[tuple[float, float]]
    edges: list[Edge]


def rigid_motion_restraints(points):
    left = min(range(len(points)), key=points.__getitem__)
    right = max(range(len(points)), key=lambda i: (points[i][0], -points[i][1]))
    if points[left][0] == points[right][0]:
        raise ValueError("point restraints require vertices with distinct x coordinates")
    return {left: 0, right: 4}


def circle(center, radius, segments, start=0.0):
    if not radius > 0 or type(segments) is not int or segments < 3:
        raise ValueError("a circle needs a positive radius and at least three segments")
    x, y = center
    angles = (start + math.tau * i / segments for i in range(segments))
    return [(x + radius * math.cos(a), y + radius * math.sin(a)) for a in angles]


def rectangle_corners(lower_left, upper_right):
    x0, y0 = lower_left
    x1, y1 = upper_right
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def rectangle_contours(args):
    w, h, size = args.width, args.height, args.size
    if not (w > 0 and h > 0):
        raise ValueError("rectangle width and height must be positive")
    load = Edge(2, *args.traction, size=size)
    outer = Contour(rectangle_corners((0.0, 0.0), (w, h)),
                    [Edge(0, size=size), load, load, Edge(3, size=size)])
    if args.shape == "rectangle":
        return [outer]
    x, y = args.hole_center or (w / 2, h / 2)
    radius, count = args.radius, args.hole_segments
    if not 0 < radius < min(x, y, w - x, h - y):
        raise ValueError("the circular hole must be strictly inside the rectangle")
    points = circle((x, y), radius, count)
    size = args.hole_size if args.hole_size is not None else 2 * radius * math.sin(math.pi / count)
    return [outer, Contour(points, [Edge(size=size)] * count)]


def kirsch_boundary(output, outer_size, hole_size):
    from compare_profile import HOLE_CENTER, HOLE_RADIUS, LOWER_LEFT, PARAMS, kirsch_stress

    check_sizes(outer_size, hole_size)
    with PARAMS.open("rb") as source:
        tension = tomllib.load(source)["fem"]["kirsch_tension"]
    if not math.isfinite(tension):
        raise ValueError("kirsch_tension must be finite")
    half_width, half_height = (c - a for a, c in zip(LOWER_LEFT, HOLE_CENTER))
    if not 0 < HOLE_RADIUS < min(half_width, half_height):
        raise ValueError("the circular hole must be strictly inside the rectangle")
    upper_right = (HOLE_CENTER[0] + half_width, HOLE_CENTER[1] + half_height)
    corners = rectangle_corners(LOWER_LEFT, upper_right)
    points = []
    for (ax, ay), (bx, by) in pairwise([*corners, corners[0]]):
        count = math.ceil(math.hypot(bx - ax, by - ay) / (outer_size or OUTER_SIZE))
        points.extend((ax + (bx - ax) * i / count, ay + (by - ay) * i / count) for i in range(count))

    offset = math.sqrt(3 / 5) / 2
    gauss = ((0.5 - offset, 5 / 18), (0.5, 4 / 9), (0.5 + offset, 5 / 18))
    edges = []
    for (ax, ay), (bx, by) in pairwise([*points, points[0]]):
        dx, dy = bx - ax, by - ay
        length = math.hypot(dx, dy)
        nx, ny = dy / length, -dx / length
        fx = fy = 0.0
        for t, w in gauss:
            xx, yy, xy = kirsch_stress(ax + t * dx, ay + t * dy, tension)
            fx += w * (xx * nx + xy * ny)
            fy += w * (xy * nx + yy * ny)
        edges.append(Edge(value_x=fx, value_y=fy, size=outer_size))
    count = max(3, math.ceil(math.tau * HOLE_RADIUS / (hole_size or HOLE_SIZE)))
    hole = Contour(circle(HOLE_CENTER, HOLE_RADIUS, count), [Edge(size=hole_size)] * count)
    write_boundary(output, [Contour(points, edges), hole], legacy=True,
                   point_restraints=rigid_motion_restraints(points))


def from_json(path):
    spec = json.loads(path.read_text(encoding="utf-8-sig"))
    contours = []
    for item in spec["contours"]:
        if ("points" in item) == ("circle" in item):
            raise ValueError("each contour must specify either points or a circle")
        if "points" in item:
            points = list(map(tuple, item["points"]))
        else:
            shape = item["circle"]
            points = circle(shape["center"], shape["radius"], shape["segments"])
        if "conditions" in item:
            if "edges" in item:
                raise ValueError("specify either conditions or edges")
            edges = [Edge(code, fx, fy, size) for code, size, fx, fy in item["conditions"]]
        elif "edges" in item:
            edges = [Edge(*edge) for edge in item["edges"]]
        else:
            size = item.get("size", spec.get("size", 0.0))
            code, fx, fy = item.get("condition", [2, 0.0, 0.0])
            edges = [Edge(code, fx, fy, size)] * len(points)
        contours.append(Contour(points, edges))
    return contours


def check_sizes(*sizes):
    if any(size is not None and (not math.isfinite(size) or size < 0) for size in sizes):
        raise ValueError("sizes must be finite and nonnegative")


def save_boundary(path, lines):
    if path.suffix.lower() != ".bdr":
        raise ValueError("expected a .bdr output file")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.{uuid4().hex}.bdr")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as out:
            out.writelines(lines)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_boundary(path, contours, *, legacy=False, point_restraints=None):
    vertices, edges = [], []
    for contour in contours:
        start, count = len(vertices), len(contour.points)
        if count < 3 or count != len(contour.edges):
            raise ValueError("expected at least three points and one condition per point")
        vertices.extend(contour.points)
        edges.extend((start + i, start + (i + 1) % count, edge) for i, edge in enumerate(contour.edges))
    if not vertices or len(set(vertices)) != len(vertices) or not all(
            math.isfinite(v) for point in vertices for v in point):
        raise ValueError("expected distinct finite boundary vertices")

    restraints = point_restraints or {}
    if restraints and (not legacy or any(type(a) is not int or not 0 <= a < len(vertices)
                       or type(code) is not int or code not in (0, 3, 4) for a, code in restraints.items())):
        raise ValueError("point restraints require edge format and valid vertex indices and codes")

    lines = [f"{len(vertices)}\n", "# x y z\n"]
    lines.extend(f"{x:.17g} {y:.17g} 0\n" for x, y in vertices)
    if legacy:
        lines.append("# a b bdr_cond value_x value_y size\n")
        lines.extend(f"{a} {b} {e.condition} {e.value_x:.17g} {e.value_y:.17g} {e.size:.17g}\n"
                     for a, b, e in edges)
        if restraints:
            lines.append("# fix vertex condition\n")
            lines.extend(f"fix {a} {code}\n" for a, code in restraints.items())
    else:
        lines.append("# edges\n")
        lines.extend(f"{a} {b}\n" for a, b, _ in edges)
        lines.append("# a bdr_cond size value_x value_y\n")
        lines.extend(f"{a} {e.condition} {e.size:.17g} {e.value_x:.17g} {e.value_y:.17g}\n" for a, _, e in edges)
    save_boundary(path, lines)


def read_boundary(path):
    """Read .bdr for resizing, keeping the positions of size fields in the source text."""
    if path.suffix.lower() != ".bdr":
        raise ValueError("expected a .bdr input file")
    with path.open(encoding="utf-8", newline="") as source:
        lines = source.readlines()
    rows = []
    for i, line in enumerate(lines):
        data = line.partition("#")[0]
        matches = list(re.finditer(r"[^;\s]+" if ";" in data else r"[^,\s]+", data))
        fields = [m[0].lstrip("\ufeff").replace(",", ".") for m in matches]
        if any(fields):
            rows.append((i, fields, matches))

    if not rows or len(rows[0][1]) != 1:
        raise ValueError("expected a vertex count")
    count = int(rows[0][1][0])
    if count < 3 or len(rows) <= count + 1:
        raise ValueError("expected vertex coordinates and boundary edges")
    xyz = [tuple(map(float, fields)) for _, fields, _ in rows[1:count + 1]]
    if any(len(point) != 3 or not all(map(math.isfinite, point)) for point in xyz):
        raise ValueError("expected finite x y z coordinates")

    rows = rows[count + 1:]
    legacy = len(rows[0][1]) != 2
    if not legacy and len(rows) != 2 * count:
        raise ValueError("expected an edge and a condition for every vertex")
    links = [[] for _ in xyz]
    pairs = [fields[:2] for _, fields, _ in rows if fields[0] != "fix"] if legacy else [
        fields for _, fields, _ in rows[:count]]
    for start, end in pairs:
        a, b = int(start), int(end)
        if not (0 <= a < count and 0 <= b < count and a != b):
            raise ValueError(f"invalid boundary edge {a} {b}")
        links[a].append(b)
        if not legacy:
            links[b].append(a)

    degree = 1 if legacy else 2
    if any(len(ends) != degree or len(set(ends)) != degree for ends in links):
        raise ValueError("expected closed boundary contours")
    if legacy and len({ends[0] for ends in links}) != count:
        raise ValueError("expected one incoming edge at every vertex")

    edges, restraints = {}, {}
    size_column = 5 if legacy else 2
    for line, fields, matches in (rows if legacy else rows[count:]):
        if legacy and fields[0] == "fix":
            a, code = map(int, fields[1:])
            if not 0 <= a < count or a in restraints or code not in (0, 3, 4):
                raise ValueError("invalid or duplicate point restraint")
            restraints[a] = code
            continue
        a = int(fields[0])
        if len(fields) != (6 if legacy else 5) or not 0 <= a < count or a in edges:
            raise ValueError("invalid or duplicate boundary condition row")
        edge = Edge(int(fields[2 if legacy else 1]), float(fields[3]), float(fields[4]), float(fields[size_column]))
        edges[a] = edge, line, matches[size_column].span()
    if len(edges) != count:
        raise ValueError("expected a condition at every vertex")

    loops, seen = [], set()
    for start in range(count):
        loop, previous, a = [], -1, start
        while a not in seen:
            seen.add(a)
            loop.append(a)
            ends = links[a]
            previous, a = a, ends[-1] if ends[0] == previous else ends[0]
        if loop:
            if len(loop) < 3:
                raise ValueError("a contour needs at least three vertices")
            loops.append(loop)

    return lines, xyz, loops, edges, restraints, legacy


def twice_area(xyz, loop):
    x0, y0, _ = xyz[loop[0]]
    points = [(xyz[a][0] - x0, xyz[a][1] - y0) for a in loop]
    return abs(sum(x * ny - y * nx for (x, y), (nx, ny) in pairwise([*points, points[0]])))


def fit_circle(points):
    x0, y0 = points[0]
    offsets = [(x - x0, y - y0) for x, y in points[1:]]
    bx, by = max(offsets, key=lambda p: math.hypot(*p))
    cx, cy = max(offsets, key=lambda p: abs(bx * p[1] - by * p[0]))
    det = 2 * (bx * cy - by * cx)
    b2, c2 = bx**2 + by**2, cx**2 + cy**2
    if abs(det) <= 1e-12 * b2:
        return None
    dx, dy = (b2 * cy - c2 * by) / det, (bx * c2 - cx * b2) / det
    center, radius = (x0 + dx, y0 + dy), math.hypot(dx, dy)
    if all(abs(math.dist(p, center) - radius) <= 1e-7 * radius for p in points):
        return center, radius
    return None


def resize_boundary(source, output, outer_size, hole_size, *, resample_holes=False):
    check_sizes(outer_size, hole_size)
    lines, xyz, loops, edges, restraints, legacy = read_boundary(source)
    outer = max(loops, key=lambda loop: twice_area(xyz, loop))
    loops = [outer, *(loop for loop in loops if loop is not outer)]
    resample = resample_holes and hole_size and all(z == 0 for _, _, z in xyz)
    contours, changed = [], False
    for loop in loops:
        size = outer_size if loop is outer else hole_size
        points = [xyz[a][:2] for a in loop]
        conditions = []
        for a in loop:
            edge, line, (start, end) = edges[a]
            if size is not None:
                lines[line] = lines[line][:start] + str(size) + lines[line][end:]
                edge = replace(edge, size=size)
            conditions.append(edge)
        if resample and loop is not outer and not restraints.keys() & set(loop) and len(set(conditions)) == 1:
            fitted = fit_circle(points)
            if fitted:
                center, radius = fitted
                count = max(3, math.ceil(math.tau * radius / hole_size))
                if count != len(points):
                    print(f"Circular hole: {len(points)} -> {count} boundary vertices")
                    angle = math.atan2(points[0][1] - center[1], points[0][0] - center[0])
                    points, conditions = circle(center, radius, count, angle), [conditions[0]] * count
                    changed = True
        contours.append(Contour(points, conditions))

    if changed:
        by_point = {xyz[a][:2]: code for a, code in restraints.items()}
        vertices = (point for contour in contours for point in contour.points)
        restraints = {a: by_point[p] for a, p in enumerate(vertices) if p in by_point}
        write_boundary(output, contours, legacy=legacy, point_restraints=restraints)
    else:
        save_boundary(output, lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", type=Path)
    modes = parser.add_subparsers(dest="shape", required=True)
    kirsch = modes.add_parser("kirsch", aliases=["kirsh"])
    resize = modes.add_parser("resize")
    for command in (kirsch, resize):
        command.add_argument("--size", type=float)
        command.add_argument("--hole-size", type=float)
    kirsch.set_defaults(size=OUTER_SIZE, hole_size=HOLE_SIZE)
    resize.add_argument("--input", type=Path, default=BOUNDARY_FILE)
    resize.add_argument("--circle-holes", action="store_true")
    rect = modes.add_parser("rectangle")
    plate = modes.add_parser("plate-hole")
    for command in (rect, plate):
        command.add_argument("--width", type=float, required=True)
        command.add_argument("--height", type=float, required=True)
        command.add_argument("--size", type=float, default=0.0)
        command.add_argument("--traction", type=float, nargs=2, default=(0.0, 0.0))
    plate.add_argument("--radius", type=float, required=True)
    plate.add_argument("--hole-center", type=float, nargs=2)
    plate.add_argument("--hole-segments", type=int, default=48)
    plate.add_argument("--hole-size", type=float)
    modes.add_parser("json").add_argument("specification", type=Path)
    args = parser.parse_args(sys.argv[1:] or ["kirsch"])

    try:
        if args.shape in ("kirsch", "kirsh"):
            output = args.output or BOUNDARY_FILE
            kirsch_boundary(output, args.size, args.hole_size)
        elif args.shape == "resize":
            sizes = (args.size, args.hole_size)
            if sizes == (None, None):
                sizes = (OUTER_SIZE, HOLE_SIZE)
            output = args.output or args.input
            resize_boundary(args.input, output, *sizes,
                            resample_holes=args.circle_holes or args.input.resolve() == BOUNDARY_FILE.resolve())
        else:
            if args.output is None:
                parser.error("generating a new boundary requires --output")
            output = args.output
            contours = from_json(args.specification) if args.shape == "json" else rectangle_contours(args)
            write_boundary(output, contours)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
