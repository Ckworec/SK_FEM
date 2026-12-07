"""Write the approved dragon plate as a Versh .bdr boundary."""

import argparse
from dataclasses import replace
import math
from pathlib import Path

from generate_boundary import Edge, from_json, rigid_motion_restraints, write_boundary


OUTER_SIZE = 0.05    # Target element size on the outer rectangle.
HOLE_SIZE = 0.0125   # Target element size on all cutouts.
TENSION = 1.0e7      # Magnitude of the opposing tensile tractions, in Pa.

GEOMETRY = Path(__file__).with_name("dragon_plate_geometry.json")
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "run" / "input_files" / "dragon.bdr"


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Edit OUTER_SIZE and HOLE_SIZE at the top of the script to set target element sizes.",
    )
    parser.add_argument("-o", "--output", type=Path, default=DEFAULT_OUTPUT,
                        help="output file (default: run/input_files/dragon.bdr)")
    args = parser.parse_args()

    for name, size in (("OUTER_SIZE", OUTER_SIZE), ("HOLE_SIZE", HOLE_SIZE)):
        if not math.isfinite(size) or size <= 0:
            parser.error(f"{name} must be a finite positive number")

    try:
        outer, *cutouts = from_json(GEOMETRY)
        # The rectangle runs counterclockwise from its lower-left corner.
        outer.edges = [
            Edge(size=OUTER_SIZE),
            Edge(value_x=TENSION, size=OUTER_SIZE),
            Edge(size=OUTER_SIZE),
            Edge(value_x=-TENSION, size=OUTER_SIZE),
        ]
        for contour in cutouts:
            contour.edges = [replace(edge, size=HOLE_SIZE) for edge in contour.edges]
        write_boundary(args.output, [outer, *cutouts], legacy=True,
                       point_restraints=rigid_motion_restraints(outer.points))
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(f"Saved {args.output}: {len(cutouts)} cutouts")


if __name__ == "__main__":
    main()
