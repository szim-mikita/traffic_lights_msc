"""Demote conflicting priority greens ('G') to yielding greens ('g').

Two movements that cross or merge must not both have priority green: SUMO lets
both drive without yielding. For every catalogue phase, each pair of 'G'
movements that are foes at the junction is resolved with the junction's own
right-of-way (``response``) matrix: the movement that must yield gets 'g'.

Usage:
    python tools/fix_conflicting_greens.py NET.xml CATALOGUE.json [--check]
"""

import argparse
import json
import sys
from pathlib import Path

import sumolib


def tls_connections(net, tls_id):
    node = net.getNode(tls_id)
    connections = {}
    for edge in node.getIncoming():
        for lane in edge.getLanes():
            for connection in lane.getOutgoing():
                if connection.getTLLinkIndex() >= 0:
                    connections[connection.getTLLinkIndex()] = connection
    return node, connections


def must_yield(node, yielding, priority):
    """True when junction link ``yielding`` has to give way to ``priority``."""
    response = node._prohibits[yielding]
    return response[len(response) - priority - 1] == "1"


def fix_state(state, node, connections):
    """Return (fixed state, unresolved foe pairs)."""
    signals = list(state)
    unresolved = []
    changed = True
    while changed:
        changed = False
        green = [i for i, s in enumerate(signals) if s == "G" and i in connections]
        for a in green:
            for b in green:
                if a >= b or signals[a] != "G" or signals[b] != "G":
                    continue
                ja = connections[a].getJunctionIndex()
                jb = connections[b].getJunctionIndex()
                if not node.areFoes(ja, jb):
                    continue
                if must_yield(node, jb, ja):
                    signals[b] = "g"
                    changed = True
                elif must_yield(node, ja, jb):
                    signals[a] = "g"
                    changed = True
                else:
                    unresolved.append((a, b))
    return "".join(signals), sorted(set(unresolved))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("net_file", type=Path)
    parser.add_argument("catalogue", type=Path)
    parser.add_argument(
        "--check", action="store_true", help="Only report; exit 1 if a fix is needed."
    )
    args = parser.parse_args()

    net = sumolib.net.readNet(str(args.net_file), withInternal=True)
    catalogue = json.loads(args.catalogue.read_text(encoding="utf-8"))
    needs_fix = False
    for tls_id, light in catalogue.items():
        node, connections = tls_connections(net, tls_id)
        for phase in light["phases"]:
            fixed, unresolved = fix_state(phase["state"], node, connections)
            if fixed != phase["state"]:
                needs_fix = True
                print(f"{tls_id} phase {phase['index']} ({phase['type']}): "
                      f"{phase['state']} -> {fixed}")
                phase["state"] = fixed
            for a, b in unresolved:
                print(f"{tls_id} phase {phase['index']}: links {a} and {b} are foes "
                      "but neither yields; check manually")
    if args.check:
        sys.exit(1 if needs_fix else 0)
    if needs_fix:
        args.catalogue.write_text(
            json.dumps(catalogue, indent=4, ensure_ascii=False), encoding="utf-8"
        )
        print(f"Updated {args.catalogue}")
    else:
        print("No conflicting priority greens found.")


if __name__ == "__main__":
    main()
