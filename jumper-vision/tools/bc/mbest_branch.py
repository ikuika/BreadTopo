"""Local four-arm bending costs extracted from cached mBEST centerlines."""

from __future__ import annotations

import gzip
from itertools import combinations
import json

import numpy as np

from .geometry import segment_hits

SPACING = 5.0
ARM_SAMPLE = 22.0
JUNCTION_MERGE = 12.0
ENERGY_MARGIN = 0.5
SCORE_WEIGHT = 0.35
MAX_AHEAD = 22.0
MAX_LATERAL = 9.0
ALIGNMENT = 0.75
ALIGNMENT_MARGIN = 0.15
WIDE_GATE = {"max_ahead_px": 32.0, "max_lateral_px": 14.0,
             "alignment": 0.65, "alignment_margin": 0.10}
SETTINGS = {
    "spacing_px": SPACING, "arm_sample_px": ARM_SAMPLE, "junction_merge_px": JUNCTION_MERGE,
    "energy_margin": ENERGY_MARGIN, "weight": SCORE_WEIGHT, "max_ahead_px": MAX_AHEAD,
    "max_lateral_px": MAX_LATERAL, "alignment": ALIGNMENT, "alignment_margin": ALIGNMENT_MARGIN,
}
PAIRINGS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))


def _arclength(points):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]


def _at(points, arc, positions):
    return np.stack([np.interp(positions, arc, axis) for axis in points.T], axis=-1)


def _pair_arms(arms):
    # With outward unit vectors, the incoming tangent is the negated first arm.
    cosine = np.clip(-arms @ arms.T, -1, 1)
    curvature = 2 * np.sqrt((1 - cosine) / np.maximum(1e-6, 1 + cosine))
    energies = [sum(curvature[i, j] for i, j in pairs) for pairs in PAIRINGS]
    best, next_best = np.argsort(energies)[:2]
    if energies[next_best] - energies[best] < ENERGY_MARGIN:
        return None
    indices = np.empty(4, dtype=int)
    for i, j in PAIRINGS[best]:
        indices[i], indices[j] = j, i
    return arms[indices]


def build_junctions(paths):
    """Find isolated crossings of two recovered centerlines and score all arm pairings."""
    strands = []
    for path in paths:
        points = np.asarray(path, dtype=float).reshape(-1, 2)
        if len(points) < 2:
            continue
        arc = _arclength(points)
        if arc[-1] >= 2 * ARM_SAMPLE:
            sampled = np.r_[np.arange(0, arc[-1], SPACING), arc[-1]]
            strands.append((_at(points, arc, sampled), points, arc, sampled))
    hits = []
    for (first, ap, aa, a_grid), (second, bp, ba, b_grid) in combinations(strands, 2):
        crossings, a_segments, b_segments = segment_hits(first, second)
        for xy, ai, bi in zip(crossings, a_segments, b_segments):
            a_x = a_grid[ai] + np.linalg.norm(xy - first[ai])
            b_x = b_grid[bi] + np.linalg.norm(xy - second[bi])
            if not ARM_SAMPLE <= a_x <= aa[-1] - ARM_SAMPLE or not ARM_SAMPLE <= b_x <= ba[-1] - ARM_SAMPLE:
                continue
            arms = np.concatenate((_at(ap, aa, [a_x - ARM_SAMPLE, a_x + ARM_SAMPLE]),
                                   _at(bp, ba, [b_x - ARM_SAMPLE, b_x + ARM_SAMPLE]))) - xy
            norms = np.linalg.norm(arms, axis=1)
            if np.min(norms) < 0.6 * ARM_SAMPLE:
                continue
            hits.append((xy, arms / norms[:, None]))
    centers, incoming, outgoing = [], [], []
    for idx, (center, arms) in enumerate(hits):
        # Skip multiple nearby crossings and nearly coincident intersection arms.
        if any(idx != other and 2 < np.linalg.norm(center - xy) <= JUNCTION_MERGE
               for other, (xy, _) in enumerate(hits)):
            continue
        if any(np.linalg.norm(center - xy) <= 2 for xy in centers):
            continue
        if np.max((arms @ arms.T)[np.triu_indices(4, 1)]) > 0.94:
            continue
        paired = _pair_arms(arms)
        if paired is not None:
            centers.append(center)
            incoming.append(arms)
            outgoing.append(paired)
    return (np.asarray(centers).reshape(-1, 2), np.asarray(incoming).reshape(-1, 4, 2),
            np.asarray(outgoing).reshape(-1, 4, 2))


def load_junctions(path, arm, stems):
    expected = set(stems)
    junctions = {}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            stem = row["sample_id"]
            if row["arm"] == arm and stem in expected:
                if stem in junctions:
                    raise ValueError(f"Duplicate mBEST path record for {stem}")
                junctions[stem] = build_junctions(row["paths_xy"])
    missing = expected - junctions.keys()
    if missing:
        raise ValueError(f"Missing mBEST path records: {sorted(missing)}")
    return junctions


def branch_bonus(junctions, history, forwards, *, wide=False):
    """Boost only one candidate when the approach and predicted exit match uniquely."""
    gate = WIDE_GATE if wide else SETTINGS
    centers, incoming, outgoing = junctions
    position = history[-1]
    heading = position - history[-4]
    length = np.linalg.norm(heading)
    if not len(centers) or length < 1:
        return None
    heading /= length
    offset = centers - position
    ahead = offset @ heading
    lateral = np.linalg.norm(offset - ahead[:, None] * heading, axis=1)
    near = np.flatnonzero((ahead >= -2) & (ahead <= gate["max_ahead_px"])
                          & (lateral <= gate["max_lateral_px"]))
    if len(near) != 1:
        return None
    index = near[0]
    best, other = np.argsort(incoming[index] @ -heading)[-2:][::-1]
    align = incoming[index] @ -heading
    threshold, margin = gate["alignment"], gate["alignment_margin"]
    if align[best] < threshold or align[best] - align[other] < margin:
        return None
    axis = outgoing[index, best]
    center = centers[index]
    scores = []
    for trajectory in forwards:
        vector = np.asarray(trajectory[-1]) - center
        distance = np.linalg.norm(vector)
        scores.append(float(vector @ axis / distance) if distance >= 6 else -1.0)
    winner = int(np.argmax(scores))
    if scores[winner] < threshold or abs(scores[0] - scores[1]) < margin:
        return None
    return winner, center
