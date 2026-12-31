r"""
Shear, bending-moment and torque (VMT) diagrams from TACS ``.f5`` files.

This module reduces the nodal load field stored in a TACS ``.f5`` solution
file to the beam quantities used to sanity-check a wing-like structure: the
shear force ``V``, bending moment ``M`` and torque ``T`` along a
piecewise-linear beam axis, together with the other three components of the
resultant force and moment.

Method
------
The beam axis is a polyline of ``npts`` vertices from root to tip, so it has
``npts - 1`` straight segments. A station is a point on one segment, at arc
length ``s`` along the axis. The structure is cut at the station by the
plane through the station point that is perpendicular to the span
direction :math:`\hat{\eta}` (see `Cut planes`_ below); the nodes beyond
that plane are outboard of the station, and the applied nodal loads
(``fx, fy, fz, mx, my, mz``) and, when present, the support reactions
(``rfx ... rmz``) of all outboard nodes are summed about the station point
:math:`\mathbf{x}_s`:

.. math::

    \mathbf{F}(s) = \sum_{i\ \mathrm{outboard}} \mathbf{f}_i, \qquad
    \mathbf{Mom}(s) = \sum_{i\ \mathrm{outboard}} \left[\mathbf{m}_i +
    (\mathbf{x}_i - \mathbf{x}_s) \times \mathbf{f}_i\right]

The resultants are resolved in a local frame made of the axis tangent
:math:`\hat{t}` (root to tip), the vertical axis :math:`\hat{v}` (the
user-supplied vertical direction with its component along :math:`\hat{t}`
removed) and the bending axis :math:`\hat{b} = \hat{v} \times \hat{t}`:

.. math::

    V = \mathbf{F} \cdot \hat{v}, \qquad
    M = \mathbf{Mom} \cdot \hat{b}, \qquad
    T = \mathbf{Mom} \cdot \hat{t}

The remaining components are the axial force :math:`\mathbf{F} \cdot
\hat{t}`, the in-plane shear force :math:`\mathbf{F} \cdot \hat{b}` and the
in-plane bending moment :math:`\mathbf{Mom} \cdot \hat{v}`. The frame
:math:`(\hat{t}, \hat{b}, \hat{v})` is right-handed and ``dM/ds = V`` holds
exactly along a segment.

Sign convention: with the default vertical direction ``(0, 0, -1)``, a
cantilever along ``+x`` with an upward tip load ``P`` in ``+z`` gives
``V = -P`` and ``M = +P (L - s)``, i.e. an upward load gives a negative shear
force and a positive (hogging) bending moment. Choose ``verticalDir`` to
point along the main load to get positive shear.

Cut planes
^^^^^^^^^^
Every cut is a plane of constant span coordinate, like a streamwise rib: a
node is outboard of a station when its coordinate along the span direction
exceeds that of the station point. The span direction is a single global
direction for the whole axis, ``spanDir``, which the f5 front ends take
from the axis deduction (or from the user) and :func:`computeVMT` deduces
from the axis vertices when it is not given. On a swept axis the cut is
therefore not perpendicular to the axis, and the free body differs from
that of a normal-to-axis section by the wedge of structure between the two
planes. This mainly shows in the torque and at concentrated loads, which
enter the free body a little further inboard than with a perpendicular cut.
Both section conventions are used for swept wings; this one is chosen
because it is well defined at the root and at kinks: the supports of a
swept root lie on the root plane and are never counted as outboard, and
the two rows at a kink see the same set of nodes. Parts of the structure
that turn away from the span direction, such as a winglet or a strut, have
nearly the same span coordinate along their length and therefore get the
same free body at every station; give such parts their own axis and span
direction.

Kinks
^^^^^
Where the axis changes direction, the local frame changes with it. Every
interior vertex of the axis therefore produces two rows in the result at
the same arc length: the same free body resolved once in the frame of the
inboard segment and once in the frame of the outboard segment, whether or
not a station was requested there. The step between the two rows is the
change of reference frame, as at the side-of-body junction of a swept wing
box. The result can hence have more rows than ``numStations``;
``VMTResult.segment`` says which segment each row belongs to.

Deduced beam axis
^^^^^^^^^^^^^^^^^
When no axis is given, :func:`computeVMTFromF5` and :func:`computeVMTCases`
deduce one from the nodal coordinates with :func:`deduceVMTAxis`. The span
direction is taken as the global axis with the largest extent of the nodes,
ignoring the vertical direction, and the root is the end at which the
support reactions act; both can be overridden with ``spanDir``. The
leading and trailing edges of the planform are fitted as piecewise-linear
functions of the span, and the axis has a vertex at the root, at the tip
and wherever either edge kinks by more than ``angleTol`` degrees, at a
fixed fraction of the local chord measured from the leading edge and at
mid-depth of the section. The axis therefore does not depend on the number
of stations. The leading edge is the end of the chord with the smaller
global ``x`` coordinate unless ``chordDir`` says otherwise. Pass an explicit
axis when the planform is not what the deduction expects.

Notes
-----
* The loads written to the f5 file (pyTACS option ``writeLoads``) are the
  total external nodal loads the solution is in equilibrium with, including
  the consistent nodal loads of pressure and inertial loads. They are only
  meaningful after the problem has been solved.
* Reactions (``writeReactions``) are genuine external forces acting on the
  structure, so summing loads and reactions over the whole model gives zero.
  Nodes on the root plane are not outboard of the root station, so a
  cantilever whose supports lie on that plane reports the total applied
  load at the root. Supports outboard of the root plane are summed like any
  other external force: a strut or a mid-span support shows as a jump in
  the shear force, and an axis that starts inboard of the supports, inside
  a clamped carry-through say, reports the internal loads of the clamped
  region, which tend towards zero at its inboard end. The axis vertices are
  drawn in the plots, so it is visible where the root station lies.
* A station that coincides with a ring of nodes treats that ring as inboard
  (the reported value is the outboard limit). Use ``stationMode="midpoint"``
  or explicit ``stations`` if the inboard limit is wanted.
* The f5 writer zeroes the load rows of constrained degrees of freedom, and
  the reactions balance only the remaining loads. External load applied
  directly at constrained nodes (for example the inertial load lumped on the
  clamped root nodes) is therefore not recoverable from the file. For a
  cantilever root this only affects the load share of the root node ring.
* Coordinates and loads are stored as ``float32`` in the f5 file; all sums are
  performed in ``float64``.

Examples
--------
Python::

    from tacs.postprocess import computeVMTFromF5, loadF5, plotVMT

    data = loadF5("pullup_000.f5")
    result = computeVMTFromF5(
        data, axisPts=[[4.0, 0.0, 0.0], [4.0, 0.0, 13.8]], verticalDir=[0, -1, 0]
    )
    plotVMT(result, data, fileName="pullup_vmt.pdf")

Several load cases with an envelope, written as a multi-page PDF::

    from tacs.postprocess import computeVMTCases, plotVMTReport

    results = computeVMTCases(
        ["pullup_000.f5", "pushover_000.f5", "gust_000.f5"],
        axisPts=[[4.0, 0.0, 0.0], [4.0, 0.0, 13.8]],
        verticalDir=[0, -1, 0],
    )
    plotVMTReport(results, "vmt_report.pdf", data=data)

Let the axis be deduced from the mesh instead, at the quarter chord::

    result = computeVMTFromF5(data, verticalDir=[0, -1, 0], chordFraction=0.25)

Command line::

    python -m tacs.postprocess pullup_000.f5 pushover_000.f5 --axis 4 0 0  4 0 13.8 \
        --vertical-dir 0 -1 0 --num-stations 30 --output vmt_report.pdf
    python -m tacs.postprocess pullup_000.f5 --vertical-dir 0 -1 0 \
        --chord-fraction 0.25 --output vmt.pdf
"""

import csv
import os
import warnings
from dataclasses import dataclass, fields, replace

import numpy as np

from .f5 import (
    _elementEdgeLength,
    _nodalCoordinates,
    _nodalLoads,
    loadF5,
    selectComponents,
)

_DIAGRAM_KEYS = ("V", "M", "T")


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VMTResult:
    """
    Resultant loads at stations along a beam axis.

    Attributes
    ----------
    s : numpy.ndarray
        Arc length of every row along the beam axis, shape ``(N,)``. Rows are
        sorted by ``s``; each interior axis vertex contributes two rows at the
        same ``s``, see the module documentation.
    segment : numpy.ndarray
        Index of the axis segment every row belongs to, shape ``(N,)``.
    localForce : numpy.ndarray
        Resultant force in the local frame, ``(N, 3)``: axial force
        ``F . tangent``, in-plane shear ``F . bendingAxis`` and the shear
        force ``V = F . verticalAxis``.
    localMoment : numpy.ndarray
        Resultant moment in the local frame, ``(N, 3)``: torque
        ``T = Mom . tangent``, bending moment ``M = Mom . bendingAxis`` and
        in-plane bending moment ``Mom . verticalAxis``.
    force, moment : numpy.ndarray
        Resultant force and moment (about the station point) of all nodes
        outboard of the station in global coordinates, ``(N, 3)``.
    stationPoints, tangent, bendingAxis, verticalAxis : numpy.ndarray
        Station point and local unit frame of every row, each ``(N, 3)``.
    nodeSpan : numpy.ndarray
        Span coordinate of every node passed to the kernel, measured along
        ``spanDir`` from the root vertex.
    axisPoints : numpy.ndarray
        Beam axis vertices after removing zero-length segments.
    axisLength : float
        Total arc length of the beam axis.
    verticalDir : numpy.ndarray
        The unit vertical direction the result was computed with.
    spanDir : numpy.ndarray
        The unit span direction the cut planes are perpendicular to, pointing
        from root to tip.
    includeReactions : bool or None
        Whether reactions were part of the summed loads (``None`` when the
        kernel was called directly with user arrays).
    elemMask : numpy.ndarray or None
        Elements of the f5 file whose nodes were summed, when the result was
        computed from a file.
    lengthScale : float
        Factor every length of the result has been multiplied by, see
        :func:`scaleVMTResult`; ``1`` for model units.
    """

    s: np.ndarray
    segment: np.ndarray
    localForce: np.ndarray
    localMoment: np.ndarray
    force: np.ndarray
    moment: np.ndarray
    stationPoints: np.ndarray
    tangent: np.ndarray
    bendingAxis: np.ndarray
    verticalAxis: np.ndarray
    nodeSpan: np.ndarray
    axisPoints: np.ndarray
    axisLength: float
    verticalDir: np.ndarray
    spanDir: np.ndarray
    includeReactions: object = None
    elemMask: object = None
    lengthScale: float = 1.0

    @property
    def V(self):
        """Shear force ``F . verticalAxis`` at every row."""
        return self.localForce[:, 2]

    @property
    def M(self):
        """Bending moment ``Mom . bendingAxis`` at every row."""
        return self.localMoment[:, 1]

    @property
    def T(self):
        """Torque ``Mom . tangent`` at every row."""
        return self.localMoment[:, 0]

    @property
    def axialForce(self):
        """Axial force ``F . tangent`` at every row."""
        return self.localForce[:, 0]

    @property
    def inPlaneShear(self):
        """In-plane shear force ``F . bendingAxis`` at every row."""
        return self.localForce[:, 1]

    @property
    def inPlaneMoment(self):
        """In-plane bending moment ``Mom . verticalAxis`` at every row."""
        return self.localMoment[:, 2]

    def asDict(self):
        """Return the row arrays as a dict keyed by CSV column name."""
        table = {
            "s": self.s,
            "V": self.V,
            "M": self.M,
            "T": self.T,
            "axialForce": self.axialForce,
            "inPlaneShear": self.inPlaneShear,
            "inPlaneMoment": self.inPlaneMoment,
        }
        for prefix, array in (
            ("F", self.force),
            ("M", self.moment),
            ("", self.stationPoints),
            ("t", self.tangent),
            ("b", self.bendingAxis),
            ("v", self.verticalAxis),
        ):
            for k, axis in enumerate("xyz"):
                table[f"{prefix}{axis}"] = array[:, k]
        table["segment"] = self.segment
        return table


# ---------------------------------------------------------------------------
# Input checks shared by the kernel and the axis deduction
# ---------------------------------------------------------------------------
def _checkNodalArrays(X, F=None, M=None, nodeMask=None):
    """Validate and mask nodal coordinates and, optionally, loads."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != 3:
        raise ValueError(f"X must have shape (n, 3), got {X.shape}")
    arrays = [X]
    if F is not None:
        F = np.asarray(F, dtype=np.float64)
        M = np.zeros_like(F) if M is None else np.asarray(M, dtype=np.float64)
        if F.shape != X.shape or M.shape != X.shape:
            raise ValueError(
                f"F and M must have the same shape as X {X.shape}, got {F.shape} "
                f"and {M.shape}"
            )
        arrays += [F, M]
    if nodeMask is not None:
        nodeMask = np.asarray(nodeMask, dtype=bool)
        if nodeMask.shape != (X.shape[0],):
            raise ValueError(
                f"nodeMask must have shape ({X.shape[0]},), got {nodeMask.shape}"
            )
        arrays = [a[nodeMask] for a in arrays]
    if arrays[0].shape[0] == 0:
        raise ValueError("no nodes selected")
    if not all(np.all(np.isfinite(a)) for a in arrays):
        raise ValueError("X, F and M must be finite")
    return arrays[0] if F is None else tuple(arrays)


def _checkDirection(name, value):
    """Return ``value`` as a finite, non-zero float64 3-vector."""
    vec = np.asarray(value, dtype=np.float64).ravel()
    if vec.shape != (3,) or not np.all(np.isfinite(vec)):
        raise ValueError(f"{name} must be a finite 3-vector")
    if np.linalg.norm(vec) == 0.0:
        raise ValueError(f"{name} must be non-zero")
    return vec


def _checkScale(name, value):
    """Return ``value`` as a float after checking it is a positive finite number."""
    try:
        scale = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive number, got {value!r}") from exc
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"{name} must be a positive number, got {value!r}")
    return scale


# ---------------------------------------------------------------------------
# Axis geometry
# ---------------------------------------------------------------------------
def _prepareAxis(axisPts):
    """Validate the axis polyline and return its segment data."""
    pts = np.asarray(axisPts, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 2:
        raise ValueError(
            "axisPts must be an (npts, 3) array with at least two points, got "
            f"shape {pts.shape}"
        )
    if not np.all(np.isfinite(pts)):
        raise ValueError("axisPts contains non-finite values")
    d = np.diff(pts, axis=0)
    segLen = np.linalg.norm(d, axis=1)
    if segLen.max() <= 0.0:
        raise ValueError("all axis points coincide; the beam axis has zero length")
    keep = segLen > 1e-12 * segLen.max()
    starts = pts[:-1][keep]
    d = d[keep]
    segLen = segLen[keep]
    cleanPts = np.vstack([starts, pts[-1:]])
    tangents = d / segLen[:, None]
    sAxis = np.concatenate([[0.0], np.cumsum(segLen)])
    return starts, d, segLen, tangents, sAxis, cleanPts


def _cutDirection(axisPts, verticalDir, spanDir):
    """
    Return the unit span direction the cut planes are perpendicular to.

    ``None`` takes the global axis along which the axis vertices have the
    largest extent, ignoring the vertical direction. Either way the sense
    is chosen so that the axis runs from root to tip along it.
    """
    if spanDir is None:
        spanHat = _deduceSpanDir(axisPts, verticalDir)
    else:
        spanHat = _checkDirection("spanDir", spanDir)
        spanHat = spanHat / np.linalg.norm(spanHat)
    along = float((axisPts[-1] - axisPts[0]) @ spanHat)
    if abs(along) <= 1e-12 * float(np.abs(axisPts).max()):
        raise ValueError(
            f"the beam axis has no extent along spanDir {spanHat.tolist()}; give "
            "a span direction that runs from the root to the tip of the axis"
        )
    return -spanHat if along < 0.0 else spanHat


def _makeStations(axisLength, numStations, stations, stationMode):
    """Return the sorted station arc lengths."""
    if stations is not None:
        s = np.asarray(stations, dtype=np.float64).ravel()
        if s.size == 0 or not np.all(np.isfinite(s)):
            raise ValueError("stations must be a non-empty array of finite values")
        if s.min() < 0.0 or s.max() > axisLength:
            raise ValueError(
                f"stations must lie within [0, {axisLength}] (the axis arc length)"
            )
        return np.sort(s)
    numStations = int(numStations)
    if numStations < 1:
        raise ValueError("numStations must be at least 1")
    if stationMode == "endpoint":
        return np.linspace(0.0, axisLength, numStations)
    if stationMode == "midpoint":
        return (np.arange(numStations) + 0.5) * axisLength / numStations
    raise ValueError(
        f"stationMode must be 'endpoint' or 'midpoint', got '{stationMode}'"
    )


def _localFrame(verticalDir, tangent, segmentIndex):
    """Return the unit vertical and bending axes of one segment."""
    v = verticalDir - np.dot(verticalDir, tangent) * tangent
    norm = np.linalg.norm(v)
    if norm <= 1e-8 * np.linalg.norm(verticalDir):
        raise ValueError(
            f"verticalDir {verticalDir.tolist()} is parallel to axis segment "
            f"{segmentIndex}; choose a vertical direction perpendicular to the axis"
        )
    v = v / norm
    b = np.cross(v, tangent)
    return v, b


# ---------------------------------------------------------------------------
# Deduced beam axis
# ---------------------------------------------------------------------------
def _deduceSpanDir(X, verticalDir):
    """Return the global axis with the largest node extent, ignoring the vertical."""
    extent = np.ptp(X, axis=0)
    extent[int(np.argmax(np.abs(verticalDir)))] = -1.0
    spanDir = np.zeros(3)
    spanDir[int(np.argmax(extent))] = 1.0
    return spanDir


def _orientChord(chordHat, chordDir=None):
    """
    Point the unit chord direction aft.

    With ``chordDir`` given, the sense that has a positive component along it
    is taken. Otherwise the chord points along +x, or +y if it has no x
    component, or +z if it has neither, so that the leading edge is the end
    with the smaller x coordinate (the aircraft convention).
    """
    if chordDir is not None:
        aft = _checkDirection("chordDir", chordDir)
        along = float(chordHat @ aft)
        if abs(along) <= 1e-8 * np.linalg.norm(aft):
            raise ValueError(
                f"chordDir {aft.tolist()} is perpendicular to the chord direction "
                f"{chordHat.tolist()} set by verticalDir and spanDir"
            )
        return -chordHat if along < 0.0 else chordHat
    for k in range(3):
        if abs(chordHat[k]) > 1e-8:
            return -chordHat if chordHat[k] < 0.0 else chordHat
    return chordHat


_MIN_SAMPLES_PER_SEGMENT = 3


def _nodeSpacing(X):
    """Typical node spacing: the 90th percentile nearest-neighbour distance."""
    if X.shape[0] < 2:
        return 0.0
    from scipy.spatial import cKDTree

    dist = cKDTree(X).query(X, k=2)[0][:, 1]
    return float(np.percentile(dist, 90))


def _edgeSamples(eta, chi, halfWidth, numSamples, sign):
    """
    Sample one planform edge as the extreme node of spanwise windows.

    Returns the span and chord coordinates of the nodes that are furthest
    along ``sign * chi`` in windows of ``2 * halfWidth`` around
    ``numSamples`` uniformly spaced span positions, sorted along the span.
    The same node can be the extreme of several windows; it is kept once.
    """
    centres = np.linspace(eta.min(), eta.max(), numSamples)
    picked = set()
    for c in centres:
        idx = np.flatnonzero(np.abs(eta - c) <= halfWidth)
        if idx.size == 0:
            continue
        extent = sign * chi[idx]
        tol = 1e-9 * (1.0 + abs(extent.max()))
        candidates = idx[extent >= extent.max() - tol]
        picked.add(int(candidates[np.argmin(np.abs(eta[candidates] - c))]))
    idx = np.array(sorted(picked, key=lambda k: (eta[k], chi[k])), dtype=np.intp)
    return eta[idx], chi[idx]


def _fitLine(E, C):
    """Least-squares line ``C = a + b E``; returns ``(a, b, sse)``."""
    A = np.column_stack([np.ones_like(E), E])
    sol, res, rank, _ = np.linalg.lstsq(A, C, rcond=None)
    if rank < 2:
        # Fewer than two distinct span positions: a horizontal line
        return float(np.mean(C)), 0.0, float(np.sum((C - np.mean(C)) ** 2))
    return float(sol[0]), float(sol[1]), float(res[0]) if res.size else 0.0


def _lineAngle(E, C, breaks, j):
    """Angle in degrees between the lines fitted on either side of break j."""
    b1 = _fitLine(E[breaks[j - 1] : breaks[j]], C[breaks[j - 1] : breaks[j]])[1]
    b2 = _fitLine(E[breaks[j] : breaks[j + 1]], C[breaks[j] : breaks[j + 1]])[1]
    return abs(np.degrees(np.arctan(b1) - np.arctan(b2)))


def _splitEdge(E, C, angleTol):
    """
    Break an edge sampled at ``(E, C)`` into straight pieces.

    Returns the break indices ``[0, ..., n]``: segment ``j`` holds the
    samples ``E[breaks[j]:breaks[j+1]]``. Top-down splitting at the sample
    furthest from the fitted line, kept only when the two halves differ by
    more than ``angleTol`` degrees; then each break is moved to the position
    of least total squared error, and breaks whose kink falls below the
    tolerance are removed one at a time, smallest first.
    """
    n = len(E)
    minPts = _MIN_SAMPLES_PER_SEGMENT

    def split(i0, i1, breaks):
        if i1 - i0 < 2 * minPts:
            return
        a, b, _ = _fitLine(E[i0:i1], C[i0:i1])
        dev = np.abs(C[i0:i1] - a - b * E[i0:i1])
        dev[:minPts] = -1.0
        dev[i1 - i0 - minPts + 1 :] = -1.0
        k = i0 + int(np.argmax(dev))
        if dev[k - i0] < 0.0:
            return
        b1 = _fitLine(E[i0:k], C[i0:k])[1]
        b2 = _fitLine(E[k:i1], C[k:i1])[1]
        if abs(np.degrees(np.arctan(b1) - np.arctan(b2))) > angleTol:
            split(i0, k, breaks)
            breaks.append(k)
            split(k, i1, breaks)

    breaks = [0, n]
    split(0, n, breaks)
    breaks = sorted(set(breaks))

    # Refine every interior break to the position of least squared error
    for _ in range(10):
        moved = False
        for j in range(1, len(breaks) - 1):
            lo, hi = breaks[j - 1] + minPts, breaks[j + 1] - minPts
            if hi < lo:
                continue
            cost = [
                _fitLine(E[breaks[j - 1] : k], C[breaks[j - 1] : k])[2]
                + _fitLine(E[k : breaks[j + 1]], C[k : breaks[j + 1]])[2]
                for k in range(lo, hi + 1)
            ]
            k = lo + int(np.argmin(cost))
            if k != breaks[j]:
                breaks[j] = k
                moved = True
        if not moved:
            break

    # Merge the smallest kink below the tolerance, positions frozen
    while len(breaks) > 2:
        angles = [_lineAngle(E, C, breaks, j) for j in range(1, len(breaks) - 1)]
        if min(angles) >= angleTol:
            break
        del breaks[1 + int(np.argmin(angles))]
    return breaks


def _evaluateEdge(E, C, breaks, etaQuery):
    """
    Evaluate the piecewise-linear edge fit and locate its kinks.

    Returns the chord coordinate of the edge at ``etaQuery`` and the span
    positions of the interior kinks. Adjacent lines meet at their
    intersection when it falls between the fitted samples, else at the
    break sample; the end segments are extrapolated over ``etaQuery``.
    """
    lines = [
        _fitLine(E[i0:i1], C[i0:i1])[:2]
        for i0, i1 in zip(breaks[:-1], breaks[1:], strict=True)
    ]
    etaV = E[np.minimum(breaks, len(E) - 1)].astype(np.float64)
    chiV = np.empty(len(breaks))
    for j in range(1, len(breaks) - 1):
        (a1, b1), (a2, b2) = lines[j - 1], lines[j]
        if abs(b1 - b2) > 1e-12:
            crossing = (a2 - a1) / (b1 - b2)
            if E[breaks[j - 1]] < crossing < E[breaks[j + 1] - 1]:
                etaV[j] = crossing
        chiV[j] = 0.5 * ((a1 + b1 * etaV[j]) + (a2 + b2 * etaV[j]))
    lo, hi = float(np.min(etaQuery)), float(np.max(etaQuery))
    etaV[0], chiV[0] = lo, lines[0][0] + lines[0][1] * lo
    etaV[-1], chiV[-1] = hi, lines[-1][0] + lines[-1][1] * hi
    return np.interp(etaQuery, etaV, chiV), etaV[1:-1]


def deduceVMTAxis(
    X,
    verticalDir=(0.0, 0.0, -1.0),
    spanDir=None,
    chordFraction=0.5,
    chordDir=None,
    nodeMask=None,
    rootMask=None,
    angleTol=3.0,
    numSamples=100,
    nodeSpacing=None,
):
    r"""
    Deduce a piecewise-linear beam axis from the nodes of a wing-like structure.

    The axis follows a fixed fraction of the local chord and has a vertex
    wherever the planform kinks, so its shape does not depend on the number
    of stations the loads are later evaluated at.

    The chord direction is :math:`\hat{c} = \hat{v} \times \hat{\eta}` with
    :math:`\hat{v}` the vertical direction and :math:`\hat{\eta}` the span
    direction (root to tip), oriented to point aft: along ``chordDir`` when
    given, else along global ``+x``, or ``+y`` or ``+z`` when the chord has
    no ``x`` component. The leading edge is hence the end of the chord with
    the smaller ``x`` coordinate, the aircraft convention; a model whose span
    runs along ``x`` needs ``chordDir`` when its flow does not run along
    ``+y``.

    The leading and trailing edges are sampled as the extreme nodes of
    ``numSamples`` spanwise windows, each at least one node spacing wide to
    either side of its centre so that an edge node is always found. Each
    edge is then fitted by a piecewise-linear function of the span: the
    samples are split where the fitted lines on either side differ by more
    than ``angleTol`` degrees, the breaks are moved to the position of least
    squared error, and kinks below the tolerance are merged again. The axis
    vertices sit at the root, the tip and the union of the kinks of both
    edges (kinks of the two edges closer than one window or 2.5 % of the
    span are merged, as at a side of body), at ``chordFraction`` of the
    chord between the fitted edges and at the mid-depth of the nodes around
    that span position. A gently curved edge becomes a few straight pieces;
    a straight tapered wing gives a two-point axis.

    Parameters
    ----------
    X : array_like
        Nodal coordinates, shape ``(n, 3)``.
    verticalDir : array_like
        Vertical direction, default ``(0, 0, -1)``.
    spanDir : array_like, optional
        Span direction from root to tip. ``None`` (default) takes the global
        axis along which the nodes have the largest extent, ignoring the
        vertical direction, and points it away from the nodes in
        ``rootMask``. Give it explicitly for very high sweep or when the
        root cannot be told from the supports. Must not be parallel to
        ``verticalDir``.
    chordFraction : float
        Chordwise position of the axis as a fraction of the local chord from
        the leading edge, default ``0.5``. Values outside ``[0, 1]``
        extrapolate beyond the modelled section.
    chordDir : array_like, optional
        Aft direction, from the leading to the trailing edge, used only to
        choose the sense of the chord. Default: see above.
    nodeMask : array_like of bool, optional
        Only nodes where the mask is True define the axis.
    rootMask : array_like of bool, optional
        Nodes at the root of the structure, typically those carrying support
        reactions. Used to orient a deduced ``spanDir``; ignored when
        ``spanDir`` is given.
    angleTol : float
        Smallest change of edge direction, in degrees, that counts as a
        kink. Default 3. A planform break of a few degrees needs a tolerance
        below its angle; a larger tolerance straightens a gently curved edge.
    numSamples : int
        Number of spanwise windows the edges are sampled in, default 100.
    nodeSpacing : float, optional
        Typical distance between neighbouring nodes, used to size the
        sampling windows. Estimated from the nodes when omitted;
        :func:`computeVMTFromF5` passes the median element edge length.

    Returns
    -------
    axisPts : numpy.ndarray
        Axis vertices from root to tip, shape ``(npts, 3)``, ``npts >= 2``.
    spanDir : numpy.ndarray
        Unit span direction that was used.

    Raises
    ------
    ValueError
        On invalid input, a span direction parallel to the vertical
        direction, or nodes without any extent along the span.
    """
    X = _checkNodalArrays(X, nodeMask=nodeMask)
    try:
        chordFraction = float(chordFraction)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"chordFraction must be a number, got {chordFraction!r}"
        ) from exc
    if not np.isfinite(chordFraction):
        raise ValueError(f"chordFraction must be finite, got {chordFraction!r}")
    angleTol = _checkScale("angleTol", angleTol)
    numSamples = int(numSamples)
    if numSamples < 2:
        raise ValueError("numSamples must be at least 2")
    if nodeSpacing is not None:
        nodeSpacing = _checkScale("nodeSpacing", nodeSpacing)

    vertHat = _checkDirection("verticalDir", verticalDir)
    if spanDir is None:
        spanHat = _deduceSpanDir(X, vertHat)
        if rootMask is not None:
            rootMask = np.asarray(rootMask, dtype=bool)
            if nodeMask is not None:
                rootMask = rootMask[np.asarray(nodeMask, dtype=bool)]
            if rootMask.shape != (X.shape[0],):
                raise ValueError(
                    f"rootMask must have shape ({X.shape[0]},), got {rootMask.shape}"
                )
            if rootMask.any():
                eta = X @ spanHat
                rootEta = eta[rootMask].mean()
                if abs(rootEta - eta.max()) < abs(rootEta - eta.min()):
                    spanHat = -spanHat
    else:
        spanHat = _checkDirection("spanDir", spanDir)
    chordCross = np.cross(vertHat, spanHat)
    if np.linalg.norm(chordCross) <= 1e-8 * np.linalg.norm(vertHat) * np.linalg.norm(
        spanHat
    ):
        raise ValueError(
            f"spanDir {spanHat.tolist()} is parallel to verticalDir "
            f"{vertHat.tolist()}; choose a span direction perpendicular to the "
            "vertical direction"
        )
    # Orthonormal section frame: span, chord (pointing aft) and depth (the
    # vertical direction with its span component removed)
    spanHat = spanHat / np.linalg.norm(spanHat)
    chordHat = _orientChord(chordCross / np.linalg.norm(chordCross), chordDir)
    depthHat = np.cross(spanHat, chordHat)

    eta = X @ spanHat
    chi = X @ chordHat
    zeta = X @ depthHat
    etaMin, etaMax = float(eta.min()), float(eta.max())
    spanLength = etaMax - etaMin
    if spanLength <= 1e-12 * max(1.0, float(np.abs(X).max())):
        raise ValueError(
            "all nodes have the same coordinate along spanDir; the structure has "
            "no span to deduce a beam axis from"
        )
    if nodeSpacing is None:
        nodeSpacing = _nodeSpacing(X)
    halfWidth = max(0.5 * spanLength / numSamples, nodeSpacing)

    # Fit both edges and collect their kinks
    ends = np.array([etaMin, etaMax])
    fits = {}
    kinks = []
    for name, sign in (("leading", -1.0), ("trailing", 1.0)):
        E, C = _edgeSamples(eta, chi, halfWidth, numSamples, sign)
        breaks = _splitEdge(E, C, angleTol)
        fits[name] = (E, C, breaks)
        kinks.extend(_evaluateEdge(E, C, breaks, ends)[1].tolist())

    # Vertices: root, the kinks of both edges (merged when closer than one
    # window or 2.5 % of the span, as at a side of body), tip
    mergeTol = max(2.0 * halfWidth, 0.025 * spanLength)
    groups = []
    for e in sorted(kinks):
        if groups and e - groups[-1][-1] <= mergeTol:
            groups[-1].append(e)
        else:
            groups.append([e])
    etaV = np.array([etaMin] + [float(np.mean(g)) for g in groups] + [etaMax])
    leading = _evaluateEdge(*fits["leading"], etaV)[0]
    trailing = _evaluateEdge(*fits["trailing"], etaV)[0]
    chiV = leading + chordFraction * (trailing - leading)

    # Depth: mid-depth of the nodes in the span window around each vertex,
    # widened on coarse meshes until it holds a node
    zetaV = np.empty(etaV.size)
    for j, e in enumerate(etaV):
        width = halfWidth
        inside = np.abs(eta - e) <= width
        while not inside.any():
            width *= 2.0
            inside = np.abs(eta - e) <= width
        zetaV[j] = 0.5 * (zeta[inside].min() + zeta[inside].max())

    axisPts = (
        etaV[:, None] * spanHat + chiV[:, None] * chordHat + zetaV[:, None] * depthHat
    )
    return axisPts, spanHat


# ---------------------------------------------------------------------------
# Pure-numpy VMT kernel
# ---------------------------------------------------------------------------
def computeVMT(
    X,
    F,
    axisPts,
    M=None,
    verticalDir=(0.0, 0.0, -1.0),
    numStations=20,
    stations=None,
    nodeMask=None,
    stationMode="endpoint",
    stationTol=1e-6,
    spanDir=None,
):
    """
    Compute the resultant loads along a piecewise-linear beam axis.

    The free body of a station is every node whose span coordinate exceeds
    that of the station point, see the module documentation for the cut
    convention and its consequences on swept axes.

    Parameters
    ----------
    X : array_like
        Nodal coordinates, shape ``(n, 3)``.
    F : array_like
        External nodal forces, shape ``(n, 3)``.
    axisPts : array_like
        Beam axis vertices from root to tip, shape ``(npts, 3)``, ``npts >= 2``.
        See :func:`deduceVMTAxis` to deduce one from the mesh.
    M : array_like, optional
        External nodal moments, shape ``(n, 3)``. Defaults to zero.
    verticalDir : array_like
        Vertical direction. Its component along the local axis tangent is
        removed on every segment. Default ``(0, 0, -1)``.
    numStations : int
        Number of stations when ``stations`` is not given. Default 20.
    stations : array_like, optional
        Explicit station arc lengths in ``[0, axisLength]``; overrides
        ``numStations`` and ``stationMode``.
    nodeMask : array_like of bool, optional
        Only nodes where the mask is True are summed.
    stationMode : {"endpoint", "midpoint"}
        ``"endpoint"`` spaces stations uniformly including the root and tip;
        ``"midpoint"`` places them at the centres of ``numStations`` equal bins.
    stationTol : float
        A node is outboard of a station when its span coordinate exceeds the
        station's by more than ``stationTol * scale``, with
        ``scale = max(axisLength, max|X|)``. Absorbs the ``float32`` round-off
        of coordinates stored in f5 files.
    spanDir : array_like, optional
        Span direction the cut planes are perpendicular to. ``None``
        (default) takes the global axis along which the axis vertices have
        the largest extent, ignoring the vertical direction; the f5 front
        ends pass the direction the axis was deduced with. The sense is
        always taken from root to tip of the axis.

    Returns
    -------
    VMTResult
        One row per station, plus one extra row per interior axis vertex so
        that every kink is evaluated with the frame of both adjoining
        segments.

    Raises
    ------
    ValueError
        On inconsistent shapes, a degenerate axis, a vertical direction
        parallel to an axis segment, a span direction along which the axis
        has no extent, or non-finite input.
    """
    X, F, M = _checkNodalArrays(X, F, M, nodeMask)
    verticalDir = _checkDirection("verticalDir", verticalDir)
    starts, d, segLen, tangents, sAxis, cleanPts = _prepareAxis(axisPts)
    axisLength = float(sAxis[-1])
    numSeg = len(segLen)
    # The frames first, so that a vertical direction along the axis is
    # reported as such rather than as a missing span extent
    frames = [_localFrame(verticalDir, t, j) for j, t in enumerate(tangents)]
    spanHat = _cutDirection(cleanPts, verticalDir, spanDir)

    nodeSpan = (X - cleanPts[0]) @ spanHat
    if X.shape[0] > 1 and np.ptp(nodeSpan) < 1e-6 * axisLength:
        warnings.warn(
            "all nodes have the same coordinate along the span direction "
            f"{spanHat.tolist()}; check that the axis runs along the structure",
            stacklevel=2,
        )
    stationS = _makeStations(axisLength, numStations, stations, stationMode)
    tol = stationTol * max(axisLength, float(np.abs(X).max()))

    rows = []
    for j, (start, t, (v, b)) in enumerate(zip(starts, tangents, frames, strict=True)):
        globalToLocal = np.array([t, b, v])
        s0, s1 = sAxis[j], sAxis[j + 1]
        # Stations inside the segment. The segment ends are evaluated as well:
        # always at a kink, and at the root and tip when a station lies there,
        # so that every kink gets one row per adjoining segment
        segmentS = list(stationS[(stationS > s0 + tol) & (stationS < s1 - tol)])
        if j > 0 or np.any(np.abs(stationS - s0) <= tol):
            segmentS.insert(0, s0)
        if j < numSeg - 1 or np.any(np.abs(stationS - s1) <= tol):
            segmentS.append(s1)
        for s in segmentS:
            xs = start + (s - s0) * t
            # Free body of every node beyond the cut plane through the station
            outboard = nodeSpan > float((xs - cleanPts[0]) @ spanHat) + tol
            Fk = F[outboard].sum(axis=0)
            Mk = M[outboard].sum(axis=0)
            Mk += np.cross(X[outboard] - xs, F[outboard]).sum(axis=0)
            rows.append(
                (s, j, globalToLocal @ Fk, globalToLocal @ Mk, Fk, Mk, xs, t, b, v)
            )

    columns = [np.array([row[k] for row in rows]) for k in range(10)]
    return VMTResult(
        s=columns[0],
        segment=columns[1].astype(np.intp),
        localForce=columns[2],
        localMoment=columns[3],
        force=columns[4],
        moment=columns[5],
        stationPoints=columns[6],
        tangent=columns[7],
        bendingAxis=columns[8],
        verticalAxis=columns[9],
        nodeSpan=nodeSpan,
        axisPoints=cleanPts,
        axisLength=axisLength,
        verticalDir=verticalDir / np.linalg.norm(verticalDir),
        spanDir=spanHat,
    )


# ---------------------------------------------------------------------------
# f5 front ends
# ---------------------------------------------------------------------------
def _loadCase(source, components, includeReactions):
    """Load a case and return its data, coordinates, loads and masks."""
    data = loadF5(source) if isinstance(source, str) else source
    X = _nodalCoordinates(data)
    F, M, reactionMask = _nodalLoads(data, includeReactions)
    elemMask, nodeMask = selectComponents(data, components)
    return data, X, F, M, reactionMask, elemMask, nodeMask


def _deduceAxisForCase(data, X, elemMask, nodeMask, reactionMask, **axisOptions):
    """
    Deduce the axis of a loaded case.

    The supports mark the root and the median element edge length sizes
    the sampling windows. Returns the axis vertices and the span direction.
    """
    return deduceVMTAxis(
        X,
        nodeMask=nodeMask,
        rootMask=reactionMask,
        nodeSpacing=_elementEdgeLength(data, elemMask),
        **axisOptions,
    )


def computeVMTFromF5(
    source,
    axisPts=None,
    verticalDir=(0.0, 0.0, -1.0),
    numStations=20,
    components=None,
    includeReactions=None,
    spanDir=None,
    chordFraction=0.5,
    chordDir=None,
    angleTol=3.0,
    **kwargs,
):
    """
    Compute the resultant loads along a beam axis from a TACS f5 file.

    Parameters
    ----------
    source : str or F5Data
        Path of an f5 file, or data already read with :func:`loadF5`.
    axisPts : array_like, optional
        Beam axis vertices from root to tip, shape ``(npts, 3)``. ``None``
        (default) deduces the axis from the selected nodes with
        :func:`deduceVMTAxis`.
    verticalDir : array_like
        Vertical direction, default ``(0, 0, -1)``.
    numStations : int
        Number of stations, default 20.
    components : None, str, int or sequence
        Components whose nodes are summed, see :func:`selectComponents`.
    includeReactions : bool or None
        Whether to add support reactions: ``True`` requires them, ``False``
        ignores them and ``None`` (default) adds them when present.
    spanDir : array_like, optional
        Span direction the cut planes are perpendicular to, see
        :func:`computeVMT`. When the axis is deduced it also orients the
        deduction, and the deduced direction is used for the cuts.
    chordFraction, chordDir, angleTol
        Passed to :func:`deduceVMTAxis` when ``axisPts`` is ``None``.
    **kwargs
        Passed to :func:`computeVMT` (``stations``, ``stationMode``,
        ``stationTol``).

    Returns
    -------
    VMTResult
    """
    data, X, F, M, reactionMask, elemMask, nodeMask = _loadCase(
        source, components, includeReactions
    )
    if axisPts is None:
        axisPts, spanDir = _deduceAxisForCase(
            data,
            X,
            elemMask,
            nodeMask,
            reactionMask,
            verticalDir=verticalDir,
            spanDir=spanDir,
            chordFraction=chordFraction,
            chordDir=chordDir,
            angleTol=angleTol,
        )
    result = computeVMT(
        X,
        F,
        axisPts,
        M=M,
        verticalDir=verticalDir,
        numStations=numStations,
        nodeMask=nodeMask,
        spanDir=spanDir,
        **kwargs,
    )
    return replace(result, includeReactions=reactionMask is not None, elemMask=elemMask)


def _caseNames(sources, names=None):
    """Return unique case names, defaulting to the f5 file names without extension."""
    if names is None:
        names = []
        for src in sources:
            fileName = src if isinstance(src, str) else src.fileName
            names.append(os.path.splitext(os.path.basename(fileName))[0])
    names = [str(name) for name in names]
    if len(names) != len(sources):
        raise ValueError(
            f"{len(names)} case names were given for {len(sources)} sources"
        )
    unique = []
    for name in names:
        candidate = name
        k = 2
        while candidate in unique:
            candidate = f"{name}_{k}"
            k += 1
        unique.append(candidate)
    return unique


def computeVMTCases(
    sources,
    axisPts=None,
    names=None,
    verticalDir=(0.0, 0.0, -1.0),
    numStations=20,
    components=None,
    includeReactions=None,
    spanDir=None,
    chordFraction=0.5,
    chordDir=None,
    angleTol=3.0,
    **kwargs,
):
    """
    Compute the resultant loads for several load cases on the same beam axis.

    Parameters
    ----------
    sources : sequence of str or F5Data
        One f5 file (or loaded data set) per load case. Files are loaded one
        at a time.
    axisPts : array_like, optional
        Beam axis vertices from root to tip, shape ``(npts, 3)``. ``None``
        (default) deduces the axis from the first case with
        :func:`deduceVMTAxis`; all cases share the same model and therefore
        the same axis.
    names : sequence of str, optional
        Case names; default to the file names without extension. Duplicates
        get a numeric suffix.
    verticalDir, numStations, components, includeReactions, spanDir, chordFraction, chordDir, angleTol, **kwargs
        Passed to :func:`computeVMTFromF5`.

    Returns
    -------
    dict
        ``{caseName: VMTResult}`` in the order of ``sources``.
    """
    sources = list(sources)
    if not sources:
        raise ValueError("at least one f5 source is required")
    names = _caseNames(sources, names)
    if axisPts is None:
        data, X, _, _, reactionMask, elemMask, nodeMask = _loadCase(
            sources[0], components, includeReactions
        )
        sources[0] = data
        axisPts, spanDir = _deduceAxisForCase(
            data,
            X,
            elemMask,
            nodeMask,
            reactionMask,
            verticalDir=verticalDir,
            spanDir=spanDir,
            chordFraction=chordFraction,
            chordDir=chordDir,
            angleTol=angleTol,
        )
    return {
        name: computeVMTFromF5(
            source,
            axisPts,
            verticalDir=verticalDir,
            numStations=numStations,
            components=components,
            includeReactions=includeReactions,
            spanDir=spanDir,
            **kwargs,
        )
        for name, source in zip(names, sources, strict=True)
    }


# ---------------------------------------------------------------------------
# Unit conversion
# ---------------------------------------------------------------------------
def scaleVMTResult(result, forceScale=1.0, lengthScale=1.0):
    """
    Return a copy of ``result`` with all forces and lengths multiplied by constants.

    This is a plain unit conversion of the numbers: forces are multiplied by
    ``forceScale``, lengths (``s``, ``nodeSpan``, ``stationPoints``,
    ``axisPoints``, ``axisLength``) by ``lengthScale`` and moments by their
    product. For example a model in N and m is converted to kN and mm with
    ``forceScale=1e-3`` and ``lengthScale=1e3``. The accumulated length
    factor is recorded in ``lengthScale`` on the result, so that
    :func:`plotVMT` draws the mesh in the same unit.

    Parameters
    ----------
    result : VMTResult
    forceScale : float
        Multiplier applied to every force, must be positive.
    lengthScale : float
        Multiplier applied to every length, must be positive.

    Returns
    -------
    VMTResult
        The same object when both factors are ``1``, otherwise a scaled copy.

    Raises
    ------
    ValueError
        If a scale factor is not a positive finite number.
    """
    forceScale = _checkScale("forceScale", forceScale)
    lengthScale = _checkScale("lengthScale", lengthScale)
    if forceScale == 1.0 and lengthScale == 1.0:
        return result
    momentScale = forceScale * lengthScale
    return replace(
        result,
        s=result.s * lengthScale,
        localForce=result.localForce * forceScale,
        localMoment=result.localMoment * momentScale,
        force=result.force * forceScale,
        moment=result.moment * momentScale,
        stationPoints=result.stationPoints * lengthScale,
        nodeSpan=result.nodeSpan * lengthScale,
        axisPoints=result.axisPoints * lengthScale,
        axisLength=result.axisLength * lengthScale,
        lengthScale=result.lengthScale * lengthScale,
    )


# ---------------------------------------------------------------------------
# Envelopes over several load cases
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VMTEnvelope:
    """
    Row-wise minimum and maximum of V, M and T over several load cases.

    Attributes
    ----------
    s : numpy.ndarray
        Arc lengths shared by all cases, shape ``(N,)``.
    caseNames : tuple of str
        Names of the load cases in the order they were given.
    Vmin, Vmax, Mmin, Mmax, Tmin, Tmax : numpy.ndarray
        Envelope values at every row.
    VminCase, VmaxCase, MminCase, MmaxCase, TminCase, TmaxCase : numpy.ndarray
        Name of the case that governs each envelope value.
    axisPoints : numpy.ndarray
        Beam axis vertices of the first case.
    axisLength : float
        Arc length of the beam axis.
    """

    s: np.ndarray
    caseNames: tuple
    Vmin: np.ndarray
    Vmax: np.ndarray
    Mmin: np.ndarray
    Mmax: np.ndarray
    Tmin: np.ndarray
    Tmax: np.ndarray
    VminCase: np.ndarray
    VmaxCase: np.ndarray
    MminCase: np.ndarray
    MmaxCase: np.ndarray
    TminCase: np.ndarray
    TmaxCase: np.ndarray
    axisPoints: np.ndarray
    axisLength: float

    def asDict(self):
        """Return the row arrays as a dict keyed by CSV column name."""
        skipped = ("caseNames", "axisPoints", "axisLength")
        return {
            f.name: getattr(self, f.name) for f in fields(self) if f.name not in skipped
        }


def _asCaseDict(results):
    """Accept a dict, a sequence or a single result and return an ordered dict."""
    if isinstance(results, VMTResult):
        return {"case 1": results}
    if isinstance(results, dict):
        cases = dict(results)
    else:
        cases = {f"case {i + 1}": res for i, res in enumerate(results)}
    if not cases:
        raise ValueError("at least one VMTResult is required")
    return cases


def computeEnvelope(results):
    """
    Compute the row-wise min/max envelope of several results.

    Parameters
    ----------
    results : dict or sequence of VMTResult
        Results computed on the same axis with the same stations, e.g. from
        :func:`computeVMTCases`.

    Returns
    -------
    VMTEnvelope

    Raises
    ------
    ValueError
        If the results do not share the same stations.
    """
    cases = _asCaseDict(results)
    names = tuple(cases.keys())
    first = next(iter(cases.values()))
    for name, res in cases.items():
        if res.s.shape != first.s.shape or not np.allclose(res.s, first.s):
            raise ValueError(
                f"case '{name}' has different stations from case '{names[0]}'; "
                "compute all cases with the same axis and station settings"
            )
    nameArray = np.array(names, dtype=object)
    values = {}
    for key in _DIAGRAM_KEYS:
        stack = np.vstack([getattr(res, key) for res in cases.values()])  # (ncase, N)
        values[f"{key}min"] = stack.min(axis=0)
        values[f"{key}max"] = stack.max(axis=0)
        values[f"{key}minCase"] = nameArray[np.argmin(stack, axis=0)]
        values[f"{key}maxCase"] = nameArray[np.argmax(stack, axis=0)]
    return VMTEnvelope(
        s=first.s.copy(),
        caseNames=names,
        axisPoints=first.axisPoints,
        axisLength=first.axisLength,
        **values,
    )


# ---------------------------------------------------------------------------
# CSV output
# ---------------------------------------------------------------------------
def _writeCsv(fileName, table, meta):
    """Write a dict of equal-length columns as CSV with ``#`` metadata lines."""
    with open(fileName, "w", newline="") as fp:
        fp.write("# tacs.postprocess.vmt\n")
        for key, value in meta.items():
            fp.write(f"# {key}={value}\n")
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(table)
        for row in zip(*table.values(), strict=True):
            writer.writerow(
                [f"{v:.12e}" if isinstance(v, (float, np.floating)) else v for v in row]
            )


def writeVMTCsv(result, fileName, metadata=None):
    """
    Write the rows of a result to a CSV file.

    The file starts with ``#``-prefixed metadata lines, followed by a header
    row and one row per station. The columns are ``s, V, M, T``, the other
    three local components ``axialForce, inPlaneShear, inPlaneMoment``, the
    global force ``Fx, Fy, Fz`` and moment ``Mx, My, Mz``, the station point
    ``x, y, z``, the local frame ``tx, ty, tz, bx, by, bz, vx, vy, vz`` and
    the axis ``segment``. It can be read back with
    ``numpy.loadtxt(fileName, delimiter=",", comments="#", skiprows=<number
    of leading # lines> + 1)``.

    Parameters
    ----------
    result : VMTResult
    fileName : str
    metadata : dict, optional
        Extra ``key=value`` pairs written to the metadata lines.
    """
    meta = {
        "axisPoints": result.axisPoints.tolist(),
        "axisLength": result.axisLength,
        "verticalDir": result.verticalDir.tolist(),
        "includeReactions": result.includeReactions,
        "lengthScale": result.lengthScale,
    }
    if metadata:
        meta.update(metadata)
    _writeCsv(fileName, result.asDict(), meta)


def writeVMTEnvelopeCsv(envelope, fileName, metadata=None):
    """
    Write an envelope to a CSV file.

    Columns are ``s, Vmin, Vmax, Mmin, Mmax, Tmin, Tmax`` followed by the
    governing case name of each envelope value. Because of the text columns,
    read it back with pandas (``comment="#"``) or with
    ``numpy.genfromtxt(..., delimiter=",", names=True, dtype=None,
    skip_header=<number of leading # lines>, encoding=None)``.

    Parameters
    ----------
    envelope : VMTEnvelope
    fileName : str
    metadata : dict, optional
        Extra ``key=value`` pairs written to the metadata lines.
    """
    meta = {
        "cases": list(envelope.caseNames),
        "axisPoints": envelope.axisPoints.tolist(),
        "axisLength": envelope.axisLength,
    }
    if metadata:
        meta.update(metadata)
    _writeCsv(fileName, envelope.asDict(), meta)
