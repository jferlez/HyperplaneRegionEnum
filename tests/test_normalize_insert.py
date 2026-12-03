"""
Test (no charm4py) of flipConstraints.insertHyperplane on an object built with normalize=1.0 (unit normals).

With normalize, every row [c, a] of the object's constraints (c + a x >= 0) is scaled so that |a| = normalize; a
slack, and every test of a point against a row with a tolerance, is then a distance. insertHyperplane rebuilt the
hyperplane rows from the unscaled nA, nb, took the fixed constraints over from the previous constraint matrix, where
they were scaled already, and multiplied ALL rows by their factors: the fixed rows were scaled once more at every
insertion. With fixed constraints whose normals have length 1 (a box) nothing was visible; with any others the
fixed rows of the object changed their scale at each insertion and allNrms no longer described them.

Arrangement: three inputs, fixed constraints with normals of lengths 2, 0.5, 3, 1, 0.25, 7 (a box, each face
scaled differently) and up to five hyperplanes with normals of lengths from 1e-3 to 40.
Checked, for flipConstraints and flipConstraintsReducedMin, built with two hyperplanes and then given three more by
insertHyperplane (one of them a duplicate of an existing hyperplane, one through the anchor point):
  1. after every insertion, every row of allConstraints and of constraints has a normal of length 1;
  2. after every insertion, the fixed rows are the fixed rows of the object as it was built (to 1e-15), and
     allNrms times the unscaled rows gives allConstraints;
  3. the result is the object built with all the hyperplanes at once: same allConstraints, same N, the same
     constraints (as a set of rows) for the region of each of 400 points;
  4. the slack of regionInteriorPoint is a distance: equal to the largest ball of the region computed from rows
     scaled here (to 1e-9), also for the region between two close parallel hyperplanes;
  5. normalize=2.5 gives normals of length 2.5, with the same behaviour;
  6. without normalize (None) insertHyperplane leaves the rows unscaled, as before.

Usage: python3 tests/test_normalize_insert.py
"""
import sys, os, itertools
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import region_helpers

failures = []
def check(name, cond, detail=''):
    print(f'{"PASS" if cond else "FAIL"}  {name}' + ('' if cond or detail == '' else f'   [{detail}]'))
    if not cond:
        failures.append(name)

d = 3
scales = np.array([2.0, 0.5, 3.0, 1.0, 0.25, 7.0]).reshape(-1, 1)
fA = scales * np.vstack([np.eye(d), -np.eye(d)]); fb = scales * (-np.ones((2 * d, 1)))          # the box [-1,1]^3
anchor = np.array([[0.11], [-0.07], [0.05]])
# hyperplanes a x >= b (rows of nA, nb); the last three are inserted
nA = np.array([[1.0, 0.3, -0.2], [-0.004, 0.003, 0.001], [30.0, -20.0, 17.0], [2.0, 0.6, -0.4], [0.5, 0.5, -1.0]])
nb = np.array([[0.4], [0.0011], [3.0], [0.8], [0.0]])
nb[4, 0] = float(nA[4] @ anchor.flatten())             # through the anchor point
nb[3, 0] = 2.0 * nb[0, 0]                              # row 3 is row 0 times 2: a duplicate hyperplane
N0 = 2

def normsOf(M):
    return np.linalg.norm(M[:, 1:], axis=1)

def ballRadius(H):
    # the largest ball in {x : c + a x >= 0}, from rows scaled here to unit normals
    Hn = H / np.linalg.norm(H[:, 1:], axis=1, keepdims=True)
    st, sol = region_helpers.findInteriorPointFull(Hn)
    return None if st != 'optimal' or sol is None else float(np.array(sol).flatten()[-1])

for cls in (region_helpers.flipConstraints, region_helpers.flipConstraintsReducedMin):
    nm = cls.__name__
    for nrmVal in (1.0, 2.5):
        tag = f'{nm}, normalize={nrmVal}'
        obj = cls(nA[:N0], nb[:N0], anchor, fA=fA, fb=fb, normalize=nrmVal)
        fixed0 = obj.allConstraints[obj.allN:, :].copy()
        rawFixed = np.hstack([-fb, fA])
        okUnit, okFixed, okNrms, detail = True, True, True, ''
        for i in range(N0, nA.shape[0]):
            obj.insertHyperplane(nA[i], nb[i, 0])
            for M, what in ((obj.allConstraints, 'allConstraints'), (obj.constraints, 'constraints')):
                if not np.allclose(normsOf(M), nrmVal, rtol=1e-13, atol=0):
                    okUnit = False; detail += f' after insertion {i}: norms of {what} {normsOf(M).tolist()};'
            if not np.allclose(obj.allConstraints[obj.allN:, :], fixed0, rtol=1e-15, atol=1e-15):
                okFixed = False
            raw = np.vstack([np.hstack([-obj.nb, obj.nA]), rawFixed])
            if obj.allNrms.shape[0] != raw.shape[0] or not np.allclose(obj.allNrms * raw, obj.allConstraints, rtol=1e-13, atol=1e-15):
                okNrms = False
        check(f'{tag}: after every insertion all rows have normals of length {nrmVal}', okUnit, detail)
        check(f'{tag}: the fixed rows stay as the object was built with them', okFixed, np.abs(obj.allConstraints[obj.allN:, :] - fixed0).max())
        check(f'{tag}: allNrms times the unscaled rows is allConstraints', okNrms)

        ref = cls(nA, nb, anchor, fA=fA, fb=fb, normalize=nrmVal)
        same = obj.allN == ref.allN and obj.N == ref.N and np.allclose(np.abs(obj.allConstraints), np.abs(ref.allConstraints), rtol=1e-13, atol=1e-15)
        # (the sign of the row through the anchor is chosen by a tie rule in both; compare regions as sets of
        # half-spaces through points instead of row by row)
        rng = np.random.default_rng(0)
        X = rng.uniform(-1.0, 1.0, size=(d, 400))
        def label(o, x):
            return tuple(int(v) for v in np.nonzero(o.constraints[:o.N, 0] + o.constraints[:o.N, 1:] @ x < 0)[0])
        okReg = same
        if same:
            for j in range(X.shape[1]):
                H1 = obj.getRegionConstraints(label(obj, X[:, j]), allN=False); H2 = ref.getRegionConstraints(label(ref, X[:, j]), allN=False)
                # (which of two duplicate hyperplanes stands for both differs between the two objects, and with it
                # the order of the rows: the rows are compared as a set)
                if H1.shape != H2.shape or not np.allclose(H1[np.lexsort(np.round(H1, 9).T)], H2[np.lexsort(np.round(H2, 9).T)], rtol=1e-13, atol=1e-15):
                    okReg = False; break
        check(f'{tag}: the object is the one built with all the hyperplanes at once (N = {ref.N} of {ref.allN}, regions of 400 points)', okReg and ref.N == 4 and ref.allN == 5, (obj.N, obj.allN, ref.N, ref.allN))

        if nrmVal == 1.0:
            okSlack, detail = True, ''
            for j in range(40):
                reg = label(obj, X[:, j])
                H = obj.getRegionConstraints(reg, allN=False)
                st, sol = region_helpers.findInteriorPointFull(H)
                r = ballRadius(H)
                if st != 'optimal' or r is None or abs(float(np.array(sol).flatten()[-1]) - r) > 1e-9:
                    okSlack = False; detail += f' region {reg}: {None if sol is None else np.array(sol).flatten()[-1]} vs {r};'
            check(f'{tag}: the slack of the interior-point LP on the object\'s rows is the radius of the largest ball of the region', okSlack, detail)

    # ---- a thin strip between two parallel hyperplanes with small normals: its slack is half its width ----
    w = np.array([0.003, 0.0009, 0.0]); width = 4e-8
    for viaInsert in (False, True):
        b0 = np.array([[-0.0003]]); b1 = b0 + width * np.linalg.norm(w)
        if viaInsert:
            o = cls(w.reshape(1, -1), b0, anchor, fA=fA, fb=fb, normalize=1.0); o.insertHyperplane(w, b1[0, 0])
        else:
            o = cls(np.vstack([w, w]), np.vstack([b0, b1]), anchor, fA=fA, fb=fb, normalize=1.0)
        p = o.regionInteriorPoint((1,))
        H = o.getRegionConstraints((1,), allN=False)
        s = None if p is None else float(np.min(H[:, 0] + H[:, 1:] @ p.flatten()))
        check(f'{nm}, normalize=1.0, second hyperplane {"inserted" if viaInsert else "given at construction"}: a strip of width {width:g} between hyperplanes with normals of length {np.linalg.norm(w):.2g} has an interior point of slack {0.5 * width:g}', \
                o.N == 2 and s is not None and abs(s - 0.5 * width) <= 1e-3 * width, (o.N, s))

    # ---- without normalize the rows are left as given ----
    obj = cls(nA[:N0], nb[:N0], anchor, fA=fA, fb=fb)
    fixed0 = obj.allConstraints[obj.allN:, :].copy()
    for i in range(N0, nA.shape[0]):
        obj.insertHyperplane(nA[i], nb[i, 0])
    raw = np.hstack([-obj.nb, obj.nA])
    check(f'{nm}, normalize=None: the rows are the unscaled hyperplanes and fixed constraints, before and after insertions', \
            obj.normalize is None and np.array_equal(obj.allConstraints[:obj.allN, :], raw) and np.array_equal(obj.allConstraints[obj.allN:, :], fixed0) \
            and np.allclose(np.sort(normsOf(fixed0)), np.sort(scales.flatten()), rtol=1e-14))

if len(failures) == 0:
    print('ALL TESTS PASSED')
else:
    print(f'{len(failures)} FAILED: {failures}')
    sys.exit(1)
