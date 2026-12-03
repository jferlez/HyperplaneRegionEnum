"""
Test (no charm4py) of flipConstraints.regionInteriorPoint and its tolerance.

regionInteriorPoint(region) returns the point of the region with the largest slack, if that slack exceeds a
tolerance. The tolerance is now, by default, the one the object was built with (tol, default 1e-9); it used to be
the default of findInteriorPoint, 1e-7, whatever the object's tolerance was. So a region that the object's user
works with at its own tolerance, with a slack between the two, had no interior point here (the TLL compiler's
tagMinTermRegions and FastBATLLNN's verifyLB both failed on such regions).

Arrangement: two parallel hyperplanes a = 0 and a = delta, a = x + 0.3 y + 0.1, in the box [-1,1]^2; the region
between them is a strip whose slack is delta / 2 (in the units of the rows, which are not normalised here).
Checked, for flipConstraints and flipConstraintsReducedMin:
  1. regions with a large slack: the same point as before, i.e. as findInteriorPoint with its default tolerance,
     and the same point whatever tolerance is asked for (it is one LP; the tolerance only decides whether its
     solution is returned);
  2. a strip with a slack between 1e-9 and 1e-7 (delta = 5e-8, 5e-9, 3e-9): a point is returned; it lies in the
     strip, with the slack that the LP reports; asking with tol=1e-7 returns None, as it did before;
  3. a strip with a slack below the object's tolerance (delta = 1.5e-9): None;
  4. the tolerance is the OBJECT's: built with tol=1e-6 the object has no point for a strip of slack 2.5e-8 nor for
     one of 2.5e-7, built with tol=1e-9 it has one for both; a tolerance given in the call overrides the object's
     in both directions;
  5. rTol is accepted (it has no effect on the result);
  6. an object that has lost its attribute tol (as one from a very old pickle might) uses 1e-9.

Usage: python3 tests/test_regionInteriorPoint.py
"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import region_helpers

failures = []
def check(name, cond, detail=''):
    print(f'{"PASS" if cond else "FAIL"}  {name}' + ('' if cond or detail == '' else f'   [{detail}]'))
    if not cond:
        failures.append(name)

W = np.array([1.0, 0.3]); OFFSET = 0.1
fA = np.vstack([np.eye(2), -np.eye(2)]); fb = -np.ones((4, 1)); anchor = np.zeros((2, 1))

def build(cls, delta, **kwargs):
    # hyperplanes W x >= -OFFSET and W x >= -OFFSET + delta; the anchor (a = 0.1) is on the positive side of both
    return cls(np.vstack([W, W]), np.array([[-OFFSET], [-OFFSET + delta]]), anchor, fA=fA, fb=fb, **kwargs)

def slackOf(obj, region, x):
    H = obj.getRegionConstraints(region, allN=False)
    return float(np.min(H[:, 0] + H[:, 1:] @ np.asarray(x).flatten()))

STRIP = (1,)        # a >= 0 and a <= delta

for cls in (region_helpers.flipConstraints, region_helpers.flipConstraintsReducedMin):
    nm = cls.__name__

    # ---- 1. regions with a large slack ----
    obj = build(cls, 1e-3)
    same = True; detail = ''
    for region in [(), STRIP, (0, 1)]:
        ref = region_helpers.findInteriorPoint(obj.getRegionConstraints(region, allN=False))
        pts = [obj.regionInteriorPoint(region), obj.regionInteriorPoint(region, tol=1e-7), obj.regionInteriorPoint(region, tol=1e-12), obj.regionInteriorPoint(region, allN=False, tol=1e-4, rTol=1e-4)]
        if ref is None or any([p is None or not np.array_equal(p, ref) for p in pts]):
            same = False; detail += f' region {region}: {ref} vs {pts};'
    check(f'{nm}: regions with a large slack get the point that findInteriorPoint gives, at every tolerance', same and obj.N == 2, detail)

    # ---- 2. thin strips above the object's tolerance ----
    for delta in (5e-8, 5e-9, 3e-9):
        obj = build(cls, delta)
        p = obj.regionInteriorPoint(STRIP)
        ok = obj.N == 2 and obj.tol == 1e-9 and p is not None
        if ok:
            a = float(W @ p.flatten() + OFFSET); s = slackOf(obj, STRIP, p)
            ok = (0.0 < a < delta) and abs(s - 0.5 * delta) <= 1e-3 * delta and s > obj.tol
        check(f'{nm}: delta = {delta:g} (slack {0.5 * delta:g}): the strip has an interior point, in the strip, with that slack', ok, f'N={obj.N} p={None if p is None else p.flatten().tolist()}')
        check(f'{nm}: delta = {delta:g}: asked with tol=1e-7 there is none (the old behaviour)', obj.regionInteriorPoint(STRIP, tol=1e-7) is None)
        check(f'{nm}: delta = {delta:g}: the regions on both sides keep their points', \
                all([obj.regionInteriorPoint(r) is not None and np.array_equal(obj.regionInteriorPoint(r), obj.regionInteriorPoint(r, tol=1e-7)) for r in [(), (0, 1)]]))

    # ---- 3. a strip below the object's tolerance ----
    obj = build(cls, 1.5e-9)
    check(f'{nm}: delta = 1.5e-9 (slack 7.5e-10 < tol 1e-9): the hyperplanes are distinct and the strip has no interior point', \
            obj.N == 2 and obj.regionInteriorPoint(STRIP) is None and obj.regionInteriorPoint(STRIP, tol=1e-10) is not None, f'N={obj.N}')

    # ---- 4. the tolerance is the object's ----
    res = {}
    for tol in (1e-6, 1e-9):
        for delta in (5e-8, 5e-7):
            o = build(cls, delta, tol=tol, rTol=tol)
            res[(tol, delta)] = (o.N, o.tol, o.regionInteriorPoint(STRIP) is not None if o.N == 2 else None, \
                                 (o.regionInteriorPoint(STRIP, tol=1e-9) is not None, o.regionInteriorPoint(STRIP, tol=1e-6) is not None) if o.N == 2 else None)
    check(f'{nm}: an object built with tol=1e-6 has no point for strips of slack 2.5e-8 and 2.5e-7; built with tol=1e-9 it has one for both', \
            all([res[(1e-6, d)][:3] == (2, 1e-6, False) for d in (5e-8, 5e-7)]) and all([res[(1e-9, d)][:3] == (2, 1e-9, True) for d in (5e-8, 5e-7)]), res)
    check(f'{nm}: a tolerance given in the call overrides the object\'s, in both directions', all([v[3] == (True, False) for v in res.values()]), res)

    # ---- 5./6. rTol, and an object without the attribute ----
    obj = build(cls, 5e-8)
    p = obj.regionInteriorPoint(STRIP)
    check(f'{nm}: rTol is accepted and does not change the point', np.array_equal(obj.regionInteriorPoint(STRIP, rTol=1e-3), p) and np.array_equal(obj.regionInteriorPoint(STRIP, tol=1e-9, rTol=0.0), p))
    del obj.tol
    p2 = obj.regionInteriorPoint(STRIP)
    check(f'{nm}: an object without the attribute tol uses 1e-9', p2 is not None and np.array_equal(p2, p))

if len(failures) == 0:
    print('ALL TESTS PASSED')
else:
    print(f'{len(failures)} FAILED: {failures}')
    sys.exit(1)
