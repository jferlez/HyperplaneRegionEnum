"""
Test (no charm4py) of the duplicate map of flipConstraints: expandRegion, insertRedundant, getRegionConstraints and
translateRegion keep, per non-redundant hyperplane, the rows of allConstraints that are the same hyperplane
(hyperSet.expandDuplicates), instead of asking the vectorSet again for every flipped hyperplane of every region.

Checked against a reference that calls hyperSet.expandDuplicates directly, on random arrangements with fixed
constraints, duplicate hyperplanes and hyperplanes that coincide with a fixed constraint, for flipConstraints and
flipConstraintsReducedMin:
  * all four methods (and the single-hyperplane form expandRegion((k,))) for random regions, the empty region and
    the region of all hyperplanes;
  * again after every insertHyperplane (new hyperplane, duplicate of a hyperplane, duplicate of a fixed constraint),
    removeHyperplanes (with and without duplicates, both index conventions) and maskHyperplanes, each time with
    the map already in use before the change, so that a stale map would be seen;
  * after serialize()/deserialize(), after a pickle round trip and after copy(); the pickled state does not contain
    the map; an object and its copy can be changed independently.

Usage: python3 tests/test_duplicate_map.py
"""
import sys, os, pickle
from itertools import chain
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import region_helpers
from region_helpers import flipConstraints, flipConstraintsReducedMin

failures = []
COUNT = {}
def check(name, cond, detail=''):
    print(f'{"PASS" if cond else "FAIL"}  {name}{("   " + str(detail)) if detail != "" and not cond else ""}', flush=True)
    if not cond:
        failures.append(name)

rng = np.random.default_rng(0)

def randomProblem(d, m, k):
    # fixed constraints: m random half-spaces around a point q, plus a box; k hyperplanes, some special
    q = rng.uniform(-1, 1, size=(d, 1))
    A = rng.normal(size=(m, d)); A /= np.linalg.norm(A, axis=1, keepdims=True)
    b = A @ q - np.abs(rng.normal(scale=0.5, size=(m, 1))) - 0.05                  # A q >= b
    fA = np.vstack([A, np.eye(d), -np.eye(d)]); fb = np.vstack([b, -3.0 * np.ones((2 * d, 1))])
    nA = rng.normal(size=(k, d)); nb = nA @ q + rng.normal(scale=0.3, size=(k, 1))
    for i in range(k):
        kind = rng.integers(0, 6)
        if kind == 0:                # coincides with a fixed constraint (possibly rescaled / negated)
            j = rng.integers(0, fA.shape[0]); s = rng.choice([-2.0, 0.5, 1.0]); nA[i] = s * fA[j]; nb[i] = s * fb[j]
        elif kind <= 2 and i > 0:    # duplicate of an earlier hyperplane
            j = rng.integers(0, i); s = rng.choice([-1.0, 3.0, 1.0]); nA[i] = s * nA[j]; nb[i] = s * nb[j]
    return nA, nb, q, fA, fb

# ---- reference: the methods as they were before the map, written with expandDuplicates only ----
def refSel(c, reg):
    return sorted(chain.from_iterable([c.hyperSet.expandDuplicates(int(h)) for h in [c.nonRedundantHyperplanes[k] for k in reg]]))

def refExpand(c, reg):
    return sorted(set(refSel(c, reg)))

def refConstraints(c, reg, allN):
    H = c.allConstraints.copy() if allN else c.constraints.copy()
    rows = refSel(c, reg) if allN and c.N != c.allN else list(reg)
    H[rows, :] = -H[rows, :]
    return H

def refTranslate(c, reg, allN):
    regSet = np.full(c.allN, True, dtype=bool)
    regSet[list(c.flipMapSet)] = False
    sel = refSel(c, reg)
    regSet[sel] = False
    regSet[[i for i in sel if i in c.flipMapSet]] = True
    if not allN:
        regSet = regSet[c.nonRedundantHyperplanes,]
    return np.nonzero(regSet)[0]

def regions(c, n=6):
    regs = [tuple(), tuple(range(c.N))]
    for _ in range(n):
        if c.N > 0:
            regs.append(tuple(sorted(rng.choice(c.N, size=int(rng.integers(1, c.N + 1)), replace=False).tolist())))
    # the forms callers use: tuple, list, tuple of numpy integers
    out = []
    for i, r in enumerate(regs):
        out.append(r if i % 3 == 0 else (list(r) if i % 3 == 1 else tuple(np.array(r, dtype=np.int64))))
    return out

def compare(c, what):
    bad = []
    for reg in regions(c):
        exp = c.expandRegion(reg)
        if [int(i) for i in exp] != refExpand(c, reg) or not isinstance(exp, tuple): bad.append(('expandRegion', reg))
        ins = c.insertRedundant(reg)
        if [int(i) for i in ins] != refSel(c, reg) or not isinstance(ins, tuple): bad.append(('insertRedundant', reg))
        for allN in (True, False):
            if not np.array_equal(c.getRegionConstraints(reg, allN=allN), refConstraints(c, reg, allN)): bad.append(('getRegionConstraints', allN, reg))
            if not np.array_equal(c.translateRegion(reg, allN=allN), refTranslate(c, reg, allN)): bad.append(('translateRegion', allN, reg))
        COUNT['regions'] = COUNT.get('regions', 0) + 1
    for k in range(c.N):
        one = c.expandRegion((k,))
        if [int(i) for i in one] != refExpand(c, (k,)) or int(c.nonRedundantHyperplanes[k]) not in one: bad.append(('single', k))
        COUNT['single'] = COUNT.get('single', 0) + 1
    # the expanded region collapses back to the region
    if c.N > 0:
        reg = tuple(sorted(rng.choice(c.N, size=int(rng.integers(1, c.N + 1)), replace=False).tolist()))
        if tuple(int(i) for i in c.collapseRegion(c.expandRegion(reg))) != reg: bad.append(('collapse', reg))
    if len(bad) > 0:
        return [(what,) + b for b in bad[:3]]
    return []

def runCase(cls, case):
    problems = []
    d = int(rng.integers(1, 5)); m = int(rng.integers(0, 8)); k = int(rng.choice([1, 2, 4, 8, 14]))
    nA, nb, q, fA, fb = randomProblem(d, m, k)
    c = cls(nA, nb, q, fA=fA, fb=fb)
    problems += compare(c, 'constructed')
    for step in range(int(rng.integers(3, 9))):
        op = int(rng.integers(0, 7))
        if op <= 2:
            if op == 0 or c.allN == 0:      # a new hyperplane
                a = rng.normal(size=(d,)); b = float(a @ q.flatten() + rng.normal(scale=0.3))
                kind = 'new'
            elif op == 1:                   # duplicate of a hyperplane of the object
                j = int(rng.integers(0, c.allN)); s = float(rng.choice([-1.0, 2.0, 1.0]))
                a = s * c.allConstraints[j, 1:]; b = float(-s * c.allConstraints[j, 0])
                kind = 'duplicate'
            else:                           # duplicate of a fixed constraint
                j = int(rng.integers(0, fA.shape[0])); s = float(rng.choice([-1.0, 2.0, 1.0]))
                a = s * fA[j]; b = float(s * fb[j, 0])
                kind = 'fixed'
            c.insertHyperplane(a.copy(), np.float64(b))
            COUNT['insert ' + kind] = COUNT.get('insert ' + kind, 0) + 1
            problems += compare(c, f'after insert ({kind})')
        elif op <= 4 and c.N > 1:
            allN = bool(rng.integers(0, 2)); inclDup = bool(rng.integers(0, 2))
            n = c.allN if allN else c.N
            hl = sorted(rng.choice(n, size=int(rng.integers(1, min(3, n - 1) + 1)), replace=False).tolist())
            try:
                c.removeHyperplanes(list(hl), allN=allN, includeDup=inclDup)
            except Exception as e:
                problems.append(('removeHyperplanes raised', repr(e)[:80])); break
            COUNT['remove'] = COUNT.get('remove', 0) + 1
            problems += compare(c, f'after remove (allN={allN}, includeDup={inclDup})')
        elif op == 5:
            # state round trips with the map in use
            how = int(rng.integers(0, 3))
            if how == 0:
                c.serialize(); c.deserialize()
                problems += compare(c, 'after serialize/deserialize')
            elif how == 1:
                state = c.__getstate__() if hasattr(c, '__getstate__') else c.__dict__
                if isinstance(state, dict) and '_dupMapCache' in state: problems.append(('pickled state contains the map',))
                c2 = pickle.loads(pickle.dumps(c))
                problems += compare(c2, 'unpickled')
                problems += compare(c, 'original after pickling')
                c = c2
            else:
                c2 = c.copy()
                problems += compare(c2, 'copy')
                # change the copy only: the original must not see it
                a = rng.normal(size=(d,)); b = float(a @ q.flatten() + rng.normal(scale=0.3))
                c2.insertHyperplane(a.copy(), np.float64(b))
                problems += compare(c2, 'copy after insert')
                problems += compare(c, 'original after insert into its copy')
            COUNT['round trip'] = COUNT.get('round trip', 0) + 1
        elif c.N > 1:
            keep = sorted(rng.choice(c.N, size=int(rng.integers(1, c.N)), replace=False).tolist())
            c.maskHyperplanes(keep)
            COUNT['mask'] = COUNT.get('mask', 0) + 1
            problems += compare(c, 'after mask')
    return problems

for cls in (flipConstraints, flipConstraintsReducedMin):
    allProblems = []
    nCases = 400
    for case in range(nCases):
        allProblems += runCase(cls, case)
    check(f'{cls.__name__}: {nCases} random sequences of inserts, removals, masks and round trips', len(allProblems) == 0, allProblems[:4])

print(f'operations: {COUNT}')
check('the test exercised objects with duplicate hyperplanes', COUNT.get('insert duplicate', 0) > 50 and COUNT.get('insert fixed', 0) > 50 and COUNT.get('remove', 0) > 50 and COUNT.get('mask', 0) > 50)
if len(failures) == 0:
    print('ALL TESTS PASSED')
else:
    print(f'{len(failures)} FAILED: {failures}')
    sys.exit(1)
