import numpy as np
import encapsulateLP
from copy import copy, deepcopy
import posetFastCharm_numba
try:
    import vectorSet
    if callable(vectorSet.vectorSet):
        pass
    else:
        raise ImportError(f'VectorSet Import failed')
except Exception as e:
    import vectorSet.vectorSet as vectorSet
from itertools import chain
import bisect
import warnings

class flipConstraints:

    # fSet: optionally, the vectorSet of the fixed constraints, i.e. vectorSet(np.hstack((-fb, fA))) for THESE fA and
    # fb, if the caller has it already. Building that set is most of the cost of this constructor when there are
    # many fixed constraints and few hyperplanes, and it is the same set for every object with the same fixed
    # constraints (e.g. the cells of several functions on one region). The set is not copied: the objects that
    # were given it share it, so none of them may change it.
    def __init__(self, nA, nb, pt, fA=None, fb=None, tol=1e-9,rTol=1e-9, normalize=None, debug=False, fSet=None):
        if not normalize is None and not ( type(normalize) is float and normalize > 0.0 ):
            raise ValueError('normalize option must be None or a float > 0.0')
        v = nA @ pt
        v = v.flatten() - nb.flatten()
        # A hyperplane through pt (within tol) has no side that contains pt, so one is chosen for it by _tieSigns
        # (the same rule as in insertHyperplane). pt is then moved into the interior of the root region below, so
        # that the anchor is never left on a hyperplane.
        self.flipMapN = np.where(v < -tol,-1,1)
        ties = np.nonzero(np.abs(v) <= tol)[0]
        if len(ties) > 0:
            self.flipMapN[ties] = self._tieSigns(nA[ties,:], pt, fA=fA, fb=fb, tol=tol, rTol=rTol)
        self.flipMapSetNP = np.nonzero(self.flipMapN < 0)[0]
        self.flipMapSet = frozenset(self.flipMapSetNP)
        self.nA = np.diag(self.flipMapN) @ nA
        self.nb = np.diag(self.flipMapN) @ nb
        if np.any( np.abs(v) <= tol ):
            updatePoint = True
        else:
            updatePoint = False
        self.N = len(nA)
        self.allN = self.N
        self.d = len(fA[0]) if fA is not None else len(nA[0])
        self.pt = pt
        self.tol = tol
        self.rTol = rTol
        self.normalize = normalize
        self.lastRemoval = None

        if (fA is not None) and (fb is not None):
            v = fA @ pt
            v = v.flatten() - fb.flatten()
            if len(np.flatnonzero(v<-tol)) > 0:
                raise ValueError('Supplied point must satisfy all specified \'fixed\' constraints -- i.e. fA @ pt >= fb !')
            self.fA = fA
            self.fb = fb
            # create a vector set for the fixed constraints (unless the caller supplied it)
            if fSet is None:
                self.fSet = vectorSet.vectorSet( np.hstack((-1*self.fb,self.fA)) )
            else:
                if not isinstance(fSet, vectorSet.vectorSet) or fSet.N != self.fA.shape[0] or fSet.d != self.fA.shape[1] + 1:
                    raise ValueError('fSet must be the vectorSet of the fixed constraints, vectorSet(np.hstack((-fb, fA)))')
                if fSet.serialized:
                    fSet.deserialize()
                self.fSet = fSet
            self.allConstraints = np.vstack( ( np.hstack((-1*self.nb,self.nA)), self.fSet.getUniqueRows() ) )

        else:
            self.fA = None
            self.fb = None
            self.allConstraints = np.hstack((-self.nb,self.nA))
            self.fSet = None

        self.allNrms = np.ones((self.allConstraints.shape[0],1),dtype=np.float64)
        if not normalize is None:
            self._checkNormals(self.allConstraints, self.allN)
            self.allNrms = self.normalize / np.linalg.norm(self.allConstraints[:,1:],axis=1).reshape(-1,1)
            self.allConstraints = self.allNrms * self.allConstraints
        else:
            self.normalize = None
        self.nrms = self.allNrms

        # Create a vector set for the main hyperplanes
        if self.N > 0:
            self.hyperSet = vectorSet.vectorSet(self.allConstraints[:self.N,:])
        else:
            # hack to create an empty vectorset
            self.hyperSet = vectorSet.vectorSet(np.ones(self.d+1,dtype=np.float64).reshape(-1,self.d+1))
            self.hyperSet.removeRow(idxOrigOrder=0)

        # self.root = bytearray( np.packbits(np.full(self.N,0,dtype=bool),bitorder='little') )
        # self.root = int.from_bytes(self.root, 'little')
        self.root = tuple()
        self.constraints = self.allConstraints
        self.nonRedundantHyperplanes = np.array(self.hyperSet.uniqRowIdx,dtype=np.int64) if self.fSet is None \
                                                            else np.array(self.hyperSet.subtractSet(self.fSet),dtype=np.int64)
        self.N = len(self.nonRedundantHyperplanes)
        if debug and self.N < self.allN:
            print(f'WARNING: some hyperplanes are duplicates or correspond to fixed boundary hyperplanes!')
        self.constraints = np.vstack([ self.constraints[self.nonRedundantHyperplanes,:], self.constraints[self.allN:,:]])
        if updatePoint:
            self.pt = findInteriorPoint( self.constraints, tol=self.tol, rTol=self.rTol )
            if debug: print(f'\nWARNING: Perturbing provided initial point to:\n{self.pt}\n')
            assert not self.pt is None, f'Unable to update anchor point to interior of root region!'
        self.nrms = np.vstack([ self.nrms[self.nonRedundantHyperplanes,], self.nrms[self.allN:,] ])
        self.redundantFlips = np.full(self.allN,-1,dtype=np.int64)
        self.redundantFlips[self.nonRedundantHyperplanes,] = np.ones_like(self.nonRedundantHyperplanes,dtype=np.int64)
        self.wholeBytes = self.N // 8
        self.tailBits = self.N % 8
        self.wholeBytesAllN = self.allN // 8
        self.tailBitsAllN = self.allN % 8
        self.rebasePt = None
        self.baseN = None

    # Orientation (+1: as given, -1: negated) of hyperplanes that pass through the point pt; A holds their normals,
    # one per row.
    #
    # The side chosen for all of them is that of ONE point next to pt:  pt + e*(1, e, e^2, ...)  for an
    # infinitesimal e > 0 (a lexicographic perturbation of pt). For that point, a.x - b has the sign of the first
    # non-zero entry of the normal a, so each hyperplane is oriented such that this entry is positive. Hence:
    #   * no hyperplane is left undecided (a normal has a non-zero entry), whatever its direction;
    #   * the chosen sides always have a full-dimensional intersection, the cell that contains that point, however
    #     many hyperplanes pass through pt (the sides "as given" need not: three lines through a point in the plane
    #     leave 6 of the 8 sign patterns);
    #   * the cell does not depend on how the hyperplanes are written: negating, scaling or reordering the rows,
    #     or giving a hyperplane twice, selects the same cell.
    # If pt lies on the boundary of the fixed constraints, the point above may be outside of them, so pt is first
    # moved towards an interior point w of the fixed constraints:  pt + e*((w - pt) + e*(1, e, e^2, ...)). A
    # hyperplane is then oriented by the sign of a.(w - pt), and by the rule above only if that is zero.
    #
    # An entry of a normal counts as zero if it is within rTol of zero relative to the largest entry of that normal
    # (so that x0 - x4 = 0 computed as 1e-17*x0 + ... is not oriented by rounding noise). A zero normal (a
    # constant "constraint", only possible without normalization) has no side to choose and is left as given.
    #
    # NB: this makes the choice well defined for one object. It does NOT make region labels comparable between
    # objects: each object moves its own anchor afterwards, and insertHyperplane orients later hyperplanes by that
    # moved anchor. Labels are translated between objects with setRebase/rebaseRegion.
    @staticmethod
    def _tieSigns(A, pt, fA=None, fb=None, tol=1e-9, rTol=1e-9):
        A = np.asarray(A, dtype=np.float64).reshape(-1, np.asarray(pt).size)
        signs = np.ones((A.shape[0],), dtype=np.int64)
        if A.shape[0] == 0:
            return signs
        with np.errstate(invalid='ignore'):
            scale = np.max(np.abs(A), axis=1)
            significant = np.abs(A) > rTol * scale.reshape(-1,1)
        hasNormal = np.any(significant, axis=1)
        first = np.argmax(significant, axis=1)
        lex = np.where(A[np.arange(A.shape[0]), first] < 0, -1, 1)
        signs[hasNormal] = lex[hasNormal]
        if fA is not None and fb is not None:
            vf = (fA @ pt).flatten() - np.asarray(fb).flatten()
            if np.any(vf <= tol):
                inner = findInteriorPoint(np.hstack([-np.asarray(fb).reshape(-1,1), fA]), tol=tol, rTol=rTol)
                if inner is not None:
                    w = inner.flatten() - np.asarray(pt).flatten()
                    side = A @ w
                    decided = hasNormal & (np.abs(side) > rTol * np.linalg.norm(A, axis=1) * np.linalg.norm(w))
                    signs[decided] = np.where(side[decided] < 0, -1, 1)
        return signs

    @staticmethod
    def _checkNormals(rows, numHypers, inserted=False):
        # A row [c, a] with a = 0 is the constraint "c >= 0": it holds everywhere or nowhere, and is not a
        # hyperplane. Normalizing it divides by ||a|| = 0 and leaves the row [+-inf, nan, ..., nan] in the
        # object, which fails much later and far from the cause (in the first LP that contains the row). Such
        # rows come from CONSTANT functions, e.g. the level set {l(x) = bound} of a constant local linear
        # function of a TLL, and have to be dealt with by the caller (TLLHypercubeReach does so for lower bound
        # verification). Without normalization (normalize=None) zero normals are accepted as before.
        # (A plain ValueError, not DegenerateHyperplane: callers catch the latter to skip a projection.)
        with np.errstate(over='ignore', invalid='ignore'):
            nrm = np.linalg.norm(rows[:,1:], axis=1)
        bad = np.nonzero(~(nrm > 0) | ~np.isfinite(nrm))[0]
        if len(bad) > 0:
            hypers = [int(i) for i in bad if i < numHypers]
            fixed = [int(i) - numHypers for i in bad if i >= numHypers]
            raise ValueError( \
                    'cannot normalize constraints with a zero (or non-finite) normal vector: ' \
                    + ('the inserted hyperplane' if inserted else (f'hyperplane(s) {hypers[:10]}{" ..." if len(hypers) > 10 else ""}' if len(hypers) > 0 else '')) \
                    + (' and ' if len(hypers) > 0 and len(fixed) > 0 else '') \
                    + (f'fixed constraint(s) {fixed[:10]}{" ..." if len(fixed) > 10 else ""}' if len(fixed) > 0 else '') \
                    + f'; first offending row [c, a] = {rows[bad[0],:].tolist()}. A zero normal is a constant constraint "c >= 0", not a' \
                    + ' hyperplane (e.g. the level set of a constant function): remove such rows before creating the constraints object,' \
                    + ' or create it with normalize=None.' \
                )

    # Called by pickle (and copy/deepcopy) instead of updating __dict__ directly. A pickle holds only the
    # attributes of an object, never the code of its class, so an object that was pickled by an older version of
    # this class comes back with the current methods and the old data; that data is brought up to date here.
    # (The vectorSet objects hyperSet and fSet upgrade themselves in the same way.)
    def __setstate__(self, state):
        self.__dict__.update(state)
        self.upgradeFromLegacy()

    # The duplicate map (see _dupRows) is a cache: it is rebuilt on demand, so it is not pickled or copied
    def __getstate__(self):
        state = self.__dict__
        if '_dupMapCache' in state:
            state = state.copy()
            del state['_dupMapCache']
        return state

    def upgradeFromLegacy(self):
        allN = self.__dict__.get('allN', None)
        redundantFlips = self.__dict__.get('redundantFlips', None)
        if allN is None or redundantFlips is None:
            return
        # Older versions of insertHyperplane did not extend redundantFlips when the new hyperplane was a
        # duplicate; the missing entries are those of the (redundant) hyperplanes that were inserted last
        if len(redundantFlips) < allN:
            self.redundantFlips = np.hstack([redundantFlips, np.full(allN - len(redundantFlips), -1, dtype=redundantFlips.dtype)])
        # ... nor did they (or the base class constructor) keep the byte lengths of "allN" regions up to date
        self.wholeBytesAllN = allN // 8
        self.tailBitsAllN = allN % 8
        hyperSet = self.__dict__.get('hyperSet', None)
        if hyperSet is not None and hyperSet.N != allN:
            # Older versions of insertHyperplane did not add duplicates of a fixed constraint to hyperSet
            warnings.warn(f'flipConstraints (legacy object): hyperSet has {hyperSet.N} rows for {allN} hyperplanes; ' \
                            + 'duplicates cannot be expanded or removed correctly for this object')

    def serialize(self):
        self.hyperSet.serialize()
        if not self.fSet is None:
            self.fSet.serialize()
        return self
    def deserialize(self):
        self.hyperSet.deserialize()
        if not self.fSet is None:
            self.fSet.deserialize()
        return self

    def copy(self):
        serialized = self.hyperSet.serialized
        self.serialize()
        retObj = deepcopy(self)
        if not serialized:
            self.deserialize()
            retObj.deserialize()
        return retObj

    def maskHyperplanes(self, hyperList, allN=False):
        try:
            hyperList = set(list(hyperList))
        except Exception as e:
            raise(ValueError('Input must be a list or list-castable object'))

        assert len(hyperList) == 0 or max(hyperList) < (self.allN if allN else self.N), f'Elements of input {hyperList} must be less than {self.allN if allN else self.N}'

        for k in range(self.allN if allN else self.N):
            idx = k if allN else self.nonRedundantHyperplanes[k]
            if not k in hyperList:
                self.redundantFlips[ idx ] = -1
        self.nonRedundantHyperplanes = np.nonzero(self.redundantFlips > 0)[0]
        self.N = len(self.nonRedundantHyperplanes)

        self.constraints = np.vstack([ self.allConstraints[self.nonRedundantHyperplanes,:], self.allConstraints[self.allN:,:]])
        self.nrms = np.vstack([ self.allNrms[self.nonRedundantHyperplanes,], self.allNrms[self.allN:,] ])
        self.wholeBytes = self.N // 8
        self.tailBits = self.N % 8

    def insertHyperplane(self,newA,newb,debug=False):
        newSign = None
        newHyperplane = np.hstack([-newb, newA])
        if not self.normalize is None:
            # (before anything is changed, so that the object stays usable if this raises)
            self._checkNormals(np.asarray(newHyperplane, dtype=np.float64).reshape(1,-1), 1, inserted=True)
        if np.abs(newA.reshape(1,-1) @ self.pt - newb) <= self.tol:
            # The new hyperplane passes through the anchor: pick its side as the constructor does (_tieSigns)
            updatePoint = True
            newSign = int(self._tieSigns(newA.reshape(1,-1), self.pt, fA=self.fA, fb=self.fb, tol=self.tol, rTol=self.rTol)[0])
        else:
            updatePoint = False
            newSign = 1 if newA.reshape(1,-1) @ self.pt >= newb else -1
        self.flipMapN = np.hstack([self.flipMapN, np.array([newSign],dtype=np.int64)])
        self.flipMapSetNP = np.nonzero(self.flipMapN < 0)[0]
        self.flipMapSet = frozenset(self.flipMapSetNP)
        # self.baseN allows us to track which hyperplanes were added using the insertHyperplane method
        if self.baseN is None:
            self.baseN = self.N
        self.nA = np.vstack([self.nA, newSign * newA])
        self.nb = np.vstack([self.nb, newSign * newb])
        if self.fA is None:
            self.allConstraints = np.hstack((-self.nb,self.nA))
        else:
            self.allConstraints = np.vstack( ( np.hstack((-1*self.nb,self.nA)), self.allConstraints[self.allN:,:] ) )

        self.allNrms = np.vstack([ self.allNrms[:self.allN,], np.array([[1]],dtype=np.float64), self.allNrms[self.allN:,] ])
        if not self.normalize is None:
            self.allNrms[self.allN,] = self.normalize / np.linalg.norm(self.allConstraints[self.allN,1:].reshape(1,-1),axis=1).reshape(-1,1)
            # Only the hyperplane rows are scaled here: they were just rebuilt from nA / nb, unscaled. The fixed
            # constraints below them were taken over from the previous allConstraints, where they are scaled
            # already (scaling them again changed them at every insertion, unless their normals had length 1).
            self.allConstraints[:self.allN+1,:] = self.allNrms[:self.allN+1,] * self.allConstraints[:self.allN+1,:]
        else:
            self.normalize = None

        self.allN += 1
        # These follow allN, whether or not the new hyperplane turns out to be redundant (i.e. a duplicate of
        # an existing hyperplane or of a fixed constraint); the new hyperplane is redundant until shown otherwise
        self.wholeBytesAllN = self.allN // 8
        self.tailBitsAllN = self.allN % 8
        self.redundantFlips = np.hstack([self.redundantFlips, np.array([-1],dtype=self.redundantFlips.dtype)])

        if debug:
            print(f'newHyperplane = {newHyperplane}; {self.fSet.isElem(newHyperplane)}')

        # hyperSet must always have one row for each of the first allN rows of allConstraints (expandDuplicates
        # and removeRow are called with those row indices), so the new row is inserted unconditionally:
        # vectorSet.insertRow keeps duplicates. It is inserted with the orientation it has in allConstraints.
        isNew = self.hyperSet.insertRow(newSign * newHyperplane)
        isFixed = (self.fSet is not None) and self.fSet.isElem(newSign * newHyperplane)
        if isNew and not isFixed:
            self.nonRedundantHyperplanes = np.array(self.nonRedundantHyperplanes.tolist() + [self.allN-1], dtype=np.int64)
            self.N = len(self.nonRedundantHyperplanes)

            self.constraints = np.vstack([ self.allConstraints[self.nonRedundantHyperplanes,:], self.allConstraints[self.allN:,:]])
            if updatePoint:
                self.pt = findInteriorPoint( self.constraints, tol=self.tol, rTol=self.rTol )
                if debug: print(f'\nWARNING: Perturbing provided initial point to:\n{self.pt} after insertion!\n')
                assert not self.pt is None, f'Unable to update anchor point to interior of root region!'
            self.nrms = np.vstack([ self.allNrms[self.nonRedundantHyperplanes,], self.allNrms[self.allN:,] ])
            self.redundantFlips = np.full(self.allN,-1,dtype=np.int64)
            self.redundantFlips[self.nonRedundantHyperplanes,] = np.ones_like(self.nonRedundantHyperplanes,dtype=np.int64)

            self.wholeBytes = self.N // 8
            self.tailBits = self.N % 8
            self.wholeBytesAllN = self.allN // 8
            self.tailBitsAllN = self.allN % 8
            return True
        else:
            return False

    def removeHyperplanes(self, hyperList, allN=False, includeDup=False):
        if not isinstance(hyperList, list) or len(hyperList) == 0:
            raise ValueError('hyperList input must be a list object with length > 0')
        N = (self.N if not allN else self.allN)
        assert all([i < N for i in hyperList]), f'All elements of hyperList must be < {N}'
        # Ensure hyperList is internally in 'allN' mode
        if not allN:
            # print(f'Input hyperList = {hyperList}')
            hyperList = self.nonRedundantHyperplanes[hyperList,].tolist()
            # print(f'Expanded hyperList = {hyperList}')
        hyperList = sorted(hyperList)
        totalRemoved = 0
        totalAdded = 0
        rootTemp = tuple(self.nonRedundantHyperplanes[self.root,])
        seq = removalSeq(N=self.N, allN=self.allN, nonRedundantHyperplanes=self.nonRedundantHyperplanes)
        while len(hyperList) > 0:
            h = hyperList.pop()
            remd, added = self.hyperSet.removeRow(h, includeDup=includeDup)
            # print(f'Removing {remd}; adding {added}')
            totalRemoved += len(remd)
            selArr = np.ones((self.allConstraints.shape[0],),dtype=np.bool_)
            selArr[remd,] = np.zeros((len(remd),),dtype=np.bool_)
            removedActive = np.any( self.redundantFlips[np.logical_not(selArr[:self.allN]),] > 0 )
            self.redundantFlips = self.redundantFlips[selArr[:self.allN],]
            # Keep nA/nb consistent with allConstraints (insertHyperplane rebuilds allConstraints from them)
            self.nA = self.nA[selArr[:self.allN],:]
            self.nb = self.nb[selArr[:self.allN],:]
            rootTemp = sorted(list(set(rootTemp) - set(remd)))
            # If a hyperplane was added back in, make sure it is counted as a non-redundant hyperplane
            # when it replaces a previously active, non-redundant hyperplane
            for idx in added:
                if removedActive:
                    self.redundantFlips[idx] = 1
                    totalAdded += 1
            seq.seq.append((remd, (added[0],) if len(added)>0 and removedActive else tuple()))
            self.allConstraints = self.allConstraints[selArr,:]
            self.allNrms = self.allNrms[selArr,]
            self.flipMapN = self.flipMapN[selArr[:self.allN],]
            self.flipMapSetNP = np.nonzero(self.flipMapN < 0)[0]
            self.flipMapSet = frozenset(self.flipMapSetNP)
            self.allN = np.count_nonzero(selArr[:self.allN])
            assert self.allN == self.hyperSet.N, f'Inconsistent removal of rows from vectorSet'
            remdSet = set(remd)
            # print(f'Remove set {remd}; hyperList pre correction {hyperList}')
            # Correct the indices of hyperList for removed rows
            if len(remd) > 0:
                # print(f'Removing {h}; pre-removal list = {hyperList} seq[-1] = {seq.seq[-1]}')
                hyperList = seq.applyRemovalSeqRaw(hyperList, seq=[seq.seq[-1]])
                # print(f'post-removal list = {hyperList}')
                # if len(added) > 0 and removedActive:
                #     hyperList.remove(added[0])
                rootTemp = seq.applyRemovalSeqRaw(rootTemp, seq=[seq.seq[-1]])
            # print(f'HyperList post correction {hyperList}')
        self.nonRedundantHyperplanes = np.nonzero(self.redundantFlips > 0)[0]
        self.root = tuple(rootTemp)
        self.N = len(self.nonRedundantHyperplanes)
        # NB: use allConstraints here (not hyperSet.getRows()): the vectorSet stores inserted hyperplanes in the
        # orientation they were inserted with, which may differ in sign from the (flipped) rows of allConstraints
        self.constraints = np.vstack([ self.allConstraints[self.nonRedundantHyperplanes,:], self.allConstraints[self.allN:,:]])
        self.nrms = np.vstack([ self.allNrms[self.nonRedundantHyperplanes,], self.allNrms[self.allN:,] ])
        self.wholeBytes = self.N // 8
        self.tailBits = self.N % 8
        self.wholeBytesAllN = self.allN // 8
        self.tailBitsAllN = self.allN % 8
        if self.rebasePt is not None:
            v = self.constraints[:self.N, 1:] @ self.rebasePt + self.constraints[:self.N, 0].reshape(-1,1)
            self.rebaseSet = frozenset(np.nonzero(v.flatten() < -self.tol)[0])
            v = self.allConstraints[:self.allN, 1:] @ self.rebasePt + self.allConstraints[:self.allN, 0].reshape(-1,1)
            self.rebaseSetAllN = frozenset(np.nonzero(v.flatten() < -self.tol)[0])
        seq.setRemovalComplete(N=self.N, allN=self.allN, nonRedundantHyperplanes=self.nonRedundantHyperplanes)
        # Update baseN... (not sure if this will work -- will have to check semantics with insertHyperplane)
        if self.baseN is not None:
            self.baseN -= totalRemoved - totalAdded
        self.lastRemoval = deepcopy(seq)
        return seq

    def applyLastRemoval(self,nodeBytesInt, allN=False):
        if self.lastRemoval is None:
            raise ValueError(f'No removals recorded.')
        if not (isinstance(nodeBytesInt, tuple) or isinstance(nodeBytesInt, bytearray) or isinstance(nodeBytesInt, list)):
            raise ValueError(f'Supplied node is not a bytearray or list-type object')
        return self.lastRemoval.applyRemovalSeq(nodeBytesInt, allN=allN)

    def filterParallel(self, vec):
        if not isinstance(vec, np.ndarray) or vec.size != self.d + 1:
            raise ValueError(f'Query vector must be a numpy array with {self.d} elements!')
        vec = vec.copy().flatten()
        pars = self.hyperSet.listParallel(vec)
        retIdenHypers = []
        retParHypers = []
        retVal = np.ones((self.N,),dtype=np.bool_)
        if pars is not None:
            # NB: the elements of nonRedundantHyperplanes and of pars[0]/pars[1] are *row indices* of hyperSet
            # (i.e. indices into allConstraints), whereas the values of uniqRowIdxSet are positions in the
            # uniqRowIdx list; these only coincide when hyperSet contains no duplicate rows.
            idenHypers = set(pars[0]) & set(self.hyperSet.uniqRowIdxSet.keys())
            parHypers = set(pars[1]) & set(self.hyperSet.uniqRowIdxSet.keys())
            for idx, i in enumerate(self.nonRedundantHyperplanes):
                if i in idenHypers:
                    retIdenHypers.append(idx)
                    retVal[idx] = False
                    # There should only be on instance of any given hyperplane represented in
                    # self.nonRedundantHyperplanes, since we're using a vectorSet there
                if i in parHypers:
                    retParHypers.append(idx)
                    retVal[idx] = False
        retIdenFHypers = []
        retParFHypers = []
        retFVal = np.ones((self.constraints.shape[0]-self.N,),dtype=np.bool_)
        if self.fSet is not None:
            pars = self.fSet.listParallel(vec)
            if pars is not None:
                idenFHypers = list(set(pars[0]) & self.fSet.uniqRowIdxSet.keys())
                if len(idenFHypers) > 0:
                    idx = self.fSet.uniqRowIdxSet[idenFHypers[0]]
                    retIdenFHypers.append(idx + self.N)
                    retFVal[idx] = False
                    # There should only be on instance of any given hyperplane represented in
                    # self.nonRedundantHyperplanes, since we're using a vectorSet there
                parFHypers = set(pars[1]) & self.fSet.uniqRowIdxSet.keys()
                for idx in [self.fSet.uniqRowIdxSet[i] for i in parFHypers]:
                    retParFHypers.append(idx + self.N)
                    retFVal[idx] = False
        return retIdenHypers + retIdenFHypers, retParHypers + retParFHypers, list(np.nonzero(retVal)[0]) + list(self.N + np.nonzero(retFVal)[0])

    def projectConstraints(self,hyperIn,subIdx=None,regSpec=None,extraConstr=None,allN=False):
        if not isinstance(hyperIn, np.ndarray) or hyperIn.size != self.d + 1:
            raise ValueError(f'Projection hyperplane vector must be a numpy array with {self.d} elements!')
        hyper = hyperIn.copy().flatten()

        idenHypers, parHypers, diffHypers = self.filterParallel(hyper)
        origParHypers = parHypers

        if regSpec is None:
            H = self.constraints.copy()
        else:
            if isinstance(regSpec,bytearray):
                nodeBytes = tuple(self.bytesToList(regSpec,allN=allN))
            else:
                nodeBytes = regSpec
            if allN:
                nodeBytes = self.collapseRegion( regSpec )
            H = self.constraints.copy()
            H[nodeBytes,:] = -H[nodeBytes,:]

        # Test each parallel hyperplane to see if it is compatible with (on the correct side of)
        # the projection constraint
        testPt = -(hyperIn[0] / np.linalg.norm(hyperIn[1:])**2) * hyperIn[1:].reshape(-1,1)
        # NB: without a region specification, the orientation of the (non-fixed) arrangement hyperplanes in H is
        # that of the root region, which says nothing about feasibility: a hyperplane parallel to an existing
        # arrangement hyperplane is still valid on *either* side of it. So only test the fixed constraints here.
        parTest = parHypers if regSpec is not None else [p for p in parHypers if p >= self.N]
        unsatPars = np.any( ( -H[parTest,1:] @ testPt > H[parTest,0].reshape(-1,1) + self.tol ).flatten() )
        H = H[diffHypers,:]

        extraDiffHypers = None
        unsatParsExtra = []
        if extraConstr is not None:
            extraSet = vectorSet.vectorSet( extraConstr )
            extraSetRows = extraSet.getUniqueRows()
            pars = extraSet.listParallel(hyper)
            retIdenHypers = []
            retParHypers = []
            retVal = np.ones((extraSet.Nunique,),dtype=np.bool_)
            if pars is not None:
                retParHypers = list(pars[0])
                retIdenHypers = list(pars[1])
                eIdenHypers = set(pars[0])
                eParHypers = set(pars[1])
                extraDiffHypers = sorted(list( (set(range(extraSet.Nunique))-eIdenHypers)-eParHypers ))
                # Test each parallel hyperplane to see if it is compatible with (on the correct side of)
                # the projection constraint
                unsatParsExtra = np.any( ( -extraSetRows[retParHypers,1:] @ testPt > extraSetRows[retParHypers,0].reshape(-1,1) + self.tol ).flatten() )
                if len(extraDiffHypers) > 0 and unsatParsExtra:
                    H = np.vstack([H,extraConstr[extraDiffHypers,:].reshape((len(extraDiffHypers),extraConstr.shape[1]))])
            else:
                H = np.vstack([H,extraConstr])

        return ( projectConstraints(H, hyper, subIdx=subIdx) + (diffHypers, extraDiffHypers) ) if not unsatPars and not unsatParsExtra else None

    # This method returns flips of the hyperplanes *as provided* to obtain the region
    # specified by nodeBytes.
    # This is useful when you don't just care about the region specification but the
    # hyperplanes themselves, as in e.g. FastBATLLNN (there the sign of the hyperplanes
    # means something for the output of the TLL).
    def translateRegion(self,nodeBytesInt, allN=True):
        if isinstance(nodeBytesInt,bytearray):
            nodeBytes = tuple(self.bytesToList(nodeBytesInt))
        else:
            nodeBytes = nodeBytesInt
        regSet = np.full(self.allN, True, dtype=bool)
        regSet[tuple(self.flipMapSet),] = np.full(len(self.flipMapSet),False,dtype=bool)
        # sel = self.nonRedundantHyperplanes[nodeBytes,]
        sel = np.array(sorted(self._expandRows(nodeBytes)),dtype=np.int64)
        regSet[sel,] = np.full(len(sel),False,dtype=bool)
        unflipped = posetFastCharm_numba.is_in_set(self.flipMapSetNP,sel.tolist())
        regSet[unflipped,] = np.full(len(unflipped),True,dtype=bool)
        if not allN:
            regSet = regSet[self.nonRedundantHyperplanes,]
        return np.nonzero(regSet)[0]

    # This method accepts region specifications *relative* to the original flipping
    # (i.e. flipped so that self.pt is on the positive side of all hyperplanes).
    # These region specifications are the ones output by the poset enumerator for example.
    # A point of the region nodeBytes that satisfies every constraint of the region with a slack of more than tol
    # (findInteriorPoint: the point with the largest slack, if that slack exceeds tol), or None if there is none.
    # tol, rTol: by default the tolerances of THIS object, i.e. those of whoever built it and decides with them
    # which regions exist and which side of a hyperplane a point is on (setRebase). (Until now the default of
    # findInteriorPoint, 1e-7, applied whatever the object's tolerance was, so a region that the object's user
    # holds in a table, with a slack between the two, had no interior point here.) The LP is the same for every
    # tolerance: a region that has a point at a larger tolerance gets the same point at a smaller one.
    def regionInteriorPoint(self,nodeBytes, allN=False, tol=None, rTol=None):
        return findInteriorPoint( \
                    self.getRegionConstraints(nodeBytes, allN=False), \
                    tol=(getattr(self, 'tol', 1e-9) if tol is None else tol), \
                    rTol=(getattr(self, 'rTol', 1e-9) if rTol is None else rTol) \
                )

    # This method also accepts region specifications relative to the original flipping
    # ** It will produce INCORRECT results if fed with the output of translateRegion!! **
    def getRegionConstraints(self, nodeBytesInt, allN=True):
        if isinstance(nodeBytesInt,bytearray):
            nodeBytes = tuple(self.bytesToList(nodeBytesInt))
        else:
            nodeBytes = nodeBytesInt
        H = self.allConstraints.copy() if allN else self.constraints.copy()
        # (the order of the rows to flip does not matter, and a row listed twice is still flipped once)
        regSet = self._expandRows(nodeBytes) if allN and self.N != self.allN else nodeBytes
        H[regSet,:] = -H[regSet,:]
        return H

    # This helper method is only meant to be called in getRegionConstraints above
    def insertRedundant(self, nodeBytesInt):
        # print(nodeBytesInt)
        if isinstance(nodeBytesInt,bytearray):
            nodeBytes = tuple(self.bytesToList(nodeBytesInt))
        else:
            nodeBytes = nodeBytesInt
        return tuple(sorted(self._expandRows(nodeBytes))) #tuple(self.nonRedundantHyperplanes[nodeBytes,])

    # The duplicate map: _dupRows(k) is the sorted tuple of the rows of allConstraints[:allN,:] that are the same
    # hyperplane as non-redundant hyperplane k (k itself included), i.e. hyperSet.expandDuplicates of its row.
    # expandDuplicates walks the sorted rows of the vectorSet with a vector comparison per step, and it used to be
    # called for every flipped hyperplane of every region (getRegionConstraints, expandRegion, translateRegion);
    # its answer only changes when the hyperplanes do, so it is kept here per hyperplane, filled on first use.
    # Nothing has to invalidate the cache: it is tied to the objects it was computed from. Every method that
    # changes the hyperplanes (insertHyperplane, removeHyperplanes, maskHyperplanes and the constructors of the
    # subclasses) assigns a new nonRedundantHyperplanes array or changes allN, and the cache is dropped as soon as
    # either differs (or hyperSet is another object). NB: a change of hyperSet or of the contents of
    # nonRedundantHyperplanes IN PLACE, without one of those, would not be noticed.
    def _dupMap(self):
        c = self.__dict__.get('_dupMapCache', None)
        if c is None or c[0] is not self.nonRedundantHyperplanes or c[1] != self.allN or c[2] is not self.hyperSet:
            c = (self.nonRedundantHyperplanes, self.allN, self.hyperSet, {})
            self._dupMapCache = c
        return c[3]

    def _dupRows(self, k):
        dm = self._dupMap()
        rows = dm.get(k, None)
        if rows is None:
            rows = tuple(self.hyperSet.expandDuplicates(self.nonRedundantHyperplanes[k]))
            dm[k] = rows
        return rows

    # The rows of allConstraints[:allN,:] of all the hyperplanes of a region (given as a sequence of non-redundant
    # hyperplane indices), as a list in no particular order
    def _expandRows(self, nodeBytes):
        dm = self._dupMap()
        rows = []
        for k in nodeBytes:
            r = dm.get(k, None)
            if r is None:
                r = self._dupRows(k)
            rows.extend(r)
        return rows

    # A region is labeled by the hyperplanes that separate it from the anchor point (self.pt) of THIS object, so
    # labels of two objects for the same arrangement are only comparable if their anchors lie in the same region.
    # setRebase/rebaseRegion translate labels between this object's anchor and another reference point: e.g.
    # obj.setRebase(other.pt) followed by obj.rebaseRegion(label w.r.t. other.pt) gives the label w.r.t. obj.pt
    # (and vice versa: the translation flips the hyperplanes that separate the two points, so it is its own
    # inverse). The rebase point must not lie on a hyperplane; an anchor point never does.
    def setRebase(self, rebasePoint):
        self.rebasePt = rebasePoint
        v = self.constraints[:self.N, 1:] @ self.rebasePt + self.constraints[:self.N, 0].reshape(-1,1)
        self.rebaseSet = frozenset(np.nonzero(v.flatten() < -self.tol)[0].tolist())
        v = self.allConstraints[:self.allN, 1:] @ self.rebasePt + self.allConstraints[:self.allN, 0].reshape(-1,1)
        self.rebaseSetAllN = frozenset(np.nonzero(v.flatten() < -self.tol)[0].tolist())

    def clearRebase(self):
        self.rebasePt = None
        self.rebaseSet = None
        self.rebaseSetAllN = None

    # Note that this function also converts rebased regions back to the "original" base
    def rebaseRegion(self, nodeBytesInt, allN=False):
        if self.rebasePt is None:
            return None
        if isinstance(nodeBytesInt,bytearray):
            nodeBytes = tuple(self.bytesToList(nodeBytesInt))
        else:
            nodeBytes = nodeBytesInt
        regSet = set(nodeBytes)
        rebaseSet = self.rebaseSetAllN if allN else self.rebaseSet
        doubleFlip = rebaseSet & regSet
        retTup = tuple(sorted(list( (rebaseSet - doubleFlip) | (regSet - doubleFlip) )))
        return tupToBytes(retTup, self.wholeBytesAllN if allN else self.wholeBytes, self.tailBitsAllN if allN else self.tailBits), retTup

    # def expandRegion(self, nodeBytesInt):
    #     if isinstance(nodeBytesInt,bytearray):
    #         nodeBytes = tuple(self.bytesToList(nodeBytesInt))
    #     else:
    #         nodeBytes = nodeBytesInt
    #     return nodeBytes

    # def collapseRegion(self, nodeBytesInt):
    #     if isinstance(nodeBytesInt,bytearray):
    #         nodeBytes = tuple(self.bytesToList(nodeBytesInt))
    #     else:
    #         nodeBytes = nodeBytesInt
    #     return nodeBytes
    def expandRegion(self,nodeBytesInt):
        if isinstance(nodeBytesInt,bytearray):
            nodeBytes = tuple(self.bytesToList(nodeBytesInt))
        else:
            nodeBytes = nodeBytesInt
        if len(nodeBytes) == 1:
            # (callers often ask for the duplicates of a single hyperplane; this is the stored tuple itself)
            return self._dupRows(nodeBytes[0])
        return tuple(sorted(set(self._expandRows(nodeBytes))))

    def collapseRegion(self,nodeBytesInt):
        if isinstance(nodeBytesInt,bytearray):
            nodeBytes = tuple(self.bytesToList(nodeBytesInt))
        else:
            nodeBytes = nodeBytesInt
        regSet = np.full(self.allN,False, dtype=bool)
        regSet[nodeBytes,] = np.full(len(nodeBytes),True,dtype=bool)
        return tuple(np.nonzero(regSet[self.nonRedundantHyperplanes,])[0])

    def bytesToList(self, nodeBytes, allN=False):
        return bytesToList(nodeBytes, self.wholeBytes if not allN else self.wholeBytesAllN, self.tailBits if not allN else self.tailBitsAllN)
    def tupToBytes(self, nodeBytes, allN=False):
        return tupToBytes(nodeBytes, self.wholeBytes if not allN else self.wholeBytesAllN, self.tailBits if not allN else self.tailBitsAllN)

    def computeRelativeRegion(self, nodeBytes, flips, allN=False):
        # Warning: will not check for multiple flips of the same hyperplane!
        N = self.N if not allN else self.allN
        for fl in flips:
            if fl >= N:
                raise ValueError(f'Index of hyperplane to flip must be less than {N} (invoked with allN = {self.allN})')
        if type(nodeBytes) == bytearray or type(nodeBytes) == bytes:
            boolIdxNoFlip = bytearray(copy(nodeBytes))
            for fl in flips:
                boolIdxNoFlip[fl//8] = boolIdxNoFlip[fl//8] ^ 1<<(fl % 8)
            return type(nodeBytes)(boolIdxNoFlip)
        else:
            INTrep = set(nodeBytes)
            for fl in flips:
                if fl in INTrep:
                    INTrep.remove(fl)
                else:
                    INTrep.add(fl)
            if type(nodeBytes) == np.ndarray:
                return np.array(sorted(list(nodeBytes)),dtype=nodeBytes.dtype)
            else:
                return type(nodeBytes)(INTrep)


class flipConstraintsReduced(flipConstraints):

    def __init__(self, nA, nb, pt, fA=None, fb=None, tol=1e-9,rTol=1e-9,normalize=None):
        print(f'WARNING: The class flipConstraintsReduced is deprecated, and may not work correctly!')
        super().__init__(nA, nb, pt, fA=fA, fb=fb, tol=tol, rTol=rTol, normalize=normalize)
        if self.fA is None:
            return

        mat = copy(self.constraints[(self.N-1):,:])
        self.redundantFlips = np.full(self.N,1,dtype=np.float64)
        for k in range(self.N):
            mat[0,:] = self.constraints[k,:]
            if len(lpMinHRep(mat,None,[0])) == 0:
                self.redundantFlips[k] = -1

        self.nA = np.diag(self.redundantFlips) @ self.nA
        self.nb = np.diag(self.redundantFlips) @ self.nb
        self.constraints = np.vstack( ( np.hstack((-1*self.nb,self.nA)), np.hstack((-1*self.fb,self.fA)) ) )

        self.flipMapN = self.redundantFlips * self.flipMapN
        self.flipMapSetNP = np.nonzero(self.flipMapN < 0)[0]
        self.flipMapSet = frozenset(self.flipMapSetNP)

        self.root = tuple(np.nonzero(self.redundantFlips<0)[0].tolist())
        self.allConstraints = self.constraints
        self.allN = self.N
        self.nonRedundantHyperplanes = np.arange(self.N)
        self.wholeBytes = self.N // 8
        self.tailBits = self.N % 8


class flipConstraintsReducedMin(flipConstraints):

    def __init__(self, nA, nb, pt, fA=None, fb=None, tol=1e-9,rTol=1e-9, normalize=None):
        super().__init__(nA, nb, pt, fA=fA, fb=fb, tol=tol, rTol=rTol, normalize=normalize)
        if self.fA is None:
            return

        mat = copy(self.constraints[(self.N-1):,:])
        # self.redundantFlips = np.full(self.allN,-1,dtype=np.float64)
        for k in range(self.N):
            mat[0,:] = self.constraints[k,:] # same as self.allConstraints[self.nonRedundantHyperplanes[k],:]
            if len(lpMinHRep(mat,None,[0])) == 0:
                self.redundantFlips[self.nonRedundantHyperplanes[k]] = -1
            else:
                self.redundantFlips[self.nonRedundantHyperplanes[k]] = 1
        self.nonRedundantHyperplanes = np.nonzero(self.redundantFlips > 0)[0]

        self.nrms = np.vstack([ self.allNrms[self.nonRedundantHyperplanes,].reshape(-1,1), self.allNrms[self.allN:,].reshape(-1,1) ])
        self.constraints = np.vstack( \
                                    ( \
                                        self.allConstraints[self.nonRedundantHyperplanes,:], \
                                        self.allConstraints[self.allN:,:] \
                                    ) \
                                )
        self.N = len(self.nonRedundantHyperplanes)
        self.wholeBytes = self.N // 8
        self.tailBits = self.N % 8
        self.wholeBytesAllN = self.allN // 8
        self.tailBitsAllN = self.allN % 8

        self.root = tuple()

    def insertHyperplane(self,newA,newb):
        N = self.N
        if self.baseN is None:
            self.baseN = self.N
        if super().insertHyperplane(newA,newb):
            mat = copy(self.constraints[(self.N-1):,:])
            # self.redundantFlips = np.hstack([self.redundantFlips, np.array([-1],dtype=np.int64)])
            for k in [self.N-1]:
                mat[0,:] = self.constraints[k,:]
                if len(lpMinHRep(mat,None,[0])) == 0:
                    self.redundantFlips[self.nonRedundantHyperplanes[k]] = -1
                else:
                    self.redundantFlips[self.nonRedundantHyperplanes[k]] = 1
            self.nonRedundantHyperplanes = np.nonzero(self.redundantFlips > 0)[0]

            self.nrms = np.vstack([ self.allNrms[self.nonRedundantHyperplanes,].reshape(-1,1), self.allNrms[self.allN:,].reshape(-1,1) ])
            self.constraints = np.vstack( \
                                        ( \
                                            self.allConstraints[self.nonRedundantHyperplanes,:], \
                                            self.allConstraints[self.allN:,:] \
                                        ) \
                                    )
            self.N = len(self.nonRedundantHyperplanes)
            self.wholeBytes = self.N // 8
            self.tailBits = self.N % 8
            self.wholeBytesAllN = self.allN // 8
            self.tailBitsAllN = self.allN % 8
            return True
        else:
            return False

    # def translateRegion(self,nodeBytesInt, allN=True):
    #     if isinstance(nodeBytesInt,bytearray):
    #         nodeBytes = tuple(self.bytesToList(nodeBytesInt))
    #     else:
    #         nodeBytes = nodeBytesInt
    #     regSet = np.full(self.allN, True, dtype=bool)
    #     regSet[tuple(self.flipMapSet),] = np.full(len(self.flipMapSet),False,dtype=bool)
    #     # sel = self.nonRedundantHyperplanes[nodeBytes,]
    #     sel = np.array(sorted(list(chain.from_iterable( \
    #                [ self.hyperSet.expandDuplicates(h) for h in self.nonRedundantHyperplanes[nodeBytes,] ] \
    #           ))),dtype=np.int64)
    #     regSet[sel,] = np.full(len(sel),False,dtype=bool)
    #     unflipped = posetFastCharm_numba.is_in_set(self.flipMapSetNP,sel.tolist())
    #     regSet[unflipped,] = np.full(len(unflipped),True,dtype=bool)
    #     if not allN:
    #         regSet = regSet[self.nonRedundantHyperplanes,]
    #     return np.nonzero(regSet)[0]

    # def expandRegion(self,nodeBytesInt):
    #     if isinstance(nodeBytesInt,bytearray):
    #         nodeBytes = tuple(self.bytesToList(nodeBytesInt))
    #     else:
    #         nodeBytes = nodeBytesInt
    #     regSet = np.full(self.allN,False,dtype=bool)
    #     sel = sorted(list(chain.from_iterable( \
    #                [ self.hyperSet.expandDuplicates(h) for h in self.nonRedundantHyperplanes[nodeBytes,] ] \
    #           )))
    #     for ii in sel:
    #         regSet[sel] = True
    #     return tuple(np.nonzero(regSet)[0])

    # def collapseRegion(self,nodeBytesInt):
    #     if isinstance(nodeBytesInt,bytearray):
    #         nodeBytes = tuple(self.bytesToList(nodeBytesInt))
    #     else:
    #         nodeBytes = nodeBytesInt
    #     regSet = np.full(self.allN,False, dtype=bool)
    #     regSet[nodeBytes,] = np.full(len(nodeBytes),True,dtype=bool)
    #     return tuple(np.nonzero(regSet[self.nonRedundantHyperplanes,])[0])

def byteLenFromN(N):
    return  N // 8  ,   N % 8

def recodeRegNewN(strip, reg, N):
    if isinstance(reg,tuple) or isinstance(reg,list):
        reg = tupToBytes( reg, *byteLenFromN(N) )
    if strip == 0:
        return reg, tuple(bytesToList(reg,*byteLenFromN(N))), N
    elif strip < 0:
        newN = N + strip
        assert newN >= 0, f'Can\'t remove {strip} hyperplane from a list of {N}'
        newWholeBytes, newTailBits = byteLenFromN(newN)
        newReg = reg[:(newWholeBytes + (1 if newTailBits > 0 else 0))]
        if newTailBits > 0:
            newReg[-1] = newReg[-1] & (2**newTailBits - 1)
    elif strip > 0:
        newN = N + strip
        newWholeBytes, newTailBits = byteLenFromN(newN)
        newReg = bytearray(b'\x00') *  (newWholeBytes + (1 if newTailBits != 0 else 0))
        newReg[:len(reg)] = reg[:]
    else:
        print(f'Error...')
        return None, None, None
    return newReg, tuple(bytesToList(newReg,newWholeBytes,newTailBits)), newN

# H2 is a CDD-style matrix specifying inequality constraints, and intIdx is a list of indices of inequalities to check for redundancy
# The return value is a list of indices into the list intIdx specifying which of those constraints are non-redundant
def lpMinHRep(H2,constraint_list_in,intIdx,solver='glpk',safe=False,lpObj=None,tol=1e-9,rTol=1e-9):
    if len(intIdx) == 0:
        return np.full(0,0,dtype=bool)

    if lpObj is None:
       lpObj = encapsulateLP.encapsulateLP()
       lpObj.initSolver(solver=solver)

    restricted = False if constraint_list_in is None else True

    # H2 should be a view into the CDD-formatted H matrix selected by taking boolIdx or intIdx rows thereof
    if safe:
        H = H2 if not restricted else H2[constraint_list_in[0:len(H2)],:]
    else:
        # This version of H has an extra row, that we can use for the another constraint
        H = np.vstack([H2, [H2[0,:]] ]) if not restricted else np.vstack([H2[constraint_list_in,:], [H2[0,:]] ])

    to_keep = []
    constraint_list = np.full(len(H),True,dtype=bool)
    if restricted:
        restIdxs = np.nonzero(constraint_list_in)[0]
        offsetTab = dict(zip(restIdxs,range(len(restIdxs))))
    for idx in range(len(intIdx)):
        if restricted and (not constraint_list_in[intIdx[idx]]):
            continue
        offsetIdx = intIdx[idx] if not restricted else offsetTab[intIdx[idx]]
        # You can test the current hyperplane for consideration by other means at this point
        if not safe:
            # Set the extra row to the negation of the pre-relaxed current constraint
            H[-1,:] = -H2[intIdx[idx],:]
        H[offsetIdx,0] += 1
        status, x = lpObj.runLP( \
                H2[intIdx[idx],1:], \
                -H[constraint_list,1:], \
                H[constraint_list,0], \
                lpopts = {'solver':solver, 'fallback':'glpk'} if solver != 'glpk' else {'solver':'glpk'}, \
                msgID = 'None' \
            )
        H[offsetIdx,0] -= 1

        if status != 'optimal' and (safe or status != 'primal infeasible') and status != 'dual infeasible':
            print('********************  WARNING!!  ********************')
            print('Infeasible or numerical ill-conditioning detected at node -- RESULTS MAY NOT BE ACCURATE!!')
            return [set([]), 0]
        if (safe and -H2[intIdx[idx],1:]@x < H2[intIdx[idx],0]) \
            or (not safe and (status == 'primal infeasible' or np.all(-H2[intIdx[idx],1:]@x - H2[intIdx[idx],0] <= tol + rTol * np.abs(H[:,0].reshape(-1,1))))):
            # inequality is redundant, so skip it
            constraint_list[offsetIdx] = False
        else:
            to_keep.append(idx)

    return to_keep

# H2 is a CDD-style matrix specifying inequality constraints
# Function returns an interior point to the associated region, if one exists, and None otherwise
def findInteriorPointFull(H2,allowEquality=None,solver='glpk',lpObj=None,tol=1e-7,rTol=1e-7,lpopts={}):
    lpopts = deepcopy(lpopts)
    lpopts['solver'] = solver

    if lpObj is None:
       lpObj = encapsulateLP.encapsulateLP()
       lpObj.initSolver(solver=solver,opts={'dim':(H2.shape[1])}),

    n = H2.shape[1]-1
    N = H2.shape[0]

    H = copy(H2)
    obj = np.zeros(n+1,dtype=np.float64)
    obj[n] = -1
    eqConstraints = np.ones((N,1),dtype=np.float64)
    if not allowEquality is None:
        eqConstraints[allowEquality,] = np.zeros_like(eqConstraints[allowEquality,])
    constraints = np.hstack([\
            np.hstack([H[:,0], 1.0, 0.0]).reshape(-1,1), \
            np.vstack([ \
                np.hstack([-H[:,1:], eqConstraints]), \
                -obj, \
                obj \
            ]) \
        ])
    constraints = constraints / np.linalg.norm(constraints,axis=1).reshape(-1,1)
    obj = constraints[-1,1:]
    status, sol = lpObj.runLP( \
                    obj, \
                    constraints[:,1:], \
                    constraints[:,0], \
                    lpopts = lpopts \
                )
    return status, (np.frombuffer(sol) if status=='optimal' else None)

def findInteriorPoint(H2,allowEqualityConstraints=None,solver='glpk',lpObj=None,tol=1e-7,rTol=1e-7,lpopts={}):
    status, sol = findInteriorPointFull(H2,solver=solver,lpObj=lpObj,allowEquality=allowEqualityConstraints,tol=tol,rTol=rTol,lpopts=lpopts)
    n = H2.shape[1]-1
    if status == 'optimal' and sol[-1] > tol:
        sol = np.array(sol)[:n].reshape(-1,1)
        return sol
    else:
        return None

def findInteriorPointOld(H2,solver='glpk',lpObj=None,tol=1e-7,rTol=0):
    if lpObj is None:
       lpObj = encapsulateLP.encapsulateLP()
       lpObj.initSolver(solver=solver)

    n = H2.shape[1]-1
    N = H2.shape[0]

    H = copy(H2)

    status, sol = lpObj.runLP( \
                    np.ones(n,dtype=np.float64), \
                    -H[:,1:], \
                    H[:,0], \
                    lpopts = {'solver':solver}
                )
    if status == 'optimal':

        actHypers = np.nonzero(np.isclose( -H[:,1:] @ sol , H[:,0], atol=tol, rtol=rTol))[0]
        if len(actHypers) == 0:
            return None

        origSol = np.array(sol,dtype=np.float64)
        # print(solList)
        for k in actHypers:
            # Try to get away from the kth active hyperplane
            newStatus, newSol = lpObj.runLP( \
                        -H[k,1:], \
                        -H[:,1:], \
                        H[:,0], \
                        lpopts = {'solver':'glpk'}
                    )
            if np.isclose(H[k,1:]@newSol, H[k,1:]@origSol, atol=tol, rtol=rTol):
                # We were unable to get off hyperplane k, so there is no interior point
                return None
            else:
                # Perturb kth hyperplane into interior of the region (the result is still non-empty,
                # since the set is convex, so origSol and newSol are connected by a segment in the region).
                H[k,0] = 0.5*(H[k,0] - H[k,1:] @ newSol)
        # If we were able to get away from all the active hyperplanes, then the last
        # newSol can be connected to origSol with a segment whose midpoint is in the interior
        # of the region.
        return 0.5*(newSol + origSol)

    else:
        return None


def regionBBox(H,solver='glpk',lpObj=None,tol=1e-7,rTol=1e-7,regionCheck=True):
    if lpObj is None:
       lpObj = encapsulateLP.encapsulateLP()
       lpObj.initSolver(solver=solver)
    if regionCheck:
        assert not findInteriorPoint(H,solver=solver,lpObj=lpObj,tol=tol,rTol=rTol) is None, 'H matrix specifies an empty region'
    n = H.shape[1]-1
    box = np.array([ [-np.inf, np.inf] for _ in range(n) ],dtype=np.float64)
    objective = np.zeros(n,dtype=np.float64)
    for idx in range(n):
        for direc, idx2 in [(1,0),(-1,1)]:
            objective[idx] = direc
            status, sol = lpObj.runLP( \
                    objective, \
                    -H[:,1:], \
                    H[:,0], \
                    lpopts = {'solver':solver, 'fallback':'glpk'} \
                )
            objective[idx] = 0
            box[idx,idx2] = np.array(sol).flatten()[idx]
    return box

def sampleRegion(H,solver='glpk',lpObj=None,tol=1e-7,rTol=1e-7,numSamples=10000):
    if lpObj is None:
       lpObj = encapsulateLP.encapsulateLP()
       lpObj.initSolver(solver=solver)
    box = regionBBox(H,solver=solver,lpObj=lpObj,tol=tol,rTol=rTol)
    # print(box)
    n = box.shape[0]
    retSamples = np.zeros((n,numSamples),dtype=np.float64)
    maxSamples = 0
    while maxSamples < numSamples:
        diff = box[:,1].reshape(-1,1) - box[:,0].reshape(-1,1)
        summ = box[:,1].reshape(-1,1) + box[:,0].reshape(-1,1)
        samps = diff * np.random.random((n,numSamples)) + 0.5 * summ - 0.5 * diff
        locs = np.nonzero(np.all(-H[:,1:] @ samps - H[:,0].reshape(-1,1) <= 0,axis=0))[0]
        newMaxSamples = min(maxSamples + len(locs),numSamples)
        locs = locs[:(newMaxSamples - maxSamples)]
        retSamples[:,maxSamples:newMaxSamples] = samps[:,locs]
        maxSamples = newMaxSamples
    return retSamples

class DegenerateHyperplane(ValueError): pass

def projectConstraints(H,hyperIn,subIdx=None,tol=1e-8,rTol=1e-8):
    hyper = hyperIn.copy().flatten()
    hyper[1:] = -hyper[1:]
    assert H.shape[1] == hyper.shape[0]
    # assert H.shape[1] > 2, 'Projecting constraints over 1-d results in points'
    tempIdx = np.nonzero(hyper[1:])[0]
    if len(tempIdx) == 0:
        raise DegenerateHyperplane
    if subIdx is None:
        subIdx = tempIdx[0]
        # print(f'Local subIdx {subIdx}')
    else:
        assert subIdx in tempIdx
    retH = np.zeros((H.shape[0],H.shape[1]-1),dtype=np.float64)
    hyperSlice = np.zeros((hyper.shape[0]-2,),dtype=np.float64)
    hyperSlice[0:subIdx] = hyper[1:(subIdx+1)]
    hyperSlice[subIdx:] = hyper[(subIdx+2):]

    A = -H[:,1:]
    b = H[:,0]
    # A @ x <= b
    retH[:,1:(subIdx+1)] = -A[:,0:subIdx] + A[:,subIdx].reshape(-1,1) * (1/hyper[subIdx+1]) * hyperSlice[0:subIdx]
    retH[:,(subIdx+1):] = -A[:,(subIdx+1):] + A[:,subIdx].reshape(-1,1) * (1/hyper[subIdx+1]) * hyperSlice[subIdx:]
    retH[:,0] = b - A[:,subIdx] * (1/hyper[subIdx+1]) * hyper[0]
    return retH, subIdx

def liftPoint(x,hyperInT,subIdx):
    hyperIn = hyperInT.flatten()
    assert subIdx < hyperIn.shape[0] - 1, f'subIdx must be one less than the dimension of the hyperplane'
    assert len(x.shape) == 2, f'Input point(s) must be a column vector or matrix of column vectors'
    assert x.shape[0] == hyperIn.shape[0] - 2, f'Input point(s) must be in 1 dimension less than input hyperplane'
    retVal = np.zeros((hyperIn.shape[0]-1,x.shape[1]),dtype=np.float64)
    retVal[subIdx] = ( \
                            hyperIn[0] + hyperIn[1:(subIdx+1)].reshape(1,-1) @ x[:subIdx,:].reshape(-1,x.shape[1]) + \
                            hyperIn[(subIdx+2):].reshape(1,-1) @ x[subIdx:,:].reshape(-1,x.shape[1]) \
                     )/(-hyperIn[subIdx+1])
    retVal[:subIdx,:] = x[:subIdx,:]
    retVal[(subIdx+1):,:] = x[subIdx:,:]
    return retVal

# Helper functions:

# https://stackoverflow.com/questions/664014/what-integer-hash-function-are-good-that-accepts-an-integer-hash-key
def hashNodeBytes(nodeBytes):
    chunks = np.array( \
        [int.from_bytes(nodeBytes[idx:min(idx+8,len(nodeBytes))],'little') for idx in range(0,len(nodeBytes),8)], \
        dtype=np.uint64 \
        )
    p = 6148914691236517205 * np.bitwise_xor(chunks, np.right_shift(chunks,32))
    hashInt = 17316035218449499591 * np.bitwise_xor(p, np.right_shift(p,32))
    return int(np.bitwise_xor.reduce(hashInt))

def tupToBytes(INTrep, wholeBytes, tailBits):
    boolIdxNoFlip = bytearray(b'\x00') *  (wholeBytes + (1 if tailBits != 0 else 0))

    for unflipIdx in range(len(INTrep)-1,-1,-1):
        boolIdxNoFlip[INTrep[unflipIdx]//8] = boolIdxNoFlip[INTrep[unflipIdx]//8] | (1<<(INTrep[unflipIdx] % 8))

    return boolIdxNoFlip

def bytesToList(boolIdxNoFlip,wholeBytes,tailBits):
    INTrep = []
    for bIdx in range(wholeBytes + (1 if tailBits != 0 else 0)):
        for bitIdx in range(8 if bIdx < wholeBytes else tailBits):
            if boolIdxNoFlip[bIdx] & ( 1 << bitIdx):
                INTrep.append(8*bIdx + bitIdx)
    return INTrep


class removalSeq:

    def __init__(self, N=None,  allN=None, nonRedundantHyperplanes=None):
        self.N = N
        self.wholeBytes = self.N // 8
        self.tailBits = self.N % 8
        self.allN = allN
        self.wholeBytesAllN = self.allN // 8
        self.tailBitsAllN = self.allN % 8
        self.nonRedundantHyperplanes = deepcopy(nonRedundantHyperplanes)
        self.seq = []
        self.finalN = None
        self.finalAllN = None
        self.finalWholeBytes = None
        self.finalTailBits = None
        self.finalWholeBytesAllN = None
        self.finalTailBitsAllN = None
        self.finalNonRedundantHyperplanes = None
        self.collapseIdx = None

    def setRemovalComplete(self, N=None, allN=None, nonRedundantHyperplanes=None):
        self.finalN = N
        self.finalWholeBytes = self.finalN // 8
        self.finalTailBits = self.finalN % 8
        self.finalAllN = allN
        self.finalWholeBytesAllN = self.finalAllN // 8
        self.finalTailBitsAllN = self.finalAllN % 8
        self.finalNonRedundantHyperplanes = deepcopy(nonRedundantHyperplanes)
        self.redundantFlips = np.zeros((self.finalAllN,),dtype=np.bool_)
        self.redundantFlips[self.finalNonRedundantHyperplanes,] = np.ones((len(self.finalNonRedundantHyperplanes),),dtype=np.bool_)
        self.collapseIdx = -1 * np.ones((self.finalAllN,),dtype=np.int64)
        self.collapseIdx[self.finalNonRedundantHyperplanes,] = np.arange(len(self.finalNonRedundantHyperplanes))

    def applyRemovalSeq(self, nodeBytesInt, allN=False, seq=None):
        if seq is None:
            seq = self.seq
        if isinstance(nodeBytesInt,bytearray):
            nodeBytes = tuple(bytesToList(nodeBytesInt,(self.wholeBytesAllN if allN else self.wholeBytes),(self.tailBitsAllN if allN else self.tailBits)))
        else:
            nodeBytes = nodeBytesInt
        if not allN:
            nodeBytes = self.nonRedundantHyperplanes[nodeBytes,]
        retVal = tuple(self.applyRemovalSeqRaw(nodeBytes, seq=seq))
        if self.finalN is None:
            return retVal
        if not allN:
            retVal = self.collapseIdx[retVal,]
            assert np.all(retVal >= 0), f'Consistency failure! retVal = {retVal}'
            retVal = tuple(retVal)
        if isinstance(nodeBytesInt,bytearray):
            retVal = tupToBytes(retVal, self.finalWholeBytesAllN if allN else self.finalWholeBytes, self.finalTailBitsAllN if allN else self.finalTailBits)
        return retVal

    def applyRemovalSeqRaw(self, nodeBytes, seq=None):
        if seq is None:
            seq = self.seq
        nodeBytes = list(nodeBytes)
        for remd, added in seq:
            removedActive = False
            if len(nodeBytes) > 0 and len(remd) > 0:
                posN = len(nodeBytes)-1
                posR = len(remd)-1
                while posR >=0 and remd[posR] > nodeBytes[posN]:
                    posR -= 1
                # print(f'  >    {posR} {remd[posR]}; {posN} {nodeBytes[posN]}')
                while posN >= 0 and posR >= 0:
                    # print(f'  >>   {posR} {remd[posR]}; {posN} {nodeBytes[posN]}')
                    if remd[posR] <= nodeBytes[posN]:
                        if remd[posR] == nodeBytes[posN]:
                            nodeBytes.pop(posN)
                            removedActive = True
                        else:
                            nodeBytes[posN] -= posR + 1
                        posN -= 1
                    else:
                        posR -= 1
                    # print(f'  >>>  {posR} {remd[posR]}; {posN} {nodeBytes[posN]}')
            if len(added) > 0 and removedActive:
                bisect.insort_right(nodeBytes,added[0])
            # print(f' ////  after addition {nodeBytes}')
        return nodeBytes

