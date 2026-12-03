import charm4py
from charm4py import charm, Chare, coro, Reducer, Group, Future, Array, Channel
from numpy import may_share_memory
import time
import itertools
import random
from copy import copy, deepcopy
import numpy as np
import numba as nb
from numba import njit
from numba.core import types
from numba.typed import Dict
from numba.np.unsafe.ndarray import to_fixed_tuple
from functools import partial, reduce
import operator
from region_helpers import hashNodeBytes
from collections import defaultdict, deque

XFER_CHUNK_SIZE = 1000

QUERYOP_DELETE = 1
# A batch of lookups: the query message is (QUERYOP_BATCH, tabIdx, [key, ...]), each key being what a single query
# carries after its (op, tabIdx), and the reply is ONE list with the reply of each key in order. Lookups only.
QUERYOP_BATCH = 2

class IgnoreArgClass:
    pass

ignoreArg = IgnoreArgClass()

tableStoreProperties = ['table',  'tagNametoID', 'tagIDtoName', 'maxTagID', 'freeTagIDs']

class Node():

    def __init__(self,localProxy, storePe, parentChare, nodeEqualityFn, tagIDtoName, tagNametoID, lsb,msb,nodeBytes,N, \
            originPe, face, witness, adj, tags, *args):
        self.lsbHash = lsb
        self.msbHash = msb
        self.nodeBytes = nodeBytes
        self.N = N
        self.localProxy = localProxy
        self.storePe = storePe
        self.parentChare = parentChare
        self.originPe = originPe
        self.face = set(face)
        self.witness = witness
        self.nodeEqualityFn = nodeEqualityFn
        self.tagIDtoName = tagIDtoName
        self.tagNametoID = tagNametoID
        self.adj = {} if adj is None else adj
        # tags=None behavior should be different for update methods
        self.tags = set() if tags is None else tags
        self.payload = args[0] if len(args) > 0 else None
        self.allowUpdateReseed = False

    def copy(self,tagIDtoName=ignoreArg,tagNametoID=ignoreArg):
        if isinstance(tagIDtoName,IgnoreArgClass):
            tagIDtoName = self.tagIDtoName
        if isinstance(tagNametoID,IgnoreArgClass):
            tagNametoID = self.tagIDtoName
        cl = type(self)
        return cl( \
                  self.localProxy, self.storePe, self.parentChare, self.nodeEqualityFn, tagIDtoName, tagNametoID, \
                  self.lsbHash, self.msbHash, copy(self.nodeBytes),self.N, self.originPe, deepcopy(self.face), deepcopy(self.witness), \
                  deepcopy(self.adj), deepcopy(self.tags), deepcopy(self.payload) \
                )

    def __hash__(self):
        return self.msbHash

    def __eq__(self,other):
        if type(other) == type(self.nodeBytes):
            return self.nodeEqualityFn(self.nodeBytes, other)
        elif isinstance(other,Node):
            return self.N == other.N and self.nodeEqualityFn(self.nodeBytes, other.nodeBytes)
        else:
            return False

    def asImmutableKey(self):
        if type(self.nodeBytes) == bytearray:
            return bytes(self.nodeBytes)
        else:
            return self.nodeBytes

    def tagTableRestore(self):
        return self.tags

# Vertex Node equality check
@njit( \
    types.int64[::1] \
    ( \
        types.float64[:,::1], \
        types.float64[::1], \
        types.float64[:,::1], \
        types.int64[::1] \
    ), \
    cache=True \
)
def vertexNodeDecode(H,H0close,aSol,aList):
    diff = (-H[:,1:] @ aSol).flatten() - H[:,0]
    flipIdxsA = ( diff > -H0close).flatten().astype(np.bool_)
    activeFlips = np.nonzero((np.abs(diff) <= H0close).flatten())[0]
    flipIdxsA[activeFlips] = np.zeros(activeFlips.shape,dtype=np.bool_)
    flipIdxsA[aList] = np.ones(aList.shape,dtype=np.bool_)
    return np.nonzero(flipIdxsA)[0]

def vertexNodeEquality(H,H0close,wholeBytes,tailBits,a,b):
    result = None
    for reg in [a,b]:
        if type(reg) == tuple and len(reg) == 2 and type(reg[1]) == tuple:
            INTrep = tuple(vertexNodeDecode(H,H0close,reg[0],np.array(reg[1],dtype=np.int64)).tolist())
        elif type(reg) == bytearray:
            INTrep = []
            for bIdx in range(wholeBytes + (1 if tailBits != 0 else 0)):
                for bitIdx in range(8 if bIdx < wholeBytes else tailBits):
                    if boolIdxNoFlip[bIdx] & ( 1 << bitIdx):
                        INTrep.append(8*bIdx + bitIdx)
            INTrep = tuple(INTrep)
        else:
            INTrep = reg

        result = INTrep if result is None else (result == INTrep)

    return result

def Join(contribs):
    return list(itertools.chain.from_iterable(contribs))
Reducer.addReducer(Join)

class HashWorker(Chare):

    def __init__(self,nodeConstructor,localVarGroup,parentProxy,pes,feederPEs,overlapPEs,trackProperties=None):
        self.hashPElist = pes
        self.feederPElist = feederPEs
        self.overlapPElist = overlapPEs
        self.hashChannelsHashEnd = []
        self.level = -1
        self.levelList = []
        self.levelDone = True
        self.tableStore = { \
                    'default':{ \
                        'table':{},\
                        'tags':defaultdict(dict), \
                        'tagIDtoName':{}, \
                        'tagNametoID':{}, \
                        'maxTagID':[0], \
                        'freeTagIDs':deque(), \
                        'properties':{} \
                    } \
                }
        self.activeTableName = 'default'
        self.table = self.tableStore['default']['table']
        self.tags = self.tableStore['default']['tags']
        self.tagIDtoName = self.tableStore['default']['tagIDtoName']
        self.tagNametoID = self.tableStore['default']['tagNametoID']
        self.freeTagIDs = self.tableStore['default']['freeTagIDs']
        self.maxTagID = self.tableStore['default']['maxTagID']
        self.localListenerActive = False
        self.localQueryListenterActive = False
        self.tableNameLUT = {0:'default'}
        self.tableNameRevLUT = {'default':0}
        self.tableNameMapMax = 1
        self.tableNameMapFree = [1]
        # Use to track the number of ready messages/status
        self.negStatusCnt = 0
        self.termStatusCnt = 0
        self.msgBufCnt = 0
        self.msgDoneCnt = self.msgBufCnt
        self.negQueryStatusCnt = 0
        self.queryBufCnt = 0
        self.queryDoneCnt = self.queryBufCnt

        self.enumListenerActive = False
        self.disableTableChanges = False
        self.mainListenerActive = False
        self.nodeConstructor = nodeConstructor
        self.nodeCalls = 0
        self.maxNodeYields = 1
        callIdx = 0
        for checkCall in ['init','update','check','tagInit','tagUpdate','tagCheckAll','tagCheckFail']:
            call = getattr(self.nodeConstructor,checkCall,None)
            if callable(call):
                self.nodeCalls += 1 << callIdx
                setattr(self,checkCall+'Dispatch',call)
            callIdx += 1
        self.localVarGroup = localVarGroup
        self.parentProxy = parentProxy
        # self.parentChannel = Channel(self,remote=self.parentProxy)
        self.loopback = Channel(self,remote=self.thisProxy[self.thisIndex])
        self.queryLoopback = Channel(self,remote=self.thisProxy[self.thisIndex])
        self.controlLoopback = Channel(self,remote=self.thisProxy[self.thisIndex])
        self.nodeEqualityFn = lambda x,y: (x == y)
        self.hashStoreMode = 1
        self.enumChannelsHashEnd = {}
        self.deferLock = False
        self.msgCounter = 0
        self.processedNodeCounter = 0
        self.hashedNodeCount = 0
        self.trackProperties = trackProperties if trackProperties is not None else []
        assert isinstance(self.trackProperties,list) and all([isinstance(p,str) for p in self.trackProperties]), f'ERROR: trackProperties must be a list of strings'
        for p in self.trackProperties:
            if getattr(self,p,None) is not None:
                raise ValueError(f'ERROR: cannot track an existing/built-in property {p}')
            else:
                setattr(self,p,None)
                self.tableStore[self.activeTableName]['properties'][p] = None
        #print(self.thisIndex)

    @coro
    def tableApplyMethod(self,method,*args):
        for ky in self.table.keys():
            methodCall = getattr(ky,method)
            methodCall(*args)

    @coro
    def setCheckDispatch(self,updateDict):
        callIdx = 0
        for checkCall in ['init','update','check','tagInit','tagUpdate','tagCheckAll','tagCheckFail']:
            if self.nodeCalls & (1 << callIdx) > 0:
                delattr(self,checkCall+'Dispatch')
                self.nodeCalls -= (1 << callIdx)
            if checkCall in updateDict:
                call = getattr(self.nodeConstructor,updateDict[checkCall],None)
                if callable(call):
                    self.nodeCalls += (1 << callIdx) if (self.nodeCalls & (1 << callIdx)) == 0 else 0
                    setattr(self,checkCall+'Dispatch',call)
                else:
                    self.nodeCalls -= (1 << callIdx) if (self.nodeCalls & (1 << callIdx)) > 0 else 0
            callIdx += 1
    @coro
    def getCheckDispatch(self):
        retVal = {}
        callIdx = 0
        for checkCall in ['init','update','check','tagInit','tagUpdate','tagCheckAll','tagCheckFail']:
            if self.nodeCalls & (1 << callIdx) > 0:
                retVal[checkCall] = getattr(self,checkCall+'Dispatch').__name__
            callIdx += 1
        return retVal

    @coro
    def newTable(self,tableName):
        if tableName in self.tableStore:
            print(f'Table name {tableName} already exists in distributed hash...')
            return False
        else:
            self.tableStore[tableName] = { \
                        'table':{}, \
                        'tags':defaultdict(dict), \
                        'tagIDtoName':{}, \
                        'tagNametoID':{}, \
                        'maxTagID':[0], \
                        'freeTagIDs':deque(), \
                        'properties':{ky: None for ky in self.trackProperties} \
                }
            #{'table':{},'tags':defaultdict(dict), 'tagIDtoName':{}, 'tagNametoID':{}, 'maxTagID':0, 'freeTagIDs':deque(), 'properties':{ky: None for ky in self.trackProperties}}
            newIdx = self.tableNameMapFree.pop()
            self.tableNameLUT[newIdx] = tableName
            self.tableNameRevLUT[tableName] = newIdx
            if len(self.tableNameMapFree) == 0:
                self.tableNameMapMax += 1
                self.tableNameMapFree.append(self.tableNameMapMax)
            return True
    @coro
    def isTable(self,tableName):
        if tableName in self.tableStore:
            return True
        else:
            return False
    @coro
    def getActiveTable(self):
        return self.activeTableName
    @coro
    def getTabIdx(self,tableName=None):
        if tableName is None:
            tableName = self.activeTableName
        return self.tableNameRevLUT[tableName]
    @coro
    def activateTable(self,tableName):
        if self.localListenerActive or self.localQueryListenterActive or self.mainListenerActive or self.disableTableChanges or self.enumListenerActive:
            raise ValueError(f'Table operations are in progress. Changing tables is not supported')
            return False
        if not tableName in self.tableStore:
            raise ValueError(f'Table {tableName} does not exist')
            return False
        else:
            for p in self.trackProperties:
                # Copy tracked properties back to the dictionary associated with the previous table
                self.tableStore[self.activeTableName]['properties'][p] = getattr(self,p,None)
                # set those same properties from the newly activated table
                setattr(self,p,self.tableStore[tableName]['properties'][p])
            self.table = self.tableStore[tableName]['table']
            self.tags = self.tableStore[tableName]['tags']
            self.tagIDtoName = self.tableStore[tableName]['tagIDtoName']
            self.tagNametoID = self.tableStore[tableName]['tagNametoID']
            self.freeTagIDs = self.tableStore[tableName]['freeTagIDs']
            self.maxTagID = self.tableStore[tableName]['maxTagID']
            self.activeTableName = tableName
            self.levelList = []
            self.level = -1
            return True
    @coro
    def copyTable(self,src=None,dest=None):
        if not isinstance(src,str) or not isinstance(dest,str):
            print(f'Must specify a source and destination as strings')
            return False
        elif not src in self.tableStore:
            print(f'Source table {src} doesn\'t exist')
            return False
        elif src == dest:
            print(f'Source and destination must be different tables')
            return False
        elif self.localListenerActive or self.localQueryListenterActive or self.mainListenerActive or self.disableTableChanges or self.enumListenerActive \
                and self.activeTableName == src or  self.activeTableName == dest:
            print(f'Table operations are in progress, and either the source or destination is the active table. Changing tables is not permitted at this time')
            print(f'self.localListenerActive = {self.localListenerActive}; self.localQueryListenterActive = {self.localQueryListenterActive}; self.mainListenerActive = {self.mainListenerActive}; self.disableTableChanges = {self.disableTableChanges}')
            return False
        else:
            if not dest in self.tableStore:
                newIdx = self.tableNameMapFree.pop()
                self.tableNameLUT[newIdx] = dest
                self.tableNameRevLUT[dest] = newIdx
                if len(self.tableNameMapFree) == 0:
                    self.tableNameMapMax += 1
                    self.tableNameMapFree.append(self.tableNameMapMax)
            self.tableStore[dest] = { \
                                        'table': {}, \
                                        'tags':defaultdict(dict), \
                                        'tagIDtoName':deepcopy(self.tableStore[src]['tagIDtoName']), \
                                        'tagNametoID':deepcopy(self.tableStore[src]['tagNametoID']), \
                                        'maxTagID':copy(self.tableStore[src]['maxTagID']), \
                                        'freeTagIDs':deepcopy(self.tableStore[src]['freeTagIDs']), \
                                        'properties':{ ky: None for ky in self.trackProperties } \
                                    }
            newTagIDtoName = self.tableStore[dest]['tagIDtoName']
            newTagNametoID = self.tableStore[dest]['tagNametoID']
            self.tableStore[dest]['table'] = { \
                                                (nTab:=val['ptr'].copy(tagIDtoName=newTagIDtoName,tagNametoID=newTagNametoID)) : {'checked':val['checked'],'ptr':nTab} \
                                                for ky,val in self.tableStore[src]['table'].items()
                                               }
            for tg in self.tableStore[src]['tags'].keys():
                self.tableStore[dest]['tags'][tg] = { \
                                                    ( nTab:=self.tableStore[dest]['table'][ky]['ptr'] ) : {'ct':deepcopy(val['ct']), 'ptr':nTab} \
                                                    for ky,val in self.tableStore[src]['tags'][tg].items() \
                                                    }
            for p in self.tableStore[src]['properties'].keys():
                self.tableStore[dest]['properties'][p] = deepcopy(self.tableStore[src]['properties'][p])
            if dest == self.activeTableName:
                self.table = self.tableStore[dest]['table']
                self.tags = self.tableStore[dest]['tags']
                self.tagIDtoName = self.tableStore[dest]['tagIDtoName']
                self.tagNametoID = self.tableStore[dest]['tagNametoID']
                self.freeTagIDs = self.tableStore[dest]['freeTagIDs']
                self.maxTagID = self.tableStore[dest]['maxTagID']
            # print(f'\n\n++++++++++++++++++++\n{self.tableStore[src]}\n\n{self.tableStore[dest]}')
            return True
    @coro
    def deleteTable(self,tableName):
        if not tableName in self.tableStore:
            print(f'Specified table cannot be deleted because it doesn\'t exist')
            return False
        elif self.localListenerActive or self.localQueryListenterActive or self.mainListenerActive or self.disableTableChanges or self.enumListenerActive \
                and tableName == self.activeTableName:
            print(f'Cannot delete table because it is active and table operations are in progress')
            return False
        else:
            del self.tableStore[tableName]['table']
            del self.tableStore[tableName]['tags']
            for p in self.tableStore[tableName]['properties'].keys():
                del self.tableStore[tableName]['properties'][p]
            del self.tableStore[tableName]['properties']
            del self.tableStore[tableName]
            newIdx = self.tableNameRevLUT[tableName]
            del self.tableNameLUT[newIdx]
            del self.tableNameRevLUT[tableName]
            self.tableNameMapFree.append(newIdx)
            if len(self.tableStore) == 0:
                self.tableStore['default'] = { \
                        'table':{}, \
                        'tags':defaultdict(dict), \
                        'tagIDtoName':{}, \
                        'tagNametoID':{}, \
                        'maxTagID':[0], \
                        'freeTagIDs':deque(), \
                        'properties':{ky: None for ky in self.trackProperties} \
                }
                # {'table':{},'tags':defaultdict(dict), 'tagIDtoName':{}, 'tagNametoID':{}, 'maxTagID':0, 'freeTagIDs':deque(), 'properties':{ky:None for ky in self.trackProperties} }
                self.tableNameLUT = {0:'default'}
                self.tableNameRevLUT = {'default':0}
                self.tableNameMapFree = [1]
                self.tableNameMapMax = 1
                self.activeTableName = 'default'
                self.table = self.tableStore['default']['table']
                self.tags = self.tableStore['default']['tags']
                self.tagIDtoName = self.tableStore['default']['tagIDtoName']
                self.tagNametoID = self.tableStore['default']['tagNametoID']
                self.freeTagIDs = self.tableStore['default']['freeTagIDs']
                self.maxTagID = self.tableStore['default']['maxTagID']
            if tableName == self.activeTableName:
                for ky in self.tableStore.keys():
                    self.activeTableName = ky
                    self.table = self.tableStore[ky]['table']
                    self.tags = self.tableStore[ky]['tags']
                    self.tagIDtoName = self.tableStore[ky]['tagIDtoName']
                    self.tagNametoID = self.tableStore[ky]['tagNametoID']
                    self.freeTagIDs = self.tableStore[ky]['freeTagIDs']
                    self.maxTagID = self.tableStore[ky]['maxTagID']
                    for p in self.trackProperties:
                        # set those same properties from the newly activated table
                        setattr(self,p,self.tableStore[tableName]['properties'][p])
                    break
            return True
    @coro
    def getTableNames(self):
        return frozenset(self.tableStore.keys())

    @coro
    def getTags(self,tableName=None):
        if tableName is None:
            tagNametoID = self.tagNametoID
        elif tableName in self.tableStore:
            tagNametoID = self.tableStore[tableName]['tagNametoID']
        else:
            raise ValueError(f'ERROR: table name {tableName} does not exist!')
        return list(tagNametoID.keys())
    @coro
    def addTag(self,tag,tableName=None):
        if tableName is None:
            tagNametoID = self.tagNametoID
            tagIDtoName = self.tagIDtoName
            freeTagIDs = self.freeTagIDs
            maxTagID = self.maxTagID
        elif tableName in self.tableStore:
            tagNametoID = self.tableStore[tableName]['tagNametoID']
            tagIDtoName = self.tableStore[tableName]['tagIDtoName']
            freeTagIDs = self.tableStore[tableName]['freeTagIDs']
            maxTagID = self.tableStore[tableName]['maxTagID']
        else:
            raise ValueError(f'ERROR: table name {tableName} does not exist!')
        if tag in tagNametoID:
            raise ValueError(f'ERROR: tag {tag} already exists!')
        if len(freeTagIDs) > 0:
            newTagID = freeTagIDs.pop()
        else:
            newTagID = maxTagID[0]
            maxTagID[0] += 1
        tagIDtoName[newTagID] = tag
        tagNametoID[tag] = newTagID
        return True
    @coro
    def renameTag(self, tag, newTag, tableName=None):
        if tableName is None:
            tagNametoID = self.tagNametoID
            tagIDtoName = self.tagIDtoName
            freeTagIDs = self.freeTagIDs
            maxTagID = self.maxTagID
        elif tableName in self.tableStore:
            tagNametoID = self.tableStore[tableName]['tagNametoID']
            tagIDtoName = self.tableStore[tableName]['tagIDtoName']
            freeTagIDs = self.tableStore[tableName]['freeTagIDs']
            maxTagID = self.tableStore[tableName]['maxTagID']
        else:
            raise ValueError(f'ERROR: table name {tableName} does not exist!')
        if tag not in tagNametoID:
            raise ValueError(f'ERROR: tag {tag} cannot be renamed because it doesn\'t exists!')
        if newTag in tagNametoID:
            raise ValueError(f'ERROR: new tag name {newTag} already exists!')
        tagID = tagNametoID[tag]
        del tagNametoID[tag]
        tagNametoID[newTag] = tagID
        tagIDtoName[tagID] = newTag
        return True
    @coro
    def getFirstInstancesByTag(self, tag, tableName=None):
        if tableName is None:
            tableName = self.activeTableName
        if tableName not in self.tableStore:
            raise ValueError(f'ERROR: table name {tableName} does not exist!')
        if tag not in self.tableStore[tableName]['tagNametoID']:
            raise ValueError(f'ERROR: tag {tag} cannot be renamed because it doesn\'t exists!')
        tags = self.tableStore[tableName]['tags']
        tagNametoID = self.tableStore[tableName]['tagNametoID']
        retVal = []
        for ky in tags[tagNametoID[tag]]:
            retVal.append((ky.nodeBytes, ky.N, -1, ky.face, ky.witness, ky.adj, ky.tags, ky.payload))
            break
        return retVal
    @coro
    def convertTagNamesToIDs(self, tags, tableName=None):
        if tableName is None:
            tagNametoID = self.tagNametoID
            tagIDtoName = self.tagIDtoName
            freeTagIDs = self.freeTagIDs
            maxTagID = self.maxTagID
        elif tableName in self.tableStore:
            tagNametoID = self.tableStore[tableName]['tagNametoID']
            tagIDtoName = self.tableStore[tableName]['tagIDtoName']
            freeTagIDs = self.tableStore[tableName]['freeTagIDs']
            maxTagID = self.tableStore[tableName]['maxTagID']
        else:
            raise ValueError(f'ERROR: table name {tableName} does not exist!')
        if not tags <= set(tagNametoID.keys()):
            raise ValueError(f'ERROR: tags {tags} contain contains non-existent tags!')
        return { tagNametoID[tg] for tg in tags }

    # TODO: implement delete tag, which should iterate over all nodes, and remove the correct tag ids
    @coro
    def deleteAllTags(self,tableName=None):
        if tableName is None:
            tableName = self.activeTableName
        if tableName not in self.tableStore:
            raise ValueError(f'ERROR: table name {tableName} does not exist!')
        self.tableStore[tableName]['tags'] = defaultdict(dict)
        self.tableStore[tableName]['tagNametoID'] = {}
        self.tableStore[tableName]['tagIDtoName'] = {}
        self.tableStore[tableName]['freeTagIDs'] = deque()
        self.tableStore[tableName]['maxTagID'] = [0]
        if tableName == self.activeTableName:
            self.tags = self.tableStore[tableName]['tags']
            self.tagNametoID = self.tableStore[tableName]['tagNametoID']
            self.tagIDtoName = self.tableStore[tableName]['tagIDtoName']
            self.freeTagIDs = self.tableStore[tableName]['freeTagIDs']
            self.maxTagID = self.tableStore[tableName]['maxTagID']
        for nd,val in self.tableStore[tableName]['table'].items():
            val['ptr'].tags = set()

    @coro
    def setTrackedProperty(self,p,val):
        if p not in self.trackProperties:
            raise ValueError(f'ERROR: {p} is not a tracked property.')
        setattr(self,p,val)
    @coro
    def getTrackedProperty(self,p):
        if p not in self.trackProperties:
            raise ValueError(f'ERROR: {p} is not a tracked property.')
        if getattr(getattr(self,p),'serialize',None) is not None and callable(getattr(getattr(self,p),'serialize')):
            serializeMethod = getattr(getattr(self,p),'serialize')
            serializeMethod()
        return getattr(self,p)

    @coro
    def setConstraint(self,hashStoreMode=1):
        self.hashStoreMode = 1

    @coro
    def updateNodeEqualityFn(self,fn=None,nodeType='standard',tol=1e-9,rTol=1e-9,H=None):
        if fn is not None:
            self.nodeEqualityFn = fn
        else:
            if nodeType == 'standard':
                self.nodeEqualityFn = lambda x,y: (x == y)
            elif nodeType == 'vertex':
                self.H0close = tol + rTol * np.abs(H[:,0])
                self.H = H
                self.wholeBytes = (len(self.H0close) + 7) // 8
                self.tailBits = len(self.H0close) - 8*(len(self.H0close) // 8)
                self.nodeEqualityFn = partial(vertexNodeEquality,self.H,self.H0close,self.wholeBytes,self.tailBits)
                # self.nodeEqualityFn = lambda x,y: ( np.all(np.isclose(x[0],y[0],rtol=rTol,atol=tol)) and (x[1] == y[1]) )
    @coro
    def getProxies(self):
        return self.thisProxy[self.thisIndex]
    def setPos(self,pos):
        self.pos = pos

    @coro
    def initHashChannelHashEnd(self,feederProxies):
        if not charm.myPe() in self.hashPElist:
            return
        self.feederProxies = feederProxies
        self.numFeederWorkers = len(feederProxies)
        self.hashChannelsHashEnd = [Channel(self, remote=proxy) for proxy in feederProxies]
        self.status = {}
        self.messages = {}
        self.workerDone = {}
        self.localListenerOnline = {}
        for ch in self.hashChannelsHashEnd:
            self.status[ch] = 0
            self.messages[ch] = {'msg':None, 'fut':None}
            self.workerDone[ch] = None
            self.localListenerOnline[ch] = False


    @coro
    def initQueryChannelHashEnd(self,feederProxies):
        if not charm.myPe() in self.hashPElist:
            return
        # Call this **after** establishing the hashing channels
        # self.feederProxies = feederProxies
        # self.numFeederWorkers = len(feederProxies)
        self.queryChannelsHashEnd = [Channel(self, remote=proxy) for proxy in feederProxies]
        self.queryStatus = {}
        self.queryMessages = {}
        self.queryDone = {}
        self.queryListenerOnline = {}
        for ch in self.queryChannelsHashEnd:
            self.queryStatus[ch] = 0
            self.queryMessages[ch] = {'msg':None, 'fut':None}
            self.queryDone[ch] = None
            self.queryListenerOnline[ch] = False

    # The following two methods allow a DistributedHash to function as a "feeder" to **another** DistributedHash!
    # To do: implement the feedback channel from the other DistributedHash...
    @coro
    def initHashChannel(self, procGroupProxies):
        if not charm.myPe() in self.hashPElist:
            return
        self.numHashWorkers = len(procGroupProxies)
        self.hashChannels = [Channel(self, remote=proxy) for proxy in procGroupProxies]
        self.numHashBits = 1
        while self.numHashBits < self.numHashWorkers:
            self.numHashBits = self.numHashBits << 1
        self.hashMask = self.numHashBits - 1
        self.numHashBits -= 1
        # print(f'Finished Executing initHashChannels on first distributed hash')
        # if self.N % 4 == 0:
        #     self.numBytes = self.N/4
        # else:
        #     self.numBytes = int(self.N/4)+1
        # print(self.hashChannels)
    @coro
    def initQueryChannel(self, procGroupProxies, distHashProxy):
        if not charm.myPe() in self.hashPElist:
            return
        # self.numHashWorkers = len(procGroupProxies)
        self.queryChannels = [Channel(self, remote=proxy) for proxy in procGroupProxies]
        self.queryMutexChannel = None
        if not self.rateChannel is None:
            self.queryMutexChannel = Channel(self, remote=distHashProxy)
    @coro
    def closeQueryChannels(self):
        if not charm.myPe() in self.hashPElist:
            return
        for ch in self.queryChannels:
            ch.send(-2)
        if not self.queryMutexChannel is None:
            self.queryMutexChannel.send(-2)

    @coro
    def initRateChannel(self,overlapPElist ):
        self.rateChannel = None
        self.overlapPElistAsFeeder = overlapPElist
        if not charm.myPe() in self.hashPElist:
            return
        if charm.myPe() in overlapPElist:
            self.rateChannel = Channel(self,remote=overlapPElist[charm.myPe()][1])
        # self.feedbackChannel = Channel(self,remote=proxy)

    @coro
    def startListening(self):
        if not charm.myPe() in self.hashPElist:
            return
        for ch in self.hashChannels:
            ch.send(-100)

    @coro
    def deferControl(self, code=1):
        if not self.rateChannel is None:
            while self.deferLock:
                suspendFut = Future()
                suspendFut.send(1)
                suspendFut.get()
            self.deferLock = True
            self.rateChannel.send(code)
            control = self.rateChannel.recv()
            while control > 0:
                control = self.rateChannel.recv()
            if control == -3:
                self.deferLock = False
                return False
        self.deferLock = False
        return True
    def hashNode(self,toHash,payload=None,vertex=None,adjUpdate=None,tags=None):
        # hashInt = int(posetFastCharm_numba.hashNodeBytes(np.array(toHash[0],dtype=np.uint8)))
        # hashInt = hashNodeBytes(np.array(toHash[0],dtype=np.uint8))
        hashInt = hashNodeBytes(toHash[0])
        if self.hashStoreMode == 0:
            regEncode = toHash[0]
        elif self.hashStoreMode == 1:
            regEncode = tuple(toHash[1])
        elif self.hashStoreMode == 2 and vertex is not None:
            regEncode = vertex
        else:
            # default to tuple mode
            regEncode = tuple(toHash[1])
        N = toHash[2]
        if len(toHash) >= 4:
            face = toHash[3]
        else:
            face = tuple()
        if len(toHash) >= 5:
            witness = toHash[4]
        else:
            witness = None
        if payload is not None:
            return ( (hashInt & self.hashMask) % self.numHashWorkers , hashInt >> self.numHashBits, regEncode, N, charm.myPe(), face, witness, adjUpdate, tags, payload)
        else:
            return ( (hashInt & self.hashMask) % self.numHashWorkers , hashInt >> self.numHashBits, regEncode, N, charm.myPe(), face, witness, adjUpdate, tags )

    @coro
    def hashAndSend(self,toHash,payload=None,vertex=None,adjUpdate=None,tags=None):
        self.hashedNodeCount += 1
        val = self.hashNode(toHash,payload=payload,vertex=vertex,adjUpdate=adjUpdate,tags=tags)
        self.hashChannels[val[0]].send(val)
        # print('Trying to hash integer ' + str(val))
        # retVal = self.thisProxy[self.thisIndex].deferControl(code=5,ret=True).get()
        retVal = self.thisProxy[self.thisIndex].deferControl(ret=True).get()
        # print('Saw defercontrol return the following within HashAndSend ' + str(retVal))
        return retVal
    @coro
    def getHashedNodeCount(self):
        return self.hashedNodeCount
    @coro
    def resetHashedNodeCount(self):
        self.hashedNodeCount = 0
    def sendAll(self,val):
        if not charm.myPe() in self.hashPElist:
            return
        for ch in self.hashChannels:
            ch.send(val)

    @coro
    def flushMessages(self):
        if not charm.myPe() in self.overlapPElistAsFeeder:
            return
        self.rateChannel.send(2)
    @coro
    def closeQueryChannels(self):
        if not charm.myPe() in self.hashPElist:
            return
        for ch in self.queryChannels:
            ch.send(-2)
        if not self.queryMutexChannel is None:
            self.queryMutexChannel.send(-2)
    @coro
    def addFeedbackChannel(self,proxy):
        if not charm.myPe() in self.hashPElist:
            return
        self.feedbackChannel = Channel(self,remote=proxy)
    @coro
    def initRateChannelHashEnd(self,overlapPElist):
        self.rateChannelHashEnd = None
        self.termProxy = None
        self.overlapPElist = overlapPElist
        if not charm.myPe() in self.hashPElist:
            return
        if charm.myPe() in overlapPElist:
            self.rateChannelHashEnd = Channel(self,remote=overlapPElist[charm.myPe()][0])
        elif len(overlapPElist) > 0:
            self.termProxy = self.overlapPElist[ list(self.overlapPElist.keys())[0] ][0]


    @coro
    def localListener(self,ch,chIdx):
        self.localListenerActive = True
        self.initiatedNodeProc = False
        self.negStatusCnt = 0
        self.termStatusCnt = 0
        self.msgBufCnt = len(self.hashChannelsHashEnd)
        self.msgDoneCnt = self.msgBufCnt
        validInput = False
        while True:
            # print('Listener started')
            # charm.wait([ch])
            # sig = str(random.random())
            # before = [self.messages[chIt]['msg'] for chIt in self.hashChannelsHashEnd]
            val = ch.recv()
            # print(f'PE{charm.myPe()} MSG:{self.msgCounter}: Recieved val ' + str(val) + 'on PE ' + str(charm.myPe()))
            # self.msgCounter += 1
            # Make sure we don't start reading until the previous level/poset was done
            if not validInput:
                if val == -100:
                    validInput = True
                continue
            # print(val)
            self.messages[ch]['msg'] = val
            ackFut = Future()
            self.messages[ch]['fut'] = ackFut
            self.msgDoneCnt -= 1
            # print(f'PE{charm.myPe()} MSG:{self.msgCounter-1}: {self.messages}')
            self.loopback.send(chIdx)
            # if not self.initiatedNodeProc:
            #     print('----'*(charm.myPe()+1) + '>>  PE'+str(charm.myPe())+'LocalListener ' + sig + ' -- Signaling to listen()' )
            if not self.initiatedNodeProc:
                self.initiatedNodeProc = True
                self.controlLoopback.send(1)
            # self.parentProxy.sendFeedbackMessage(-1*charm.myPe())
            # print('----'*(charm.myPe()+1) + '>>  PE'+str(charm.myPe())+'LocalListener ' + sig + ' -- initiatedNodeProc = ' + str(self.initiatedNodeProc) + ' Before: ' + str(before) + ' After: ' + str([self.messages[chIt]['msg'] for chIt in self.hashChannelsHashEnd]))
            ackFut.get()
            # self.parentProxy.sendFeedbackMessage(charm.myPe())
            self.messages[ch]['msg'] = None
            self.messages[ch]['fut'] = None
            if val == -3 or val == -2:
                # print('----'*(charm.myPe()+1) + '>>  PE'+str(charm.myPe())+'LocalListener ' + sig + ' -- TERMINATING!')
                break
        self.localListenerActive = False
        return 1

    @coro
    def localQueryListener(self,ch,chIdx):
        self.localQueryListenterActive = True
        self.initiatedQueryProc = False
        self.negQueryStatusCnt = 0
        self.queryBufCnt = len(self.queryChannelsHashEnd)
        self.queryDoneCnt = self.queryBufCnt
        while True:
            # print('Listener started')
            # charm.wait([ch])
            # sig = str(random.random())
            # before = [self.queryMessages[chIt]['msg'] for chIt in self.queryChannelsHashEnd]
            val = ch.recv()
            # print(val)
            self.queryMessages[ch]['msg'] = val
            ackFut = Future()
            self.queryMessages[ch]['fut'] = ackFut
            self.queryDoneCnt -= 1
            self.queryLoopback.send(chIdx)
            # if not self.initiatedNodeProc:
                # print('===='*(charm.myPe()+1) + '>>  PE'+str(charm.myPe())+'QUERYLocalListener ' + sig + ' -- Signaling to listen()' )
            if not self.initiatedQueryProc:
                self.initiatedQueryProc = True
                self.controlLoopback.send(2)
            # self.parentProxy.sendFeedbackMessage(-1*charm.myPe())
            # print('===='*(charm.myPe()+1) + '>>  PE'+str(charm.myPe())+'QUERYLocalListener ' + sig + ' -- initiatedQueryProc = ' + str(self.initiatedNodeProc) + ' Before: ' + str(before) + ' After: ' + str([self.queryMessages[chIt]['msg'] for chIt in self.queryChannelsHashEnd]))
            ackFut.get()
            # self.parentProxy.sendFeedbackMessage(charm.myPe())
            self.queryMessages[ch]['msg'] = None
            self.queryMessages[ch]['fut'] = None
            if val == -2:
                # print('===='*(charm.myPe()+1) + '>>  PE'+str(charm.myPe())+'QUERYLocalListener ' + sig + ' -- TERMINATING!')
                break
        self.localQueryListenterActive = False
        return 1

    @coro
    def initListen(self,fut,queryReturnInfo=False):
        self.processedNodeCounter = 0
        self.queryReturnInfo = queryReturnInfo
        if not charm.myPe() in self.hashPElist:
            return
        # Make sure all of the loopback channels are empty:
        for loopbackIt in [self.loopback, self.queryLoopback, self.controlLoopback]:
            loopbackIt.send(-100)
            while True:
                m = loopbackIt.recv()
                if m == -100:
                    break
        for ch in self.hashChannelsHashEnd:
            self.status[ch] = 0
            self.messages[ch] = {'msg':None, 'fut':None}
            self.workerDone[ch] = None
        self.negStatusCnt = 0
        self.msgBufCnt = len(self.hashChannelsHashEnd)
        self.msgDoneCnt = self.msgDoneCnt
        self.listenerStatus = []
        for k in range(len(self.hashChannelsHashEnd)):
            self.listenerStatus.append( self.thisProxy[self.thisIndex].localListener(self.hashChannelsHashEnd[k],k, ret=True) )
            self.workerDone[self.hashChannelsHashEnd[k]] = Future()

        for ch in self.queryChannelsHashEnd:
            self.queryStatus[ch] = 0
            self.queryMessages[ch] = {'msg':None, 'fut':None}
            self.queryDone[ch] = None
        self.negQueryStatusCnt = 0
        self.queryBufCnt = len(self.queryChannelsHashEnd)
        self.queryDoneCnt = self.queryBufCnt
        for k in range(len(self.queryChannelsHashEnd)):
            self.listenerStatus.append( self.thisProxy[self.thisIndex].localQueryListener(self.queryChannelsHashEnd[k],k,ret=True) )
            self.queryDone[self.queryChannelsHashEnd[k]] = Future()

        # print('Done initListen on PE ' + str(charm.myPe()))
        self.level += 1
        self.levelList = []
        self.termCount = 0
        self.levelDone = False
        fut.send(1)



    @coro
    def listen(self):
        self.mainListenerActive = True
        # print('Started main listener')
        free = False
        pendingChecks = False
        pendingQueries = False
        processOnly = False
        selfQuery = False
        queryOnly = False
        yieldCount = 0
        cnt = 1
        msgCount = {}
        for ch in self.hashChannelsHashEnd:
            msgCount[ch] = 0
        # while any([self.queryStatus[ch] > -2 for ch in self.queryChannelsHashEnd]) or \
        #     any([self.status[ch] > -2 for ch in self.hashChannelsHashEnd]): # or not free:
        while self.negStatusCnt < self.msgBufCnt or \
            self.negQueryStatusCnt < self.queryBufCnt: # or not free:
            # traceSig = random.random()
            # peSig = 2*charm.myPe()*'    ' + 'PE_' + str(charm.myPe()) + 2*(charm.numPes()+4 - charm.myPe())*' ' + '  '
            # indent = cnt*8*' '
            # prefix = peSig + indent + str(traceSig)
            # print(prefix + ' Hash worker on PE ' + str(charm.myPe()) + ' START STATE ---> [pendingChecks, pendingQueries] = ' + str([pendingChecks, pendingQueries]) +  \
            #     'Node Listener status: ' + str([self.status[chIt] for chIt in self.hashChannelsHashEnd]) + ' Query Listener status: ' + str([self.queryStatus[chIt] for chIt in self.queryChannelsHashEnd]) + ' ' \
            #         + 'Node messages buffered: ' + str([self.messages[ch]['msg'] for ch in self.hashChannelsHashEnd]) + ' Query messages buffered: ' + str([self.queryMessages[ch]['msg'] for ch in self.queryChannelsHashEnd])  + ' ' \
            #             + 'Message buffers: ' + str([self.messages[ch]['fut'] for ch in self.hashChannelsHashEnd]) + str([self.queryMessages[ch]['fut'] for ch in self.queryChannelsHashEnd]))
            # If we're running on the same PE as a feeder worker, and he hasn't signaled "free run mode" (i.e. he has no more work to do)
            # then wait for the feeder to transfer control
            if not self.rateChannelHashEnd is None and not free:
                control = self.rateChannelHashEnd.recv()
                # print(prefix + ' RECEIVED RELEASE CONTROL SIGNAL ' + str(control) + ' on PE ' + str(charm.myPe()) + ' ')
                if control == 2:
                    free = True
                    queryOnly = False
                    selfQuery = False
                    processOnly = True
                if control <= 0:
                    self.rateChannelHashEnd.send(control)
                    continue
                if control == 5:
                    queryOnly = False
                    selfQuery = False
                    processOnly = True
                if control == 1:
                    queryOnly = False
                    selfQuery = False
                    processOnly = False
                if control == 4:
                    queryOnly = True
                    selfQuery = False
                    processOnly = False
                if control == 3:
                    queryOnly = True
                    selfQuery = True
                    processOnly = False
                # if all([self.status[ch] <= -2 for ch in self.hashChannelsHashEnd]) and \
                #         all([self.queryStatus[ch] <= -2 for ch in self.queryChannelsHashEnd]):
                if self.negStatusCnt == self.msgBufCnt and \
                        self.negQueryStatusCnt == self.queryBufCnt:
                    self.rateChannelHashEnd.send(min([self.status[ch] for ch in self.hashChannelsHashEnd]))
                    break
                # print('Received control of ' + str(control) + ' on PE ' + str(charm.myPe()))
                # if all([self.messages[ch]['fut'] is None for ch in self.hashChannelsHashEnd]) and \
                #     all([self.queryMessages[ch]['fut'] is None for ch in self.queryChannelsHashEnd]):
                if self.msgDoneCnt == self.msgBufCnt and \
                    self.queryDoneCnt == self.queryBufCnt:
                    self.rateChannelHashEnd.send(-1)
                    continue
                # if queryOnly and not selfQuery and all([self.queryMessages[ch]['fut'] is None for ch in self.queryChannelsHashEnd]):
                if queryOnly and not selfQuery and self.queryDoneCnt == self.queryBufCnt:
                    self.rateChannelHashEnd.send(-1)
                    continue

            # print(prefix + ' Starting trace on PE ' + str(charm.myPe()) + ' -------------------------')
            pendingWork = [3,3]
            if not processOnly:
                pendingWork[0] = self.controlLoopback.recv()
                # if ((not pendingChecks and pendingWork[0] > 1) and any([not self.messages[ch]['fut'] is None for ch in self.hashChannelsHashEnd])) or \
                #         pendingWork[0] == 1 and any([not self.queryMessages[ch]['fut'] is None for ch in self.queryChannelsHashEnd]):
                if ((not pendingChecks and pendingWork[0] > 1) and self.msgDoneCnt < self.msgBufCnt) or \
                        pendingWork[0] == 1 and self.queryDoneCnt < self.queryBufCnt:
                    pendingWork[1] = self.controlLoopback.recv()
                if 1 in pendingWork:
                    pendingChecks = True
                    self.initiatedNodeProc = False
                if 2 in pendingWork:
                    pendingQueries = True
                    self.initiatedQueryProc = False

            # print(prefix + ' Received control signal ' + str(pendingWork[0]) + ' on PE ' + str(charm.myPe()))
            # print(prefix + ' [pendingChecks, pendingQueries] = ' + str([pendingChecks, pendingQueries]) + ' on PE ' + str(charm.myPe()))
            # print(prefix + ' Hash worker on PE ' + str(charm.myPe()) + ' CONTROL STATE ---> pendingWork=' + str(pendingWork) + ' ' +  \
            #     'Node Listener status: ' + str([self.status[chIt] for chIt in self.hashChannelsHashEnd]) + ' Query Listener status: ' + str([self.queryStatus[chIt] for chIt in self.queryChannelsHashEnd]) + ' ' \
            #         + 'Node messages buffered: ' + str([self.messages[ch]['msg'] for ch in self.hashChannelsHashEnd]) + ' Query messages buffered: ' + str([self.queryMessages[ch]['msg'] for ch in self.queryChannelsHashEnd])  + ' ' \
            #             + 'Message buffers: ' + str([self.messages[ch]['fut'] for ch in self.hashChannelsHashEnd]) + str([self.queryMessages[ch]['fut'] for ch in self.queryChannelsHashEnd]))


            # Count the number of times we execute when there are queries pending:
            # if pendingChecks or not pendingQueries or all([self.queryStatus[chIt] == -2 for chIt in self.queryChannelsHashEnd]):
            if pendingChecks or not pendingQueries or self.negQueryStatusCnt == self.queryBufCnt:
                yieldCount += 1

            # print(prefix + ' Hash worker on PE ' + str(charm.myPe()) + ' pendingWork=' + str(pendingWork) + ' ' + \
            #    str([self.messages[ch]['msg'] for ch in self.hashChannelsHashEnd]) + ' ' + \
            #        str([self.queryMessages[ch]['msg'] for ch in self.queryChannelsHashEnd])  + ' ' + str(self.status))
            # Respond to hash table queries
            chList = []
            answeredSelf = False
            if pendingQueries:
                # numPending = sum([not self.queryMessages[ch]['fut'] is None for ch in self.queryChannelsHashEnd])
                numPending = self.queryBufCnt - self.queryDoneCnt
                # print('numPending on PE ' + str(charm.myPe()) + ' is ' + str(numPending))
                i = 0
                while i < numPending:
                    chIdx = self.queryLoopback.recv()
                    ch = self.queryChannelsHashEnd[chIdx]
                    msg = self.queryMessages[ch]
                    chList.append(ch)
                    val = msg['msg']
                    # print(prefix + ' Processing QUERY message ' + str(val) + ' on PE ' + str(charm.myPe()))
                    if type(val) is tuple and len(val) == 3 and val[0] == QUERYOP_BATCH:
                        # (QUERYOP_BATCH: the lookup of the single query below, once per key; one reply)
                        tabIdx = val[1]
                        if tabIdx == -1:
                            tabIdx = self.tableNameRevLUT[self.activeTableName]
                        if (not charm.myPe() in self.overlapPElist) or (not selfQuery or charm.myPe() == chIdx):
                            answeredSelf = True
                        if not tabIdx in self.tableNameLUT:
                            print(f'||||||   ERROR: table index not found {self.tableNameLUT}')
                            self.queryChannelsHashEnd[chIdx].send([(-1,) for _ in val[2]])
                        else:
                            table = self.tableStore[self.tableNameLUT[tabIdx]]['table']
                            replies = []
                            for key in val[2]:
                                newNode = self.nodeConstructor(self.localVarGroup, charm.myPe(), self, self.nodeEqualityFn, self.tagIDtoName, self.tagNametoID, *key)
                                if newNode in table:
                                    nd = table[newNode]['ptr']
                                    replies.append((1,) if not self.queryReturnInfo else (1, nd.face, nd.witness, nd.adj, nd.tags, nd.payload))
                                else:
                                    replies.append((-1,))
                            self.queryChannelsHashEnd[chIdx].send(replies)
                    elif type(val) is tuple and len(val) >= 5:
                        qOp = val[0]
                        tabIdx = val[1]
                        # print(f' [ + ][ + ][ + ]     Received tabIdx = {tabIdx}')
                        if tabIdx == -1:
                            tabIdx = self.tableNameRevLUT[self.activeTableName]
                            # print(f' [ + ][ + ][ + ]     Received tabIdx = {tabIdx}')
                            # print(f' [ + ][ + ][ + ]     tabname = {self.tableNameLUT[tabIdx]} {self.tableNameLUT}')
                        if tabIdx in self.tableNameLUT:
                            table = self.tableStore[self.tableNameLUT[tabIdx]]['table']
                            tags = self.tableStore[self.tableNameLUT[tabIdx]]['tags']
                        if (not charm.myPe() in self.overlapPElist) or (not selfQuery or charm.myPe() == chIdx):
                            answeredSelf = True
                        newNode = self.nodeConstructor(self.localVarGroup, charm.myPe(), self, self.nodeEqualityFn, self.tagIDtoName, self.tagNametoID, *val[2:])
                        if not tabIdx in self.tableNameLUT:
                            print(f'||||||   ERROR: table index not found {self.tableNameLUT}')
                            self.queryChannelsHashEnd[chIdx].send((-1,))
                        elif newNode in table:
                            # print('Responding to query ' + str(val) + ' on channel ' + str(chIdx))
                            nd = table[newNode]['ptr']
                            self.queryChannelsHashEnd[chIdx].send((1,) if not self.queryReturnInfo else \
                                    (1, nd.face, nd.witness, nd.adj, nd.tags, nd.payload))
                            if qOp == QUERYOP_DELETE:
                                for tg in tags.keys():
                                    if newNode in tags[tg]:
                                        del tags[tg][newNode]
                                table[newNode]['ptr'] = None
                                del table[newNode]
                        else:
                            # print('Responding to query ' + str(val) + ' on channel ' + str(chIdx))
                            self.queryChannelsHashEnd[chIdx].send((-1,))
                    elif isinstance(val,int) and val < 0:
                        answeredSelf = True
                        # for chIt in self.queryChannelsHashEnd:
                        self.queryStatus[ch] = -2
                        self.negQueryStatusCnt += 1
                        self.queryDone[ch].send(True)
                    else:
                        print('PE' + str(charm.myPe()) + ' : Unexpected query received. Query was ' + str(val))
                    i += 1
                    # Ensure we catch any messages arriving at the local listener while we were receiving on the queryLoopback channel
                    # numPending = sum([not self.queryMessages[ch]['fut'] is None for ch in self.queryChannelsHashEnd])
                    numPending = self.queryBufCnt - self.queryDoneCnt
                    # If this is a self query and it hasn't been answered yet, repeat the loop until it is
                    if selfQuery and not answeredSelf and i == numPending:
                        numPending += 1

                for ch in chList:
                    # We're all done with this message, so report back
                    localFut = self.queryMessages[ch]['fut']
                    self.queryMessages[ch]['fut'] = None
                    self.queryDoneCnt += 1
                    if not localFut is None:
                        localFut.send(1)


                pendingQueries = False

            # Now take care of any hashing/checking any pending nodes supplied by (any) feeder worker
            chList = []
            # Don't actually process hash requests until we have yielded at least this many times
            # to the query processing -- this effectively prioritizes processing queries, and should
            # reduce the processing latency for them at the expense of latency for new node hashing/checking
            # print(prefix + ' PendingChecks is ' + str(pendingChecks) + ' and pendingQueries is ' + str(pendingQueries))
            if pendingChecks and (not queryOnly or free) and yieldCount >= self.maxNodeYields:
                # print(prefix + ' Pending messages on PE ' + str(charm.myPe()) + ' are ' + str(self.messages))
                # numPending = sum([not self.messages[ch]['fut'] is None for ch in self.hashChannelsHashEnd])
                numPending = self.msgBufCnt - self.msgDoneCnt
                # print(prefix + 'numPending nodes is ' + str(numPending) + 'on PE ' + str(charm.myPe()))
                i = 0
                while i < numPending:
                    chIdx = self.loopback.recv()
                    # print(prefix + ' Recieved a chIdx of ' + str(chIdx) + ' on PE ' + str(charm.myPe()))
                    ch = self.hashChannelsHashEnd[chIdx]
                    msg = self.messages[ch]
                    # print(prefix + ' Processing node ' + str(msg) + ' on PE ' + str(charm.myPe()))
                    chList.append(ch)
                    val = msg['msg']
                    msgCount[ch] += 1
                    if val == -3:
                        # for ch in self.hashChannelsHashEnd:
                        if self.status[ch] != -2 and self.status[ch] != -3:
                            self.workerDone[ch].send(True)
                        self.status[ch] = -3
                        self.termStatusCnt += 1
                        self.negStatusCnt += 1
                        self.localVarGroup.setSkip(True)
                    elif val == -4:
                        # msgFalseSet = False
                        # for ch in self.hashChannelsHashEnd:
                        if self.status[ch] != -2 and self.status[ch] != -3:
                            self.workerDone[ch].send(False)
                            msgFalseSet = True
                        self.status[ch] = -3
                        self.termStatusCnt += 1
                        self.negStatusCnt += 1
                        # if not msgFalseSet:
                        #     pass
                        #     # print('**WARNING**: \'False\' early termination signal was received, but didn\'t set any return values. Possible synchronization issue!')
                    elif val == -2:
                        if self.status[ch] != -2 and self.status[ch] != -3:
                            self.workerDone[ch].send(True)
                            self.status[ch] = -2
                            self.negStatusCnt += 1
                        # self.workerDone[ch].send(True)
                        # if all([self.status[chIt] <= -2 for chIt in self.hashChannelsHashEnd]):
                        if self.negStatusCnt == self.msgBufCnt:
                            self.levelDone = True
                    elif type(val) == tuple and len(val) >= 3:
                        newNode = self.nodeConstructor(self.localVarGroup, charm.myPe(), self, self.nodeEqualityFn, self.tagIDtoName, self.tagNametoID, *val)
                        if self.nodeCalls & 1:
                            self.initDispatch(newNode)
                            if self.nodeCalls & 8:
                                # tagInitDispatch should set the tags property of the node
                                newTags = self.tagInitDispatch(newNode)
                                if newTags is not None:
                                    for tg in newTags:
                                        self.tags[tg][newNode] = {'ptr':newNode}
                                    newNode.tags = newTags
                        if not newNode in self.table:
                            self.table[newNode] = {'checked':False, 'ptr':newNode}
                            # self.levelList.append((val[2],*newNode.payload))
                            self.levelList.append(newNode)
                            if self.nodeCalls & 32:
                                # This allows for a node to be tagged exactly once
                                newTags = self.tagCheckAllDispatch(newNode)
                                if newTags is not None:
                                    for tg in newTags:
                                        self.tags[tg][newNode] = {'ptr':newNode}
                                    newNode.tags = newTags
                            # Check node here:
                            if self.nodeCalls & 4 and not self.checkDispatch(newNode): # If result of node check is False return False on all the workerDone Futures
                                if self.nodeCalls & 64:
                                    newTags = self.tagCheckFailDispatch(self.table[newNode]['ptr'],*val)
                                    if newTags is not None:
                                        for tg in newTags:
                                            self.tags[tg][self.table[newNode]['ptr']] = {'ptr':self.table[newNode]['ptr']}
                                        self.table[newNode]['ptr'].tags = newTags
                                if self.status[ch] != -2 and self.status[ch] != -3 and not self.workerDone[ch] is None:
                                    self.workerDone[ch].send(False)
                                self.status[ch] = -3
                                self.negStatusCnt += 1
                                self.termStatusCnt += 1
                                # self.parentProxy.sendFeedbackMessage(charm.numPes()+1)
                                self.levelDone = True
                        elif self.nodeCalls & 2:
                            allowUpdateReseed = self.updateDispatch(self.table[newNode]['ptr'],*val)
                            if allowUpdateReseed is not None and allowUpdateReseed:
                                self.levelList.append(self.table[newNode]['ptr'])
                            if self.nodeCalls & 16:
                                # Add updated node to a tag list
                                oldTagIDSet = deepcopy(self.table[newNode]['ptr'].tags)
                                newTagIDSet = self.tagUpdateDispatch(self.table[newNode]['ptr'],*val)
                                # it is tagUpdateDispatch's responsibility to update the 'internal' tag property of the node
                                # so we only have to fix the 'external' tables
                                if newTagIDSet is not None:
                                    for tg in oldTagIDSet - newTagIDSet:
                                        if self.table[newNode]['ptr'] in self.tags[tg]:
                                            del self.tags[tg][self.table[newNode]['ptr']]
                                    for tg in newTagIDSet - oldTagIDSet:
                                        self.tags[tg][self.table[newNode]['ptr']] = {'ptr':self.table[newNode]['ptr']}
                                    self.table[newNode]['ptr'].tags = newTagIDSet
                    # If self.status[ch] == -2 or -3, we know we're supposed to shutdown so ignore any other messages
                    elif self.status[ch] != -2 and self.status[ch] != -3 and not msg['fut'] is None:
                        print(self.status)
                        print(msg)
                        print(val)
                        print('Received unexpected message ' + str(val) + ' on hash worker ' + str(self.thisIndex))

                    # if len(chList) == numPending:
                    #     # Done processing the number of buffered nodes we saw at first, so break out of the while
                    #     # loop to reset those buffers
                    #     break
                    # print('Hash table on PE ' + str(charm.myPe()) + str(self.table))
                    i += 1
                    # numPending = sum([not self.messages[ch]['fut'] is None for ch in self.hashChannelsHashEnd])
                    numPending = self.msgBufCnt - self.msgDoneCnt
                    yieldCount = 0
                    pendingChecks = False

                for ch in chList:
                    # We're all done with this message, so report back
                    localFut = self.messages[ch]['fut']
                    self.messages[ch]['fut'] = None
                    self.msgDoneCnt += 1
                    if not localFut is None:
                        localFut.send(1)



            # Release the feeder to get back to work:
            processOnly = False
            retControl = -3 if self.termStatusCnt > 0 else -1
            if not self.rateChannelHashEnd is None and not free:
                self.rateChannelHashEnd.send(retControl)
            elif not self.termProxy is None and retControl == -3:
                self.termProxy.sendAll(-3, awaitable=True).get()
            # print(prefix + ' Hash worker on PE ' + str(charm.myPe()) + ' FINAL STATE ---> pendingWork=' + str(pendingWork) + ' ' +  \
            #     'Node Listener status: ' + str([self.status[chIt] for chIt in self.hashChannelsHashEnd]) + ' Query Listener status: ' + str([self.queryStatus[chIt] for chIt in self.queryChannelsHashEnd]) + ' ' \
            #         + 'Node messages buffered: ' + str([self.messages[ch]['msg'] for ch in self.hashChannelsHashEnd]) + ' Query messages buffered: ' + str([self.queryMessages[ch]['msg'] for ch in self.queryChannelsHashEnd])  + ' ' \
            #             + 'Message buffers: ' + str([self.messages[ch]['fut'] for ch in self.hashChannelsHashEnd]) + str([self.queryMessages[ch]['fut'] for ch in self.queryChannelsHashEnd]))
            # print(prefix + ' Finished trace on PE ' + str(charm.myPe()) + ' ----------------------')
            cnt += 1
        # print('Shutting down main listener on PE ' + str(charm.myPe()))
        self.mainListenerActive = False
        return 1

    @coro
    def awaitLevel(self):
        retVal = all([self.workerDone[ch].get() for ch in self.hashChannelsHashEnd])
        self.levelDone = True
        return retVal
    def getLevelDone(self):
        return self.levelDone
    @coro
    def awaitQueries(self):
        return all([self.queryDone[ch].get() for ch in self.queryChannelsHashEnd])
    @coro
    def awaitListenerShutdown(self, shutdownFut):
        cnt = 0
        if charm.myPe() in self.hashPElist:
            for fut in charm.iwait(self.listenerStatus):
                cnt += fut.get()
            self.listenerStatus = []
        self.reduce(shutdownFut, cnt, Reducer.sum)

    @coro
    def getLevelList(self, levelListFut):
        if self.levelDone:
            # payload is now either None or a NamedTuple
            self.reduce(levelListFut, [(nd.nodeBytes, nd.payload) for nd in self.levelList], Reducer.Join)
            # self.levelList = []
            # self.table = {}
        else:
            print('Warning: tried to retrieve level list before level was done!')
            self.reduce(levelListFut, [], Reducer.Join)
    @coro
    def getLevelSizes(self):
        return len(self.levelList)
    @coro
    def getTableLen(self,tableName=None):
        table = self.table if tableName is None else self.tableStore[tableName]
        return len(table)

    @coro
    def clearHashTable(self,tableName=None):
        if tableName is None:
            tableName = self.activeTableName
        self.levelList = []
        self.tableStore[tableName] = { \
                        'table':{}, \
                        'tags':defaultdict(dict), \
                        'tagIDtoName':{}, \
                        'tagNametoID':{}, \
                        'maxTagID':[0], \
                        'freeTagIDs':deque(), \
                        'properties':{ky: None for ky in self.trackProperties} \
                    }
        self.table = self.tableStore[tableName]['table']
        self.tags = self.tableStore[tableName]['tags']
    @coro
    def getTable(self, tableName=None):
        table = self.table if tableName is None else self.tableStore[tableName]['table']
        return [(ky.nodeBytes, ky.N, -1, ky.face, ky.witness, ky.adj, ky.tags, ky.payload) \
                for ky in table.keys()]
    @coro
    def getTaggedNodes(self,tableName=None,tags=None):
        Ttags = self.tags if tableName is None else self.tableStore[tableName]['tags']
        tagNametoID = self.tagNametoID if tableName is None else self.tableStore[tableName]['tagNametoID']
        if tags is None:
            tags = list(tagNametoID.keys())
        return list(itertools.chain.from_iterable( \
                [ \
                    [(ky.nodeBytes, ky.N, -1, ky.face, ky.witness, ky.adj, ky.tags, ky.payload) \
                    for ky in Ttags[tagNametoID[tg]]] \
                    for tg in tags
                ] \
                ))
    @coro
    def getTableHash(self,tableName=None):
        table = self.table if tableName is None else self.tableStore[tableName]['table']
        return {ky.asImmutableKey():(ky.nodeBytes, ky.N, -1, ky.face, ky.witness, ky.adj, ky.tags, ky.payload) for ky in table.keys()}
    def getTaggedNodesHash(self,tableName=None,tags=None):
        Ttags = self.tags if tableName is None else self.tableStore[tableName]['tags']
        tagNametoID = self.tagNametoID if tableName is None else self.tableStore[tableName]['tagNametoID']
        if tags is None:
            tags = list(tagNametoID.keys())
        return { \
                tg: {ky.asImmutableKey():(ky.nodeBytes, ky.N, -1, ky.face, ky.witness, ky.adj, ky.tags, ky.payload) \
                for ky in Ttags[tagNametoID[tg]]} \
                    for tg in tags \
            }
    @coro
    def getTableStoreProperties(self,props=None,tableName=None):
        tableStore = self.tableStore[self.activeTableName] if tableName is None else self.tableStore[tableName]
        propsFull = set(tableStore.keys())
        if props is None or isinstance(props,list) or isinstance(props,set):
            if props is None: props = copy(propsFull)
            props = set(props) - {'table','tags'}
            if not props <= propsFull: raise ValueError(f'ERROR: properties {props} must a be a subset of {propsFull}')
        else:
            raise ValueError('ERROR: properties specified must be a list or set')
        return { \
                    ky: tableStore[ky] \
                    for ky in props
                }
    @coro
    def setTableStoreProperties(self,props,tableName=None):
        tableStore = self.tableStore[self.activeTableName] if tableName is None else self.tableStore[tableName]
        propsFull = set(tableStore.keys())
        if isinstance(props,dict) and set(props.keys()) <= propsFull:
            for ky in props.keys():
                if ky == 'table' or ky == 'tags': continue
                tableStore[ky] = deepcopy(props[ky])
        else:
            raise ValueError(f'ERROR: properties specified must be a dict whose properties are in {propsFull}')
        return True
    @coro
    def resetLevelCount(self):
        self.level=-1
    # @coro
    # def receiveOnNodeChannel(self):
    #     if not charm.myPe() in self.hashPElist:
    #         return
    #     count = 0
    #     for i in charm.iwait([self.hashChannelsHashEnd[ch].recv() for ch in self.hashChannelsHashEnd]):
    #         count += 1
    #     return count
    @coro
    def seedLevelListFullTable(self):
        self.levelList = [nd['ptr'] for nd in self.table.values()]
        self.level = 0
    @coro
    def distributeTableChunk(self,feederPEoffset,retFut,clearTable=True):
        self.disableTableChanges = True
        while len(self.levelList) > 0:
            chunkSize = min(XFER_CHUNK_SIZE * len(self.feederPElist), len(self.levelList))
            xferDone = [Future() for _ in range(len(self.feederPElist))]
            for feederPEidx in range(len(self.feederPElist)):
                idx = (feederPEidx + feederPEoffset) % len(self.feederPElist)
                self.feederProxies[idx].appendToWorkList([(nd.nodeBytes, nd.N, nd.originPe, nd.face, nd.witness, nd.adj, nd.tags, nd.payload) for nd in self.levelList[feederPEidx:chunkSize:len(self.feederPElist)]],xferDone[feederPEidx])
            cnt = 0
            for fut in charm.iwait(xferDone):
                cnt += fut.get()
            if clearTable:
                for idx in range(chunkSize):
                    te = self.table.pop(self.levelList[idx])
                    for tg in self.tags.keys():
                        if te['ptr'] in self.tags[tg]:
                            self.tags[tg].pop(te['ptr'])
                    te = None
            self.levelList = self.levelList[chunkSize:]
        self.disableTableChanges = False
        retFut.send(1)

    @coro
    def registerEnumHashEnd(self, remChare, chareKey):
        if chareKey in self.enumChannelsHashEnd:
            print(f'Error: coordinating chare is already registered.')
            return
        self.enumChannelsHashEnd[chareKey] = {'data':Channel(self,remote=remChare),'ctrl':Channel(self,remote=remChare),'lock':False}

    @coro
    def enumListener(self, chareKey, statusFut):
        self.enumListenerActive = True
        if not chareKey in self.enumChannelsHashEnd:
            print(f'Error: {chareKey} is not registered...')
            statusFut.send(-1)
            return False
        if self.enumChannelsHashEnd[chareKey]['lock']:
            print(f'Error: {chareKey} already has a lock!')
            statusFut.send(-1)
        self.enumChannelsHashEnd[chareKey]['lock'] = True
        statusFut.send(self.hashPElist.index(charm.myPe()))
        ctrlChan = self.enumChannelsHashEnd[chareKey]['ctrl']
        dataChan = self.enumChannelsHashEnd[chareKey]['data']
        term = False
        for nd in self.table.keys():
            ctrlVal = ctrlChan.recv()
            if ctrlVal > 0:
                ptr = self.table[nd]['ptr']
                dataChan.send((ptr.lsbHash, ptr.msbHash, ptr.nodeBytes, ptr.N, ptr.originPe, ptr.face, ptr.witness, ptr.adj, ptr.tags, ptr.payload))
            else:
                term = True
                dataChan.send(None)
                break
        if not term:
            ctrlVal = ctrlChan.recv()
            dataChan.send(None)
        # print(f'Shutting down enumListener on PE {charm.myPe()}... Reason: ' + ('table done' if not term else 'shutdown requested'))
        self.enumListenerActive = False
        self.enumChannelsHashEnd[chareKey]['lock'] = False



class DistHash(Chare):
    @coro
    def __init__(self, feederGroup, nodeConstructor, localVarGroup, hashPEs, posetPEs, feederSpec, trackProperties=None):
        self.feederGroup = feederGroup
        self.posetPEs = posetPEs
        self.posetPElist = list(itertools.chain.from_iterable( \
               [list(range(r[0],r[1],r[2])) for r in self.posetPEs] \
            ))
        self.nodeConstructor = nodeConstructor
        if self.nodeConstructor is None:
            self.nodeConstructor = Node
        self.localVarGroup = localVarGroup
        self.hashPEs = hashPEs
        self.hashPElist = list(itertools.chain.from_iterable( \
               [list(range(r[0],r[1],r[2])) for r in self.hashPEs] \
            ))

        # Get a list of proxies for all memembers of the feeder group:
        secs = self.feederGroup.getProxies(ret=True).get()
        self.feederProxies = list(itertools.chain.from_iterable( \
                [secs[r[0]:r[1]:r[2]] for r in self.posetPEs]
            ))
        # print(feederProxies)

        feeders = sorted(self.posetPElist)
        hashes = sorted(self.hashPElist)
        overlapPElist = {}
        feederIdx = 0
        hashIdx = 0
        # Everything is sorted by PE, so we can proceed sequentially
        while feederIdx < len(feeders) and hashIdx < len(hashes):
            if feeders[feederIdx] == hashes[hashIdx]:
                overlapPElist[feeders[feederIdx]] = (feeders[feederIdx], hashes[hashIdx])
                feederIdx += 1
            hashIdx += 1
        self.overlapPElist = copy(overlapPElist)

        self.trackProperties = trackProperties if trackProperties is not None else []
        assert isinstance(self.trackProperties,list) and all([isinstance(p,str) for p in self.trackProperties]), f'ERROR: tracked properties must be strings.'

        self.hWorkersFull = Group(HashWorker,args=[self.nodeConstructor, self.localVarGroup, self.thisProxy, self.hashPElist, self.posetPElist, overlapPElist])
        charm.awaitCreation(self.hWorkersFull)
        secs = [self.hWorkersFull[r[0]:r[1]:r[2]] for r in self.hashPEs]
        self.hWorkers = charm.combine(*secs)
        self.hashWorkerProxies = self.hWorkersFull.getProxies(ret=True).get()
        self.hashWorkerProxies = list(itertools.chain.from_iterable( \
                [self.hashWorkerProxies[r[0]:r[1]:r[2]] for r in self.hashPEs]
            ))
        self.amFeeder = False
        self.hashStoreMode = 0
        # self.hashWorkerProxies = self.hashWorkerProxies.get()

        self.enumChannels = {}

        if feederSpec is None:
            feederSpec = []
        feederKeys = ['nodeConstructor', 'localVarGroup', 'hashPEs', 'usePosetChecking', 'opts']
        if len(feederSpec) > 0:
            feederDef = feederSpec[0]
            assert isinstance(feederDef,dict)
            for ky in feederKeys:
                assert ky in feederDef
        # @coro
        # def initAsFeeder(self, nodeConstructor, localVarGroup, hashPEs, usePosetChecking, opts={} ):
            self.usePosetChecking = feederDef['usePosetChecking']
            self.nodeConstructorAsFeeder = feederDef['nodeConstructor']
            self.localVarGroupAsFeeder = feederDef['localVarGroup']
            self.targetHashPEs = feederDef['hashPEs']
            self.targetHashPElist = list(itertools.chain.from_iterable( \
                [list(range(r[0],r[1],r[2])) for r in self.targetHashPEs] \
                ))
            self.targetDistHashTable = Chare(DistHash,args=[ \
                self.hWorkersFull, \
                self.nodeConstructorAsFeeder, \
                self.localVarGroupAsFeeder , \
                self.targetHashPEs, \
                self.hashPEs, \
                feederSpec[1:] \
            ],onPE=0)
            charm.awaitCreation(self.targetDistHashTable)
            # self.targetDistHashTable.migrate(self.targetHashPElist[0],awaitable=True).get()
            self.hWorkersFull.setConstraint(**feederDef['opts'],awaitable=True).get()

            self.amFeeder = True
    @coro
    def getMigrationInfo(self):
        if self.amFeeder:
            # self.targetDistHashTable.migrate(self.targetHashPElist[0],awaitable=True).get()
            return [(self.targetHashPElist, self.targetDistHashTable)] + self.targetDistHashTable.getMigrationInfo(ret=True).get()
        else:
            return []
    @coro
    def getTargetDistHashProxy(self):
        return self.targetDistHashTable
    @coro
    def initialize(self):
        # self.hashWorkerChannels = [Channel(self, remote=proxy) for proxy in self.hashWorkerProxies]
        if self.amFeeder:
            # print('Initialized distHashTable group')
            initFut = self.targetDistHashTable.initialize(awaitable=True)
            initFut.get()
            if self.usePosetChecking:
                self.localVarGroupAsFeeder.init(self.hWorkersFull,self.hashPElist,awaitable=True).get()
        # Establish a feedback channel so that the hash table can send messages to the feeder workers:
        feeders = sorted(zip(self.posetPElist,self.feederProxies))
        hashes = sorted(zip(self.hashPElist,self.hashWorkerProxies))
        # TO DO
        # The presence of the following two lines seem to be a bug, since they ensure that no "overlap" PEs are detected.
        # As a result, no query mutex listener is started, so there is effectively no deadlock prevention when two successor worker
        # PEs suspend to query each other. These deadlocks were definitely occurring in pre-HSCC testing, but they don't seem to be
        # occurring now. I don't know it this is because I fixed a bug in hashNode (before many, many nodes were hashed to the same
        # value), and the deadlock is just much, much less likely to occur, or whether the query mutex is now no longer needed.
        # This needs to be ascertained, though.
        self.overlapPElist = {}
        self.mappedPElist = {}
        for idx in self.overlapPElist:
            self.overlapPElist[idx] = (feeders[self.overlapPElist[idx][0]][1], hashes[self.overlapPElist[idx][1]][1])


        myFut = self.feederGroup.initRateChannel(self.overlapPElist, awaitable=True)
        myFut.get()
        #self.feedbackChannels = [Channel(self, remote=proxy) for proxy in feederProxies]

        myFut = self.hWorkersFull.initRateChannelHashEnd(self.overlapPElist,awaitable=True)
        myFut.get()

        # Establish channels from each feeder worker to each hash worker
        myFut = self.feederGroup.initHashChannel(self.hashWorkerProxies , awaitable=True)
        myFut.get()

        myFut = self.hWorkersFull.initHashChannelHashEnd(self.feederProxies,awaitable=True)
        myFut.get()

        # Establish Query channels from each feeder worker to each hash worker
        myFut = self.feederGroup.initQueryChannel(self.hashWorkerProxies , self.thisProxy, awaitable=True)
        myFut.get()

        self.queryMutexChannelsHashEnd = []
        self.queryMutexChannelsHashEnd =  [ Channel(self, remote=self.overlapPElist[pxyIdx][0]) for pxyIdx in self.overlapPElist ]
        self.queryMutexLoopback = Channel(self, remote=self.thisProxy)
        self.queryMutexStatus = {}
        self.queryMutexFuts = {}
        for ch in self.queryMutexChannelsHashEnd:
            self.queryMutexStatus[ch] = 0
            self.queryMutexFuts[ch] = None
        self.queryMutexDone = None

        myFut = self.hWorkersFull.initQueryChannelHashEnd(self.feederProxies,awaitable=True)
        myFut.get()

    @coro
    def updateNodeEqualityFn(self,fn=None, nodeType='standard', tol=1e-9, rTol=1e-9, H=None):
        self.hWorkersFull.updateNodeEqualityFn(fn=fn,nodeType=nodeType,tol=tol,rTol=rTol, H=H, awaitable=True).get()

    @coro
    def setCheckDispatch(self,updateDict):
        assert isinstance(updateDict,dict), f'New dispatch table must be a dictionary!'
        self.hWorkersFull.setCheckDispatch(updateDict,awaitable=True).get()
    @coro
    def getCheckDispatch(self):
        return self.hashWorkerProxies[0].getCheckDispatch(ret=True).get()

    @coro
    def tableApplyMethod(self,method,*args):
        if not isinstance(method,str):
            raise ValueError(f'ERROR: method must be a string')
        self.hWorkersFull.tableApplyMethod(method,*args,awaitable=True).get()

    @coro
    def newTable(self,tableName):
        retVal = self.hWorkersFull.newTable(tableName,ret=True).get()
        return all(retVal)
    @coro
    def isTable(self,tableName):
        retVal = self.hWorkersFull.isTable(tableName,ret=True).get()
        return all(retVal)
    @coro
    def getActiveTable(self):
        retVal = self.hWorkersFull.getActiveTable(ret=True).get()
        assert len(retVal) > 0, f'Error'
        assert all([v==retVal[0] for v in retVal]), f'Error: inconsistent active table names'
        return retVal[0]
    @coro
    def getTabIdx(self,tableName=None):
        if tableName is None:
            tableName = self.thisProxy.getActiveTable(ret=True).get()
        if not self.thisProxy.isTable(tableName,ret=True).get():
            raise ValueError(f'ERROR: table name \'{tableName}\' does not exist!')
        retVal = self.hWorkersFull.getTabIdx(tableName=tableName,ret=True).get()
        assert len(retVal) > 0, f'Error'
        assert all([v==retVal[0] for v in retVal]), f'Error: inconsistent table idx {retVal}'
        return retVal[0]
    @coro
    def activateTable(self,tableName):
        retVal = self.hWorkersFull.activateTable(tableName,ret=True).get()
        return all(retVal)
    @coro
    def copyTable(self,src=None,dest=None):
        retVal = self.hWorkersFull.copyTable(src=src,dest=dest,ret=True).get()
        return all(retVal)
    @coro
    def deleteTable(self,tableName):
        retVal = self.hWorkersFull.deleteTable(tableName,ret=True).get()
        return all(retVal)
    @coro
    def addTag(self,tag,tableName=None):
        retVal = self.hWorkersFull.addTag(tag,tableName=tableName,ret=True).get()
        return retVal
    @coro
    def renameTag(self,tag, newTag, tableName=None):
        retVal = self.hWorkersFull.renameTag(tag,newTag,tableName=tableName,ret=True).get()
        return retVal
    @coro
    def getTags(self,tableName=None):
        retVal = self.hWorkersFull.getTags(tableName=tableName,ret=True).get()[0]
        return retVal
    @coro
    def convertTagNamesToIDs(self, tags, tableName=None):
        retVal = self.hWorkersFull.convertTagNamesToIDs(tags, tableName=tableName,ret=True).get()[0]
        return retVal
    @coro
    def deleteAllTags(self,tableName=None):
        self.hWorkersFull.deleteAllTags(tableName=tableName,awaitable=True).get()
    @coro
    def getFirstInstancesByTag(self, tag, tableName=None):
        return list(itertools.chain.from_iterable( \
                    self.hWorkersFull.getFirstInstancesByTag(tag,tableName=tableName,ret=True).get() \
                ))
    @coro
    def setTrackedProperty(self,p,val):
        self.hWorkersFull(p,val,awaitable=True).get()
    @coro
    def getTrackedProperty(self,p):
        return self.hWorkersFull(p,ret=True).get()[0]
    @coro
    def getTableNames(self):
        retVal = self.hWorkersFull.getTableNames(ret=True).get()
        assert len(retVal) > 0, f'Error'
        assert all([v==retVal[0] for v in retVal]), f'Error: inconsistent active table names {retVal}'
        return sorted(list(retVal[0]))
    @coro
    def decHashedNodeCountFeeder(self,pe):
        self.feederGroup[pe].decHashedNodeCount()

    @coro
    def queryMutexLocalListener(self,ch,chIdx):
        # print('Starting queryMutex LocalListener')
        while True:
            val = ch.recv()
            if val == -2:
                self.queryMutexStatus[ch] = -2
                val = -chIdx
                if any([self.queryMutexStatus[chIt] != -2 for chIt in self.queryMutexChannelsHashEnd]):
                    break
            else:
                val = chIdx

            # print('Query mutex requested for PE ' + str(val))
            ackFut = Future()
            self.queryMutexFuts[ch] = ackFut
            self.queryMutexLoopback.send(val)
            ackFut.get()
            if val < 0:
                break


    @coro
    def queryMutexListen(self):
        while True:
            chIdx = self.queryMutexLoopback.recv()
            # print('reqPE = ' + str(chIdx))
            if chIdx < 0:
                self.queryMutexFuts[self.queryMutexChannelsHashEnd[-chIdx]].send(1)
                self.queryMutexDone.send(1)
                break
            ch = self.queryMutexChannelsHashEnd[chIdx]
            ch.send(1)
            ch.recv()
            localFut = self.queryMutexFuts[ch]
            self.queryMutexFuts[ch] = None
            localFut.send(1)

    @coro
    def sendFeedbackMessage(self,msg):
        for ch in self.feedbackChannels:
            ch.send(msg)


    # This method is superceded by the DistributedHash.initListening -> DistributedHash.levelDone().get() sequence
    # It should be replaced by a method to signal the feeders on the feedback channel when early termination happens
    # @coro
    # def levelDoneChannel(self, doneFut):
    #     hashWorkerStatus = {}
    #     for ch in self.hashWorkerChannels:
    #         hashWorkerStatus[ch] = 0
    #     for ch in charm.iwait(self.hashWorkerChannels):
    #         val = ch.recv()
    #         if val == -2 or val == -3:
    #             hashWorkerStatus[ch] = val
    #         if all([hashWorkerStatus[ch] < 0 for ch in self.hashWorkerChannels]):
    #             doneFut.send(1)
    #             break

    @coro
    def levelDone(self):
        res = all(self.hWorkers.awaitLevel(ret=True).get())
        return res
    @coro
    def levelClosed(self):
        res = all(self.hWorkers.getLevelDone(ret=True).get())
        return res
    @coro
    def seedLevelFullTable(self,clearTable=True):
        status = self.hWorkers.getLevelDone(ret=True).get()
        if any(status) and not all(status):
            print(f'ERROR: cannot reset level because level enumeration is in progress')
            return False
        self.hWorkers.seedLevelListFullTable(awaitable=True).get()
        self.thisProxy.scheduleNextLevel(clearTable=clearTable,awaitable=True).get()
        return True
    @coro
    def levelDoneSecondary(self):
        checkVal = None
        if self.amFeeder:
            if self.usePosetChecking:
                self.targetDistHashTable.awaitPending(awaitable=True).get()
            # print(f'Secondary Hash table shut down listener')
            self.hWorkers.sendAll(-2,awaitable=True).get()
            self.hWorkers.closeQueryChannels(awaitable=True).get()
            self.hWorkers.flushMessages(ret=True).get()

            # print('Finished looking for successors on level ' + str(level))
            checkVal = self.targetDistHashTable.levelDone(ret=True).get()
            # if not checkVal or timedOut:
            #     if timedOut: checkVal = None
        return None
    @coro
    def awaitShutdownSecondary(self):
        feederVal = None
        if self.amFeeder:
            feederVal = self.targetDistHashTable.awaitShutdown(ret=True).get()
        return feederVal
    @coro
    def getLevelList(self):
        nextlevel = Future()
        self.hWorkersFull.getLevelList(nextlevel)
        return nextlevel.get()

    @coro
    def scheduleNextLevel(self,clearTable=True):
        doneFuts = [Future() for k in range(len(self.feederProxies))]
        for k in range(len(doneFuts)):
            self.feederProxies[k].initList(doneFuts[k])

        cnt = 0
        for fut in charm.iwait(doneFuts):
            cnt += fut.get()

        nextLevel = self.hWorkersFull.getLevelSizes(ret=True).get()
        nextLevelSize = sum(nextLevel)

        hashPEidx = 0
        doneFuts = []
        feederPEOffset = 0
        for hashPEidx in range(len(self.hashPElist)):
            if nextLevel[self.hashPElist[hashPEidx]] > 0:
                doneFuts.append(Future())
                self.hashWorkerProxies[hashPEidx].distributeTableChunk(feederPEOffset,doneFuts[-1],clearTable=clearTable)
                feederPEOffset = nextLevel[self.hashPElist[hashPEidx]] % len(self.posetPElist)
        cnt = 0
        for fut in charm.iwait(doneFuts):
            cnt += fut.get()

        return nextLevelSize




    @coro
    def awaitPending(self, usePosetChecking=True):
        outstandingHashesPrev = None
        cnt = 0
        while usePosetChecking:
            outstandingHashes = self.feederGroup.getHashedNodeCount(ret=True).get()
            hashCount = [ x == 0 for x in outstandingHashes ]
            # print(f'hashCount = {hashCount} P{self.feederGroup.getHashedNodeCount(ret=True).get()}')
            # print(f'PE {charm.myPe()}: pendingCnt = {(hashCount, schedCount)}; hashPEs = {self.hashPElist}')
            if all(hashCount):
                break
            if not outstandingHashesPrev is None and sum(outstandingHashes) >= sum(outstandingHashesPrev):
                if cnt < 9:
                    f = Future()
                    f.send(1)
                    f.get()
                else:
                    charm.sleep(0.001)
            outstandingHashesPrev = outstandingHashes
            cnt = (cnt + 1) % 10
        if usePosetChecking:
            self.feederGroup.resetHashedNodeCount(awaitable=True).get()

    @coro
    def awaitShutdown(self):
        if not self.queryMutexDone is None:
            self.queryMutexDone.get()
        all(self.hWorkers.awaitQueries(ret=True).get())
        listenerShutdownFut = Future()
        # print('Awaiting listener shutdown...')
        self.hWorkersFull.awaitListenerShutdown(listenerShutdownFut)
        val = listenerShutdownFut.get()
        # print('Finished listener shutdown...')
        # print('Count was ' + str(val))
        return val

    @coro
    def getWorkerProxy(self):
        return self.hWorkers
    @coro
    def getWorkerProxyFull(self):
        return self.hWorkersFull
    @coro
    def initListening(self,allDone,queryReturnInfo=False):
        for ch in self.queryMutexChannelsHashEnd:
            self.queryMutexStatus[ch] = 0
        if len(self.queryMutexChannelsHashEnd) > 0:
            for k in range(len(self.queryMutexChannelsHashEnd)):
                self.thisProxy.queryMutexLocalListener(self.queryMutexChannelsHashEnd[k],k)
            self.queryMutexDone = Future()
            self.thisProxy.queryMutexListen()
        doneFuts = [Future() for k in range(len(self.hashWorkerProxies))]
        for k in range(len(doneFuts)):
            self.hashWorkerProxies[k].initListen(doneFuts[k],queryReturnInfo=queryReturnInfo)
        cnt = 0
        for fut in charm.iwait(doneFuts):
            cnt += fut.get()
        # print('**** Count is ' + str(cnt) + ' ****')


        allDone.send(cnt)
        self.hWorkers.listen()
        # print('All workers done!')
        # self.hWorkers.listen()

    @coro
    def initListeningSecondary(self,allDone):
        self.targetDistHashTable.initListening(allDone,awaitable=True).get()

    @coro
    def startListeningSecondary(self):
        self.hWorkersFull.startListening(awaitable=True).get()

    @coro
    def clearHashTable(self):
        self.hWorkersFull.clearHashTable(awaitable=True).get()

    @coro
    def resetLevelCount(self):
        self.hWorkersFull.resetLevelCount(awaitable=True).get()

    @coro
    def getTable(self,tableName=None):
        if tableName is not None and not self.thisProxy.isTable(tableName,ret=True).get():
            raise ValueError(f'ERROR: table {tableName} does not exist!')
        return list(itertools.chain.from_iterable(self.hWorkersFull.getTable(tableName=tableName,ret=True).get()))
    @coro
    def getTableStore(self,props=None,tableName=None):
        if tableName is not None and not self.thisProxy.isTable(tableName,ret=True).get():
            raise ValueError(f'ERROR: table {tableName} does not exist!')
        retVal = {}
        retVal['table'] = list(itertools.chain.from_iterable(self.hWorkersFull.getTable(tableName=tableName,ret=True).get()))
        retVal2 = self.thisProxy.getTableStoreProperties(props=props,tableName=tableName,ret=True).get()
        return retVal | retVal2
    @coro
    def getTableStoreProperties(self,props=None,tableName=None):
        if tableName is not None and not self.thisProxy.isTable(tableName,ret=True).get():
            raise ValueError(f'ERROR: table {tableName} does not exist!')
        return self.hashWorkerProxies[0].getTableStoreProperties(props=props,tableName=tableName,ret=True).get()
    @coro
    def setTableStoreProperties(self,props,tableName=None):
        if tableName is not None and not self.thisProxy.isTable(tableName,ret=True).get():
            raise ValueError(f'ERROR: table {tableName} does not exist!')
        self.hWorkersFull.setTableStoreProperties(props,tableName=tableName,awaitable=True).get()
        return True
    @coro
    def getTableNonFlat(self,tableName=None):
        if tableName is not None and not self.thisProxy.isTable(tableName,ret=True).get():
            raise ValueError(f'ERROR: table {tableName} does not exist!')
        return self.hWorkersFull.getTable(tableName=tableName,ret=True).get()
    @coro
    def getTableHash(self,tableName=None):
        if tableName is not None and not self.thisProxy.isTable(tableName,ret=True).get():
            raise ValueError(f'ERROR: table {tableName} does not exist!')
        return reduce(operator.ior, self.hWorkersFull.getTableHash(tableName=tableName,ret=True).get(), {})
    @coro
    def getTableLen(self,tableName=None):
        if tableName is not None and not self.thisProxy.isTable(tableName,ret=True).get():
            raise ValueError(f'ERROR: table {tableName} does not exist!')
        return sum(self.hWorkersFull.getTableLen(tableName=tableName,ret=True).get())
    @coro
    def getTaggedNodes(self,tags=None,tableName=None):
        if tableName is not None and not self.thisProxy.isTable(tableName,ret=True).get():
            raise ValueError(f'ERROR: table {tableName} does not exist!')
        return list(itertools.chain.from_iterable(self.hWorkersFull.getTaggedNodes(tags=tags,tableName=tableName,ret=True).get()))
    @coro
    def getTaggedNodesHash(self,tags=None,tableName=None):
        if tableName is not None and not self.thisProxy.isTable(tableName,ret=True).get():
            raise ValueError(f'ERROR: table {tableName} does not exist!')
        return reduce(operator.ior, self.hWorkersFull.getTaggedNodesHash(tags,tableName=tableName,ret=True).get(), {})
    @coro
    def registerEnumChannels(self, remChare):
        if remChare in self.enumChannels:
            print(f'Warning: remote Chare already registered!')
            return
        chans = {'extData':Channel(self,remote=remChare), 'extCtrl':Channel(self,remote=remChare), 'hashWorkers':[]}
        remChare.registerEnum(self.thisProxy,awaitable=True).get()
        chans['hashWorkers'] = [{'data':Channel(self,remote=r),'ctrl':Channel(self,remote=r)} for r in self.hashWorkerProxies]
        for r in self.hashWorkerProxies:
            r.registerEnumHashEnd(self.thisProxy,remChare,awaitable=True).get()
        self.enumChannels[remChare] = chans

    @coro
    def enumTable(self, remChare, statusFut):
        if not remChare in self.enumChannels:
            print(f'Error: remote chare is not registered!')
            return
        dataChan = self.enumChannels[remChare]['extData']
        ctrlChan = self.enumChannels[remChare]['extCtrl']
        hashChannels = self.enumChannels[remChare]['hashWorkers']

        listenerStats = []
        remsReady = []
        for r in self.hashWorkerProxies:
            f = Future()
            r.enumListener(remChare,f)
            listenerStats.append(f)
        for remStat in charm.iwait(listenerStats):
            v = remStat.get()
            if v >= 0:
                remsReady.append(v)
        if len(remsReady) < len(self.hashWorkerProxies):
            for rIdx in remsReady:
                hashChannels[rIdx]['ctrl'].send(-1)
                rcvVal = hashChannels[r]['data'].recv()
                while not rcvVal is None:
                    rcvVal = hashChannels[rIdx]['data'].recv()
            print(f'Failed to start all enumerator listeners on hash workers. Exiting...')
            statusFut.send(False)
            return
        statusFut.send(True)
        print(f'Successfully started all enumerator listeners')
        term = False
        next = False
        for rIdx in range(len(self.hashWorkerProxies)):
            ch = hashChannels[rIdx]
            dataVal = 1
            while not dataVal is None:
                if next and not term:
                    ctrlVal = 1
                    next = False
                elif term:
                    ctrlVal = -1
                else:
                    ctrlVal = ctrlChan.recv()
                if ctrlVal > 0:
                    # print(f'Passing next signal to hash workers')
                    ch['ctrl'].send(1)
                else:
                    ch['ctrl'].send(-1)
                    dataVal = ch['data'].recv()
                    # print(f'Shutting down enumListener on PE {charm.myPe()} (received {dataVal})')
                    assert dataVal is None
                    term = True
                    continue
                dataVal = ch['data'].recv()
                if not dataVal is None:
                    dataChan.send(dataVal)
                else:
                    # print(f'Sent transition value on control channel')
                    if rIdx < len(self.hashWorkerProxies) - 1:
                        next = True
        dataChan.send(None)




        # for ch in hashChannels:
        #     ch['ctrl'].send(-1)
        # for ch in hashChannels:
        #     rcvVal = ch['data'].recv()
        #     while not rcvVal is None:
        #         rcvVal = ch['data'].recv()
        #     print(f'Finished shutting down enumerator listener {ch}')



