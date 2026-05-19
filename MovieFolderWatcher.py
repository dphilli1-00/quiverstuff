import traceback

import matlab.engine

from pwPCA import compress_save_qsm

import sys
import json
import time
from datetime import datetime
from threading import Timer

import concurrent.futures

import os.path
from os.path import exists
from os.path import basename

from shutil import copyfile

class MovieFolderWatcher:

    def __init__(self):
        self.rootToCompress = 'W:\\'
        self.rootToCompressKeep = 'W:\\CompressAndKeepOriginal'
        self.rootToIgnore = 'W:\\NoCompressionAction'
        self.rootDestination = 'V:\\'
        self.time2WakeupInSec = 30 * 60  # 30 minutes
        self.compressionStatusLog = 'V:\\compressionStatus.log'
        self.copyLocalToCompress = True
        self.saveToDestinationDirectly = False
        self.qsmCompletionCue = 'Csharpsvcmplt'
        self.filesCompletionCue = 'Matlabsvcmplt'
        self.nProc = -1
        self.myId = -1

        self.isCompressionPerformed = False
        self.time2WakeupInSecCurrent = self.time2WakeupInSec;
        self.time2WakeupInSecUpperBound = min(self.time2WakeupInSec*100, 60*30) # <=30 minutes
        self.time2WakeupInSecLowerBound = max(self.time2WakeupInSec/100, 5) # 5 seconds
        self.time2checkThreadHealth = 60*60*2 # once every 2 hours
        self.keepRunning = False
        self.moviesCompressedInBatch = 0

        self.wakesSinceLastCompression = 0  # number of times folder-search has happened w/o finding a movie
        self.disconnectEngineThreshold = 5

        self.batchActive = False
        self.prev_batchActive = False
        self.prev_moviesCompressedInBatch = 0
        self.currentHealthCheckCount = 0 # incremented on every health check callback
        self.maxHealthChecksBeforeRestart = 3 # max downtime (i.e. no compression) = self.time2checkThreadHealth * this
        self.maxHeartbeat = 1000

        self.T = None
        self.heartbeatCheck = None
        self.heartbeat = 0
        self.prev_heartbeat = -1
        self.useGpu = True

        self.matlabEngine = None
        self.requiredConfigValues = [ 'rootToCompress', 'rootToCompressKeep', 'rootToIgnore', 'rootDestination',\
                                      'time2WakeupInSec', 'compressionStatusLog', 'copyLocalToCompress',\
                                      'saveToDestinationDirectly']
        self.threadPool = None

        self.fullDebugLogs = False   # Setting to true will cause any calls to debugLogMessage to write to the log files.
                                    # Setting to false will cause any call to debugLogMessage to return w/o writing.
                                    # useful for diagnosing errors that occur during the recursive search however,
                                    # enabling this does result in very large status logs that might become unyieldy for
                                    # manual parsing.

    def Start(self, myidA, nProcA, cfgFilename):
        myid = int(myidA)
        nProc = int(nProcA)

        if (myid < 1) or (nProc < 1) or (myid > nProc):
            print( 'Bad myid/nProc for MovieFolderWatcher. Both shall be positive ints and myid <= nProc.' )
            return

        if exists(cfgFilename) is False:
            print( 'cfg file does not exist  for movieFolderWatcher. Default may be inappropriate.' )
            return

        if (self.matlabEngine is None):
            self.matlabEngine = matlab.engine.start_matlab()

        self.myId = myid
        self.nProc = nProc

        # read cfg from file
        cfg = None

        try:
            with open(cfgFilename, "r") as cfgFile:
                cfg = json.load(cfgFile) # returns as dict
        except BaseException as ex:
            print( 'failed to open configuration file; exiting' )
            print( ex )
            return

        for i in range(len(self.requiredConfigValues)):
            if self.requiredConfigValues[i] not in cfg:
                print( 'missing required  value in config file. missing value = ' + str(self.requiredConfigValues[i]))
                return

        self.rootToCompress         = cfg['rootToCompress']
        self.rootToCompressKeep     = cfg['rootToCompressKeep']
        self.rootToIgnore           = cfg['rootToIgnore']
        self.rootDestination        = cfg['rootDestination']
        self.time2WakeupInSec       = int(cfg['time2WakeupInSec'])
        self.compressionStatusLog   = cfg['compressionStatusLog']

        if int(cfg['copyLocalToCompress']) == 0:
            self.copyLocalToCompress = False
        else:
            self.copyLocalToCompress = True

        if int(cfg['saveToDestinationDirectly']) == 0:
            self.saveToDestinationDirectly = False
        else:
            self.saveToDestinationDirectly = True

        # change the log filename so each process has its own log
        self.compressionStatusLog = self.compressionStatusLog + str(myid) + 'of' + str(nProc) + '.log'

        # wakeup related settings
        self.time2WakeupInSecCurrent = self.time2WakeupInSec;
        self.time2WakeupInSecUpperBound = min(self.time2WakeupInSec*100, 60*30) # <=30 minutes
        self.time2WakeupInSecLowerBound = max(self.time2WakeupInSec/100, 5) # 5 seconds
        self.isCompressionPerformed = False

        # safe_listdir fields
        if (self.threadPool is None):
            self.threadPool = concurrent.futures.ThreadPoolExecutor()

        self.updateCompressionStatusLog( 'new thread initialization' )

        self.batchProc() # always process at startup

        # Create timer to call next batchProc() in configured interval
        self.T = Timer(self.time2WakeupInSecCurrent, self.compressionTimerCallback)
        self.T.start()

        # Create timer to create self-checking heartbeat thread
        self.heartbeatCheck = Timer(self.time2checkThreadHealth, self.compressionThreadHealthCallback)
        self.heartbeatCheck.daemon = True
        self.heartbeatCheck.start()

        self.keepRunning = True
        while (self.keepRunning):
            time.sleep(self.time2WakeupInSec)

        self.T = None   # main process thread
        self.heartbeatCheck = None   # thread health

        self.matlabEngine.quit()
        self.matlabEngine = None
        self.updateCompressionStatusLog( str.format( 'stop condition {0}; thread exiting', self.keepRunning) )
        sys.exit(0)

    def batchProc(self):
        """
        Main function that performs depth-first search for files to compression.
        """
        self.updateCompressionStatusLog( 'Start batch compression' )
        self.isCompressionPerformed = False
        self.moviesCompressedInBatch = 0

        if self.batchActive is False:
            self.batchActive = True

        # If 3 roots don't meet the assumption above, traverse in order
        self.findAndCompressInPath(self.rootToCompress)

        if (self.moviesCompressedInBatch > 0):
            self.updateCompressionStatusLog( str.format( 'movies compressed in batch = {0}', self.moviesCompressedInBatch) )
            self.wakesSinceLastCompression = 0
        elif (self.matlabEngine is not None):
            # only need to increment if the engine is still initialized when no movies are compressed in batch
            self.wakesSinceLastCompression = self.wakesSinceLastCompression + 1

        self.updateCompressionStatusLog( 'End batch compression' )

        if self.batchActive is True:
            self.batchActive = False;

        if (self.wakesSinceLastCompression >= self.disconnectEngineThreshold and self.matlabEngine is not None):
            self.updateCompressionStatusLog( str.format('No movies found in last {0} wake cycles, stopping matlab engine', self.wakesSinceLastCompression ) )
            self.matlabEngine.quit()
            self.matlabEngine = None
            self.updateCompressionStatusLog( 'matlab engine stopped' )

        if (self.isCompressionPerformed):
            self.time2WakeupInSecCurrent = self.time2WakeupInSecUpperBound
        else:
            self.time2WakeupInSecCurrent = min(self.time2WakeupInSecCurrent*2, self.time2WakeupInSecUpperBound)
        # Don't update timer here (may not be created yet). See timer callback


    def updateCompressionStatusLog(self, msg):
        """
        Update compression log with provided message and appended timestamp
        """
        fd = open(self.compressionStatusLog, "a")
        fd.write( datetime.now().strftime("%Y/%m/%d, %H:%M:%S") + ' STATUS:' + msg + '\n')
        fd.close()
        fd = None

    def debugLogMessage(self, msg):
        """
        Update compression log with provided message and appended timestamp.
        Only logs a message if self.fullDebugLogs is true; otherwise returns w/o logging anything
        """
        if not self.fullDebugLogs:
            return

        fd = open(self.compressionStatusLog, "a")
        fd.write( datetime.now().strftime("%Y/%m/%d, %H:%M:%S") + ' DEBUG: ' + msg + '\n')
        fd.close()
        fd = None

    def isLeafNode(self, dirPath):
        """
        Args:
            dirPath: Full path to location to determine if dirPath is a leaf node

        Returns:
            leafNode: boolean, True if dirPath is a leaf node
            qsmComplete: boolean, True if C# marker file is found
            filesComplete: boolean, True if Matlab marker file is found
            emptyDir: boolean, True if dirPath is empty
        """
        leafNode = True
        qsmComplete = True
        filesComplete = True
        emptyDir = True

        self.debugLogMessage('listing = os.listdir( ' + dirPath + ' )')
        #listing = os.listdir(dirPath)
        [listing, ret] = self.safe_listdir(dirPath)
        if (listing is None) and (ret <= 0):
            self.debugLogMessage( f'isLeafNode: safe_listdir returned none, returning up recursion')
            # all values will return as true
            return leafNode, qsmComplete, filesComplete, emptyDir, -1

        self.debugLogMessage('listing = ' + str(listing) )
        sz = len(listing)

        for i in range(sz):
            dir_struct = dirPath + os.path.sep + listing[i]
            if (listing[i] == '.') or (listing[i] == '..'):
                continue
            emptyDir = False

            if basename(dir_struct).endswith('.qsm'):
                name = os.path.splitext(basename(dir_struct))[0]  # grab name of file without extension
                mFile = '.' + name + self.qsmCompletionCue
                csFile = '.' + name + self.filesCompletionCue
                mFound = False
                csFound = False

                for j in range(sz):
                    mydir_struct = dirPath + os.path.sep + listing[j]
                    if (basename(mydir_struct) == mFile):
                        mFound = True
                    elif (basename(mydir_struct) == csFile):
                        csFound = True

                if not mFound or not csFound:
                    if not csFound:
                        qsmComplete = False
                    if not mFound:
                        filesComplete = False
                    break

            if os.path.isdir(dir_struct):
                leafNode = False
                break
        # END of outer FOR loop

        return leafNode, qsmComplete, filesComplete, emptyDir, 1

    def deleteSavingCompletionIndicators(self, fullpath):
        """
        Deletes saving completion cue files in passed file path.
        """
        if exists(fullpath):
            #listing = os.listdir(fullpath)
            [listing, ret] = self.safe_listdir(fullpath)
            if (listing is None) and (ret <= 0):
                self.debugLogMessage( f'deleteSavingCompletionIndicators: safe_listdir returned none, returning up recursion')
                return

            sz = len(listing)

            for i in range(sz):
                dir_struct = fullpath + os.path.sep + listing[i]

                if basename(dir_struct).endswith(self.qsmCompletionCue) or \
                   basename(dir_struct).endswith(self.filesCompletionCue):
                    print('deleting file ' + dir_struct + '\n')
                    os.remove(dir_struct)

    def findAndCompressInPath(self, dirPath):
        """
        Performs a depth-first search for .QSM files to perform compression on.
        Previously named "depthFirstTraverse".
        """
        self.heartbeat_beat()

        if dirPath.startswith(self.rootToIgnore):
            return
        if dirPath.endswith('stop'):
            self.keepRunning = False
            return

        self.debugLogMessage('checking if leaf node = ' + dirPath)
        leafNode, qsmComplete, filesComplete, emptyDir, ret = self.isLeafNode(dirPath)
        self.debugLogMessage('results: ' + str(leafNode) + str(qsmComplete) + str(filesComplete) + str(emptyDir))

        if leafNode and qsmComplete and filesComplete and emptyDir and (ret < 0):
            # impossible conditions for valid compression folders as qsmComplete/filesComplete only True with presence
            # of marker files, conflicting with emptyDir = True
            self.debugLogMessage('early recursion exit due to timeout')
            return

        if (leafNode) and not (qsmComplete and filesComplete):
            self.debugLogMessage('leaf node dirPath = ' + dirPath + '  : filesComplete FALSE, qsmComplete FALSE')
            return # wait until both complete

        if leafNode and emptyDir and \
            dirPath is not self.rootToIgnore and \
            dirPath is not self.rootToCompressKeep and \
            dirPath is not self.rootToCompress:
            try:
                if exists(dirPath):
                    self.debugLogMessage('non-exception, leaf & empty dir found, removing')
                    os.removedirs(dirPath)
            except BaseException as ex:
                self.debugLogMessage('exception caught: ' + str(ex))
            return

        #listing = os.listdir(dirPath)
        [listing, ret] = self.safe_listdir(dirPath)
        if (listing is None) and (ret <= 1):
            self.debugLogMessage( f'findAndCompressInPath: safe_listdir returned none, returning up recursion')
            return

        sz = len(listing)
        cleanupSavingCompletion = True

        for i in range(sz):
            dir_struct = dirPath + os.path.sep + listing[i]
            if basename(dir_struct) == '.' or basename(dir_struct) == '..':
                continue

            fullpath = dir_struct
            if os.path.isdir(dir_struct):
                self.debugLogMessage('search down: ' + fullpath)
                # Skip FOVs not assigned to this process
                if basename(dir_struct).startswith('FOV_'):
                    fov = int(basename(dir_struct)[5:8])
                    if fov % self.nProc is not (self.myId - 1):
                        continue
                # END of IF dir_struct.startswith('FOV_')

                self.findAndCompressInPath(fullpath)
                # keep the stop folder so other programs can react to it
                if len(dir(fullpath)) == 2 and ~fullpath.endswith('stop') and (fullpath is not self.rootToCompressKeep):
                    try:
                        if exists(fullpath):
                            self.debugLogMessage( 'removing directory at ' + fullpath)
                            os.removedirs(fullpath) # processed and folder becomes empty now
                    except BaseException as ex:
                        print(ex)
            else: # dir_struct is not a directory
                # skip them and delete them after the loop

                if dir_struct.endswith(self.qsmCompletionCue) or dir_struct.endswith(self.filesCompletionCue):
                    continue

                print( 'processing file ' + fullpath)
                keepOriginal = fullpath.startswith(self.rootToCompressKeep)

                toFullpath = ''

                if keepOriginal:
                    toFullpath = fullpath.replace(self.rootToCompressKeep, self.rootDestination)
                else:
                    toFullpath = fullpath.replace(self.rootToCompress, self.rootDestination)

                print('src=' + fullpath + ', des=' + toFullpath)

                try:
                    if dir_struct.endswith('qsm'):
                        origQsm = fullpath
                        compQsm = toFullpath
                        if self.copyLocalToCompress:
                            origQsm = dir_struct
                            copyfile( fullpath, origQsm )

                        if not self.saveToDestinationDirectly:
                            # change compressed qsm file to temporary name
                            compQsm = os.path.dirname(fullpath) + os.path.sep + str(self.myId) + 'of' + str(self.nProc) + '.qsm'
                        else:
                            self.ensureFoldersInPath( toFullpath )

                        # Replacement calls for CompressMovieViaPCA
                        origQsmQ = origQsm
                        compQsmQ = compQsm
                        tempFile = ''

                        if self.matlabEngine is None:
                            self.updateCompressionStatusLog( 'new movies found, matlab engine initializing' )
                            self.matlabEngine = matlab.engine.start_matlab()
                            self.updateCompressionStatusLog( 'matlab engine initialized' )

                        # Create patch size temp file from matlab function (requires LoadMovie)
                        # nargout required to for Matlab Engine to output correct number of return values (default = 1)
                        origQsm, compQsm, tempFile = self.matlabEngine.CreateTempFileForPCA( origQsmQ, compQsmQ, nargout=3 )

                        # remove artifacts caused by data marshaling when returning strings from Matlab code
                        origQsm = origQsm.replace('\'', '')
                        compQsm = compQsm.replace('\'', '')
                        tempFile = tempFile.replace('\'', '')

                        compress_save_qsm(origQsm, compQsm, usingFloat32=True, usingGpu=self.useGpu)

                        if exists(tempFile):
                            os.remove(tempFile)

                        # Update compression movie metadata (requires LoadMovie)
                        if exists(compQsm):
                            # Functions called via Matlab Engine default to 1 return value.
                            # Functions w/o output arguments need to specify nargout=0
                            self.moviesCompressedInBatch = self.moviesCompressedInBatch + 1
                            self.matlabEngine.UpdateCompressedMetadataFromPy(compQsm, nargout=0)
                            # TODO: Modifying the movie metadata does not require the use of the Matlab engine, but
                            #   to do so in Python this does require us to be able to call LoadMovie in Python.
                            #   Remove matlab engine after LoadMovie has been migrated to Python.

                        if not self.saveToDestinationDirectly:
                            self.copyFileEnsureFolder( compQsm, toFullpath )
                            self.debugLogMessage( 'saveToDestinationDirectly = ' + str(self.saveToDestinationDirectly) + '; deleting ' + compQsm )
                            os.remove(compQsm)

                        if keepOriginal:
                            originalQsmPath = self.composePathWithOriginal( toFullpath )
                            self.copyFileEnsureFolder( origQsm, originalQsmPath )

                        if self.copyLocalToCompress:
                            self.debugLogMessage( 'copyLocalToCompress = ' + str(self.copyLocalToCompress) + '; deleting ' + origQsm)
                            os.remove( origQsm )
                    else:
                        self.copyFileEnsureFolder( fullpath, toFullpath ) # non-qsm files

                    self.debugLogMessage( 'removing path on NAS ' + fullpath )
                    os.remove( fullpath ) # delete at NAS
                    self.isCompressionPerformed = True
                except BaseException as ex:
                    # Don't do anything - most likely issues are transient, e.g.
                    # network issues, file being updated, etc. Hopefully, the issues would
                    # be resolved on the next traversal
                    cleanupSavingCompletion = False
                    self.updateCompressionStatusLog( 'exception caught:' + str(ex) )
                    self.debugLogMessage( f'  stack trace: {traceback.format_exc()}')

                # END of TRY-EXCEPT
            # END of IF-ELSE
        # END of FOR loop

        # clean-up the folder content so it can be removed at its parent level
        # if failed, don't clean up to allow revisit next round
        if qsmComplete and filesComplete and cleanupSavingCompletion:
            self.debugLogMessage('cleanup for ' + dirPath)
            self.deleteSavingCompletionIndicators( dirPath )
    # END of function

    def ensureFoldersInPath(self, toPath):
        """
        Verifies full path exists. If any part of the path is not found, the required
        folders will be created while traversing to the destination
        """
        pathParts = toPath.split( os.path.sep )
        if len( pathParts ) > 1:
            if toPath[0] is os.path.sep:
                tmpPath = os.path.sep
            else:
                tmpPath  = ''

            for i in (range(len(pathParts) - 1)):
                tmpPath = tmpPath + pathParts[i] + os.sep
                if not exists( tmpPath ):
                    os.mkdir( tmpPath )
            # END of FOR loop
        # END of IF statement
    # END of function

    def copyFileEnsureFolder(self, fromPath, toPath):
        """
        Verifies toPath exists and copies file pointed to by fromPath and copies
        to location specified by toPath.
        """
        self.ensureFoldersInPath( toPath )
        copyfile( fromPath, toPath )

    def composePathWithOriginal(self, path):
        """
        Takes the passed file path and appends '_original' to the filename
        while preserving the full path and file extension. Does not make any guarantees the
        path is valid.
        """
        pathParts = os.path.split(path)
        pathStr = pathParts[0]
        name = pathParts[1]
        fileNme, ext = os.path.splitext(name)
        originalPath = pathStr + os.sep + name + '_original' + ext
        return originalPath

    def compressionTimerCallback(self): # obj, event):
        """
        Callback function used to proc the next wakeup event for the main folder watcher.
        """
        print('compression callback @ ' + datetime.now().strftime("%H:%M:%S"))

        self.batchProc()
        if self.keepRunning:
            self.T = None
            self.T = Timer(self.time2WakeupInSecCurrent, self.compressionTimerCallback).start()

    def compressionThreadHealthCallback(self):
        """
        Callback function used to check current thread health
        """
        threadHealthy = True

        if self.batchActive or (self.prev_batchActive != self.batchActive):
            self.currentHealthCheckCount = self.currentHealthCheckCount + 1
            self.debugLogMessage(f'compression health check')

            # conditions where thread is potentially unhealthy and needs a restart
            #   - batchActive AND (lastCompressedCount == currentCompressedCount)
            #   - prev_heartbeat == cur_heartbeat
            if self.batchActive:
                if self.prev_moviesCompressedInBatch == self.moviesCompressedInBatch:
                    # it's possible this could be
                    threadHealthy = False
        # end of batchActive conditions

        if self.prev_heartbeat == self.heartbeat:
            # heartbeat increments on every call of findAndCompressInPath entry
            threadHealthy = False
        else:
            self.prev_heartbeat = self.heartbeat

        if (self.prev_batchActive != self.batchActive):
            self.prev_batchActive = self.batchActive

        if not threadHealthy:
            # only reschedule main process if we have exceeded number of checks
            if self.currentHealthCheckCount > self.maxHealthChecksBeforeRestart:
                self.debugLogMessage(f'compression thread health poor; restarting' )

                # reschedule new timer for main compression loop
                self.T = None
                self.T = Timer(self.time2WakeupInSecCurrent, self.compressionTimerCallback)
                self.T.daemon = False # need to set this to avoid setting it to a daemon thread by the calling thread
                self.T.start()
        else:
            self.currentHealthCheckCount = 0

        #else
        #   do nothing, no need to check thread health if a batch is not active
        if self.keepRunning:
            self.heartbeatCheck = None
            self.heartbeatCheck = Timer(self.time2checkThreadHealth, self.compressionThreadHealthCallback)
            self.heartbeatCheck.daemon = True
            self.heartbeatCheck.start()

    def heartbeat_beat(self):
        """
        Increments heartbeat counter by 1 and if exceeded max, reset to 0.
        """
        self.heartbeat = self.heartbeat + 1

        if self.heartbeat > self.maxHeartbeat:
            self.heartbeat = 0

    def safe_listdir(self, path, timeout=5):
        """
        returns 0 if not initialized, returns -1 if timeout, returns 1 for valid result
        """
        if self.threadPool is None:
            return [None, 0]

        listDirFuture = self.threadPool.submit(os.listdir, path)
        try:
            return [listDirFuture.result(timeout), 1]
        except concurrent.futures.TimeoutError as timeoutErr:
            self.debugLogMessage( f'listdir TimeoutError caught. timeoutErr = {timeoutErr}' )
            return [None, -1]


if __name__ == '__main__':
    argv = sys.argv

    if len(argv) != 4:
        print( 'Incorrect number of arguments - expect python MovieFolderWatcher.py myid nProc cfgFilename')
    else:
        watcher = MovieFolderWatcher()
        watcher.Start(argv[1], argv[2], argv[3])
