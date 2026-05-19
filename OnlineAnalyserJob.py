import os
import re
from datetime import datetime

# Max Movie size
_xlargeMax  = 8000  # MB
_2xlargeMax = 16000
_4xlargeMax = 32000
_8xlargeMax = 39000

_instanceSizeBuffer = 7000 # MB

class OnlineAnalyserJob:
  def __init__(self):
    self.Complete = False
    self.beingRun = False
    self.numDeliverables = None
    self.FailedToDeliverMessages = 0
    self.FailureMessage = ''  # used to propagate a description of a failure condition upwards
    self.blockingJobs = []
    self.targets = []
    self.logFile = None
    self.numFailures = 0
    self.MaximumFailures = 2
    self.workUnits = 1.0  # default, this is used to compute timeToFinish in AWS_LoadBalancer
    self.instanceType = 'r5.xlarge'
    self.ramdiskSize = '15000'    # in Mb

  def StartMessage(self):
    """
    returns a list of messages to send to the client to begin this Job
    """
    messages = self._makeMessages()
    self.numDeliverables = sum('upload:' in m for m in messages)
    return messages

  def _makeMessages(self):
    """
    This must be overridden in derived class.
    returns a list of messages to send to the client to begin this Job
    """
    raise NotImplementedError()

  def IsReady(self):
    """
    returns true if the job is ready to be run
    """
    return all(job.Complete for job in self.blockingJobs) \
           and not self.beingRun

  def IsDone(self):
    """
    returns true if self.progress is 1
    """
    return self.numDeliverables <= 0

  def __str__(self):
    """
    returns text description of Job
    """
    if len(self.targets) == 0:
      targetStr = 'no targets'
    elif len(self.targets) == 1:
      targetStr = 'target: %s' % self.targets[0]
    else:
      targetStr = 'targets: %s' % ', '.join(self.targets)
    return '%s with %s' % (self.__class__.__name__, targetStr)


class SegmentJob(OnlineAnalyserJob):
  def __init__(self, fullFileName, volatileFolder,
               matlabRuntime, bReleaseTest=0, analysisArguments='', instanceOverride='Auto'):
    OnlineAnalyserJob.__init__(self)
    self.bReleaseTest = bReleaseTest
    self.volatileFolder = volatileFolder
    self.targets = [fullFileName]
    self.matlabRuntime = matlabRuntime
    self.analysisArguments = analysisArguments
    # pathInBucket is everything after the first '/'
    #  (path to file with no bucket name, no starting '/'
    pathInBucket = fullFileName.split('/', 1)[1]
    # filename is path to file without extension
    #  (path to file with no bucket name, no starting '/'
    self.fileName = os.path.splitext(pathInBucket)[0]
    # parentFolder is full path to parent folder
    #  (no bucket name, no starting '/', but there is trailing '/')
    self.parentFolder, baseName = os.path.split(self.fileName)
    self.logFile = self.parentFolder + '/' + \
                   'clientError_%s.log' % baseName
    if (instanceOverride == 'Auto'):
      self.instanceType = DetermineInstanceType(DetermineMovieSize(fullFileName))
    else:
      self.instanceType = instanceOverride

    self.ramdiskSize = str(DetermineRamdiskSize(self.instanceType))

  def _makeMessages(self):
    """
    returns a list of messages to send to the client to begin this Job
    """
    messages = []
    target = self.targets[0]
    messages.append('download:%s:~/%s.qsm' % (target, self.fileName))
    fileToRunOn = '~/%s.qsm' % self.fileName
    if self.bReleaseTest==1:
        runCommand = 'execute:~/run_CompiledAnalyzeMovieReleaseTest.sh %s %s' \
               % (self.matlabRuntime, fileToRunOn.replace(' ', '\ '))
    elif self.bReleaseTest==0:
        runCommand = 'execute:~/run_CompiledAnalyzeMovie.sh %s %s' \
               % (self.matlabRuntime, fileToRunOn.replace(' ', '\ '))
    elif self.bReleaseTest==-1:
        runCommand = 'execute:~/run_CompiledAnalyzeMovieSynapticAssay.sh %s %s' \
               % (self.matlabRuntime, fileToRunOn.replace(' ', '\ '))
        
    if self.analysisArguments:
      runCommand += ' ' + self.analysisArguments
    messages.append(runCommand)
    messages.append('delete:~/%s.qsm' % self.fileName)
    messages.append('upload:~/%s.savefast:%s/%s.savefast' % (self.fileName,
                    self.volatileFolder, self.fileName))
    messages.append('delete:~/%s.savefast' % self.fileName)
    messages.append('upload:~/%s.json:%s/%s.json' % (self.fileName,
                    self.volatileFolder, self.fileName))
    messages.append('delete:~/%s.json' % self.fileName)
    messages.append('upload:~/client.log:%s/%s' %
                    (self.volatileFolder, self.logFile))
    return messages


class PairwiseJob(OnlineAnalyserJob):
  def __init__(self, targets, blockingJobsList, volatileFolder,
               matlabRuntime, bReleaseTest=0, analysisArguments='', instanceOverride='Auto'):
    OnlineAnalyserJob.__init__(self)
    self.bReleaseTest = bReleaseTest
    self.analysisArguments = analysisArguments
    self.volatileFolder = volatileFolder
    self.matlabRuntime = matlabRuntime
    self.targets = targets
    self.blockingJobs = blockingJobsList
    # pathInBucket is everything after the first '/'
    #  (path to file with no bucket name, no starting '/'
    pathInBucket = self.targets[0].split('/', 1)[1]
    # filename is path to file without extension
    #  (path to file with no bucket name, no starting '/'
    fileName = os.path.splitext(pathInBucket)[0]
    # parentFolder is full path to parent folder
    #  (no bucket name, no starting '/', but there is trailing '/')
    self.parentFolder, baseName = os.path.split(fileName)
    self.logFile = self.parentFolder + '/' + \
                   'clientError_pairwise_%s.log' % baseName

    # WillA, 11/18/2020:  Probably not necessary considering PWA is done with 2 movies
    cumulativeSize = 0
    for i in range(len(targets)):
      cumulativeSize = cumulativeSize + DetermineMovieSize(targets[i])

    if instanceOverride == 'Auto':
      # Preferring to use a smaller instance allows us to potentially avoid extra instance creation cycles
      self.instanceType = DetermineInstanceType(cumulativeSize)
      self.ramdiskSize = (cumulativeSize * 1000) + _instanceSizeBuffer
    else:
      self.instanceType = instanceOverride
      self.ramdiskSize = DetermineRamdiskSize(self.instanceType)

    # If the total size of the movies to be analyzed are greater than the ramdisk allocation, it is likely
    #  the instance will hang during the analysis. There is a possibility that we will create an instance
    #  that will hang if there are enough synaptic jobs to exceed the instance size.
    if (cumulativeSize * 1000 > self.ramdiskSize) and (
            cumulativeSize * 1000 < (self.ramdiskSize - _instanceSizeBuffer) * 4):
      self.ramdiskSize = cumulativeSize + _instanceSizeBuffer
    self.ramdiskSize = str(self.ramdiskSize)

  def _makeMessages(self):
    """
    returns a list of messages to send to the client to begin this Job
    """
    messagesFront = []
    messagesBack = []
    if self.bReleaseTest==1:
        middleMessage = 'execute:~/run_CompiledPairAnalysesReleaseTest.sh %s' \
                  % self.matlabRuntime
    elif self.bReleaseTest==0:
        middleMessage = 'execute:~/run_CompiledPairAnalyses.sh %s' \
                  % self.matlabRuntime                  
    elif self.bReleaseTest==-1:
        middleMessage = 'execute:~/run_CompiledPairAnalysesSynapticAssay.sh %s' \
                  % self.matlabRuntime                  
    for target in self.targets:
      projectFolder = target.split('/', 1)[1]
      fileName = projectFolder[:projectFolder.rfind('.')]
      
      messagesFront.append('download:%s:~/%s.qsm' % (target, fileName))
      messagesFront.append('download:%s/%s.savefast:~/%s.savefast' %
                           (self.volatileFolder, fileName, fileName))
      messagesBack.append('delete:~/%s.qsm' % fileName)
      messagesBack.append('upload:~/%spairwise.savefast:%s/%spairwise.savefast' %
                          (fileName, self.volatileFolder, fileName))
      messagesBack.append('delete:~/%spairwise.savefast' % fileName)
      messagesBack.append('upload:~/%spairwise.json:%s/%spairwise.json' %
                          (fileName, self.volatileFolder, fileName))
      messagesBack.append('delete:~/%spairwise.json' % fileName)
      messagesBack.append('delete:~/%s.savefast' % fileName)
      fileToRunOn = '~/' + fileName + '.qsm'
      middleMessage += ' ' + fileToRunOn.replace(' ','\ ')
    if self.analysisArguments:
      middleMessage += ' ' + self.analysisArguments
    messages = messagesFront + [middleMessage] + messagesBack
    
    messages.append('upload:~/client.log:%s/%s' %
                    (self.volatileFolder, self.logFile))
    # for debugging:
    # for message in messages:
    #     print( message )
    return messages


# A synaptic job works on one folder which can contain either 1 or 
# multiple qsm files. There is no separate function for single or paired moies.
class SynapticJob(OnlineAnalyserJob):
  def __init__(self, targets, volatileFolder,
               matlabRuntime, bReleaseTest=-1, analysisArguments='', instanceOverride='Auto'):
    OnlineAnalyserJob.__init__(self)
    self.bReleaseTest = bReleaseTest
    self.analysisArguments = analysisArguments
    self.volatileFolder = volatileFolder
    self.matlabRuntime = matlabRuntime
    self.targets = targets
    # pathInBucket is everything after the first '/'
    #  (path to file with no bucket name, no starting '/'
    pathInBucket = self.targets[0].split('/', 1)[1]
    # filename is path to file without extension
    #  (path to file with no bucket name, no starting '/'
    fileName = os.path.splitext(pathInBucket)[0]
    # parentFolder is full path to parent folder
    #  (no bucket name, no starting '/', but there is trailing '/')
    self.parentFolder, baseName = os.path.split(fileName)
    self.logFile = self.parentFolder + '/' + \
                   'clientError_synaptic_%s.log' % baseName

    cumulativeSize = 0
    for i in range(len(targets)):
      # adam note: extensive testing was not done, but it seems that syanptic analysis needs more space
      # hence the * 2 below
      cumulativeSize = cumulativeSize + (DetermineMovieSize(targets[i]) * 2)

    if instanceOverride == 'Auto':
      self.instanceType = DetermineInstanceType(cumulativeSize / len(targets))
    else:
      self.instanceType = instanceOverride

    self.ramdiskSize = DetermineRamdiskSize(self.instanceType)

    # If the total size of the movies to be analyzed are greater than the ramdisk allocation, it is likely
    #  the instance will hang during the analysis. There is a possibility that we will create an instance
    #  that will hang if there are enough synaptic jobs to exceed the instance size.
    if (cumulativeSize*1000 > self.ramdiskSize) and (cumulativeSize*1000 < (self.ramdiskSize - _instanceSizeBuffer) * 4):
      self.ramdiskSize = cumulativeSize + _instanceSizeBuffer
    self.ramdiskSize = str(self.ramdiskSize)

  def _makeMessages(self):
    """
    returns a list of messages to send to the client to begin this Job
    """
    messagesFront = []
    messagesBack = []
    assert self.bReleaseTest==-1
    middleMessage = 'execute:~/run_CompiledPairAnalysesSynapticAssay.sh %s' % self.matlabRuntime                  
    for target in self.targets:
      projectFolder = target.split('/', 1)[1]
      fileName = projectFolder[:projectFolder.rfind('.')]
      
      messagesFront.append('download:%s:~/%s.qsm' % (target, fileName))
      
      messagesBack.append('delete:~/%s.qsm' % fileName)
      messagesBack.append('upload:~/%s.savefast:%s/%s.savefast' %
                          (fileName, self.volatileFolder, fileName))
      messagesBack.append('delete:~/%s.savefast' % fileName)

      fileToRunOn = '~/' + fileName + '.qsm'
      middleMessage += ' ' + fileToRunOn.replace(' ','\ ')
    if self.analysisArguments:
      middleMessage += ' ' + self.analysisArguments
    messages = messagesFront + [middleMessage] + messagesBack
    
    messages.append('upload:~/client.log:%s/%s' %
                    (self.volatileFolder, self.logFile))
    # for debugging:
    # for message in messages:
    #    print( message )
    return messages

# A single cell stim job works on one folder which must contain multiple movies
# it runs on all of the movies in the folder, but only returns a single savefast
class SingleCellStimJob(OnlineAnalyserJob):
    def __init__(self, targets, volatileFolder,
                 matlabRuntime, bReleaseTest=-2, analysisArguments='', instanceOverride='Auto'):
      OnlineAnalyserJob.__init__(self)
      self.bReleaseTest = bReleaseTest
      self.analysisArguments = analysisArguments
      self.volatileFolder = volatileFolder
      self.matlabRuntime = matlabRuntime
      self.targets = targets
      # pathInBucket is everything after the first '/'
      #  (path to file with no bucket name, no starting '/'
      pathInBucket = self.targets[0].split('/', 1)[1]
      # filename is path to file without extension
      #  (path to file with no bucket name, no starting '/'
      fileName = os.path.splitext(pathInBucket)[0]
      # parentFolder is full path to parent folder
      #  (no bucket name, no starting '/', but there is trailing '/')
      self.parentFolder, baseName = os.path.split(fileName)
      self.logFile = self.parentFolder + '/' + \
                     'clientError_SingleCellStim_%s.log' % baseName

      cumulativeSize = 0
      for i in range(len(targets)):
        cumulativeSize = cumulativeSize + DetermineMovieSize(targets[i])

      if instanceOverride == 'Auto':
        # Preferring to use a smaller instance allows us to potentially avoid extra instance creation cycles
        self.instanceType = DetermineInstanceType(cumulativeSize)
        self.ramdiskSize = (cumulativeSize * 1000) + _instanceSizeBuffer
      else:
        self.instanceType = instanceOverride
        self.ramdiskSize = DetermineRamdiskSize(self.instanceType)

      # If the total size of the movies to be analyzed are greater than the ramdisk allocation, it is likely
      #  the instance will hang during the analysis. There is a possibility that we will create an instance
      #  that will hang if there are enough synaptic jobs to exceed the instance size.
      if (cumulativeSize * 1000 > self.ramdiskSize) and (
              cumulativeSize * 1000 < (self.ramdiskSize - _instanceSizeBuffer) * 4):
        self.ramdiskSize = cumulativeSize + _instanceSizeBuffer
      self.ramdiskSize = str(self.ramdiskSize)

    def _makeMessages(self):
      """
      returns a list of messages to send to the client to begin this Job
      """
      messagesFront = []
      messagesBack = []
      middleMessage = 'execute:~/run_CompiledAnalyzeScsMovie.sh %s' % self.matlabRuntime
      outputTarget = self._findDataMovie(self.targets)
      if len(outputTarget) == 0:
        return []
      for target in self.targets:
        projectFolder = target.split('/', 1)[1]
        fileName = projectFolder[:projectFolder.rfind('.')]

        messagesFront.append('download:%s:~/%s.qsm' % (target, fileName))

        messagesBack.append('delete:~/%s.qsm' % fileName)
        if target == outputTarget:
          messagesBack.append('upload:~/%s.savefast:%s/%s.savefast' %
                              (fileName, self.volatileFolder, fileName))
          messagesBack.append('delete:~/%s.savefast' % fileName)
        fileToRunOn = '~/' + fileName + '.qsm'
        middleMessage += ' ' + fileToRunOn.replace(' ', '\ ')
      if self.analysisArguments:
        middleMessage += ' ' + self.analysisArguments
      messages = messagesFront + [middleMessage] + messagesBack

      messages.append('upload:~/client.log:%s/%s' %
                      (self.volatileFolder, self.logFile))
      # for debugging:
      # for message in messages:
      #   print( message )
      return messages

    def _findDataMovie(self, targets):
      """
      Finds the data movie, that is the one for which the SCS pipeline will return a savefast file
      The data movie is known to be the final movie captured, if the filenames have been changed or there is only one
      movie then it will record an error message and return an empty string as the data cannot be successfully
      analysed online
      """
      if len(targets) == 1:
        # Record an error message as this is not a SCS movie
        self.FailureMessage = ['Could not analyse SCS movie found at %s'
                               ' online as there is only one movie in the folder' % targets[0]]
        return ''
      datetimeValues = [DetermineMovieTime(i) for i in targets]
      emptyDatetimes = [i is None for i in datetimeValues]
      if sum(emptyDatetimes) > 0:
        # datetime is not a viable metric, so we record an error message
        self.FailureMessage = ['Could not analyse SCS movies found at %s'
                               ' online as some of the filenames have been changed' % targets[0]]
        return ''
      zippedListForSorting = zip(datetimeValues, targets)
      sortedList = sorted(zippedListForSorting)
      return sortedList[-1][1]

# ====================================================
# Instance chooser functions that can be used by all analyser jobs
def DetermineMovieTime(targetMovie):
  """
  returns the datetime for the targetMovie, returning None of no single datetime can be identified
  """
  # this regex matches a date time of the form "2021-05-11_15_22_43_059"
  datetime_regex_pattern = '(\d{4}(?:-\d\d){2}(?:_\d\d){4}\d)'
  matchedSubstrings = re.findall(datetime_regex_pattern, targetMovie)
  if len(matchedSubstrings) > 1 or len(matchedSubstrings) == 0:
    return None
  else:
    return datetime.strptime(matchedSubstrings[0], "%Y-%m-%d_%H_%M_%S_%f")

def DetermineMovieSize(targetMovie):
  """
  Determines an appropriately size for the targetMovie size.
  """
  movieSize     = 1   #'r5.xlarge'  Default instance type (32GB)
  movieSizeChar = 'g' # Character used to determine size units

  # Expected file name format: 'datetime_scopename_filesize.qsm'
  # Filesize format: 'iG' given 'i' is a non-zero integer between 1 to 3 characters and 'G' is for Gigabytes
  if (type(targetMovie) is not str) or (targetMovie.endswith('.qsm') is False):
    return movieSize
  else:
    strMovie = str(targetMovie).lower()
    # regex to search for substring that:
    #   - preceded by a '-'
    #   - 1 to 3 numerical string preceding a 'g' character
    #   - followed by any number of characters until file extension '.qsm'
    patternSearch = re.search(r'(?<=[-])\d{1,3}(?=(g|g.*).qsm$)', strMovie)

    if patternSearch is not None:
      movieSize = int(patternSearch.group(0))

  return movieSize

def DetermineInstanceType(movieSize):
  """    Returns EC2 name based on expected movie size.    """
  # Instance Selection
  # On the matter of choosing an appropriately sized instance, our current investigations have shown:
  #   .xlarge  :  9.5GB pass, 10.3 GB fail or OOM
  #   .2xlarge : 18.5GB pass, 20.5 GB fail or OOM
  # A conservative 25% rule will work for movies < 18.5GB in size it seems but fail beyond that.
  # More investigation is needed to determine a true pattern.
  if movieSize < (_xlargeMax / 1000):
      instType = 'r5.xlarge'  #32GiB
  elif movieSize < (_2xlargeMax / 1000):
      instType = 'r5.2xlarge' #64GiB
  elif movieSize < (_4xlargeMax / 1000):
      instType = 'r5.4xlarge' #128GiB
  elif movieSize < (_8xlargeMax / 1000):
      instType = 'r5.8xlarge' #256GiB
  else:
      instType = 'r5.xlarge'

  return instType

def DetermineRamdiskSize(instanceType):
  """     Returns ramdisk size (in mb) needed based on currently set instance type.    """
  # The ramdisk size was arbitrarily chosen to provide enough of a buffer to include the movie file and the
  # compiled code. The current formula used is:
  #       ramdiskSize = (max movie size for selected instance) + 7000
  if instanceType == 'r5.xlarge':
    ramdiskSize = _xlargeMax
  elif instanceType == 'r5.2xlarge':
    ramdiskSize = _2xlargeMax
  elif instanceType == 'r5.4xlarge':
    ramdiskSize = _4xlargeMax
  elif instanceType == 'r5.8xlarge':
    ramdiskSize = _8xlargeMax
  else:
    ramdiskSize = _xlargeMax

  ramdiskSize = ramdiskSize + _instanceSizeBuffer

  return ramdiskSize

