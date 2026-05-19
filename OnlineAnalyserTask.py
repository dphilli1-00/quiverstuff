import os
from .OnlineAnalyserJob import SegmentJob, PairwiseJob, SynapticJob, SingleCellStimJob
from UsefulFunctions.FindS3Files import GetFileList

# bucket were results are stored:
_analysisBucket = "qstatebio-volatile"
# bucket were results are stored if running a non-production version:
_analysisBucketTest = "qstatebio-testing"
# which matlab runtime to use
_matlabRuntime = '/home/ubuntu/MATLAB_Runtime/v910'
# records the codes for different Task Types for running special case tasks
# NOTE it will default to 'regular' which should be unspecified
_taskTypeCodes = {'synaptic':-1, 'regular':0, 'masterTestRun':0, 'releaseTest': 1, 'singleCellStim': -2} #TODO remove this as it doesn't do very much and should be replaced by using the 'clientUpdates'

# list of exec files for client to download/update from S3
_clientUpdates = [
  'qstatebio-persistent-data/Programs/AWS_Client.py',
  'qstatebio-persistent-data/Programs/run_CompiledAnalyzeMovie.sh',
  'qstatebio-persistent-data/Programs/CompiledAnalyzeMovie',
  'qstatebio-persistent-data/Programs/run_CompiledPairAnalyses.sh',
  'qstatebio-persistent-data/Programs/CompiledPairAnalyses',
  'qstatebio-persistent-data/Programs/qsmysql.py',
  'qstatebio-persistent-data/Programs/pwPCA.py'
]

_clientUpdatesReleaseTest = [
  'qstatebio-persistent-data/Programs/AWS_Client.py',
  'qstatebio-persistent-data/Programs/run_CompiledAnalyzeMovieReleaseTest.sh',
  'qstatebio-persistent-data/Programs/CompiledAnalyzeMovieReleaseTest',
  'qstatebio-persistent-data/Programs/run_CompiledPairAnalysesReleaseTest.sh',
  'qstatebio-persistent-data/Programs/CompiledPairAnalysesReleaseTest',
  'qstatebio-persistent-data/Programs/qsmysql.py',
  'qstatebio-persistent-data/Programs/pwPCA.py'
]

_clientUpdatesSynapticAssay = [
  'qstatebio-persistent-data/Programs/AWS_Client.py',
  'qstatebio-persistent-data/Programs/run_CompiledPairAnalysesSynapticAssay.sh',
  'qstatebio-persistent-data/Programs/CompiledPairAnalysesSynapticAssay',
  'qstatebio-persistent-data/Programs/qsmysql.py',
  'qstatebio-persistent-data/Programs/pwPCA.py'
]

_clientUpdatesSingleCellStimAssay = [
  'qstatebio-persistent-data/Programs/AWS_Client.py',
  'qstatebio-persistent-data/Programs/run_CompiledAnalyzeScsMovie.sh',
  'qstatebio-persistent-data/Programs/CompiledAnalyzeScsMovie',
  'qstatebio-persistent-data/Programs/qsmysql.py',
  'qstatebio-persistent-data/Programs/pwPCA.py'
]


class OnlineAnalyserTask():
  """
  This class deals with tracking the jobs and progress of each online analyser task
  """
  def __init__(self, ID, awsLocation, replaceFiles, s3Client, taskType='regular', analysisArguments='', \
               noPairing=False, instanceOverride='Auto'):
    self.TaskID = ID
    self.JobListToRun = []
    self.JobFailureMessages = []
    self.JobsInProgress = {} # when passed to an InstanceContainer jobs will be moved to here in the form {InstanceID:Job}
    self.JobFailures = 0
    self.noPairing = noPairing
    self.taskType = taskType
    self.analysisArguments = analysisArguments # NOTE - these have never been used, so if included would need to be tested
    if taskType == 'synaptic':
      self.clientUpdates = _clientUpdatesSynapticAssay
      self.analysisBucket = _analysisBucketTest
    elif taskType == 'singleCellStim':
      self.clientUpdates = _clientUpdatesSingleCellStimAssay
      self.analysisBucket = _analysisBucketTest
    elif taskType == 'masterTestRun':
      self.clientUpdates = _clientUpdates
      self.analysisBucket = _analysisBucketTest
    elif taskType == 'releaseTest':
      self.clientUpdates = _clientUpdatesReleaseTest
      self.analysisBucket = _analysisBucketTest
    else:
      # this is the default type, expected to be defined as 'regular'
      self.clientUpdates = _clientUpdates
      self.analysisBucket = _analysisBucket
    self.PopulateJobList(awsLocation, s3Client, replaceFiles, instanceOverride=instanceOverride)
    self.OriginalNumberOfJobs = str(len(self.JobListToRun)) # since this is only referenced for adding to strings we store it as a string

  def CreateReport(self):
    # creates a simple report on the task for emailing the user
    if len(self.JobListToRun) + len(self.JobsInProgress) > 0:
      # then there were still jobs left to do
      report = '(INCOMPLETE):Analysed: ' + str(int(self.OriginalNumberOfJobs) - (len(self.JobsToDo) + len(self.JobsInProgress))) + ' of ' + self.OriginalNumberOfJobs + ' movies\n'
    else:
      # then all jobs were completed though some may have failed and been skipped
      report = 'Analysed: ' + self.OriginalNumberOfJobs + ' movies with ' +  str(self.JobFailures) + ' failing to analyse\n'
    return report

  def CleanUpFailedJob(self, job):
    """
    removes a job and any jobs which it blocks (or which it was blocked by)
    and record the failure messages and failure logs
    """
    needClear = set([job])
    while needClear:
      job = needClear.pop()
      needClear.update(downstream for downstream in self.JobListToRun
                       if job in downstream.blockingJobs)
      if job in self.JobListToRun:
        self.JobListToRun.remove(job)
    self.JobFailures += 1
    self.JobFailureMessages.append('%s failed to analyse 3 times'% job)

  def PopulateJobList(self, awsLocation, s3Client, reanalyzeFiles, instanceOverride='Auto'):
    """
    Adds the new files to the JobListToRun, ignoring movies which already
    have a .savefast file if reanalyze is not set
    """
    if awsLocation.find('/') == 0:
      awsLocation = awsLocation[1:]
    bucketName = awsLocation.split('/', 1)[0]
    volatileLocation = self.analysisBucket + \
                       awsLocation[awsLocation.find('/'):]
    qsmFileList = [os.path.splitext(f)[0]
                   for f in GetFileList(awsLocation, '.qsm',
                                        s3Client=s3Client)]
    if reanalyzeFiles:
      savefastFileList = []
    else:
      savefastFileList = [os.path.splitext(f)[0]
                          for f in GetFileList(volatileLocation, '.savefast',
                                               s3Client=s3Client)]
    fovDict = {}

    # ADAM NOTE - I don't like this next section, it is written the way it is to prevent re-writing a lot of
    #   legacy code.  In the long term the job property which uses the tasktypecodes (the middle message) should
    #   be pulled out to be a property of the type of Task that this is
    if self.taskType == 'releaseTest' or self.taskType == 'regular' or self.taskType == 'masterTestRun':
      # do it the regular way, that is, first single-movie analysis, then pairing if there are multiple movies in the same FOV folder:
      for movieFile in qsmFileList:
        fovId = os.path.dirname(movieFile)

        if fovId in fovDict:
          fovDict[fovId]['files'].append(movieFile)
        else:
          fovDict[fovId] = {'files':[movieFile], 'jobs':[]}
        if movieFile not in savefastFileList:
          # this file has not been segmented yet, so we start that job
          job = SegmentJob( bucketName + '/' + movieFile + '.qsm',
                            volatileFolder=self.analysisBucket,
                            matlabRuntime=_matlabRuntime,
                            bReleaseTest = _taskTypeCodes[self.taskType],
                            analysisArguments=self.analysisArguments,
                            instanceOverride=instanceOverride)
          self.JobListToRun.append(job)
          fovDict[fovId]['jobs'].append(job)

      if not self.noPairing:
        for fovId, fovData in fovDict.items():
          movieFiles = fovData['files']
          if len(movieFiles) <= 1 or \
              all( m + 'pairwise' in savefastFileList for m in movieFiles ):
            continue
          targets = [bucketName + '/' + m + '.qsm' for m in movieFiles]
          # fovData['jobs'] is passed in because these are the jobs that must be completed before this one can be completed
          job = PairwiseJob( targets, fovData['jobs'],
                             volatileFolder=self.analysisBucket,
                             matlabRuntime=_matlabRuntime,
                             bReleaseTest = _taskTypeCodes[self.taskType],
                             analysisArguments=self.analysisArguments,
                             instanceOverride=instanceOverride)
          self.JobListToRun.append(job)
    elif self.taskType == 'synaptic': # for synaptic assay
      # we only do pairwise jobs since the compiled function works for btoh single movies and multiple movies in the same folder. Just call the same function for both cases
      for movieFile in qsmFileList:
        fovId = os.path.dirname(movieFile)

        if fovId in fovDict:
          fovDict[fovId]['files'].append(movieFile)
        else:
          fovDict[fovId] = {'files':[movieFile], 'jobs':[]}
      if self.noPairing:
        raise Exception('Unsupported option.')
      for fovId, fovData in fovDict.items():
        movieFiles = fovData['files']
        if len(movieFiles) == 0 or all( m in savefastFileList for m in movieFiles ):
          continue
        targets = [bucketName + '/' + m + '.qsm' for m in movieFiles]
        job = SynapticJob( targets,
                           volatileFolder=self.analysisBucket,
                           matlabRuntime=_matlabRuntime,
                           bReleaseTest = _taskTypeCodes[self.taskType],
                           analysisArguments=self.analysisArguments,
                           instanceOverride=instanceOverride)
        self.JobListToRun.append(job)
    elif self.taskType == 'singleCellStim':
      for movieFile in qsmFileList:
        fovId = os.path.dirname(movieFile)
        if fovId in fovDict:
          fovDict[fovId]['files'].append(movieFile)
        else:
          fovDict[fovId] = {'files':[movieFile], 'jobs':[]}
      for fovId, fovData in fovDict.items():
        movieFiles = fovData['files']
        if len(movieFiles) == 0 or all( m in savefastFileList for m in movieFiles ):
          continue
        targets = [bucketName + '/' + m + '.qsm' for m in movieFiles]
        job = SingleCellStimJob( targets,
                           volatileFolder=self.analysisBucket,
                           matlabRuntime=_matlabRuntime,
                           bReleaseTest = _taskTypeCodes[self.taskType],
                           analysisArguments=self.analysisArguments,
                           instanceOverride=instanceOverride)
        self.JobListToRun.append(job)