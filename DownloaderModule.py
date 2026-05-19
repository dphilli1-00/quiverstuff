import os
import time
from collections import deque
import botocore

from PipelineControl.PipelineModules.ModuleBaseClass import ModuleBaseClass
from PipelineControl.PipelineTaskList import TaskProgressStruct
from UsefulFunctions.Logger import Logger
from UsefulFunctions.ThreadedClassBaseClass import ThreadedClassBaseClass
from UsefulFunctions.FindS3Files import GetFileList

# bucket where results are stored:
_analysisBucket = "qstatebio-volatile"
# bucket where results are stored if running a non-production version:
_analysisBucketTest = "qstatebio-testing"
_analysisFileType = '.savefast'
_movieFileType = '.qsm'


"""
This module manages the download tasks.  It holds a list of DownloadTaskStruct
objects, it tracks how downloads are going within each and it provides
feedback and information to the PipelineController
"""

class Downloader(ModuleBaseClass, ThreadedClassBaseClass):

  numberOfFailuresToAllow = 3
  secondsToWaitAfterAFailure = 20
  FailureMessages = []
  downloadFailures = 0
  ReportableFailure = False

  def __init__(self, setupNameValuePairs):
    self.ConstructFromDictionary(setupNameValuePairs)
    self.logger = Logger(self.LoggingDirectory, 'DownloaderModule')

    self.s3Client = self.credentialHelper.getClient( 's3' )
    self.CurrentTasks = deque()# a list of DownloadTaskStruct

  def GetTaskProgress(self, TaskID):
    """
    returns the TaskProgress of the task defined by TaskID as a string
    """
    # first we find the queried task, this is slow, but there should not be
    # a large enough number of queued tasks for it to make a difference
    task = None
    for workingTasks in self.CurrentTasks:
      if workingTasks.TaskID == TaskID:
        task = workingTasks
        break
    # now we return a taskProgressStruct based on the current progress
    if not task:
      # then that task doesn't exist here anymore
      return TaskProgressStruct(TaskID, 'Finished Downloading', True)
    elif len(task.JobsToDo) == 0:
      # then the task is awaiting completion, but not yet removed so we set complete to false
      return TaskProgressStruct(TaskID, 'Finished Downloading', False)
    else:
      JobsStillToDo = len(task.JobsToDo)
      description = 'Still ' + str(JobsStillToDo) + ' files to download of ' + task.OriginalNumberOfJobs
      return TaskProgressStruct(TaskID, description, False)

  def StartTask(self, TaskList):
    """
    Creates the jobs and queues the download task for the task list linked
    Also creates the target folder if it doesn't already exist
    """
    downloadLocation = TaskList.UserInput['LocalDownloadLocation']
    if not os.path.isdir(downloadLocation):
      # if the target download folder doesn't exist then we create it
      os.makedirs(downloadLocation)
    if TaskList.UserInput['TypeOfRun'] in ['synaptic', 'releaseTest', 'masterTestRun', 'singleCellStim']:
      # then this is a test run so we use the test bucket for savefasts
      analysisBucket = _analysisBucketTest
    else:
      analysisBucket = _analysisBucket
    awsParts = TaskList.UserInput['S3Location'].split('/')
    movieFiles = list(GetFileList(TaskList.UserInput['S3Location'], '.qsm', s3Client=self.s3Client))
    saveFastFiles = list(GetFileList('/'.join([analysisBucket] + awsParts[1:]), '.savefast', s3Client=self.s3Client))
    pairwiseType = 'pairwise.savefast'
    pairwiseFiles = [fileName for fileName in saveFastFiles if fileName.endswith(pairwiseType)]
    if len(pairwiseFiles) > 0:
      # then by default we just download the pairwise files
      saveFastFiles = pairwiseFiles
    self.CurrentTasks.append(DownloadTaskStruct(TaskList.TaskListId,
                                                saveFastFiles,
                                                movieFiles,
                                                analysisBucket,
                                                TaskList.UserInput['S3Location'],
                                                TaskList.UserInput['LocalDownloadLocation'],
                                                TaskList.UserInput['LocalLocation'],
                                                TaskList.UserInput['DeleteQSMsAfterDownloading'],
                                                TaskList.UserInput['ReplaceFiles']))

  def Close(self):
    self.logger.log('closed')
    self.Stop()

  def Run(self):
    self.running = True
    self.logger.log('Starting running')
    while self.running:
      self.DownloadNextFile()
      if self.numberOfFailuresToAllow <= self.downloadFailures:
        # then there have been too many failures so we end
        self.ReportableFailure = True
      time.sleep(self.timeToPauseOnEachIterationOfMainLogicThread)
      if self.stop or self.ReportableFailure:
        self.running = False

  def DownloadNextFile(self):
    """
    Downloads the next file in the queue in the current task in the queue (if
    there is one), also checks if it should replace the local file or not.
    Then checks that it downloaded correctly if it needed to download before
    continuing
    """
    while len(self.CurrentTasks) > 0 and len(self.CurrentTasks[0].JobsToDo) == 0:
      # if this is the case then that task is complete so we remove it
      self.logger.log('Download complete for task: '  + self.CurrentTasks[0].TaskID)
      self.TaskIDStatusReport[self.CurrentTasks[0].TaskID] = self.CurrentTasks[0].CreateReport()
      self.CurrentTasks.popleft()
      self.ResetClassSpecificThreadValuesForRestart()
    if len(self.CurrentTasks) == 0:
      # then there is nothing left to do so we exit
      return
    target = self.CurrentTasks[0].JobsToDo.pop()
    localTarget = os.path.join(self.CurrentTasks[0].downloadLocation, os.path.basename(target))
    if os.path.isfile(localTarget) and not self.CurrentTasks[0].replaceFiles:
      # then this file has already been downloaded so we return
      self.logger.log('file already downloaded to: ' + localTarget)
      return
    try:
      self.s3Client.download_file(self.CurrentTasks[0].bucket, target, localTarget)
    except OSError or IOError:
      # then the synology is down or local location is missing/inaccessible
      if len(self.CurrentTasks) > 0:
        self.CurrentTasks[0].JobsToDo.append(target)
      self.downloadFailures += 1
      self.FailureMessages.append('Unable to connect to Synology/Find Local Files')
      self.logger.error('Unable to connect to Synology/Find Local Files')
      time.sleep(self.secondsToWaitAfterAFailure)
    except self.s3Client.exceptions.ClientError:
      # then the file wasn't found on S3
      if len(self.CurrentTasks) > 0:
        self.CurrentTasks[0].JobsToDo.append(target)
      self.downloadFailures += 1
      self.FailureMessages.append('Couldn\'t find file on S3')
      self.logger.error('Couldn\'t find file on S3 at: ' + target)
      time.sleep(self.secondsToWaitAfterAFailure)
    except botocore.exceptions.EndpointConnectionError:
      # then the internet connection is currently down
      if len(self.CurrentTasks) > 0:
        self.CurrentTasks[0].JobsToDo.append(target)
      self.downloadFailures += 1
      self.FailureMessages.append('Internet Down')
      self.logger.error('Internet Down')
      time.sleep(self.secondsToWaitAfterAFailure)
    else:
      if not os.path.isfile(localTarget):
        # then the file failed to download correctly
        if len(self.CurrentTasks) > 0:
          self.CurrentTasks[0].JobsToDo.append(target)
        self.downloadFailures += 1
        self.FailureMessages.append('Download failed')
        self.logger.error('Download of file failed to: ' + localTarget)
        time.sleep(self.secondsToWaitAfterAFailure)
      else:
        if len(self.CurrentTasks) > 0 and self.CurrentTasks[0].deleteQSMs:
          # then we delete the local qsm
          s3TargetParts = target.split('/')
          s3MainParts = self.CurrentTasks[0].s3Location.split('/')[1:] # remove the first part as that is the bucket
          fullLocalQSMPath = os.path.join(*[self.CurrentTasks[0].originalLocalLocation] + s3TargetParts[len(s3MainParts):])
          fullLocalQSMPath = fullLocalQSMPath.replace('.savefast', '.qsm')
          if not os.path.isfile(fullLocalQSMPath):
            self.logger.error('Couldn\'t find a local qsm to delete for s3 target: ' + target + ' at: ' + fullLocalQSMPath)
          else:
            os.remove(fullLocalQSMPath)

  def ClearAllTaskLists(self):
    """
    used after a failure to clear the current tasks
    """
    self.CurrentTasks = deque()
    self.TaskIDStatusReport = {}
    self.logger.log('clearing download module')

  def removeTaskListsByID(self, TaskListsIDs):
    """
    removes task lists by removing their current IDs, doesn't stop tasks from
    task list from running, but just removes the Tasklist so no new ones get
    queued
    """
    for IDToRemove in TaskListsIDs:
      for TaskInd in range(len(self.CurrentTasks)):
        if self.CurrentTasks[TaskInd].TaskID == IDToRemove:
          self.InterruptActiveTask(IDToRemove)
          self.CurrentTasks.remove(self.CurrentTasks[TaskInd])
          if IDToRemove in self.TaskIDStatusReport:
            self.TaskIDStatusReport.pop(IDToRemove)
          if TaskInd == 0:
            self.ResetClassSpecificThreadValuesForRestart()

  def ResetClassSpecificThreadValuesForRestart(self):
    """
    Called withing the threaded base class to reset values used within the
    main loop which are specific to this class
    """
    self.FailureMessages = []
    self.downloadFailures = 0
    self.ReportableFailure = False

  def GetFailureReport(self):
    """
    Called after a ReportableFailure is detected. Unpacks the FailureMessages
    to report what happened in a more readable form
    returns tuple of strings of the form:
      [Topline Reason for failure, breakdown of failure parts]
    """
    topLineFailureMessage = 'There was an error Downloading Files'
    breakdownOfFailureParts = 'The Failures had the following reasons:'
    failureCounts = {}
    for messageSet in self.FailureMessages:
      if type(messageSet) == str:
        # then this is just a single string rather than a list so we don't iterate
        if messageSet in failureCounts:
          failureCounts[messageSet] += 1
        else:
          failureCounts[messageSet] = 1
      else:
        # this is a list of strings
        for message in messageSet:
          if message in failureCounts:
            failureCounts[message] += 1
          else:
            failureCounts[message] = 1
    for failType in failureCounts.keys():
      breakdownOfFailureParts += '\n error: ' + failType + ' occurred ' + str(failureCounts[failType]) + ' times'
    return [topLineFailureMessage, breakdownOfFailureParts]

  def InterruptActiveTask(self, taskId):
    """
    If the target task is currently in the process of downloading files, remove remaining files
    from queue and allow currently downloading files to finish.
    """
    self.logger.log("Checking queued downloads for jobs from Task: " + str(taskId))
    for task in self.CurrentTasks:
      if task.TaskID == taskId:
        task.JobsToDo.clear()
        break
    return

class DownloadTaskStruct():
  """
  This class is essentially a struct, used to track sets of DownloadJobs
  """
  def __init__(self, ID, awsFiles, movieFilesOnAWS, analysisBucket, s3Location, DownloadLocation, originalLocalLocation, deleteQSMs, replaceFiles):
    self.TaskID = ID
    self.deleteQSMs = deleteQSMs
    self.replaceFiles = replaceFiles
    self.originalLocalLocation = originalLocalLocation
    self.downloadLocation = DownloadLocation
    self.s3Location = s3Location
    self.movieFilesOnAWS = str(len(movieFilesOnAWS)) # used for user to see if there are movies with no savefast or savefasts with no movie
    self.JobsToDo = awsFiles
    self.bucket = analysisBucket
    self.OriginalNumberOfJobs = str(len(awsFiles)) # since this is only referenced for adding to strings we store it as a string

  def CreateReport(self):
    # creates a simple report on the task for emailing the user
    if len(self.JobsToDo) > 0:
      # then there were still jobs left to do
      report = '(INCOMPLETE):Downloaded: ' + str(int(self.OriginalNumberOfJobs) - len(self.JobsToDo)) + ' of ' + self.OriginalNumberOfJobs + ' savefasts\n'
    else:
      # then all jobs were completed
      report = 'Downloaded: ' + self.OriginalNumberOfJobs + ' savefasts found for ' + self.movieFilesOnAWS + ' QSMs\n'
    return report