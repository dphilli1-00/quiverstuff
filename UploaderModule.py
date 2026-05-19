import os
import time
from collections import deque

from PipelineControl.PipelineModules.ModuleBaseClass import ModuleBaseClass
from PipelineControl.PipelineModules.UploaderModule.ParallelUploader import ParallelUploader
from PipelineControl.PipelineTaskList import TaskProgressStruct
from UsefulFunctions.FixFilePathForS3 import FixFilePathForS3
from UsefulFunctions.Logger import Logger
from UsefulFunctions.ThreadedClassBaseClass import ThreadedClassBaseClass

"""
This module manages the uploading tasks.  It holds a list of ParallelUploaders
which do the actual uploading.  It passes the individual jobs in to them,
keeping track of what still needs to happen and monitoring errors within
the uploaders themselves.
"""

class Uploader(ModuleBaseClass, ThreadedClassBaseClass):
  maxUploaderThreads = 3 # Careful setting this number above 5 or there may be some churn in the Global Interpreter
  numberOfFailuresToAllow = 3

  FailureMessages = []
  OngoingFailuresWithoutSuccesses = 0
  ReportableFailure = False

  def __init__(self, setupNameValuePairs):
    self.ConstructFromDictionary(setupNameValuePairs)
    self.logger = Logger(self.LoggingDirectory, 'UploaderModule')

    self.UploaderThreads = [ ParallelUploader(self.LoggingDirectory, self.credentialHelper, i) for i in range(self.maxUploaderThreads)]
    self.CurrentTasks = deque()# a list of UploadTaskStructs
    self.ReadyForNewUpload = range(len(self.UploaderThreads)) # Specifies the IDs of all Uploader threads that are ready (at initilisation that is all of them)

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
      return TaskProgressStruct(TaskID, 'Finished Uploading', True)
    elif len(task.JobsToDo) + len(task.JobsInProgress) == 0:
      # then the task is completed but not yet removed so we set complete to False
      return TaskProgressStruct(TaskID, 'Finished Uploading', False)
    else:
      JobsStillToDo = len(task.JobsToDo) + len(task.JobsInProgress)
      description = 'Still ' + str(JobsStillToDo) + ' files to upload of ' + task.OriginalNumberOfJobs
      return TaskProgressStruct(TaskID, description, False)

  def StartTask(self, TaskList):
    """
    Creates the jobs and queues the upload task for the task list linked
    """
    localFolder = TaskList.UserInput['LocalLocation']
    if not os.path.isdir(localFolder):
      # in this case the local file is not valid so we fail
      self.FailureMessages.append('Local Folder Chosen was not valid')
      self.ReportableFailure = True
    else:
      S3Path = TaskList.UserInput['S3Location']
      localFiles = []
      partsOfLocal = localFolder.rstrip(os.sep).split(os.sep)
      for dirpath, dirnames, filenames in os.walk(localFolder):
        for filename in filenames:
          localFiles.append(os.path.join(dirpath, filename))
      startIndexOfBottomFolder = len(localFolder)-len(partsOfLocal[-1])
      UploadLocations = [FixFilePathForS3(S3Path + '/' + file[len(localFolder):].lstrip(os.sep), True) for file in localFiles]
      self.CurrentTasks.append(UploadTaskStruct(TaskList.TaskListId, localFiles, UploadLocations, TaskList.UserInput['DeleteQSMsAfterUploading'], TaskList.UserInput['ReplaceFiles']))

  def Close(self):
    self.logger.log('closed')
    self.Stop()
    for uploaderThread in self.UploaderThreads:
      uploaderThread.Close()

  def Run(self):
    self.running = True
    self.logger.log('Starting running')
    while self.running:
      self.UpdateUploadStatusAndQueueNewUploads()
      self.TidyUpFinishedUploadTasks()
      self.CheckForFailures()
      time.sleep(self.timeToPauseOnEachIterationOfMainLogicThread)
      if self.stop or self.ReportableFailure:
        for uploaderThread in self.UploaderThreads:
          uploaderThread.Stop()
        self.running = False

  def StartThread(self):
    """
    overrides the super class method to make sure it restarts all of the uploader threads too
    """
    for UpThread in self.UploaderThreads:
      UpThread.StartThread()
    super(Uploader, self).StartThread()

  def ClearAllTaskLists(self):
    """
    used after a failure to clear the current tasks from here and from the upload threads
    """
    self.CurrentTasks = deque()
    self.TaskIDStatusReport = {}
    self.logger.log('clearing upload module')
    for UpThread in self.UploaderThreads:
        UpThread.ClearAllTasks()

  def removeTaskListsByID(self, TaskListsIDs):
    """
    removes task lists by removing their current IDs, doesn't stop tasks from
    task list from running, but just removes the Tasklist so no new ones get
    queued
    """
    for IDToRemove in TaskListsIDs:
      for Task in self.CurrentTasks:
        if Task.TaskID == IDToRemove:
          self.InterruptActiveTask(IDToRemove)
          if IDToRemove in self.TaskIDStatusReport:
            self.TaskIDStatusReport.pop(IDToRemove)
          self.CurrentTasks.remove(Task)

  def ResetClassSpecificThreadValuesForRestart(self):
    """
    Called withing the threaded base class to reset values used within the
    main loop which are specific to this class
    """
    self.FailureMessages = []
    self.OngoingFailuresWithoutSuccesses = 0
    self.ReportableFailure = False

  def CheckForFailures(self):
    """
    Checks each of the upload threads for any errors.  If there have been any
    then the messages are stored and the threads re-started
    Once enough failures have been recorded the reportableFailure value is set
    true which will be caught by the PipelineController and which will cause
    this class' main thread to stop
    """
    for uploadThread in self.UploaderThreads:
      if uploadThread.ReportableFailure or not uploadThread.IsRunning():
        # then the job failed somehow
        threadID = uploadThread.threadID
        for task in self.CurrentTasks:
          if threadID in task.JobsInProgress:
            # then this is the job that failed
            failedJob = task.JobsInProgress.pop(threadID)
            # we add the job to the back of the queue to retry last
            task.JobsToDo.append(failedJob)
        self.FailureMessages.append(uploadThread.uploadFailureMessages)
        self.OngoingFailuresWithoutSuccesses += 1

        if uploadThread.AbortTask is False: # Most-likely scenario
          uploadThread.StartThread() # called in all cases, since it wont restart unless it was stopped
        else:
          self.logger.error('Abort task flag raised by uploader threads; aborting task')
          self.ReportableFailure = True

    if self.OngoingFailuresWithoutSuccesses > self.numberOfFailuresToAllow:
      self.ReportableFailure = True

  def GetFailureReport(self):
    """
    Called after a ReportableFailure is detected. Unpacks the FailureMessages
    to report what happened in a more readable form
    returns tuple of strings of the form:
      [Topline Reason for failure, breakdown of failure parts]
    """
    topLineFailureMessage = 'There was an error Uploading Files'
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
      breakdownOfFailureParts += '\n error: ' + failType + ' occured ' + str(failureCounts[failType]) + ' times'
    return [topLineFailureMessage, breakdownOfFailureParts]

  def UpdateUploadStatusAndQueueNewUploads(self):
    """
    Checks each of the uploader threads to see if they are finished, if so
    updates the jobs that they were working on. Then finds new jobs for the
    ready threads
    """
    for uploadThread in self.UploaderThreads:
      if uploadThread.ReadyToUpload():
        # then try to find the job this was working on and clear it
        threadID = uploadThread.threadID
        for task in self.CurrentTasks:
          if threadID in task.JobsInProgress:
            task.JobsInProgress.pop(threadID)
            # if we reach here then this was a successful completion of a job
            # so we reduce the number of failures, but not below zero
            self.OngoingFailuresWithoutSuccesses = max(self.OngoingFailuresWithoutSuccesses-1, 0)
            break #there should only be one task with that threadID in progress
        # then find a new job for this to work on
        for task in self.CurrentTasks:
          if len(task.JobsToDo) > 0:
            newJob = task.JobsToDo.popleft()
            self.logger.log('Queueing Job with local file: ' + newJob[0] + ' to uploader number : ' + str(threadID))
            self.UploaderThreads[threadID].fileQueue.append(newJob)
            task.JobsInProgress[threadID] = newJob
            break # we break so that we don't end up queueing multiple jobs
    # now checks the tasks to see if they are complete
    while len(self.CurrentTasks) > 0 and len(self.CurrentTasks[0].JobsToDo) == 0 and len(self.CurrentTasks[0].JobsInProgress) == 0:
      # if this is the case then that task is complete so we remove it
      self.TaskIDStatusReport[self.CurrentTasks[0].TaskID] = self.CurrentTasks[0].CreateReport()
      self.CurrentTasks.popleft()

  def TidyUpFinishedUploadTasks(self):
    """
    NOTE - this is currently obselete and does nothing.  Depending on reception of current work it may be decided that is needed to perform work as a result for now it is left in in the short term (as of 9/18/18)
    For any tasks where all of the jobs are completed this does the clean up.
    That is: move remaining files	elsewhere on the synology, then mark the task as done
    """
    for taskList in self.CurrentTasks:
      if len(taskList.JobsInProgress) + len(taskList.JobsToDo) == 0:
        # then all of the uploading from the tasklist is complete
        pass

  def InterruptActiveTask(self, taskId):
    """
    If the target task is currently in the process of uploading files, allow currently uploading files
    to finish uploading but prevent additional files from queueing up.
    """
    self.logger.log("Checking queued uploads for jobs from Task: " + str(taskId))
    for task in self.CurrentTasks:
      if task.TaskID == taskId:
        task.JobsToDo.clear()
        break


class UploadTaskStruct():
  """
  This class is essentially a struct, used to track sets of UploadJobs
  """
  def __init__(self, ID, localFiles, UploadLocations, deleteQSMs, replaceFiles):
    self.TaskID = ID
    self.JobsToDo = deque(zip(localFiles, UploadLocations, [deleteQSMs]*len(localFiles), [replaceFiles]*len(localFiles)))
    self.JobsInProgress = {} # when passed to a paralleluploader jobs will be in here in the form {uploaderIndex:(localFile,UploadLocation)}
    self.OriginalNumberOfJobs = str(len(localFiles)) # since this is only referenced for adding to strings we store it as a string

  def CreateReport(self):
    # creates a simple report on the task for emailing the user
    if len(self.JobsToDo) + len(self.JobsInProgress) > 0:
      # then there were still jobs left to do
      report = '(INCOMPLETE):Uploaded: ' + str(int(self.OriginalNumberOfJobs) - (len(self.JobsToDo) + len(self.JobsInProgress))) + ' of ' + self.OriginalNumberOfJobs + ' files\n'
    else:
      # then all jobs were completed
      report = 'Uploaded: ' + self.OriginalNumberOfJobs + ' files\n'
    return report
