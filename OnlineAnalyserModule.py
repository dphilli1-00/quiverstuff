#!/usr/bin/python

import datetime
import math
import os
import time
import botocore
from collections import deque
from threading import Lock

from UsefulFunctions.ThreadedClassBaseClass import ThreadedClassBaseClass
from UsefulFunctions.Logger import Logger
from PipelineControl.PipelineModules.ModuleBaseClass import ModuleBaseClass
from .OnlineAnalyserTask import OnlineAnalyserTask
from .BalanceInstanceCountFunctions import BalanceInstanceCountFunctions
from PipelineControl.PipelineTaskList import TaskProgressStruct

"""
Messages should be sent to QueueName=LoadBalancerQueue available inputs are:
  pause - will pause queueing and creating new instances, but already running
    analyses will continue
  continue - will pick up operation again after a pause command
  clear - will clear the JobListToRun and averageTimePerMovie to their
    original values and then resume operations
  terminate - will terminate all active instances, close all queues and then
    close itself
  set:valueName:value - sets a valueName (such as targetHoursToClearQueue or
    averageTimePerMovie) to the given value (i.e. 'set:targetHoursToClearQueue:3')
  queue:Filelocation - queues either a file or all the files in the directory
    structure specified by 'FileLocation'

"""

# assume movies take this long at first (in seconds, should be an
# underestimate)
_averageTimePerMovie = 60
# how many hours to try to finish task in?
_targetHoursToClearQueue = 1
# maximum number of instances to fire up
_maxNumInstances = 150
# obfuscate the suggested queue name by hashing it?
_obfuscateQueue = False
# maximum time for a single instance to run (minutes), regardless of jobs
_maxInstanceTime = 60*24
# maximum time to wait for the connection to come back (seconds) if it is found to be down
_timeToWaitForLostConnection = 60 * 5
# number of Job failures to allow before declaring a task as being failed and stopping
_maxNumberOfJobFailures = 5


class OnlineAnalyser(ModuleBaseClass, ThreadedClassBaseClass, BalanceInstanceCountFunctions):

  maxNumInstances = _maxNumInstances
  threadLock = Lock()
  def __init__(self, setupNameValuePairs):
    """
    sets up the class values and begins the main loop
    """
    self.ConstructFromDictionary(setupNameValuePairs)
    self.logger = Logger(self.LoggingDirectory, 'OnlineAnalyser')
    self.logger.log('initialising')
    self.badLogs = set()
    self.isShutdown = False
    self.queueName = self._getQueueName()
    self.logger.log('hooking up to queue named: ' + self.queueName)
    self.ec2Resource = self.credentialHelper.getResource('ec2')
    self.sqsResource = self.credentialHelper.getResource('sqs')
    self.s3Client = self.credentialHelper.getClient('s3')
    self.messageQueue = self.sqsResource.create_queue(QueueName=self.queueName, Attributes={ 'VisibilityTimeout': '0', 'ReceiveMessageWaitTimeSeconds': '5'})
    self.messageQueue.purge()
    self.currentInstances = dict()
    self.currentTaskType = None # this tracks the types of tasks we are currently running
    self.ReportableFailure = False
    self.FailureMessages = []
    self.CurrentTasks = deque()# a queue of OnlineAnalyserTasks
    self.maxInstanceTime=_maxInstanceTime

   # Used by BalanceInstanceCountFunctions part of class:
    self.lastRebalanceTime = None
    self.previousAnalysisTimes = deque()
    self.targetHoursToClearQueue = _targetHoursToClearQueue
    self.averageTimePerMovie = _averageTimePerMovie

    self.StartThread()

  def _getQueueName(self):
    queueName = os.path.basename(os.path.expanduser('~') \
                                        .rstrip('/').replace(' ','_') \
                                        + str(time.time())).replace('.', '_')
    if _obfuscateQueue:
      from _md5 import md5
      hasher = md5()
      hasher.update(queueName)
      queueName = hasher.hexdigest(queueName)

    return queueName
  
  def __enter__(self):
    """
    allow with-as synatax
    """
    return self
  
  def __exit__(self, error_type, error_value, traceback):
    """
    allow with-as syntax
    """
    self.shutdown()
  
  def __del__(self):
    """
    destruct self
    """
    self.shutdown()
    
  def shutdown(self):
    """
    free AWS resources
    """
    if self.running:
      self.running = False

    if not hasattr(self, 'isShutdown') or self.isShutdown:
      return
    if hasattr(self, 'messageQueue'):
      try:
        # This is clumsy, but there are many ways this can fail and since this
        # is only happening on shutdown it is slightly ammeliorated ugliness
        self.messageQueue.delete()
      except:
        pass
    self.terminateAllInstances()

  def terminateAllInstances(self):
    """
    close all running instances and close their queues
    """
    if hasattr(self, 'currentInstances') is False:
      return

    with self.threadLock:
      if not self.running and len(self.currentInstances) == 0:
        return

      numInstances = int(len(self.currentInstances))
      self.logger.log('Closing all (%d) instances' % numInstances)

      # call the shutdown() command for each instance explicitly.
      # SD-2197: calling clear() on the dictionary is not enough because some
      # instances might be referenced from other places and their __del__
      # function will not be called.
      for instanceID, instanceContainer in self.currentInstances.items():
        self.logger.log('Terminating instance %s' % instanceID)

        # first we find the job and move it back to be done
        for task in self.CurrentTasks:
          if instanceID in task.JobsInProgress:
            job = task.JobsInProgress.pop(instanceID)
            job.beingRun = False
            task.JobListToRun.append(job)

        instanceContainer.shutdown()

      self.currentInstances.clear()
    # ==================== END OF WITH-LOCK

  def ResetClassSpecificThreadValuesForRestart(self):
    self.FailureMessages = []
    self.ReportableFailure = False
    self.lastRebalanceTime = None
    self.averageTimePerMovie = _averageTimePerMovie

  def ClearAllTaskLists(self):
    self.CurrentTasks = deque()
    self.previousAnalysisTimes.clear()
    self.TaskIDStatusReport = {}
    self.terminateAllInstances()

  def Close(self):
    self.logger.log('closed')
    self.Stop()
    self.shutdown()

  def removeTaskListsByID(self, TaskListIDs):
    """
    removes task lists by removing their current IDs, doesn't stop jobs from
    task from running, but just removes the Task so no new ones get queued
    """
    with self.threadLock:
      for IDToRemove in TaskListIDs:
        for Task in self.CurrentTasks:
          if Task.TaskID == IDToRemove:
            self.InterruptActiveTask(IDToRemove)
            self.CurrentTasks.remove(Task)
            if IDToRemove in self.TaskIDStatusReport:
              self.TaskIDStatusReport.pop(IDToRemove)
            break
    # --- end of with lock ---

  def GetTaskProgress(self, TaskID):
    """
    returns the TaskProgress of the task defined by TaskID as a string
    """
    task = None
    for workingTask in self.CurrentTasks:
      if workingTask.TaskID == TaskID:
        task = workingTask
        break
    if not task:
      return TaskProgressStruct(TaskID, 'Finished Analysing', True)
    elif len(task.JobListToRun) == 0 and len(task.JobsInProgress) == 0:
      # then the task is complete, but not yet removed, so we wait on setting complete to true
      return TaskProgressStruct(TaskID, 'Finished Analysing', False)
    else:
      description = 'Still ' + str(len(task.JobListToRun)) + ' files to start, with ' + \
                                  str(len(task.JobsInProgress) ) + ' files currently ' +\
                                  'analysing of the original ' + task.OriginalNumberOfJobs + ' jobs'
      return TaskProgressStruct(TaskID, description, False)

  def GetFailureReport(self):
    """
    Called after a ReportableFailure is detected. Unpacks the FailureMessages
    to report what happened in a more readable form
    returns tuple of strings of the form:
      [Topline Reason for failure, breakdown of failure parts]
    """
    topLineFailureMessage = 'There was an error Analysing the Files'
    breakdownOfFailureParts = 'The Failures had the following reasons:'
    for message in self.FailureMessages:
      breakdownOfFailureParts += '\n' + message
    return [topLineFailureMessage, breakdownOfFailureParts]


  def Run(self):
    """
    Runs the main control loop, checking for messages, queueing more movies,
    re-balancing and checking for failure
    """
    self.running = True
    while self.running:
      self.manageMessages()
      self.checkForFailures()
      self.CheckForStopConditions()
      if self.running:
        # this allows breaking out of the loop midway through
        self.rebalance()
        self.QueueJobs()
        self.cleanup()
        time.sleep(self.timeToPauseOnEachIterationOfMainLogicThread)
        self.CheckForStopConditions()

  def CheckForStopConditions(self):
    """
    Called from the main loop, seperated out because it is called several times
    to allow stopping throughout each loop
    """
    if not self.running:
      return

    if self.stop or self.ReportableFailure:
        self.terminateAllInstances()
        self.downloadBadLogs()
        self.running = False

  def StartTask(self, TaskList):
    """
    Creates and queues the task based on the information in the input tasklist
    """
    if not TaskList.UserInput['UseOnlineAnalyser']:
      # this should not have ended up here so we just return
      return
    else:
      self.CurrentTasks.append(OnlineAnalyserTask(TaskList.TaskListId,
                                                  TaskList.UserInput['S3Location'],
                                                  TaskList.UserInput['ReplaceFiles'],
                                                  self.s3Client,
                                                  TaskList.UserInput['TypeOfRun'],
                                                  TaskList.UserInput['AnalysisArguments'],
                                                  TaskList.UserInput['NoPairing'],
                                                  TaskList.UserInput['InstanceOverride']))
      self.logger.log('Queued new task with: ' + str(len(self.CurrentTasks[-1].JobListToRun)) +
                       ' jobs and target of: ' + TaskList.UserInput['S3Location'])

  def checkForFailures(self):
    """
    checks each of the tasks to see if they have failed, if so it grabs their
    failure messages for reporting and sets us as having failed
    """
    if self.ReportableFailure:
      # a failure was already detected so we do nothing
      return
    for task in self.CurrentTasks:
      # we check if the number of failures exceeds the maximum or if it equals the number of original jobs queued
      if task.JobFailures >= _maxNumberOfJobFailures or task.JobFailures == int(task.OriginalNumberOfJobs) and int(task.OriginalNumberOfJobs) > 0:
        self.ReportableFailure = True
        self.FailureMessages = ['Task with ID: ' + task.TaskID + ' failed for reasons: '] + task.JobFailureMessages

  def downloadBadLogs(self):
    """
    download logs from jobs that failed. If they can't be downloaded,
    it's probably due to S3 latency, so try again later
    """
    for volatileFolder, logFile in self.badLogs.copy():
      localLog = os.path.join(self.LoggingDirectory, os.path.basename(logFile))
      try:
        self.s3Client.download_file(volatileFolder, logFile, localLog)
        self.badLogs.remove((volatileFolder, logFile))
      except Exception:
        self.logging.error('Unable to download log file %s/%s\n' %
                              (volatileFolder, logFile))

  def QueueJobs(self):
    while len(self.CurrentTasks) > 0 and len(self.CurrentTasks[0].JobListToRun) == 0 and \
          len(self.CurrentTasks[0].JobsInProgress) == 0:
      # if this is the case then that task is complete so we remove it
      self.TaskIDStatusReport[self.CurrentTasks[0].TaskID] = self.CurrentTasks[0].CreateReport()
      self.CurrentTasks.popleft()

    if len(self.CurrentTasks) == 0:
      # then there is nothing left to do so we exit
      return

    activeTask = 0
    activeTaskType = self.CurrentTasks[activeTask].taskType
    activeID = None
    if not self.currentTaskType == activeTaskType:
      # then we still have the instances left running the old task type, so we do nothing
      return

    for instanceID, instanceContainer in self.currentInstances.items():
      if len(self.CurrentTasks[activeTask].JobListToRun) == 0:
        # then we check to see if any later tasks have jobs to be run
        noJobsToRun = True
        for i in range(activeTask+1,len(self.CurrentTasks)):
          if not self.CurrentTasks[i].taskType == activeTaskType:
            # then we do nothing more, because we need to work through the tasks in order
            # even if later ones may be of the same type
            break
          if len(self.CurrentTasks[i].JobListToRun) > 0:
            # then this is the next task we should draw jobs from
            noJobsToRun = False
            activeTask = i
            # then we break to ensure we run through the tasks in order
            break
        if noJobsToRun:
          break
      if not instanceContainer.IsReady:
        continue

      # NOTE - this is inefficient but it will do for now
      nextJob = None
      sizeMismatch = False
      for job in self.CurrentTasks[activeTask].JobListToRun:
        if job.instanceType != instanceContainer.instanceType or job.ramdiskSize != instanceContainer.ramdiskSize:
          sizeMismatch = True

        if job.IsReady() and not job.Complete and \
           (job.instanceType == instanceContainer.instanceType) and\
           (job.ramdiskSize == instanceContainer.ramdiskSize):

          nextJob = job
          self.CurrentTasks[activeTask].JobListToRun.remove(job)
          self.CurrentTasks[activeTask].JobsInProgress[instanceID] = job
          break

      if nextJob is None:
        # no current jobs to queue, so we break
        if sizeMismatch is True and instanceContainer.toBeShutdown is not True:
          self.logger.log('no jobs remaining of matching size for instance %s ; flagging for termination' % instanceID)
          self.logger.log('instance %s type: %s' % (instanceID, instanceContainer.instanceType))
          instanceContainer.toBeShutdown = True
        break

      activeID = self.CurrentTasks[activeTask].TaskID

      if instanceContainer.currentTaskId is not activeID:
        instanceContainer.currentTaskId = activeID

      instanceContainer.CurrentJob = nextJob
      messages = nextJob.StartMessage()
      if len(messages) == 0:
        # then there was an error, so we set the failure, record the message and immediately return
        self.ReportableFailure = True
        self.logger.error(nextJob.FailureMessage)
        self.FailureMessages = nextJob.FailureMessage
        return
      for message in messages:
        instanceContainer.sendMessage(message)

      instanceContainer.IsReady = False
      instanceContainer.currentAnalysesStartTime = time.time()
      nextJob.beingRun = True
      self.logger.log('queueing %s to start running a %s'% (instanceID, nextJob))
      self.logger.log('current active Task has ' + str(len(self.CurrentTasks[activeTask].JobListToRun)) +
                       ' jobs not started and ' + str(len(self.CurrentTasks[activeTask].JobsInProgress)) + ' jobs running')

  def getNewMessages(self):
    """
    returns messages from the master queue, also deals with issues if the
    internet is down or the queue gets deleted
    """
    messages = []
    try:
      messages = self.messageQueue.receive_messages(
        MessageAttributeNames=['InstanceID'])
    except self.sqsResource.meta.client.exceptions.QueueDoesNotExist:
      # This means something deleted the main queue, we cannot continue in this case so we log the error and terminate
      # This is not treated like a reportable error since it is so unlikely
      self.logger.error('The main queue was deleted, unable to continue, shutting down')
      self.Close()
    except botocore.exceptions.EndpointConnectionError:
      if len(self.CurrentTasks) == 0:
        # then we don't care about connecting to the queue for now so we just continue
        return messages
      else:
        # then we weren't able to connect to the queue and we need to
        # so we try for the specified amount of time before giving up and flagging a connection error
        connectionLossStart = time.time()
        while True:
          time.sleep(10)
          if time.time() - connectionLossStart < _timeToWaitForLostConnection:
            # then the internet has been down for too long, so we fail and ensure the error will be reported
            self.ReportableFailure = True
            self.FailureMessages = ['Internet went down']
          try:
            messages = self.messageQueue.receive_messages(
              MessageAttributeNames=['InstanceID'])
          except botocore.exceptions.EndpointConnectionError:
            continue
          break # if we successfully connected then we break so that we can return these new messages
    return messages

  def manageMessages(self):
    """
    deals with messages in the master queue
    """
    messages = self.getNewMessages()
    while len(messages) > 0 and not self.stop:
      #for message in messages:
      message = messages[0]
      messageText = message.body
      messageAttributes = message.message_attributes
      if messageAttributes is not None:
        instanceID = messageAttributes.get('InstanceID').get('StringValue')
      else:
        instanceID = None
      message.delete()

      if instanceID is not None:
        # then this is a message from an instance
        if not instanceID in self.currentInstances:
          # then this is a message from an old obselete instance so we ignore it
          self.logger.log('instance: ' + instanceID + ' has already been stopped, ignoring message')
        else:
          messageParts = messageText.split(':')
          if messageParts[0] == 'debug':
            # used for more verbose debugging
            # self.logger.log(instanceID + '- debug message receieved - ' + messageParts[1])
            pass
          else:
            instance = self.currentInstances[instanceID]
            if messageParts[0] == 'uploaded':
              # a job was just successfully completed on this instance
              instance.CurrentJob.numDeliverables -= 1
              if instance.CurrentJob.IsDone():
                self.updateAverageAnalysisTime(instance)
                self.cleanUpCompletedJob(instance)
            elif messageParts[0] == 'failed':
              # a job just failed on this instance, these failures will be detected and dealt with in cleanup()
              self.logger.error('failure message %s' % messageText)
              instance.CurrentJob.FailedToDeliverMessages += 1
            else:
              self.logger.error('Unhandled message "%s"' % messageText)
      else:
        # this isn't a message we recognise
        self.logger.error('Error:message not recognised - ' + messageText)
      # note: sometimes messages can be retrieved AFTER being deleted.
      # FOR 100% reliability it is necessary to attach a message tag
      # (instanceID + integer that is increased for each successive message
      # sent by instance).
      # For now, just relying on rareness + relative high tolerance for
      # repeated messages in this design
      messages = self.getNewMessages()

  def cleanUpCompletedJob(self, instance):
    """
    remove a job and all of the blocking jobs it relied on once it is complete
    """
    self.logger.log('instance %s completed job %s' %
                     (instance.ID, instance.CurrentJob))
    for task in self.CurrentTasks:
      if instance.ID in task.JobsInProgress:
        task.JobsInProgress.pop(instance.ID)
    instance.CurrentJob.Complete = True
    instance.IsReady = True

  def InterruptActiveTask(self, taskId):
    """
    If the target task is active in any running instances we will remove the task
    from the module's queue and shutdown the instances. Number of instances terminated
    will be logged.
    """
    self.logger.log("Checking running analysis instances for jobs from Task: " + str(taskId))
    count = 0
    for instanceId, instanceContainer in self.currentInstances.items():
      if instanceContainer.currentTaskId == taskId:
        # Remove Schwarzenegger-ed instance from jobs-in-progress monitor
        for task in self.CurrentTasks:
          if instanceContainer.ID in task.JobsInProgress:
            task.JobsInProgress.pop(instanceContainer.ID)

        instanceContainer.shutdown()
        count = count + 1

    self.logger.log('Number of instances interrupted = ' + str(count))
    return

