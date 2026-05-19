import os
import time
from collections import deque
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from cryptography.fernet import Fernet

from PipelineControl.PipelineModules.ModuleBaseClass import ModuleBaseClass
from PipelineControl.PipelineTaskList import TaskProgressStruct
from UsefulFunctions.Logger import Logger
from UsefulFunctions.ThreadedClassBaseClass import ThreadedClassBaseClass
from UsefulFunctions.EmailWrapper import EmailWrapper


"""
This module manages the Emailing the results of successful and failed runs to
users once they are finished
"""

_userCrypt = 'gAAAAABcCoNbHlr9E45fUK8Jp7FEiPKcOK8TEApWFxf78KIXknzMto-S_NLiiDZ9D8QVeSIAeOxT19UcZl2LRCxcTrS6Fqmvy6ihOei7Vm_37ar7bh9RhtA='
_passwordCrypt = 'gAAAAABcCoPpsXKdXTbWlay38t7QyuGiFZUAM19AyRIo2Cqzw86_xUZofh2sHcZcRL6rmHz1C6S65Agojsp3oWeinb6MzLl1hg=='

_emailKeyFile = r'T:\Users\adam.barnett\EmailEncryptionKeyDONTDELETE\details.txt'


class Emailer(ModuleBaseClass, ThreadedClassBaseClass):

  numberOfFailuresToAllow = 3
  secondsToWaitAfterAFailure = 20
  FailureMessages = []
  emailFailures = 0
  ReportableFailure = False

  def __init__(self, setupNameValuePairs):
    self.ConstructFromDictionary(setupNameValuePairs)
    self.logger = Logger(self.LoggingDirectory, 'EmailerModule')
    self.CurrentTasks = deque()# a list of EmailTaskStruct
    self.emailer = EmailWrapper()
    if not self.emailer.Connected:
      # then a connection could not be established so we mark ourselves as having failed
      self.ReportableFailure = True
      self.FailureMessages.append(self.emailer.LatestErrorMessage)
      self.logger.error(self.emailer.LatestErrorMessage)

  def GetTaskProgress(self, TaskID):
    """
    returns the TaskProgress of the task defined by TaskID as a string
    """
    if len([matches for matches in self.CurrentTasks if matches.TaskID == TaskID]) > 0:
      # then the task still exists in the current tasks
      return TaskProgressStruct(TaskID, 'Waiting to Email', False)
    else:
      # then the task has been completed
      return TaskProgressStruct(TaskID, 'Finished Emailing', True)

  def AddSingleEmailTask(self, ID, recipients, subject, body):
    """
    Queues a task without using a tasklist, used to just set up a single email
    job.  General use case is when the pipeline has a failure (and so there is
    no associated TaskList)
    """
    self.CurrentTasks.append(EmailTaskStruct(ID, recipients, subject, body))


  def StartTask(self, TaskList):
    """
    Creates the jobs and queues the download task for the task list linked
    Also creates the target folder if it doesn't already exist
    """
    if not TaskList.UserInput['UseEmailer'] or len(TaskList.UserInput['EmailRecipients']) == 0:
      # then there is nothing to email so we return
      return
    else:
      subject = 'Task: ' +  TaskList.HumanReadableName + ' Completed'
      additional = '\n\nJob Was run on: '
      if ('LocalLocation' in TaskList.UserInput and len(TaskList.UserInput['LocalLocation']) > 0 and
        TaskList.UserInput['UseUploader']):
        additional += '\nLocal folder: ' + TaskList.UserInput['LocalLocation']
      if ('S3Location' in TaskList.UserInput and len(TaskList.UserInput['S3Location']) > 0 and
        (TaskList.UserInput['UseOnlineAnalyser'] or TaskList.UserInput['UseDownloader'])):
        additional += '\n S3 Folder: ' + TaskList.UserInput['S3Location']
      self.CurrentTasks.append(EmailTaskStruct(TaskList.TaskListId,
                                               TaskList.UserInput['EmailRecipients'],
                                               subject,
                                               TaskList.FullReport + additional))

  def Close(self):
    self.logger.log('closed')
    self.Stop()

  def Run(self):
    self.running = True
    self.logger.log('Starting running')
    while self.running:
      self.EmailNextMessage()
      if self.emailFailures >= self.numberOfFailuresToAllow:
        self.ReportableFailure = True
      time.sleep(self.timeToPauseOnEachIterationOfMainLogicThread)
      if self.stop or self.ReportableFailure:
        self.running = False

  def EmailNextMessage(self):
    """
    This tries to send the next item in the current tasks if there is one
    """
    if len(self.CurrentTasks) > 0:
      task = self.CurrentTasks.popleft()
      sentSuccessfully = self.emailer.EmailMessage(task.emailRecipients, task.subject, task.body)
      if not sentSuccessfully:
        # then the message failed to send
        self.emailFailures += 1
        self.FailureMessages.append(self.emailer.LatestErrorMessage)
        self.logger.error(self.emailer.LatestErrorMessage)
        self.CurrentTasks.appendleft(task)
        time.sleep(self.secondsToWaitAfterAFailure)
      else:
        # the message sent successfully so we decrement the failures counter
        self.emailFailures -= 1

  def ClearAllTaskLists(self):
    """
    used after a failure to clear the current tasks
    """
    self.CurrentTasks = deque()
    self.logger.log('clearing email module')

  def removeTaskListsByID(self, TaskListsIDs):
    """
    removes task lists by removing their current IDs, doesn't stop tasks from
    task list from running, but just removes the Tasklist so no new ones get
    queued
    """
    for IDToRemove in TaskListsIDs:
      for TaskInd in range(len(self.CurrentTasks)):
        if self.CurrentTasks[TaskInd].TaskID == IDToRemove:
          self.CurrentTasks.remove(self.CurrentTasks[TaskInd])

  def ResetClassSpecificThreadValuesForRestart(self):
    """
    Called withing the threaded base class to reset values used within the
    main loop which are specific to this class
    """
    self.FailureMessages = []
    self.emailFailures = 0
    self.ReportableFailure = False

  def GetFailureReport(self):
    """
    Called after a ReportableFailure is detected. Unpacks the FailureMessages
    to report what happened in a more readable form
    returns tuple of strings of the form:
      [Topline Reason for failure, breakdown of failure parts]
    """
    topLineFailureMessage = 'There was an error sending Email'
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

class EmailTaskStruct():
  """
  This class is essentially a struct,
  """
  def __init__(self, ID, emailRecipients, subject, body):
    self.TaskID = ID
    self.emailRecipients = emailRecipients
    self.subject = subject
    self.body = body