import os
import sys
import time
import subprocess
import inspect

from PyQt5 import QtGui, QtWidgets, QtCore

from PipelineControl.PipelineGUI.PipelineControllerGUI import PipelineControllerGUI
from PipelineControl.PipelineGUI.PipelineAddCredentialsGUI import PipelineAddCredentialsGUI
from PipelineControl.PipelineTaskList import PipelineTaskList
from UsefulFunctions.FixFilePathForS3 import FixFilePathForS3
from UsefulFunctions.Logger import Logger
from UsefulFunctions.ThreadedClassBaseClass import ThreadedClassBaseClass
from UsefulFunctions.FindS3Files import GetFileList

from PipelineControl.PipelineModules.UploaderModule.UploaderModule import Uploader
from PipelineControl.PipelineModules.OnlineAnalyserModule.OnlineAnalyserModule import OnlineAnalyser
from PipelineControl.PipelineModules.DownloaderModule.DownloaderModule import Downloader
from PipelineControl.PipelineModules.EmailerModule.EmailerModule import Emailer
from PipelineControl.PipelineCredentialHelper import PipelineCredentialHelper

from PipelineControl.PipelineModules.OnlineAnalyserModule.OnlineAnalyserJob import DetermineInstanceType as GetInstType
from PipelineControl.PipelineModules.OnlineAnalyserModule.OnlineAnalyserJob import DetermineMovieSize as GetMovieSize

# Return the git revision as a string
def git_version():
  def _minimal_ext_cmd(cmd):
    # construct minimal environment
    env = {}
    for k in ['SYSTEMROOT', 'PATH']:
      v = os.environ.get(k)
      if v is not None:
          env[k] = v
    # LANGUAGE is used on win32
    env['LANGUAGE'] = 'C'
    env['LANG'] = 'C'
    env['LC_ALL'] = 'C'
    # foo = inspect.getfile(inspect.currentframe()) # script filename (usually with path)
    # env['PATH'] = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
    out = subprocess.Popen(cmd, stdout = subprocess.PIPE, env=env).communicate()[0]
    return out

  try:
    out = _minimal_ext_cmd(['git', 'rev-parse', 'HEAD'])
    GIT_REVISION = 'git HEAD is ' + out.strip().decode('ascii')
    out = _minimal_ext_cmd(['git', 'describe', '--always'])
    GIT_REVISION += '\n' + out.strip().decode('ascii')
    out = _minimal_ext_cmd(['git', 'status'])
    GIT_REVISION += '\n' + out.strip().decode('ascii')
  except OSError:
    GIT_REVISION = "Unknown"

  return GIT_REVISION


class PipelineController(ThreadedClassBaseClass, QtCore.QObject):
  orderOfModules = ['Uploader', 'OnlineAnalyser', 'Downloader', 'FigureGenerator', 'Emailer']
  PipelineModules = {}
  defaultAwsRegion = 'us-east-1'
  defaultKeyPairName = 'adamConnect'
  secondsToWaitForFailureEmail = 20

  UIUpdateMessage = QtCore.pyqtSignal(str)
  UIFileCheck = QtCore.pyqtSignal(str, dict)
  newTaskReadyToAddEvent = QtCore.pyqtSignal(str)
  taskCompleteEvent = QtCore.pyqtSignal(str)

  def __init__(self, pipelinemodulesNames):
    self.QTapp = QtWidgets.QApplication(sys.argv)
    QtCore.QObject.__init__(self)
    self.SetupLoggingFolder()
    self.logger = Logger(self.LoggingDirectory, 'PipelineController')
    self.git = git_version()
    self.logger.log('Git Status: ' + self.git)
    self.CredentialHelper = PipelineCredentialHelper(self.defaultAwsRegion, self.defaultKeyPairName)
    if self.CredentialHelper.FailedToFindCredentials():
      # Then we warn the user and give them information about how to store their credentials locally
      # then we return without doing anything (as the pipeline should not operate without credentials)
      self.UI = PipelineAddCredentialsGUI()
      self.UI.show()
      self.QTapp.exec_()
      return
    self.fullTaskList = []
    self.TasksToAdd = [] # this will be a list of tuples added by the UI of the form [user input, Remove old tasks]
      # where Remove old tasks is a bool which if true tells us to remove all old tasks with the same input previously queued
    self.lastReportedProgress = ''
    self.UI = PipelineControllerGUI(self)
    self.UI.show()
    self.UIUpdateMessage.connect(self.UI.UpdateStatus)
    self.UIFileCheck.connect(self.UI.ShowUtilizationWarningDialog)
    success = self.ConstructPipelinemodules(pipelinemodulesNames)
    self.UI.taskIDRemovedEvent.connect(self.RemoveTaskFromUiList)
    self.newTaskReadyToAddEvent.connect(self.UI.AddTaskToList)
    if not success:
      # creating the modules failed, so we proceed no further
      self.Close()
    else:
      self.StartThread()
      self.QTapp.exec_()

  def SetupLoggingFolder(self):
    """
    This function creates a specifically named logging folder based on the
    start time where this class and all classes it owns will put their logs.
    It will store the location in the class to pass to modules on creation
    """
    userDirectory = os.path.expanduser('~')
    loggingFolder = time.strftime('%Y-%m-%d_%H-%M-%S', time.localtime(time.time()))
    self.LoggingDirectory = os.path.join(userDirectory, 'Documents', 'MATLAB', 'DataPipelineLogs', loggingFolder)
    os.makedirs(self.LoggingDirectory)


  def ConstructPipelinemodules(self, modulesNames):
    """
    A factory for filling up PipelineModules with anonomysed pipeline modules
    on construction of the class.
    Note - there are more elegant ways of creating classes from strings, but
    this is clearer for now given the limited number of modules
    """
    moduleConstructionElements = {'LoggingDirectory':self.LoggingDirectory, 'credentialHelper':self.CredentialHelper}
    success = True
    for module in modulesNames:
      try:
        tempConstructor = globals()[module]
        self.PipelineModules[module] = tempConstructor(moduleConstructionElements)
        if self.PipelineModules[module].ReportableFailure:
          # then something went wrong on start up so we report the failure to the user
          self.UI.CreateErrorBoxToShowUser(str(self.PipelineModules[module].FailureMessages), 'Problem Starting ' + module)
          time.sleep(10) # a brief wait so that the user can see the error messages displayed before the control shuts down
          success = False
        else:
          self.logger.log('Created Module with type ' + module)
      except KeyError:
        self.UI.CreateErrorBoxToShowUser('unable to create module with type: ' + module + ' please check that this is a valid module', 'Problem Starting ' + module)
        self.logger.error('unable to create module with type: ' + module + ' please check that this is a valid module')
        success = False
    return success

  def StartThread(self):
    """
    Restarts this thread and any submodules currently being used
    overrides the super class method
    """
    for moduleKey in self.PipelineModules.keys():
      maxWaitTime = 20
      startTime = time.time()
      self.PipelineModules[moduleKey].StartThread()
      # we wait for all of the modules to get fully restarted so they have a
      # chance to clear out any error states they may have left over from last run
      while not self.PipelineModules[moduleKey].IsRunning() and time.time() - startTime < maxWaitTime:
        time.sleep(0.2)
    super(PipelineController, self).StartThread()

  def ResetClassSpecificThreadValuesForRestart(self):
    """
    Called withing the threaded base class to reset values used within the
    main loop which are specific to this class
    """
    self.lastReportedProgress = ''

  def ClearAllTaskLists(self):
    """
    Clears all Tasklists from here and all Modules
    NOTE - this will not clear tasks within those tasklists which are currently being run (i.e.
      Once a movie is uploading that command will finish)
    """
    self.logger.log('Clearing the Pipeline')
    self.fullTaskList = []
    for moduleKey in self.PipelineModules.keys():
      self.PipelineModules[moduleKey].ClearAllTaskLists()

  def Close(self):
    self.logger.log('Closing')
    self.Stop()
    self.UI.close()
    for moduleKey in self.PipelineModules.keys():
      self.PipelineModules[moduleKey].Close()

  def Run(self):
    self.running = True
    self.stop = False
    failure = False
    self.logger.log('Starting running')
    self.UIUpdateMessage.emit('Pipeline is running, waiting for tasks')
    while(self.running):
      self.checkForUIUpdates()
      self.updateTaskListStatus()
      self.startNewTaskParts()
      failure = self.CheckForFailure()
      time.sleep(self.timeToPauseOnEachIterationOfMainLogicThread)
      if self.stop == True or failure:
        self.running = False
        self.stop = False
        for moduleKey in self.PipelineModules.keys():
          # since we are being stopped, we stop all of the parts of the pipeline
          self.PipelineModules[moduleKey].Stop()
    # then we need to update the message to let the user know that it is stopped
    self.UIUpdateMessage.emit('<b>Currently Stopped</b>, hit restart to start queueing jobs again')

  def checkForUIUpdates(self):
    """
    This will check the UI for new user inputs, currently this means a stop command and new tasks to run
    """
    if self.UI.stopControl:
      self.stop = True
      self.UI.stopControl = False
      return # we return since we no longer care about adding new tasks

    # check for new tasks
    for i in range(len(self.UI.TasksToAdd)):
      # we pop as many as there were tasks when we first arrived here to avoid conflict
      [userInput, removeOldTasks] = self.UI.TasksToAdd.popleft()
      newTaskLists = self.CreateNewTasksFromUserInput(userInput)

      # If the user decided to cancel queuing the task due to the instance override feature,
      #  we need to continue onto the next task.
      if not newTaskLists:
        if newTaskLists is None:
          self.logger.log('user canceled task queueing')
        else:
          self.logger.log('empty task returned by user input')
        continue

      for newTaskList in newTaskLists:
        # we iterate because a single user input can lead to multiple tasklists
        if removeOldTasks:
          taskIdsToRemove = []
          # then we remove the old tasks from this tasklist and from all module's tasklists
          for currentTaskList in self.fullTaskList:
            # task equality is determined by user input equivalence
            if currentTaskList.UserInput == newTaskList.UserInput:
              # then we also remove this tasklist from all modules
              taskIdsToRemove.append(currentTaskList.TaskListId)
              self.logger.log('replacing task with ID: ' + currentTaskList.TaskListId)
              self.fullTaskList.remove(currentTaskList)
          if len(taskIdsToRemove) > 0:
            for moduleKey in self.PipelineModules:
              self.PipelineModules[moduleKey].removeTaskListsByID(taskIdsToRemove)

        inputString = ''
        for key in newTaskList.UserInput.keys():
          inputString = inputString + '\n' + key + ':' + str(newTaskList.UserInput[key])

        self.newTaskReadyToAddEvent.emit(newTaskList.TaskListId)
        self.logger.log('Added New Task with user inputs: '+  inputString)
        self.fullTaskList.append(newTaskList)

  def CheckForFailure(self):
    """
    watches for reportable failures in any of the submodules, dealing with them
     then stopping itself if detected
    """
    failure = False
    for moduleKey in self.PipelineModules:
      if self.PipelineModules[moduleKey].ReportableFailure:
        failure = True
        [topLineFailure, fullReport] = self.PipelineModules[moduleKey].GetFailureReport()
        self.UIUpdateMessage.emit('<b> Currently Stopped </b>' + topLineFailure + '<br>' + fullReport)
        self.logger.error(topLineFailure)
        self.logger.error(fullReport)
      elif not self.PipelineModules[moduleKey].IsRunning():
        # then this was a silent failure which caused the module to crash entirely so we stop and report that
        failure = True
        topLineFailure = 'module ' + moduleKey + ' stopped unexpectedly'
        fullReport = 'module: ' + moduleKey + ' had an uncaught failure or crash, check the log for details'
        self.UIUpdateMessage.emit('<b> Currently Stopped </b>' + topLineFailure + '<br>' + fullReport)
        self.logger.error(topLineFailure)
        self.logger.error(fullReport)
      if failure:
        # we email a report as well if:
          # - we have an emailer module
          # - the emailer module isn't what failed
          # - the most recently queued tasklist useable has email details
        if 'Emailer' in self.PipelineModules and moduleKey != 'Emailer' and \
            len(self.fullTaskList) > 0 and self.fullTaskList[-1].UserInput['UseEmailer'] and \
            len(self.fullTaskList[-1].UserInput['EmailRecipients']) > 0:
          self.logger.log('Sending Failure Email')
          self.PipelineModules['Emailer'].ClearAllTaskLists()
          self.PipelineModules['Emailer'].AddSingleEmailTask('failureEmailID', self.fullTaskList[-1].UserInput['EmailRecipients'],
                                                         'DataPipeline Failed', 'The ' + moduleKey + 'failed with reason: ' +
                                                         topLineFailure + ' and messages: \n' + fullReport)
          secondsWaited = 0
          while secondsWaited < self.secondsToWaitForFailureEmail:
            progress = self.PipelineModules['Emailer'].GetTaskProgress('failureEmailID')
            if progress.IsComplete:
              break
            else:
              time.sleep(1)
              secondsWaited += 1
        # Then we break to avoid looping over this
        break
    return failure

  def CreateNewTasksFromUserInput(self, userInput):
    """
    the userInput is a dictionary with the fields:
    - LocalLocation String
    - S3Location String
    - LocalDownloadLocation String
    - FigureGenFileToRun String
    - RunPlatesSeparately Boolean
    - UseUploader Boolean
    - UseOnlineAnalyser Boolean
    - UseDownloader Boolean
    - UseFigureGenerator Boolean
    - UseEmailer Boolean
    - EmailRecipients [String]
    - DeleteQSMsAfterUploading Boolean
    - DeleteQSMsAfterDownloading Boolean
    - ReplaceFiles Boolean
    - TypeOfRun String (options: 'synaptic', 'releaseTest', 'masterTestRun' or 'regular')
    - AnalysisArguments String
    - UseAdvancedControls Boolean
    - InstanceOverride String (options: 'Auto', 'r5.xlarge', 'r5.2xlarge', 'r5.4xlarge', 'r5.8xlarge')
    Results:
      - These are always returned as a list of Tasks (even when it is just one task)
    """
    if userInput['UseOnlineAnalyser'] and userInput['UseAdvancedControls'] and \
      userInput['InstanceOverride'] != 'Auto':
      earlyTermination = False

      s3Client = self.PipelineModules['OnlineAnalyser'].s3Client
      fileList = [os.path.splitext(f)[0]
                     for f in GetFileList(userInput['S3Location'], '.qsm',
                                          s3Client=s3Client)]
      mismatches = {}

      # Check all files at the location for possible under/over instance utilization
      #  and record any found
      for file in fileList:
        lastInstType = GetInstType(GetMovieSize(file))
        if lastInstType != userInput['InstanceOverride']:
          mismatches[file] = lastInstType

      if len(mismatches) > 0:
        fullMismatchesStr = ''
        for key in mismatches:
          fullMismatchesStr = '%sFile name: %s   \n\tRecommended instance type: %s\n' % \
                              (fullMismatchesStr, key, mismatches[key])

        self.logger.log('possible over/under utilization detected for requested analysis')
        self.logger.log('waiting for user confirmation before proceeding')
        self.UIFileCheck.emit(fullMismatchesStr, userInput)
        ret = self.UI.GetLastUtilizationWarningReturnCode()

        while ret is None:  # Wait for the user to select an option
          ret = self.UI.GetLastUtilizationWarningReturnCode()
          time.sleep(0.5)

        if ret == QtWidgets.QMessageBox.No:
          self.logger.log('user terminated task creation')
          earlyTermination = True
        elif ret == QtWidgets.QMessageBox.Yes:
          self.logger.log('user confirmed instance override for all files; type %s' % userInput['InstanceOverride'])
        else:
          self.logger.log('user confirmed instanced override for file type %s ; checking remaining files' % lastInstType)

      if earlyTermination:
         return

    if userInput['RunPlatesSeparately']:
      # then we find the plates and make a separate userInput for each one
      # re-calling this function with eachTaskProgressStruct
      paths = os.listdir(userInput['LocalLocation'])
      allPlates = []
      for path in paths:
        fullPath = userInput['LocalLocation'] + os.sep + path
        if os.path.isdir(fullPath) and 'PlateNumber' in path:
          allPlates.append(path)
      if len(allPlates) == 0:
        # we should not reach here as the UI should check for us if the user
        # has this selected, but we throw an error and do nothing
        self.logger.error('Could not find plates at path: ' + userInput['LocalLocation'])
      else:
        allNewTaskLists = []
        for platePath in allPlates:
          # we construct a new user input for this separate tasklist
          plateUserInput = dict(userInput)
          plateUserInput['RunPlatesSeparately'] = False
          plateUserInput['LocalLocation'] = plateUserInput['LocalLocation'] + os.sep + platePath
          plateUserInput['S3Location'] = plateUserInput['S3Location'] + '/' + platePath
          if 'LocalDownloadLocation' in plateUserInput:
            plateUserInput['LocalDownloadLocation'] = plateUserInput['LocalDownloadLocation'] + os.sep + platePath
          plateUserInput['S3Location'] = plateUserInput['S3Location']
          # then we queue this tasklist
          allNewTaskLists = allNewTaskLists + self.CreateNewTasksFromUserInput(plateUserInput)
        return allNewTaskLists
    else:
      if userInput['UseUploader']:
        # then we construct the subfolder where all of this will go on S3, as every part of the control will need to refer back to that
        fileParts = userInput['LocalLocation'].rstrip(os.sep).split(os.sep)
        if fileParts[-1].startswith('PlateNumber') and userInput['S3Location'].rstrip('/').rstrip('\\').endswith(fileParts[-2]):
          # then this is a plate but the s3 location hasn't taken the plate into account, so we take the larger context into consideration
          uploadFolder = userInput['S3Location'].rstrip('/').rstrip('\\') + os.sep + fileParts[-1]
        else:
          uploadFolder = userInput['S3Location'].rstrip('/').rstrip('\\')
        userInput['S3Location'] = FixFilePathForS3(uploadFolder)
      else:
        # the subfolder should just be what the user entered (sanitised for S3)
        userInput['S3Location'] = FixFilePathForS3(userInput['S3Location'].rstrip('/').rstrip('\\'))
      newTaskList = PipelineTaskList(userInput, self.orderOfModules)
      return [newTaskList]

  def updateTaskListStatus(self):
    """
    This updates the TaskList status objects
    """
    # ADAM NOTE - I hate how clunky this code is, but in order to get nice formatting
      # for the UI while not messing up the logs it was necessary
    FullProgress = ''
    FullProgressLog = ''
    for taskList in self.fullTaskList:
      if not taskList.ReadyToStartNextModule:
        # if the task isn't waiting to start its next module, then we can ask it's current one for progress
        progress = self.PipelineModules[taskList.GetCurrentModule()].GetTaskProgress(taskList.TaskListId)
        taskList.UpdateTaskProgress(progress)
      FullProgress = (FullProgress + '<b>' + taskList.HumanReadableName + '</b>' + \
        ' - ' + taskList.TaskProgressOnCurrentModule.CurrentStateDescription + '<br>')
      FullProgressLog = (FullProgressLog + taskList.HumanReadableName.replace(' ', '') + \
        ' - ' + taskList.TaskProgressOnCurrentModule.CurrentStateDescription + ' - ')
    if len(FullProgress) == 0:
      # then there are no tasks currently in progress
      FullProgress = '<b>No Tasks currently In Progress</b> - All Tasks Complete'
      FullProgressLog = 'No Tasks currently In Progress - All Tasks Complete'
    if self.lastReportedProgress != FullProgress:
      # then we report what happenned
      self.UIUpdateMessage.emit(FullProgress.replace('_', ' '))
      self.lastReportedProgress = FullProgress
      self.logger.log(FullProgressLog)

  def startNewTaskParts(self):
    """
    For all
    TaskList objects whose ReadyToStartNextModule property is true,
    this starts them on their next module(and sets ReadyToStartNextModule to False)
    """
    #TODO: Potential to attempt to start a non-existent task module if __main__ is missing
    #   arguments from initial call
    taskListToRemove = []
    for taskList in self.fullTaskList:
      if taskList.ReadyToStartNextModule:
        # then first update the report for the completed module
        if not taskList.LastCompletedModule == '':
          taskList.FullReport += self.PipelineModules[taskList.LastCompletedModule].GetTaskReport(taskList.TaskListId)
        nextModule = taskList.GetCurrentModule()
        if not nextModule:
          # then the task is complete so we remove it from our list
          self.logger.log('Task list with ID: ' + taskList.TaskListId + ' is complete')
          taskListToRemove.append(taskList)
        else:
          self.PipelineModules[nextModule].StartTask(taskList)
          taskList.ReadyToStartNextModule = False

    for taskList in taskListToRemove:
      if taskList in self.fullTaskList:
        self.fullTaskList.remove(taskList)
        self.taskCompleteEvent.emit(taskList.TaskListId)

  def RemoveTaskFromUiList(self, taskID):
    if len(self.fullTaskList) == 0:
      return

    self.logger.log('Attempting to remove task from queue: ' + taskID)

    for taskList in self.fullTaskList:
      if taskList.TaskListId == taskID:
        self.logger.log('Task found, checking active module')
        # Prepares the taskList for removal
        taskList.DequeueNonRunningModules()

        currentModule = taskList.GetCurrentModule()
        self.logger.log('Interrupted task current module = ' + str(currentModule))

        for module in self.PipelineModules:
          if len(self.PipelineModules[module].CurrentTasks) > 0:
            self.PipelineModules[module].removeTaskListsByID([taskID])


if __name__ == "__main__":
    pipelineController = PipelineController(['Uploader', 'OnlineAnalyser', 'Downloader'])