
import sys
import os
import re
import time
import datetime
from collections import deque
from PyQt5 import QtCore, QtGui, QtWidgets, uic
from PipelineControl.PipelineGUI.ClickableQListWidget import ClickableQListWidget

"""
This class manages the pyqt gui creation and calls from it.  It also deals with
checking commands made by users and sending error messages or warning when
necessary
NOTE by necessity it must exist on the main Python thread as a requirement of
it being a PyQt gui
"""

qtCreatorFile = "pipelineGuiQTFile.ui"
thisFilesFolder = os.path.dirname(os.path.abspath(__file__))

Ui_MainWindow, QtBaseClass = uic.loadUiType(os.path.join(thisFilesFolder, qtCreatorFile))

class PipelineControllerGUI(QtWidgets.QMainWindow, Ui_MainWindow):
  previouslyQueuedJobs = [] # this tracks jobs which have been queued and the time when they were queued to prevent re-queueing
  listWidgetQueuedTasks = None
  taskIDRemovedEvent = QtCore.pyqtSignal(str)

  def __init__(self, PipelineController):
    QtWidgets.QMainWindow.__init__(self)
    Ui_MainWindow.__init__(self)
    self.setupUi(self)
    self.stopControl = False
    self.TestMode = False #this value is used for testing the GUI on its own without other elements present
    self.ClosePipelineHandle = PipelineController.Close
    # setting up the advanced controls
    self.frameAdvancedControls.setEnabled(False)
    self.frameAdvancedControls.setVisible(False)
    self.checkBoxShowAdvancedControls.stateChanged.connect(self.ShowOrHideAdvancedControls)
    # hooking up the rest of the controls
    self.pushButtonStopPipeline.clicked.connect(PipelineController.Stop)
    self.pushButtonRestartPipeline.clicked.connect(PipelineController.StartThread)
    self.pushButtonClearPipeline.clicked.connect(self.ClearTaskListsRequested)
    self.ClearTaskListsHandle = PipelineController.ClearAllTaskLists
    self.PipelineRunningHandle = PipelineController.IsRunning
    self.pushButtonQueueCurrentJob.clicked.connect(self.QueueCurrentJob)
    self.pushButtonChooseLocalUploadLocation.clicked.connect(self.SelectLocalUploadFolder)
    self.pushButtonChooseLocalDownloadLocation.clicked.connect(self.SelectLocalDownloadFolder)
    self.TasksToAdd = deque()
    self.lastChosenLocalUploadFolder = os.path.expanduser('~')
    self.lastUtilizationWarningReturnCode = None
    self._initTaskList()
    PipelineController.taskCompleteEvent.connect(self.OnTaskComplete)

  def StopPipeline(self):
    self.stopControl = True
    if self.TestMode:
      self.close()

  def ClearTaskListsRequested(self):
    """
    First checks if the PipelineController is running, if so we tell the user
    to stop it first  Additionally as clearing all tasks is quite drastic, then
    checks if the user is sure and only if so does we call the Clear handle in
    the Pipeline Controller
    """
    if self.PipelineRunningHandle():
      #then it is still running so we warn the user and do nothing
      self.CreateErrorBoxToShowUser('Could Not Clear, the Pipeline is running, Stop it first', 'Error With Clear')
    else:
      answer = QtWidgets.QMessageBox.question(self, 'Clear all Tasks', 'Are you sure you want to clear all tasks?',
                                              QtWidgets.QMessageBox.Yes, QtWidgets.QMessageBox.No)
      if answer == QtWidgets.QMessageBox.Yes:
        #only in this one case do we do what the user asked
        self.ClearTaskListsHandle()
        self.previouslyQueuedJobs = []
        self._clearTaskListWidget()

  def CreateErrorBoxToShowUser(self, message, title):
    """
    A generic error box, called from various places to show the user that
    something went wrong with their command
    Only used for user command GUI errors
    """
    errorMessage = QtWidgets.QMessageBox()
    largerFont = QtGui.QFont()
    largerFont.setPointSize(12)
    errorMessage.setFont(largerFont)
    errorMessage.setIcon(QtWidgets.QMessageBox.Critical)
    errorMessage.setText(message)
    errorMessage.setWindowTitle(title)
    errorMessage.setStandardButtons(QtWidgets.QMessageBox.Ok)
    errorMessage.setWindowModality(QtCore.Qt.ApplicationModal)
    errorMessage.exec_()

  def ShowOrHideAdvancedControls(self, event):
    """
    shows or hides the advanced controls frame depending on the checkbox
    """
    newState = self.checkBoxShowAdvancedControls.isChecked()
    self.frameAdvancedControls.setEnabled(newState)
    self.frameAdvancedControls.setVisible(newState)

  def closeEvent(self, event):
    """
    Captures the close event to ensure the Pipeline Controller also gets closed
    """
    self.ClosePipelineHandle()
    super(PipelineControllerGUI, self).closeEvent(event)

  def SelectLocalUploadFolder(self):
    """
    Used to select the local folder to upload from
    """
    qtFolder = QtWidgets.QFileDialog.getExistingDirectory(self, "Select Local Upload Folder",
                                                      self.lastChosenLocalUploadFolder, QtWidgets.QFileDialog.ShowDirsOnly)
    newFolder = str(r'' + str(qtFolder))
    if len(newFolder) > 0:
      # if the user hit cancel then this will be empty
      self.labelLocalFolderDisplay.setText(newFolder)
      self.lastChosenLocalUploadFolder = newFolder
      # this logic tries to build a sensible download location based on this upload location
  #    parts = newFolder.split(os.sep)
      parts = newFolder.split('/') #TODO: Monitor after release for potential issues
      if parts[1].lower() == 'internal':
        parts.remove(parts[1])
        parts[0] = 'T:'
      elif parts[1].lower() == 'production':
        parts.remove(parts[1])
        parts[0] = 'S:'
      if parts[-1].startswith('PlateNumber'):
        plateFolder = parts[-1]
        parts = parts[:-1]
        parts.append('Savefasts')
        parts.append(plateFolder)
      else:
        parts.append('Savefasts')
      if parts[0].endswith(':'):
        # then this is a drive letter so to make a full path we add a file separator
        # as windows will not do it otherwise
        parts[0] = r'' + parts[0] + os.sep
      downloadFolder = os.path.join('', *parts)
      self.plainTextEditLocalDownloadLocation.setPlainText(downloadFolder)

  def SelectLocalDownloadFolder(self):
    """
    Used to select the local folder to download to
    """
    qtFolder = QtWidgets.QFileDialog.getExistingDirectory(self, "Select Local Download Folder",
                                                          self.plainTextEditLocalDownloadLocation.toPlainText(),
                                                          QtWidgets.QFileDialog.ShowDirsOnly)
    newFolder = str(qtFolder)
    if len(newFolder) > 0:
      # if the user hit cancel then this will be empty
      if not newFolder.endswith('Savefasts'):
        newFolder = newFolder + os.sep + 'Savefasts'
      self.lastChosenLocalDownloadFolder = newFolder
      self.plainTextEditLocalDownloadLocation.setPlainText(newFolder)

  def QueueCurrentJob(self):
    """
    Queues a new job with the PipelineController based on all of the current
     settings that are present in the UI. For a full list of all settings
     check PipelineControl\PipelineController.py function:
     CreateNewTasksFromUserInput
    The majority of the code deals with various errors, these are:
      - the chosen local folder doesn't exist
      - the PipelineController is not running
      - running plates separately was checked, but there are no plate folders
        available in the local location
      - The task chosen is already running
    """

    # This section of code tries to account for and sensibly warn users about
    #   any impossible or disallowed sets of input options
    if not os.path.isdir(self.labelLocalFolderDisplay.text()) and self.checkBoxUseUploader.isChecked():
      self.CreateErrorBoxToShowUser('Could Not Queue Job, Folder doesn\'t exist', 'Error With Queue')
      return
    elif not self.PipelineRunningHandle():
      # then the pipeline is not running so we ask them to start it first
      self.CreateErrorBoxToShowUser('Pipeline is not running, Start it before queueing', 'Error With Queue')
    elif len(self.plainTextEditAWSLocation.toPlainText()) == 0:
      # then no aws location has been entered, so we throw an error
      self.CreateErrorBoxToShowUser('Please enter an AWS location before Queueing jobs', 'Error With Queue')
    elif self.checkBoxUseUploader.isChecked() and self.checkBoxUseDownloader.isChecked() and not self.checkBoxUseOnlineAnalyser.isChecked():
      # this is not an allowed combination they must analyse if they are also uploading and downloading
      self.CreateErrorBoxToShowUser('Must Use Analyser if also Uploading and Downloading', 'Error With Queue')
    elif not self.checkBoxUseUploader.isChecked() and self.checkBoxDeleteQSMsAfterUploading.isChecked():
      self.CreateErrorBoxToShowUser('Can\'t delete Qsms after uploading if not uploading', 'Error With Queue')
    elif self.checkBoxDeleteQSMsAfterDownloading.isChecked() and self.checkBoxDeleteQSMsAfterUploading.isChecked():
      self.CreateErrorBoxToShowUser('Please choose to delete the QSMs after uploading or after downloading not both', 'Error With Queue')
    elif not self.checkBoxUseDownloader.isChecked() and self.checkBoxDeleteQSMsAfterDownloading.isChecked():
      self.CreateErrorBoxToShowUser('Can\'t delete Qsms after downloading if not downloading', 'Error With Queue')
    elif self.checkBoxRunPlatesSeparately.isChecked() and not self.checkBoxUseUploader.isChecked():
      # this is a possible future feature but currently isn't supported
      self.CreateErrorBoxToShowUser('Apologies, we can\'t currently run plates separately unless the uploader is being used', 'Error With Queue')
    elif self.checkBoxUseDownloader.isChecked() and len(self.plainTextEditLocalDownloadLocation.toPlainText()) == 0:
      # then no download location was provided
      self.CreateErrorBoxToShowUser('Please Provide a download location if using the downloader', 'Error With Queue')
    else:
      if self.checkBoxUseDownloader.isChecked():
        partsOfFile = str(r'' + str(self.plainTextEditLocalDownloadLocation.toPlainText())).split(os.sep)
        if not os.path.isdir(partsOfFile[0]):
          # then the Drive chosen is not a valid drive
          self.CreateErrorBoxToShowUser('The drive ' + partsOfFile[0] + ' in the download location doesn\'t exist or can\'t be contacted' , 'Error With Queue')
          return
        if self.checkBoxDeleteQSMsAfterDownloading.isChecked() and (len(self.labelLocalFolderDisplay.text()) == 0
            or not os.path.isdir(self.labelLocalFolderDisplay.text())):
          # there must be a valid download location for the QSMs to be deleted
          self.CreateErrorBoxToShowUser('You must provide a local location for the QSMs to be deleted after downloading', 'Error With Queue')
        if not self.checkBoxUseUploader.isChecked() and not self.checkBoxUseOnlineAnalyser.isChecked():
          # then the user is just using the downloader on its own so we check if they have set the s3 location and analysis type correctly
          answer = QtWidgets.QMessageBox.question(self, 'Queueing Download Job',
                                              'Warning, if setting a download only job then make sure to set the S3 Location to be the location of the movies'
                                              + ' AND the type of analysis to the type used when creating the savefasts (this is so that the savefasts can be found '
                                              + ' successfully). Are you satisfied that this has been done?',
                                              QtWidgets.QMessageBox.Yes, QtWidgets.QMessageBox.No)
          if answer == QtWidgets.QMessageBox.No:
            # then we return so the user can set this up properly
            return

      if self.checkBoxUseEmailer.isChecked():
        # then we check that the given email addresses are all valid
        if len(self.plainTextEditEmailRecipients.toPlainText()) == 0:
          # then no email address was provided
          self.CreateErrorBoxToShowUser('You must provide an email address if use emailer is checked', 'Error With Emailer')
          return
        recipients = [address.strip() for address in str(self.plainTextEditEmailRecipients.toPlainText()).split(',')]
        for address in recipients:
          if not address.endswith('@qstatebio.com') or address == '@qstatebio.com':
            # valid email addresses must be company email addresses and must have
              # something before the @
            self.CreateErrorBoxToShowUser('The Email address: ' + address + ' is not a valid Qstate email address', 'Error With Emailer')
            return

      if self.checkBoxRunPlatesSeparately.isChecked():
        if self.checkBoxUseUploader.isChecked():
          paths = os.listdir(str(self.labelLocalFolderDisplay.text()))
          foundValidPlate = False
          for path in paths:
            fullPath = str(self.labelLocalFolderDisplay.text()) + os.sep + path
            if os.path.isdir(fullPath) and 'PlateNumber' in path:
              foundValidPlate = True
              break
          if not foundValidPlate:
            self.CreateErrorBoxToShowUser('Could not find any plates in the local Folder, please choose a new folder or uncheck \'the Run plates through separately\' option', 'Error With Queue')
            return
        else:
          self.CreateErrorBoxToShowUser('Run must include Uploader to benefit from Run plates separately. Uncheck \'the Run plates through separately\' option', 'Error With Queue')
          return

      # Check if S3 Path begins with "S3://" and remove if present
      awsPath = str(self.plainTextEditAWSLocation.toPlainText())
      if (awsPath.startswith('s3://', 0)):
          awsPath = awsPath.lstrip('s3://')

      # Constructing the user input dictionary for creation of a new Tasklist
      userInputDictionary = {}
      userInputDictionary['S3Location'] = (awsPath.lstrip('\\')).strip()
      userInputDictionary['DeleteQSMsAfterUploading'] = self.checkBoxDeleteQSMsAfterUploading.isChecked()
      userInputDictionary['DeleteQSMsAfterDownloading'] = self.checkBoxDeleteQSMsAfterDownloading.isChecked()
      userInputDictionary['UseUploader'] = self.checkBoxUseUploader.isChecked()
      userInputDictionary['UseDownloader'] = self.checkBoxUseDownloader.isChecked()
      userInputDictionary['UseOnlineAnalyser'] = self.checkBoxUseOnlineAnalyser.isChecked()
      userInputDictionary['UseEmailer'] = self.checkBoxUseEmailer.isChecked()
      userInputDictionary['EmailRecipients'] = [address.strip() for address in str(self.plainTextEditEmailRecipients.toPlainText()).split(',')]
      userInputDictionary['LocalLocation'] = str(self.labelLocalFolderDisplay.text())
      if userInputDictionary['UseDownloader']:
        userInputDictionary['LocalDownloadLocation'] = str(r'' + str(self.plainTextEditLocalDownloadLocation.toPlainText()))
      userInputDictionary['RunPlatesSeparately'] = self.checkBoxRunPlatesSeparately.isChecked()
      userInputDictionary['ReplaceFiles'] = self.checkBoxReplaceFiles.isChecked()
      userInputDictionary['UseAdvancedControls'] = self.checkBoxShowAdvancedControls.isChecked()

      # If Advanced controls are not used, resort to default settings
      if userInputDictionary['UseAdvancedControls']:
        userInputDictionary['TypeOfRun'] = str(self.comboBoxTypeOfRun.itemText(self.comboBoxTypeOfRun.currentIndex()))
        userInputDictionary['AnalysisArguments'] = str(self.plainTextEditAnalysisArguments.toPlainText())
        userInputDictionary['NoPairing'] = self.checkBoxDontDoPairedAnalysis.isChecked()
        userInputDictionary['InstanceOverride'] = self.comboBoxSizeOfInstance.itemText(self.comboBoxSizeOfInstance.currentIndex())
      else:
        userInputDictionary['TypeOfRun'] = str(self.comboBoxTypeOfRun.itemText(0))    # default: regular
        userInputDictionary['AnalysisArguments'] = str('')
        userInputDictionary['NoPairing'] = False
        userInputDictionary['InstanceOverride'] = str(self.comboBoxSizeOfInstance.itemText(0))  # default: 'Auto'

      removePreviousTask = False
      for [timeQueued, input] in self.previouslyQueuedJobs:
        if input == userInputDictionary:
          # The user queued this job before so we ask them how they want to proceed
          checkWithUserMessageBox = QtWidgets.QMessageBox()
          largerFont = QtGui.QFont()
          largerFont.setPointSize(12)
          checkWithUserMessageBox.setFont(largerFont)
          checkWithUserMessageBox.setWindowTitle('Job Queued before')
          checkWithUserMessageBox.setText(' You previously Queued that job before, at ' + timeQueued + '\n         Would you like to:   ')
          cancelQueueButton = checkWithUserMessageBox.addButton('   Cancel Queueing, keep current Job   ', QtWidgets.QMessageBox.NoRole)
          clearJobButton = checkWithUserMessageBox.addButton('   Clear the current Job and start the new one   ', QtWidgets.QMessageBox.YesRole)
          checkWithUserMessageBox.exec_()
          if checkWithUserMessageBox.clickedButton() == cancelQueueButton:
            # then the user did not want to queue after all so we do nothing
            return
          elif checkWithUserMessageBox.clickedButton() == clearJobButton:
            # then we set the flag so that the Pipeline Controller knows to replace previous jobs and we remove the current job found
            removePreviousTask = True
            self.previouslyQueuedJobs.remove([timeQueued, input])
            break
      self.TasksToAdd.append([userInputDictionary, removePreviousTask])
      # we store the fact that this was queued, creating a copy of the dictionary so that this JUST include what was done by the UI/user
      self.previouslyQueuedJobs.append([datetime.datetime.fromtimestamp(time.time()).strftime('%Y-%m-%d %H:%M:%S'), dict(userInputDictionary)])

  def _initTaskList(self):
    # Initialize our version of QListWidget
    self.listWidgetQueuedTasks = ClickableQListWidget(self)

    # Adjust SizePolicy for our widget
    sp = self.listWidgetQueuedTasks.sizePolicy()
    sp.setHorizontalPolicy(QtWidgets.QSizePolicy.Preferred)
    sp.setVerticalPolicy(QtWidgets.QSizePolicy.Preferred)
    self.listWidgetQueuedTasks.setSizePolicy(sp)

    # Set other properties
    self.listWidgetQueuedTasks.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
    self.listWidgetQueuedTasks.setDefaultDropAction(QtCore.Qt.IgnoreAction)
    self.listWidgetQueuedTasks.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
    self.listWidgetQueuedTasks.setWordWrap(False)

    # Add created widget to existing layout of scrollAreaWidgetContents
    layout = self.scrollAreaWidgetContents.layout()
    layout.addWidget(self.listWidgetQueuedTasks)

    self.scrollAreaWidgetContents.setLayout(layout)
    self.scrollAreaWidgetContents.update()  # Queue repaint on next ui thread loop

    self.listWidgetQueuedTasks.itemRemovedEvent.connect(self.RemoveTaskItem)
    return

  def AddTaskToList(self, taskListId):
    entry = taskListId
    taskItem = QtWidgets.QListWidgetItem(entry)
    self.listWidgetQueuedTasks.addItem(entry)

  def GetLastUtilizationWarningReturnCode(self):
    ret = None
    if self.lastUtilizationWarningReturnCode is not None:
      ret = self.lastUtilizationWarningReturnCode
      self.lastUtilizationWarningReturnCode = None
    return ret

  def OnTaskComplete(self, taskListId):
    items = self.listWidgetQueuedTasks.findItems(taskListId, QtCore.Qt.MatchExactly)
    if items is not None:
      for item in items:
        self.listWidgetQueuedTasks.DeleteItem(item)

  def _clearTaskListWidget(self):
    self.listWidgetQueuedTasks.clear()

  @QtCore.pyqtSlot(str)
  def UpdateStatus(self, text):
    """
    Used to display the status of the different Tasklists to the user
    """
    self.labelTasksStatus.setText(text)

  @QtCore.pyqtSlot(str, dict)
  def ShowUtilizationWarningDialog(self, fullDetails, userInput):
    msg = QtWidgets.QMessageBox()
    msg.setIcon(QtWidgets.QMessageBox.Warning)
    msg.setWindowTitle('Instance Utilization Warning')
    msg.setText('Over/Under utilization detected: movie(s) mismatched for requested instance %s type' % \
                (userInput['InstanceOverride']))
    msg.setInformativeText('Proceeding with the selected instance type provides no guarantee of successful ' \
                           + 'analysis and should only be done by advanced users. Proceed?')
    msg.setDetailedText('The listed files are estimated to be either too large or too small for the selected instance '
                        'type. Too large files can lead to out-of-memory errors during analysis. Too small files'
                        ' can lead to using an instance size that is mostly wasted and inefficient.\n%s'
                        % fullDetails)
    msg.setStandardButtons(QtWidgets.QMessageBox.No | QtWidgets.QMessageBox.Yes) # | QtWidgets.QMessageBox.YesToAll)
    ret = msg.exec_()
    self.lastUtilizationWarningReturnCode = ret

  @QtCore.pyqtSlot(int, QtWidgets.QListWidgetItem)
  def RemoveTaskItem(self, itemIndex, item):
    if self.PipelineRunningHandle():
      self.CreateErrorBoxToShowUser('Pipeline is running, Stop before removing queued tasks', 'Error With Task Removal')
      return

    self.taskIDRemovedEvent.emit(item.text())
    self.listWidgetQueuedTasks.DeleteItem(item)

# 'Type ''list'' doesn't have expected attributes 'close', 'Stop', 'StartThread', 'ClearAllTaskLists',
#   'IsRunning':300
# PyCharm may indicate failure to find functions. This can be ignored.
if __name__ == "__main__":
  app = QtWidgets.QApplication(sys.argv)
  pipelineGUI = PipelineControllerGUI([])
  pipelineGUI.show()
  pipelineGUI.TestMode = True
  app.exec_()
  #sys.exit(app.exec_())