
import sys
import os
import time
import datetime

from collections import deque

from PyQt5 import QtCore, QtGui, QtWidgets, uic

"""
This class manages the pyqt dialog telling the users to add their credentials
locally
NOTE by necessity it must exist on the main Python thread as a requirement of
it being a PyQt gui
"""

qtCreatorFile = "PipelineAddCredentialsGUI.ui"
thisFilesFolder = os.path.dirname(os.path.abspath(__file__))

Ui_MainWindow, QtBaseClass = uic.loadUiType(os.path.join(thisFilesFolder, qtCreatorFile))

class PipelineAddCredentialsGUI(QtWidgets.QMainWindow, Ui_MainWindow):
  previouslyQueuedJobs = [] # this tracks jobs which have been queued and the time when they were queued to prevent re-queueing
  def __init__(self):
    QtWidgets.QMainWindow.__init__(self)
    Ui_MainWindow.__init__(self)
    self.setupUi(self)