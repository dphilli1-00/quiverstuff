"""
This is a class from which all modules will inherit to allow them to be more
easily created in a factory and to allow simple changing of all of them in a
unified way.
It is also a central location for keeping a record of the expected interface
of all pipeline modules
"""

from PipelineControl.PipelineTaskList import TaskProgressStruct


"""
Expected Properties:
- ReportableFailure (Bool) (is true if there was a failure deemed serious enough to report)
- LoggingDirectory (string) (this should always be provided on creation through the ConstructFromDictionary function)
- credentialHelper (PipelineCredentialHelper class) (this is always provided on creation through the ConstructFromDictionary function)
Expected interface:
- GetFailureReport() returns - [topLineFailure (string), fullReport (string)]
- Close()
- ClearAllTaskLists()
- RemoveTaskListsById(TaskListIDs ([string]))
- GetTaskProgress(taskListID (string)) returns - progress (string)
- StartTask(taskList (PipelineTaskList) )
"""



class ModuleBaseClass():

  LoggingDirectory = '' # This should always be provided to new modules on creation in the dictionary used for their construction
  TaskIDStatusReport = {} # This dictionary is used to store reports on each task using their ID for addition to the emailer
  ReportableFailure = False  # This is true if there was a failure deemed serious enough to report

  def ConstructFromDictionary(self, dictionary):
    """
    This allows anonymous construction of the modules from name:value pairs
    placed in a dictionary
    """
    for propertyName in dictionary.keys():
      setattr(self, propertyName, dictionary[propertyName])

  def GetTaskReport(self, TaskID):
    """
    If the task is complete this returns a short string with a report about the
    work that was completed if not then it returns an empty string
    """
    if TaskID in self.TaskIDStatusReport:
      # the report gets removed from the dictionary when requested
      report = self.TaskIDStatusReport.pop(TaskID)
    else:
      report = ''
    return report

  # The following functions must be defined in any subclasses

  def GetFailureReport(self):
    """
    This must be overridden in derived class.
    Called after ReportableFailure is detected.  Compiles two strings returned
    as the tuple [topLineFailure (string), fullReport (string)]
    they are:
    topLineFailure - a simple string readable for anyone about which module failed
    fullReport - a detailed many lined string which details all of the causes of the failures
    """
    raise NotImplementedError()

  def GetTaskProgress(self, TaskID):
    """
    This must be overridden in derived class.
    Returns the progress for the given TaskID in the form of a PipelineTaskList.TaskProgressStruct()
    """
    raise NotImplementedError()

  def Close(self):
    """
    This must be overridden in derived class.
    Stops the module and any submodules and releases all resources
    """
    raise NotImplementedError()

  def ClearAllTaskLists(self):
    """
    This must be overridden in derived class.
    Clears all information about currently running Tasks but keeps resources ready for restarting
    """
    raise NotImplementedError()

  def RemoveTaskListsByID(self, TaskListIDs):
    """
    This must be overridden in derived class.
    Clears all information about the specified Tasks but keeps running everything else
    NOTE this will happen while the Module is actively running
    """
    raise NotImplementedError()

  def StartTask(self, taskList):
    """
    This must be overridden in derived class.
    Takes a PipelineTaskList as input and queues it for that modules internal
    tracking and running
    NOTE - will only be called if this module is intended to be run on that
    TaskList
    """
    raise NotImplementedError()