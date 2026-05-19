import time
import os

"""
This class provides tracking of the user's input, with what still needs to be
done as it moves through the pipeline.
It knows about the order that the tasks should happen in, as well as its
current progress (both in actual terms and as a human readable string)
"""

class PipelineTaskList:
  def __init__(self, userInput, orderOfModules):
    self.UserInput = userInput
    self._SetNameAndUniqueTaskListID()
    if orderOfModules:
      self.orderOfModules = orderOfModules # list of strings which are keys to the TaskPartsQueue
    self.Tasks = {}# takes the form: {'Uploader':True, 'LoadBalancer':True, 'Downloader':False,'FigureGenerator':False, 'Emailer':True} where the boolean determines if it is still to be run or not
    for module in self.orderOfModules:
      if ('Use' + module) in userInput and userInput['Use' + module]:
        self.Tasks[module] = True
      else:
        self.Tasks[module] = False
    self.TaskProgressOnCurrentModule = TaskProgressStruct(self.TaskListId, 'No work has been started yet', False)
    self.ReadyToStartNextModule = True
    self.LastCompletedModule = ''
    self.FullReport = '' # as each module is completed this is appended with a report on how it did with that module

  def _SetNameAndUniqueTaskListID(self):
    """
    generates a unique id for tracking this task list based on what the task contains
     and sets a human readable name for the task
    """
    if ('LocalLocation' in self.UserInput and len(self.UserInput['LocalLocation']) > 0 and
        self.UserInput['UseUploader']):
      self.HumanReadableName = os.path.basename(self.UserInput['LocalLocation'] \
                                          .rstrip('\\'))
    elif ('S3Location' in self.UserInput and len(self.UserInput['S3Location']) > 0 and
            (self.UserInput['UseOnlineAnalyser'] or self.UserInput['UseDownloader'])):
      self.HumanReadableName =  os.path.basename(self.UserInput['S3Location'] \
                                          .rstrip('/'))
    else:
      self.HumanReadableName =  'JobStartedAt:' + str(time.time()).replace('.', '_')
    if len(self.HumanReadableName) > 25:
      # then we add spaces so it can be more easily printed in the GUI
      for i in range(25, 26, len(self.HumanReadableName)-1):
        self.HumanReadableName = self.HumanReadableName[0:i] + ' ' + self.HumanReadableName[i:]
    self.TaskListId = self.HumanReadableName + str(time.time()).replace('.', '_')

  def GetCurrentModule(self):
    """
    returns the string of the next module in the list to be run
    (if there are no Tasks left to run then returns and empty string)
    """
    for module in self.orderOfModules:
      if(self.Tasks[module] == True):
        return module
    return '' #if we reach here then all of the modules are complete

  def DequeueNonRunningModules(self):
    """
    Sets remaining tasks (all but currently running) to false
    """
    firstFoundFlag = False
    for module in self.Tasks:
      if (firstFoundFlag is False) and (self.Tasks[module] == True):
        firstFoundFlag = True
      else:
        self.Tasks[module] = False

  def UpdateTaskProgress(self, newProgress):
    """
    updates the internal progress variable and uses the completeness to update
    the current module
    """
    if newProgress.IsComplete == True:
      self.LastCompletedModule = self.GetCurrentModule()
      self.Tasks[self.GetCurrentModule()] = False
      self.ReadyToStartNextModule = True
    self.TaskProgressOnCurrentModule = newProgress

class TaskProgressStruct():
  """
  This class is essentially a struct, used to pass information about the
  progress of Tasks back from modules to the PipelineController.  These
  should only ever exist in local scope
  """
  def __init__(self, ID, CurrentStateDescription, IsComplete):
    self.TaskID = ID
    self.CurrentStateDescription = CurrentStateDescription
    self.IsComplete = IsComplete


if __name__ == "__main__":
  testTaskList = PipelineTaskList('Z:\\2018-06-11_JaneJacques_FireflyFour_UCB-062_02',\
                                {'Uploader':True, 'LoadBalancer':True,\
                                 'Downloader':False,'FigureGenerator':False, 'Emailer':True},\
                                ['Uploader', 'LoadBalancer', 'Downloader', 'FigureGenerator', 'Emailer'])

  print(testTaskList.TaskProgressOnCurrentModule.CurrentStateDescription)