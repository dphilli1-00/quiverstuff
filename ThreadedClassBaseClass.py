import threading
"""
This provides some of the base structure for all of the threaded classes which are running in the pipeline.
They are centralised here to avoid boilerplate code and to allow simple changing of certain values in
a centralised manner
"""

class ThreadedClassBaseClass(object):
  # this is a time in seconds, used to prevent spam of the various threads running and prevent churn in terms of the global intepreter
  #  can be reduced if it becomes necessary to make the control more responsive
  timeToPauseOnEachIterationOfMainLogicThread = 2
  MainLogicThread = None
  stop = False
  """
  All subclasses must have properties:
  - logger (a Logger class)
  And functions:
  - Run (a class function which runs the main logic)
  - ResetClassSpecificThreadValuesForRestart
  """
  def Stop(self):
    if not self.stop:
      self.logger.log('stopped')
      self.stop = True

  def StartThread(self):
    if not self.IsRunning():
      self.logger.log('Starting thread now')
      self.ResetClassSpecificThreadValuesForRestart()
      self.stop = False
      self.MainLogicThread = threading.Thread(target=self.Run, args=())
      self.MainLogicThread.start()

  def IsRunning(self):
    if self.MainLogicThread is None:
      return False
    else:
      return self.MainLogicThread.is_alive()

  def Run(self):
    """
    This must be overridden in derived class.
    This is the main logic which will be assigned to MainLogicThread and run
    """
    raise NotImplementedError()

  def ResetClassSpecificThreadValuesForRestart(self):
    """
    This must be overridden in derived class.
    resets information which the class relies on to track its main thread
    """
    raise NotImplementedError()

