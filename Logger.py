import logging
import os

"""
A simple wrapper for the python logging package which allows multiple classes to
output to different files all at the same time
The primary purpose of this is to allow easy replacement of the logging package
by another more efficient package if required
"""


class Logger:

  def __init__(self, folderLocation, fileName, commandLine=True):
    self.loggingInstance = logging.getLogger(fileName)
    self.loggingInstance.setLevel('DEBUG')
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    self.fileHandler = logging.FileHandler(os.path.join(folderLocation, fileName + '.txt'))
    self.fileHandler.setFormatter(formatter)
    self.loggingInstance.addHandler(self.fileHandler)
    self.log('created logger')
    if commandLine:
      streamHandler = logging.StreamHandler()
      streamHandler.setFormatter(formatter)
      self.loggingInstance.addHandler(streamHandler)


  def close(self):
    del self.fileHandler
    del self.loggingInstance

  def log(self, message, level='info'):
    # call the given level of the logger with the given message
    # allowable message levels are:
    #   info
    #   debug
    #   warning
    #   error
    #   critical
    logFunction = getattr(self.loggingInstance, level)
    logFunction(message)

  def error(self, message):
    # this is included for code clarity (though it is not technically needed)
    logFunction = getattr(self.loggingInstance, 'error')
    logFunction(message)


if __name__ == "__main__":
  log = Logger('C:\\Users\\adam.barnett\\Documents\\MATLAB', 'testLogging')
  log.log('hello', level='debug')

