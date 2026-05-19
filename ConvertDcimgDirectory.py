#!/usr/bin/python
import os, sys
from time import sleep
from tempfile import gettempdir
import re
#from commands import getstatusoutput

def convertDcimgDirectory(dcimgDirectory, textOutWindow=None, excludePatterns=[]):
  """
  Convert all .dcimg files in specified directory to .qsm files
  """
  dcimgDirectory = os.path.abspath(dcimgDirectory)
  print( dcimgDirectory )
  """
  dcimgFiles = [];
  for dirName, subdirList, fileList in os.walk(dcimgDirectory):
    print('Checking %s' % dirName)
    foundAny = False;
    for fName in fileList:
      if fName.endswith('.dcimg'):
        foundAny = True;
        fullName = os.path.join( dirName, fName )
        dcimgFiles.append( fullName )
        print( fullName )
    if not foundAny:
      print('Bad dir: %s' % dirName )
  print('Done!!!')
  """
  """
  dcimgFiles = [os.path.join(dirName, fName) \
                  for dirName, subdirList, fileList in os.walk(dcimgDirectory) \
                    for fName in fileList if fName.endswith('.dcimg')]
  """
  dcimgFiles = list( recursiveGetFiles(dcimgDirectory) )
  #for dcimgFile in dcimgFile:
  #  print(dcimgFile)
  
  for dcimgFile in dcimgFiles:
    if any( re.match( pattern, dcimgFile ) is not None \
            for pattern in excludePatterns ):
      continue # don't convert files that match excludePatterns
    convertDcimg2Qsm(dcimgFile, textOutWindow)
  # ensure all remaining temp dcimg files have been removed
  while [f for f in os.listdir( gettempdir() ) if f.endswith('.dcimg')]:
    sleep(1)
    deleteTempDcimg()

def recursiveGetFiles(folder):
  """
  Get all the dcimg files in the folder
  """
  folders = [folder]
  while folders:
    folder = folders.pop()
    print(folder)
    contents = [item for item in os.listdir(folder) if not item.endswith('.tif')]
    print('%d contents' % len(contents))
    for item in contents:
      fName = os.path.join(folder, item)
      if fName.endswith('.dcimg'):
        yield fName
      elif os.path.isdir( fName ):
        folders.append(fName)
    print( '%d folders' % len( folders ) )
  print('Done!')
  
def convertDcimg2Qsm(dcimgFile, textOutWindow=None):
  """
  Convert specified .dcimg file to .qsm file
  """
  sys.stdout.write('Converting %s ...' % dcimgFile)
  matlabCmd = 'ExecuteCommandAndQuit'
  args = ['Dcimg2Qsm', dcimgFile, 'showProgress', False, 'deleteDcimg', False, \
          'remoteFile', True]
  convertArg = lambda a: "'%s'" % a if type(a) is str else str(a).lower()
  
  if args:
    argStr = ','.join( convertArg(a) for a in args )
    matlabCmd = '"%s(%s)"' % (matlabCmd, argStr)
  convertCmd = 'MATLAB.EXE -nojvm -nosplash -r %s' % matlabCmd
  
  startDir = os.path.abspath('.')
  matlabDir = os.path.join(os.path.expanduser('~'), 'Documents', 'MATLAB')
  statusFile = os.path.normpath( os.path.join(matlabDir, 'status.txt') )
  if os.access(statusFile, os.R_OK):
    os.remove(statusFile)

  #[status, output] = getstatusoutput( convertCmd )
  #print(status, output)
  if textOutWindow is not None:
    textOutWindow('Converting %s ...' % dcimgFile)
  os.chdir(matlabDir)
  os.system( convertCmd )
  # wait until conversion completes
  while not os.access(statusFile, os.R_OK):
    sleep(1)
  sleep(1) # sleep one more time to ensure status file is closed
  
  with open(statusFile, 'r') as fIn:
    status = fIn.read()
  if status == 'Success\n':
    # delete the status file
    os.remove(statusFile)
    # get the access and modification times of the original dcimg file
    aTime = os.path.getatime(dcimgFile)
    mTime = os.path.getmtime(dcimgFile)
    # set the access and modification times of the new qsm file
    extInd = dcimgFile.rfind('.dcimg')
    qsmFile = dcimgFile[:extInd] + '.qsm'
    os.utime( qsmFile, (aTime, mTime) )
    # delete the original dcimg file
    os.remove(dcimgFile)
    # delete any local .dcimg temp files
    deleteTempDcimg()
    print(' OK.')
    if textOutWindow is not None:
      textOutWindow(' OK.\n')
    os.chdir(startDir)
  else:
    print(' ERROR.')
    os.chdir(startDir)
    raise RuntimeError(status)


def deleteTempDcimg():
  """
  Delete any temporary .dcimg files that have been closed
  """
  for tempFile in os.listdir( gettempdir() ):
    if tempFile.endswith('.dcimg'):
      tempFile = os.path.normpath(
        os.path.join( gettempdir(), tempFile ) )
    try:
      os.remove(tempFile)
    except WindowsError as err:
      # matlab is presumably still running, just continue and delete
      # the tempFile next time
      pass


def uigetDir():
  """
  Get directory from ui chooser
  """
  from Tkinter import Tk
  from tkFileDialog import askdirectory
  # don't create full gui, just popup single ui element
  Tk().withdraw()
  dir = askdirectory()
  return str(dir)

# define getch(), which waits for keyboard input
try:
  from msvcrt import getch  # try to import Windows version
except ImportError:
  def getch():   # define non-Windows version
    import sys, tty, termios
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
      tty.setraw(sys.stdin.fileno())
      ch = sys.stdin.read(1)
    finally:
      termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
    return ch

class TextOutWindow():
  def __init__(self):
    import Tkinter
    from Tkinter import Tk, Frame, Text, Scrollbar
    self._frame = Frame();
    self._text = Text(self._frame, wrap=Tkinter.NONE, setgrid=True)
    self._scroll = Scrollbar(self._frame, orient=Tkinter.VERTICAL)
    self._scroll.config(command = self._text.yview)
    self._text.config(yscrollcommand = self._scroll.set)
    
    self._text.grid(column=0, row=0)
    self._scroll.grid(column=1, row=0, sticky=Tkinter.S + Tkinter.N)
    self._frame.pack()
    
    self._root = Tk()
    self._root.update()
  
  def log(self, message):
    self._text.insert('end', message)
    self._root.update()
  
  def waitUntilClosed(self):
	self._text.wait_window()


def _parseArguments():
  arguments = sys.argv
  if len(arguments) == 1 or not os.path.isdir( arguments[1] ):
    dcimgDirectory = uigetDir()
    excludePatterns = arguments[2:]
  else:
    dcimgDirectory = arguments[1]
    excludePatterns = arguments[2:]
    
  if not dcimgDirectory:
    sys.exit(0)
  return dcimgDirectory, excludePatterns

if __name__ == "__main__":
  dcimgDirectory, excludePatterns = _parseArguments()
  import traceback
  #textOutWindow = TextOutWindow()
  try:
    #convertDcimgDirectory(dcimgDirectory, textOutWindow)
    #textOutWindow.log("Success. Close window to exit.\n")
    convertDcimgDirectory(dcimgDirectory, excludePatterns=excludePatterns)
    #print("Success. Press a key to exit")
    #getch()
  except Exception as err:
	traceback.print_exc(err)
	#Print("Press a key to exit")
	#getch()
	#textOutWindow.log(traceback.format_exc(err))
	#textOutWindow.log("\nClose window to exit.\n")
  #textOutWindow.waitUntilClosed()
