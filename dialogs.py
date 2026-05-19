#!/usr/bin/python
# This file was copied from the 'old' pipeline code due to being used in
# FindS3Files.

from tkinter import Tk, Toplevel
from tkinter.filedialog import askdirectory
from tkinter.simpledialog import askstring
import tkinter.messagebox as tkMessageBox

Tk().withdraw()

def errorMessage(message, title='Error'):
  """
  create an error message box
  """
  #TODO ADAM this blocks the main thread as it waits for you to click okay... solution seems to be to write our own tkinter dialog box
  tkMessageBox.showerror(title, message)

def uiGetDir(initialDir='', title='', mustExist=False):
  """
  Get directory from ui chooser
  """
  # don't create full gui, just popup single ui element
  #Tk().withdraw()
  dirName = askdirectory(initialdir=initialDir, title=title,
                         mustexist=mustExist)
  return str(dirName)


def uiGetString(title, prompt, initialvalue=""):
  """
  Get string from ui dialog
  """
  #Tk().withdraw()
  answer = askstring(title, prompt, initialvalue=initialvalue)
  if answer is not None:
    answer = str(answer)
  return answer

if __name__ == "__main__":
  answer1 = uiGetString( "Foo1", "Bar1" )
  answer2 = uiGetString( "Foo2", "Bar2" )
  print( answer1 )
  print( answer2 )
