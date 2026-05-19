# # this file is a simple check to see what issues there were with accessing a
# # string from multiple threads concurrently
#
# import threading, random, time
# #from PipelineControl.PipelineTaskList import TaskProgress
# changingThread = 100
# accessingThread = 1
# repeats = 300
#
# class stringContainer:
#   def __init__(self):
#     self.accessString = 'string not yet changed'
#
# def change(stringContainer, repeats):
#   for i in range(1,repeats):
#       val = random.randint(1,30000)
#       #print 'about to change'
#       stringContainer.accessString = str(val)
#
# def access(stringContainer, repeats):
#     for i in range(1, repeats):
#       local = stringContainer.accessString
#       print local
#
#
# allThreads = []
# cont = stringContainer()
# for i in range(0,accessingThread):
#   allThreads.append(threading.Thread(target=access,args=(cont, repeats)))
# for i in range(0,changingThread):
#   allThreads.append(threading.Thread(target=change,args=(cont, repeats)))
# print 'setup done'
# for i in range(0,len(allThreads)):
#   allThreads[i].start()
#
# running = True
# while running:
#   print 'the current value is ' + cont.accessString
#   running = False
#   for i in range(0,len(allThreads)):
#     if allThreads[i].isAlive():
#       running = True
#       break
#
#
# print 'the final value is ' + cont.accessString