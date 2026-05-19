#!/usr/bin/python

import sys
import time
import boto3
from boto3.session import Session
import os
import sys
import stat
import requests
import datetime

# Typical sequence of messages for updating local script:
"""
download:bucket/path/to/myScript.py:~/myScript.py
make executable:~/myScript.py
download:bucket/path/to/matlabSegmentationBinary:~/matlabSegmentationBinary
make executable:~/matlabSegmentationBinary
download:bucket/path/to/matlabPairwiseBinary:~/matlabPairwiseBinary
make executable:~/matlabPairwiseBinary
quit:
"""
# Note, if downloading takes place, re-invocation of AWS_Client.py should
# be passed with --messageNumber [numMessages]
# (numMessages is equal to twice the number of files that must be
# downloaded)

# Typical sequence of messages for segmentation job
# (NOTE: *this* script does not depend on path to matlab runtime, this is
#  just an example)
"""
download:bucket/path/to/movieFile.qsm:~/movieFile.qsm
execute:~/run_CompiledAnalyzeMovie.sh ~/MATLAB_Runtime/v90 ~/movieFile.qsm
delete:~/movieFile.qsm
upload:~/movieFile.savefast qstatebio-volatile/path/to/movieFile.savefast
delete:~/movieFile.savefast
"""
# If segmentation is successful the analysis file will be generated
# Upon completion of upload task:
# If file exists, client will send message to master:
"""
uploaded:~/fileToUpload
"""
# If file does not exist, client will send message:
"""
failed:~/fileToUpload
"""
# Typical sequence of messages for pairing job
"""
download:bucket/path/to/movieFile1.qsm:~/movieFile1.qsm
download:bucket/path/to/movieFile1.savefast:~/movieFile1.savefast
download:bucket/path/to/movieFile2.qsm:~/movieFile2.qsm
download:bucket/path/to/movieFile2.savefast:~/movieFile2.savefast
execute:~/run_CompiledPairAnalyses.sh ~/MATLAB_Runtime/v90 ~/movieFile1.qsm ~/movieFile2.qsm
delete:~/movieFile1.qsm
delete:~/movieFile2.qsm
upload:~/movieFile1.savefast qstatebio-volatile/path/to/movieFile1.savefast
upload:~/movieFile2.savefast qstatebio-volatile/path/to/movieFile2.savefast
delete:~/movieFile1.savefast
delete:~/movieFile2.savefast
"""
# Success and failure work similarly, except you will get two success or
# error messages


if sys.version_info[0] == 3:
  import subprocess
else:
  # prepare for migration to python 3
  import commands as subprocess


def getStatusOutput(cmd):
  """
  Execute system call and return stdout as a string
  """
  (retVal, output) = subprocess.getstatusoutput(cmd)
  if len(output) > 0:
    output += '\n'
  return output


_homeDir = '/home/ubuntu/ramdisk'
# doesn't work: this script is currently running as root...
#_homeDir = os.path.join(os.path.expanduser('~'), 'ramdisk')
_awsRegion = 'us-east-1'#'us-west-2'#
_messagePollInterval = 1.0 #sec
_maxWaitTimeBeforeQuit = 60.0 * 55.0 # sec
# if instance fails, wait this many minutes before terminating:
_debugWait = 55 # in minutes


def expanduser(fileName):
  """
  return fileName with '~' replaced by home directory
  """
  return fileName.replace('~', _homeDir)


def s3FileNameToLocal(s3FileName):
  """
  Get a local file name suitable to mirror an s3 file name
  """
  if s3FileName.startswith(os.sep):
    localFileName = s3FileName[len(os.sep):]
  else:
    localFileName = s3FileName
  localFileName = os.path.join(_homeDir, localFileName)
  return localFileName


def localFileNameToS3(localFileName):
  """
  Infer the original location of a s3 file based on local file name
  """
  if localFileName.startswith(_homeDir):
    localFileName = localFileName[len(_homeDir):]
  if localFileName.startswith(os.sep):
    s3FileName = localFileName[len(os.sep):]
  else:
    s3FileName = localFileName
  return s3FileName


def getInstanceId():
  """
  Use AWS cloud-utils to get the instance id
  """
  #cmd = 'ec2-metadata --instance-id'
  #processId = getStatusOutput(cmd).split(':')[1].strip()
  response = requests.get('http://169.254.169.254/latest/meta-data/instance-id')
  return response.text


def makeFileExecutable(fileName):
  """
  set file permissions to executable
  """
  fileName = expanduser(fileName)
  st = os.stat(fileName)
  os.chmod(fileName, st.st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def deleteLocalFile(localFileName):
  """
  Delete local file. Ignore error if file doesn't exist.
  """
  try:
    os.remove(expanduser(localFileName))
  except OSError:
    pass
  

class InstanceClient:
  def __init__(self, masterQueueName, clientId, aws_access_key_id,
               aws_secret_access_key, awsRegion, messageNumber,
               maxWaitTimeBeforeQuit=_maxWaitTimeBeforeQuit):
    # set some initial parameters
    print(datetime.datetime.now())
    print('InstanceClient:__init__()')
    self.masterQueueName = masterQueueName
    if not clientId:
      clientId = getInstanceId()
    self.clientId = clientId
    self.clientQueueName = clientId
    self.aws_access_key_id = aws_access_key_id
    self.aws_secret_access_key = aws_secret_access_key
    self.awsRegion = awsRegion
    self.messageNumber = messageNumber
    self.maxWaitTimeBeforeQuit = maxWaitTimeBeforeQuit
    # connect to necessary AWS resources
    self._connectToResources()


  def _connectToResources(self):
    """
    Connect this client to all necessary resources
    """
    print(datetime.datetime.now())
    print('InstanceClient:_connectToResources()')
    # store resources in dict() object
    self.session = Session(self.aws_access_key_id,
                           self.aws_secret_access_key,
                           region_name=self.awsRegion)
    # connect to s3 to access stored data
    self.s3 = self.session.resource('s3')
    # connect to sqs to access message queues
    self.sqs = self.session.resource('sqs', self.awsRegion)
    # get needed queues
    print(datetime.datetime.now())
    print('connecting to masterQueue: %s' % self.masterQueueName)
    self.masterQueue = self.sqs.get_queue_by_name(QueueName=self.masterQueueName)
    needQueue = True
    while needQueue:
      try:
        self.clientQueue = self.sqs.get_queue_by_name(
                                                  QueueName=self.clientQueueName)
        needQueue = False
      except Exception as err:
        time.sleep(_messagePollInterval)
    print(datetime.datetime.now())
    print('Connected to clientQueue: %s' % self.clientQueueName )  


  def mainLoop(self):
    """
    Do main client loop
    """
    while True:
      message = self.getNextMessage()
      messageType, details = message.split(':', 1)
      messageType = messageType.lower()
      if messageType == 'quit':
        print(datetime.datetime.now())
        print('Execute quit command.')
        break
      elif messageType == 'download':
        self.copyFileFromS3(details)
      elif messageType == 'upload':
        self.copyFileToS3(details)
      elif messageType == 'make executable':
        makeFileExecutable(details)
      elif messageType == 'execute':
        self.executeCommand(details)
      elif messageType == 'delete':
        deleteLocalFile(details)
      elif messageType == 'terminate':
        self.terminateInstance()
        break
      else:
        raise IOError('Cannot interpret command "%s"' % message)


  def getNextMessage(self):
    """
    Get next message from master process and return as string
    """
    # get the prefix of the message we're waiting for
    wantedPrefix = '%d:' % self.messageNumber
    # check messages
    messages = self.clientQueue.receive_messages()
    t0 = time.time()
    while True:
      for message in messages:
        messageBody = message.body
        if messageBody.startswith(wantedPrefix):
          # this is the message we're waiting for
          message.delete()
          self.messageNumber += 1
          print(datetime.datetime.now())
          print(messageBody)          
          return messageBody[len(wantedPrefix):]
      
      # if we get here, the message we're waiting for hasn't arrived yet    
      time.sleep(_messagePollInterval) # wait a bit
      messages = self.clientQueue.receive_messages() # check messages
      tElapsed = time.time() - t0
      if tElapsed > self.maxWaitTimeBeforeQuit:
        print(datetime.datetime.now())
        print( '%g seconds without message. Quitting' % tElapsed )
        return 'terminate:'
      

  def sendMessage(self, messageText):
    """
    Send message to master with instance ID included
    """
    attributes={'InstanceID': {'StringValue': self.clientId,
                               'DataType': 'String'}
               }
    response = self.masterQueue.send_message(MessageBody=messageText,
                                             MessageAttributes=attributes)
    failed = response.get('Failed')
    if failed:
      raise IOError(failed)


  def copyFileFromS3(self, details):
    """
    copy file at s3FileName from s3 to a local file, return local fileName
    """
    if ':' in details:
      s3FileName, localFileName = details.split(':', 1)
      localFileName = expanduser(localFileName)
    else:
      s3FileName = details
      localFileName = s3FileNameToLocal(s3FileName)
      
    # split the s3FileName into bucket and keyName
    if s3FileName[0] == os.sep:
      s3FileName = s3FileName[1:]
    topLevelInd = s3FileName.index(os.sep)
    bucketName = s3FileName[:topLevelInd]
    fileKeyName = s3FileName[topLevelInd+1:]
    # get a key to that file
    #key = s3.get_bucket(bucketName).get_key(fileKeyName)
    # copy to that file location
    #key.get_contents_to_filename(localFileName)
    bottomLevelInd = localFileName.rfind(os.sep)
    if not os.path.exists(localFileName[:bottomLevelInd]):
      self.sendMessage('debug:about to make folder locally at - %s' %
                       localFileName[:bottomLevelInd])
      os.makedirs(localFileName[:bottomLevelInd])
    self.sendMessage('debug:copying file across from '
                      'bucket %s  and filename %s' % (bucketName,
                      fileKeyName))
    try:
      self.s3.Bucket(bucketName).download_file(fileKeyName, localFileName)
    except: # don't crash, but this will cause an error message later
      pass
    # return local file location
    return localFileName


  def copyFileToS3(self, details):
    """
    copy local file to s3, return s3FileName
    """
    if ':' in details:
      localFileName, s3FileName = details.split(':', 1)
      localFileName = expanduser(localFileName)
    else:
      localFileName = expanduser(details)
      s3FileName = localFileNameToS3(localFileName)

    # split the s3FileName into bucket and keyName
    topLevelInd = s3FileName.index(os.sep)
    bucketName = s3FileName[:topLevelInd]
    fileKeyName = s3FileName[topLevelInd+1:]
    # get a key to that file
    #key = resources['s3'].get_bucket(bucketName).new_key(fileKeyName)
    # copy file contents
    #key.set_contents_from_file(localFileName)
    
    if os.access(localFileName, os.R_OK):
      self.s3.Bucket(bucketName).upload_file(localFileName, fileKeyName)
      self.sendMessage('uploaded:%s-to:%s' % (localFileName, fileKeyName))
    else:
      self.sendMessage('failed:%s' % localFileName)
    
    return s3FileName
  
  
  def executeCommand(self, details, debugMessage=True):
    """
    Use getStatusOutput to execute command in shell environment
    """
    self.sendMessage('debug:about to execute command: %s' % details)
    command = expanduser(details)
    outputText = getStatusOutput(command)
    with open(expanduser('~/client.log'), 'w') as fOut:
      fOut.write(outputText)
    self.sendMessage('debug:finished executing command: %s' % details)


  def terminateInstance(self, waitMinutes=0):
    """
    Terminate this instance
    """
    try: # this should work, but put in try-catch just in case
      # delete queue, since probably the master went down
      self.clientQueue.delete()
    except Exception:
      pass
    try: # this should work, but put in try-catch just in case
      # terminate instance
      ec2 = self.session.resource('ec2')
      #ec2.terminate_instances(instance_ids=self.clientId)
      ec2.Instance(self.clientId).terminate()
    except Exception:
      pass
    # but also shutdown just to be sure
    self.executeCommand('shutdown -P +%d' % waitMinutes,
                        debugMessage=False)


def _parseArguments():
  """
  Parse command-line arguments to client program
  """
  import argparse
  parser = argparse.ArgumentParser(description=
    """Handle requests to analyze .qsm movies and pass results to master process.
       Required resources are python-boto3 and cloud-utils""",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter)
  parser.add_argument("masterId", help="instance ID of master process",
                      type=str)
  parser.add_argument("accessKeyId", help="aws access key ID", type=str)
  parser.add_argument("secretAccessKey", help="aws secret access key",
                      type=str)
  parser.add_argument("clientId", nargs="?", default="", type=str,
             help="instance ID of client process (auto-discover if empty)")
  parser.add_argument("-r", "--region", nargs="?", default=_awsRegion,
                      help="Region of AWS to connect to for queue",
                      type=str)
  parser.add_argument("-m", "--messageNumber", nargs="?", default=0, type=int,
                      help="Which message number should the client start listening for")
  parser.add_argument("-w", "--maxWaitTimeBeforeQuit", nargs="?", type=float,
                      default=_maxWaitTimeBeforeQuit,
                      help="Quit if this many seconds pass without a message")
  return parser.parse_args()


if __name__ == "__main__":
  options = _parseArguments()
  try:
    client = InstanceClient(options.masterId, options.clientId,
                            options.accessKeyId, options.secretAccessKey,
                            options.region, options.messageNumber,
                            maxWaitTimeBeforeQuit=options.maxWaitTimeBeforeQuit)
  except:
    # if can't create client, wait a bit for debugging purposes, but then
    # terminate instance
    getStatusOutput( 'shutdown -P +%d' % _debugWait )
    sys.exit(-1)
  try:
    client.mainLoop()
  except Exception:
    client.terminateInstance(_debugWait)
    sys.exit(-1)
  sys.exit(0)
