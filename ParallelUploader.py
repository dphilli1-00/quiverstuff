#import threading
import boto3
import time
import os
import hashlib
import binascii
from collections import deque
import botocore
from UsefulFunctions.Logger import Logger
from UsefulFunctions.ThreadedClassBaseClass import ThreadedClassBaseClass

"""
This class uploads individual files and then checks them (deleting the local
QSM if required) in a parallel way. It also reports failures after a certain
number have occurred.
It is expected that many of these will exist at any one time
"""


class ParallelUploader(ThreadedClassBaseClass):

  numberOfFailuresToAllow = 2
  secondsToWaitAfterAFailure = 20
  # These following values are used for tracking data in the thread
  uploadFailures = 0
  uploadFailureMessages = []
  ReportableFailure = False
  AbortTask = False

  def __init__(self, LoggingDirectory, credentialHelper, threadID):
    self.currentlyUploading = None # when in use currentlyUploading will be a dict containing the:
      # - localLocation of the file
      # - s3Bucket to upload to
      # - s3Location within that bucket to upload to
    self.logger = Logger(LoggingDirectory, 'ParallelUploader_' + str(threadID))
    self.threadID = threadID
    # initialising the aws assets
    self.s3Client = credentialHelper.getClient( 's3' )
    self.transferConfig = boto3.s3.transfer.TransferConfig()
    self.transferConfig.multipart_threshold = 8 * 1024 * 1024
    self.transferConfig.multipart_chunksize = 8 * 1024 * 1024
    self.transfer = boto3.s3.transfer.S3Transfer(self.s3Client, self.transferConfig)
    self.fileQueue = deque()
    self.deletingQSMs = True # this should be set by each new job
    self.replaceFiles = True # this should be set by each new job
    self.ResetClassSpecificThreadValuesForRestart() # we call this on initialisation to ensure the properties are populated

  def Close(self):
    self.logger.log('closed')
    self.Stop()

  def Run(self):
    self.running = True
    self.logger.log('Starting running')
    while self.running:
      if self.currentlyUploading is None:
        self.CheckFileQueue()
      else:
        if not self.replaceFiles:
          fileFound = self.CheckUpload(True) # with input True this will not throw an error but will just return true or fales if the file is there or not
          # if fileFound is true then the job has been removed as it is already uploaded
          # if not then we need to do a regular upload so set replaceFiles to false and continue
          if not fileFound:
            self.replaceFiles = True
        else:
          successUploading = self.UploadFile()

          if successUploading and self.currentlyUploading is not None:
            # only check if the upload appeared to be successful, otherwise we loop again
            self.CheckUpload(False) # with input False this will count it as an error if the file is not there

      if self.uploadFailures > self.numberOfFailuresToAllow:
        # then we report this file as failed and THEN set currently uploading to None
        self.ReportableFailure = True
        self.logger.error('too many errors reported, stopping uploader')

      if self.stop == True or self.ReportableFailure:
        self.running = False
      else:
        # we pause to prevent churn
        time.sleep(self.timeToPauseOnEachIterationOfMainLogicThread)

  def ClearAllTasks(self):
    """
    used when the user clears all Tasks
    """
    self.logger.log('clearing upload thread')
    self.currentlyUploading = None
    self.fileQueue = deque()

  def ResetClassSpecificThreadValuesForRestart(self):
    """
    Called withing the threaded base class to reset values used within the
    main loop which are specific to this class
    """
    self.uploadFailures = 0
    self.uploadFailureMessages = []
    self.ReportableFailure = False
    self.AbortTask = False

  def ReadyToUpload(self):
    """
    returns true if there are no tasks being run or waiting to be run and the
     uploader is both running and not awaiting a stop (which can happen if it
     is stopped while the main thread runs a long command)
    """
    if self.currentlyUploading is None and len(self.fileQueue) == 0 and self.IsRunning() and not self.stop:
      return True
    else:
      return False

  def CheckFileQueue(self):
    """
    checks if the fileQueue has a new file to be queued, if so unpack it and
    call AddNewFile on it
    items in the filequeue should be tuples formed of [localLocation (string),
      S3Location (string), deleteQSMs (Bool)]
    """
    if len(self.fileQueue) > 0:
      local = self.fileQueue[0][0]
      s3Loc = self.fileQueue[0][1]
      deleteQSMs = self.fileQueue[0][2]
      replaceFiles = self.fileQueue[0][3]
      self.AddNewFile(local, s3Loc, deleteQSMs, replaceFiles)
      # only once it is added, THEN we pop the item from the queue, this prevents
      # ReadyToUpload from ever incorrectly returning True
      self.fileQueue.popleft()

  def AddNewFile(self, LocalLocation, FullS3Location, deleteQSM, replaceFiles):
    """
    Takes the location of a local file and the target location on S3.
    If the uploader is not ready or the locations are not valid then it
    returns false.  Else it creates a new currentlyUploading object and
    returns True
    """
    successAddingFile = True
    if self.currentlyUploading is not None:
      # the Uploader attempted to add a new file while there is currently one
      #   being uploaded
      message = 'Tried to queue a file to upload while one already uploading'
      self.logger.error(message)
      self.uploadFailureMessages.append(message)
      successAddingFile = False
    else:
      s3Parts = FullS3Location.split('/')
      bucket = ''
      s3Location = ''
      for i in range(len(s3Parts)):
        if len(s3Parts[i]) > 0:
          bucket = s3Parts[i]
          s3Location = '/'.join(s3Parts[i+1:])
          break
      if len(bucket) == 0:
        # No valid bucket was found
        message = 'no bucket provided to upload file to'
        self.logger.error(message)
        self.uploadFailureMessages.append(message)
        successAddingFile = False
      if not os.path.isfile(LocalLocation):
        # the local file is not valid
        message = 'local location provided is not valid'
        self.logger.error(message)
        self.uploadFailureMessages.append(message)
        successAddingFile = False
      self.deletingQSMs = deleteQSM
      self.replaceFiles = replaceFiles
      self.currentlyUploading = {'localLocation': LocalLocation, 's3Bucket': bucket, 's3Location': s3Location}
      if successAddingFile:
        self.uploadFailures = 0
        self.uploadFailureMessages = []
        self.logger.log('Queued upload from ' + LocalLocation + ' to ' + bucket + '/' + s3Location)
      else:
        self.ReportableFailure = True

  def UploadFile(self):
    """
    Tries to upload the file, returns True if successful and False if not, also
    storing information about the failure
    """
    try:
      self.logger.log('About to upload file at: ' + self.currentlyUploading['localLocation'])
      self.transfer.upload_file(self.currentlyUploading['localLocation'], self.currentlyUploading['s3Bucket'], self.currentlyUploading['s3Location'])
    except OSError or IOError:
      # then the synology is down so we record the failure and pause for required time
      self.uploadFailures += 1
      self.uploadFailureMessages.append('Unable to connect to Synology/Find Local Files')
      self.logger.error('Unable to connect to the local file')
      time.sleep(self.secondsToWaitAfterAFailure)
      return False
    except botocore.exceptions.EndpointConnectionError:
      # then the connection is down so we record the failure and pause for required time
      self.uploadFailures += 1
      self.uploadFailureMessages.append('Internet Down')
      self.logger.error('Internet Down')
      time.sleep(self.secondsToWaitAfterAFailure)
      return False
    except self.s3Client.exceptions.NoSuchBucket:
       self.uploadFailures += self.numberOfFailuresToAllow + 1
       self.uploadFailureMessages.append('Invalid S3 bucket target')
       self.logger.error('Invalid S3 bucket target')
       self.AbortTask = True
       return False
    else:
      return True

  def CheckUpload(self, noError):
    """
    Checks whether the current job's file uploaded successfully, if noError is
     set to true then it simply returns false if the file doesn't exist
     if it is set to false then it raises an error and waits on any failure
    """
    try:
      self.logger.log('About to check upload of file from: ' + self.currentlyUploading['localLocation'])
      # getting the hash from s3
      self.s3Client.get_object(Bucket=self.currentlyUploading['s3Bucket'], Key=self.currentlyUploading['s3Location'] )
    except botocore.exceptions.EndpointConnectionError:
      # then the connection is currently down so we store that and return after a pause (to give time for the connection to come back up)
      # NOTE - this is treated as a regular failure even though it is possible the file may have uploaded before the internet went down
      #          this simplifies the logic considerably without effecting the desired behaviour too seriously
      self.uploadFailures += 1
      self.uploadFailureMessages.append('Internet Down')
      self.logger.error('Internet Down')
      time.sleep(self.secondsToWaitAfterAFailure)
      return False
    except self.s3Client.exceptions.NoSuchBucket:
      self.uploadFailures += self.numberOfFailuresToAllow + 1
      self.uploadFailureMessages.append('Specified S3 bucket not found')
      self.logger.error('Specified S3 bucket not found')
      self.AbortTask = True
      return False
    except self.s3Client.exceptions.NoSuchKey:
      if not noError:
        # then we thought we just uploaded but  file was not successfully uploaded so we store that and return after a pause (to give time for the connection to improve)
        self.uploadFailures += 1
        self.uploadFailureMessages.append('Upload of File failed')
        self.logger.error('Upload failed')
        time.sleep(self.secondsToWaitAfterAFailure)
      return False
    else:
      # then we were able to verify that the file was uploaded successfully so
      # we delete the local copy if required and clear currently uploading to
      # prep for the next upload
      if self.currentlyUploading['localLocation'].endswith('.qsm') and self.deletingQSMs:
        os.remove(self.currentlyUploading['localLocation'])
      self.currentlyUploading = None
      return True

  def CheckHashOfFile(self):
    """
    This checks the hash of the file on S3 and the file locally, returning true if
    they match and false otherwise.
    It is no longer used but has been kept for possible future use
    """
    # getting the hash from s3
    fileObjectOnS3 = self.s3Client.get_object(Bucket=self.currentlyUploading['s3Bucket'], Key=self.currentlyUploading['s3Location'] )
    awsmd5 = fileObjectOnS3['ETag'][1:-1]

    # computing the hash for the local file
    fileSize = os.path.getsize(self.currentlyUploading['localLocation'])
    if fileSize < self.transferConfig.multipart_chunksize:
      # then the file is smaller than the chunksize so we use a simpler calculation for the hash
      hash_md5 = hashlib.md5()
      with open(self.currentlyUploading['localLocation'], "rb") as f:
        for chunk in iter(lambda: f.read(self.transferConfig.multipart_chunksize), ""):
          hash_md5.update(chunk)
      localmd5 = hash_md5.hexdigest()
    else:
      block_count = 0
      md5string = ""
      with open(self.currentlyUploading['localLocation'], "rb") as f:
          for block in iter(lambda: f.read(self.transferConfig.multipart_chunksize), ""):
              localHash = hashlib.md5()
              localHash.update(block)
              md5string = md5string + binascii.unhexlify(localHash.hexdigest())
              block_count += 1
      f.close()
      localHash = hashlib.md5()
      localHash.update(md5string)
      localmd5 =  localHash.hexdigest() + "-" + str(block_count)

    if localmd5 == awsmd5:
      return True
    else:
      # then the file failed to upload, so we do nothing here and on the next
      # cycle it will re-upload
      return False

if __name__ == "__main__":
  uploader = ParallelUploader()
  uploader.fileQueue.append(('T:\\Users\\adam.barnett\\2018-08-01_DerekCyr_FireflyThree\\PlateNumber_1\\FOV_0002\\2018-08-01_16_49_49_274.qsm',
                             'qstatebio-volatile/testPipeline/AdamTestingUploads/2018-08-01_DerekCyr_FireflyThree/PlateNumber_1/FOV_0002/2018-08-01_16_49_49_274.qsm') )
  time.sleep(2)
  while not uploader.ReadyToUpload():
    time.sleep(1)
  uploader.Stop()


