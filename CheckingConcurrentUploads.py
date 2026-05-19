import threading
import boto3
import time

class ParallelUploader(threading.Thread):# NOTE TO FUTURE ME!! THIS IS NOT THE RECOMMENDED WAY TO USE THREADING IN PYTHON https://stackoverflow.com/a/660974
  def __init__(self, localLocation, S3Location, S3Bucket):
    threading.Thread.__init__(self)
    self.localLocation = localLocation
    self.S3Location = S3Location
    self.S3Bucket = S3Bucket
    self.IsDone = False

  def run(self):
    self.IsDone = False
    # boto3.resource('s3')
    session = boto3.Session()
    s3_client = session.client( 's3' )
    transferConfig = boto3.s3.transfer.TransferConfig()
    transferConfig.multipart_threshold = 8 * 1024 * 1024
    transferConfig.multipart_chunksize = 8 * 1024 * 1024
    # cli = boto3.client('s3',
    #   aws_access_key_id='AKIAIEVVMAHBC6YM5BGA',
    #   aws_secret_access_key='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')
    transfer = boto3.s3.transfer.S3Transfer(s3_client, transferConfig)


    #print('starting upload of ' + self.localLocation)
    transfer.upload_file(self.localLocation, self.S3Bucket, self.S3Location)
    #print('upload finished of ' + self.localLocation)
    self.IsDone = True




class serialUploader():
  def __init__(self, localLocations, S3Locations, S3Bucket):
    self.localLocations = localLocations
    self.S3Locations = S3Locations
    self.S3Bucket = S3Bucket

  def run(self):
    boto3.resource('s3')
    transferConfig = boto3.s3.transfer.TransferConfig()
    transferConfig.multipart_threshold = 8 * 1024 * 1024
    transferConfig.multipart_chunksize = 8 * 1024 * 1024
    cli = boto3.client('s3',
      aws_access_key_id='AKIAIEVVMAHBC6YM5BGA',
      aws_secret_access_key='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')
    transfer = boto3.s3.transfer.S3Transfer(cli, transferConfig)

    for i in range(0,len(self.localLocations)):
      #print('starting upload of ' + self.localLocations[i])
      transfer.upload_file(self.localLocations[i], self.S3Bucket, self.S3Locations[i])
      #print('upload finished of ' + self.localLocations[i])



if __name__ == '__main__':
  testNum = 1
  localFiles = ['T:\\Users\\adam.barnett\\S3UploadTestFiles\\ConcurrencyTestMovie1.qsm',
                'T:\\Users\\adam.barnett\\S3UploadTestFiles\\ConcurrencyTestMovie2.qsm',
                'T:\\Users\\adam.barnett\\S3UploadTestFiles\\ConcurrencyTestMovie3.qsm',
                'T:\\Users\\adam.barnett\\S3UploadTestFiles\\ConcurrencyTestMovie4.qsm',
                'T:\\Users\\adam.barnett\\S3UploadTestFiles\\ConcurrencyTestMovie5.qsm']
                # 'T:\\Users\\adam.barnett\\S3UploadTestFiles\\ConcurrencyTestMovie1.qsm',
                # 'T:\\Users\\adam.barnett\\S3UploadTestFiles\\ConcurrencyTestMovie2.qsm',
                # 'T:\\Users\\adam.barnett\\S3UploadTestFiles\\ConcurrencyTestMovie3.qsm',
                # 'T:\\Users\\adam.barnett\\S3UploadTestFiles\\ConcurrencyTestMovie4.qsm',
                # 'T:\\Users\\adam.barnett\\S3UploadTestFiles\\ConcurrencyTestMovie5.qsm',
                # 'T:\\Users\\adam.barnett\\S3UploadTestFiles\\ConcurrencyTestMovie1.qsm',
                # 'T:\\Users\\adam.barnett\\S3UploadTestFiles\\ConcurrencyTestMovie2.qsm',
                # 'T:\\Users\\adam.barnett\\S3UploadTestFiles\\ConcurrencyTestMovie3.qsm',
                # 'T:\\Users\\adam.barnett\\S3UploadTestFiles\\ConcurrencyTestMovie4.qsm',
                # 'T:\\Users\\adam.barnett\\S3UploadTestFiles\\ConcurrencyTestMovie5.qsm',
                # 'T:\\Users\\adam.barnett\\S3UploadTestFiles\\ConcurrencyTestMovie1.qsm',
                # 'T:\\Users\\adam.barnett\\S3UploadTestFiles\\ConcurrencyTestMovie2.qsm',
                # 'T:\\Users\\adam.barnett\\S3UploadTestFiles\\ConcurrencyTestMovie3.qsm',
                # 'T:\\Users\\adam.barnett\\S3UploadTestFiles\\ConcurrencyTestMovie4.qsm',
                # 'T:\\Users\\adam.barnett\\S3UploadTestFiles\\ConcurrencyTestMovie5.qsm']
  bucket = 'qstatebio-volatile'
  s3Files = ['testPipeline/AdamTestingUploads/ConcurrencyTestMovie1.qsm',
             'testPipeline/AdamTestingUploads/ConcurrencyTestMovie2.qsm',
             'testPipeline/AdamTestingUploads/ConcurrencyTestMovie3.qsm',
             'testPipeline/AdamTestingUploads/ConcurrencyTestMovie4.qsm',
             'testPipeline/AdamTestingUploads/ConcurrencyTestMovie5.qsm']
             # 'testPipeline/AdamTestingUploads/ConcurrencyTestMovie6.qsm',
             # 'testPipeline/AdamTestingUploads/ConcurrencyTestMovie7.qsm',
             # 'testPipeline/AdamTestingUploads/ConcurrencyTestMovie8.qsm',
             # 'testPipeline/AdamTestingUploads/ConcurrencyTestMovie9.qsm',
             # 'testPipeline/AdamTestingUploads/ConcurrencyTestMovie10.qsm',
             # 'testPipeline/AdamTestingUploads/ConcurrencyTestMovie11.qsm',
             # 'testPipeline/AdamTestingUploads/ConcurrencyTestMovie12.qsm',
             # 'testPipeline/AdamTestingUploads/ConcurrencyTestMovie13.qsm',
             # 'testPipeline/AdamTestingUploads/ConcurrencyTestMovie14.qsm',
             # 'testPipeline/AdamTestingUploads/ConcurrencyTestMovie15.qsm',
             # 'testPipeline/AdamTestingUploads/ConcurrencyTestMovie16.qsm',
             # 'testPipeline/AdamTestingUploads/ConcurrencyTestMovie17.qsm',
             # 'testPipeline/AdamTestingUploads/ConcurrencyTestMovie18.qsm',
             # 'testPipeline/AdamTestingUploads/ConcurrencyTestMovie19.qsm',
             # 'testPipeline/AdamTestingUploads/ConcurrencyTestMovie20.qsm']
  # timing parallel upload
  totalTimeForParallel = 0
  print('starting parallel uploads')
  for tests in range(0, testNum):
    parallelStart = time.time()
    parallelUploaders = []
    for i in range(len(localFiles)):
      parallelUploaders.append(ParallelUploader(localFiles[i], s3Files[i], bucket))
    for uploader in parallelUploaders:
      uploader.start()
    done = False
    while not done:
      time.sleep(0.5)
      done = True
      for uploader in parallelUploaders:
        if not uploader.IsDone:
          done = False
    finishedParallel = time.time()
    print('time passed for all of parallel process was: ' + str(finishedParallel - parallelStart))
    totalTimeForParallel += finishedParallel - parallelStart
  # timing serial upload
  totalTimeForSerial = 0
  print('starting serial uploads')
  for tests in range(0, testNum):
    serial = serialUploader(localFiles, s3Files, bucket)
    serialStart = time.time()
    serial.run()
    serialEnd = time.time()
    print('time passed for serial uploading was: ' + str(serialEnd - serialStart))
    totalTimeForSerial += serialEnd - serialStart
  print('RESULTS over ' + str(testNum) + ' of uploading ' + str(len(localFiles)*3.37) + ' Gigabytes')
  print('In serial it took an average of ' + str(totalTimeForSerial/testNum) + ' seconds, or ' + str(len(localFiles)*3.37 / totalTimeForSerial) + ' GigaBYTEs per second')
  print('In parallel it took an average of ' + str(totalTimeForParallel/testNum) + ' seconds, or ' + str(len(localFiles)*3.37 / totalTimeForParallel) + ' GigaBYTE per second')

