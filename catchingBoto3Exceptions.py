import boto3, botocore
from botocore.exceptions import ClientError
import time


boto3.resource('s3')
transferConfig = boto3.s3.transfer.TransferConfig()
transferConfig.multipart_threshold = 8 * 1024 * 1024
transferConfig.multipart_chunksize = 8 * 1024 * 1024
# transferConfig.use_threads = False
cli = boto3.client('s3')
transfer = boto3.s3.transfer.S3Transfer(cli, transferConfig)
uploadMovieLocationLocal = 'C:\\Users\\adam.barnett\\Desktop\\ConcurrencyTestMovie1.qsm'
uploadMovieLocationSynology = 'T:\\Users\\adam.barnett\\S3UploadTestFiles\\ConcurrencyTestMovie1.qsm'
uploadLocation = 'testPipeline/AdamTestingUploads/testSingleMovie.qsm'
bucket = 'qstatebio-volatile'
session = boto3.Session()
s3Client = session.client( 's3' )
isAnS3File = 'testPipeline/AdamTestingUploads/testSingleMovie.qsm'
notAnS3File = 'testPipeline/AdamTestingUploads/testSingleMovie2.qsm'
obj = None
try:
  transfer.upload_file(uploadMovieLocationSynology, bucket, uploadLocation)
  # s3Client.get_object(Bucket=bucket, Key=isAnS3File )
except s3Client.exceptions.NoSuchKey:
  # if the file doesn't exist then we end up here
  print('file doesnt exist, this likely means an earlier upload failed')
except botocore.exceptions.ConnectionClosedError:
  print('This doesnt appear to ever happen')
except botocore.exceptions.EndpointConnectionError:
  # if no connection then we end up here
  print('theres no connection')
except OSError:
  # if the local file can't be accessed (likely because synology is down) we end up here
  print('For some reason the local file could not be accessed')
except Exception as inst:
  print('failed Once with another exception (see below)')
  print(inst)
  time.sleep(30)
  try:
    obj = s3Client.get_object(Bucket=bucket, Key=isAnS3File)
  except Exception as exception:
    print('failed Twice')
    print exception
    time.sleep(30)
    try:
      obj = s3Client.get_object(Bucket=bucket, Key=isAnS3File)
    except Exception as exception:
      print('failed Three times!!!!')
      print exception
print('got here')

