import boto3
import hashlib
import binascii
import os

# This file demonstrates how to check the hashes for a file on aws to ensure that it was uploaded successfully

# These three values would be likely inputs to a function which performs this check, change them to test it
# fileOnS3 = 'testPipeline/AdamTestingUploads/2018-05-24_09_26_11_432.qsm'
# bucket = 'qstatebio-volatile'
# correct file
# fileLocally = 'T:\\Users\\adam.barnett\\S3UploadTestFiles\\2018-05-24_09_26_11_432.qsm'
# incorrectly named file, but otherwise identical
# fileLocally = 'T:\\Users\\adam.barnett\\S3UploadTestFiles\\ConcurrencyTestMovie2.qsm'

# Smaller File to check:
fileOnS3 = 'testPipeline/AdamTestingUploads/testSingleMovie.qsm'
bucket = 'qstatebio-volatile'
# correct file
fileLocally = 'C:\\Users\\adam.barnett\\Desktop\\ConcurrencyTestMovie1.qsm'
# Our files so far at least have been uploaded in chunks of 8mb, this value will need to be changed if it is done differently elsewhere
AWS_UPLOAD_PART_SIZE = 8 * 1024 * 1024

# getting the hash from s3 (requires credentials)
print('getting s3 Hash')
cli = boto3.client('s3')
obj = cli.get_object(Bucket=bucket, Key=fileOnS3 )
awsmd5 = obj['ETag'][1:-1]

# computing the hash for the local file
fileSize = os.path.getsize(fileLocally)
localmd5 = None
if fileSize < AWS_UPLOAD_PART_SIZE:

  hash_md5 = hashlib.md5()
  with open(fileLocally, "rb") as f:
    for chunk in iter(lambda: f.read(AWS_UPLOAD_PART_SIZE), ""):
      hash_md5.update(chunk)
  localmd5 = hash_md5.hexdigest()
else:
  block_count = 0
  md5string = ""
  print('starting to get local hash')
  with open(fileLocally, "rb") as f:
      for block in iter(lambda: f.read(AWS_UPLOAD_PART_SIZE), ""):
          hash = hashlib.md5()
          hash.update(block)
          md5string = md5string + binascii.unhexlify(hash.hexdigest())
          block_count += 1
  f.close()
  hash = hashlib.md5()
  hash.update(md5string)
  localmd5 =  hash.hexdigest() + "-" + str(block_count)
print('finished getting local hash')


print('local MD5 ' + localmd5)
print('AWS MD5 ' + awsmd5)
if localmd5 == awsmd5:
  print('they are equal')
else:
  print('they are NOT equal')