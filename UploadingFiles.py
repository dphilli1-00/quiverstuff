import boto3
from ProgressPercentage import ProgressPercentage

# inputs to the final function
# localFileLocation = 'T:\\Users\\adam.barnett\\S3UploadTestFiles\\2018-05-24_09_26_11_432.qsm'
# an incorrect file for testing
#localFileLocation = 'T:\\Users\\adam.barnett\\S3UploadTestFile\\notAMovie.qsm'
# a file that is the same but named different
localFileLocation = 'T:\\Users\\adam.barnett\\S3UploadTestFiles\\ConcurrencyTestMovie4.qsm'
# a file which is identical except for one metadata field
# localFileLocation = 'T:\\Users\\adam.barnett\\S3UploadTestFiles\\metadatachanged\\2018-05-24_09_26_11_432.qsm'
bucket = 'qstatebio-volatile'
nameInS3 = 'testPipeline/AdamTestingUploads/2018-05-24_09_26_11_432.qsm'

# setting up the upload resources
boto3.resource('s3')
transferConfig = boto3.s3.transfer.TransferConfig()
transferConfig.multipart_threshold = 8 * 1024 * 1024
transferConfig.multipart_chunksize = 8 * 1024 * 1024
cli = boto3.client('s3')
transfer = boto3.s3.transfer.S3Transfer(cli, transferConfig)


print('starting upload')
transfer.upload_file(localFileLocation, bucket, nameInS3, callback=ProgressPercentage(localFileLocation))
print('upload finished')
