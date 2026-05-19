import boto3
import time


uploadMovieLocation = 'T:\\Users\\adam.barnett\\S3UploadTestFiles\\ConcurrencyTestMovie1.qsm'
uploadLocation = 'testPipeline/AdamTestingUploads/testSingleMovie.qsm'
bucket = 'qstatebio-volatile'


boto3.resource('s3')
transferConfig = boto3.s3.transfer.TransferConfig()
transferConfig.multipart_threshold = 8 * 1024 * 1024
transferConfig.multipart_chunksize = 8 * 1024 * 1024
cli = boto3.client('s3')
transfer = boto3.s3.transfer.S3Transfer(cli, transferConfig)

print('starting upload')
startTime = time.time()
results = transfer.upload_file(uploadMovieLocation, bucket, uploadLocation)
finishTime = time.time()
print('time passed for all of upload was: ' + str(finishTime - startTime))
print(results)


# transferConfig.use_threads = False
# transfer2 = boto3.s3.transfer.S3Transfer(cli, transferConfig)
# print('starting UNthreaded upload')
# startTime = time.time()
# results = transfer2.upload_file(uploadMovieLocation, bucket, uploadLocation)
# finishTime = time.time()
# print('time passed for all of upload was: ' + str(finishTime - startTime))
# print(results)