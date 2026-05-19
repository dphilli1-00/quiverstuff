from PipelineControl.PipelineCredentialHelper import PipelineCredentialHelper
from UsefulFunctions.FindS3Files import GetFileList

"""
To run this change the options below for where on glacier the files are and how you want them restored then run the script
It requires that you have entered your credentials locally through the awsClient for it to run
"""

# User Options
target = '' #this should be your target location minus the glacier bucket name
filetype = '.qsm' #if changed to another filetype this must contain the dot
daysToRestore = 7
tier = 'Bulk'

if (len(target) > 0):
  maxKeys = 100000
  cred = PipelineCredentialHelper('us-east-2', '')
  s3Client = cred.getClient('s3')
  restoreDict = {'Days': daysToRestore, 'GlacierJobParameters':{'Tier':tier}}
  allMovieKeys = [i for i in GetFileList('qstatebio-production-data/' + target, filetype, s3Client=s3Client)]
  s3Resource = cred.getResource('s3')
  for key in allMovieKeys:
    S3Object = s3Resource.Object('qstatebio-production-data', key)
    if (S3Object.storage_class == 'GLACIER' or S3Object.storage_class == 'DEEP_ARCHIVE') and S3Object.restore is None:
      print('restoring ' + key)
      S3Object.restore_object(RestoreRequest=restoreDict)