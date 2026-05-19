#!/usr/bin/python

import boto3

from UsefulFunctions.FindS3Files import GetFileList
from PipelineControl import PipelineCredentialHelper as CredentialHelper

def fixStupid(searchPath, fileExt, awsCredentials=None):
  if awsCredentials is None:
    awsCredentials = CredentialHelper()
  if awsCredentials.accessKey is None:
    return
  s3Client = awsCredentials.getClient('s3')

  bucket, folder = searchPath.split('/', 1)
  analysisFiles = list(GetFileList(searchPath, fileExt, s3Client=s3Client))
  for analysisFile in analysisFiles:
    folderInd = analysisFile.rfind(folder)
    if folderInd > 0:
      # this file name is stupid. Fix it
      fixStupidFile(bucket, analysisFile, analysisFile[folderInd:], s3Client)


def fixStupidFile(bucket, stupidPath, fixedPath, s3Client):
  print( '%s: %s->%s' % (bucket,stupidPath,fixedPath))
  s3Client.copy_object(Bucket=bucket, CopySource=bucket + '/' + stupidPath,
                       Key=fixedPath)
  s3Client.delete_object(Bucket=bucket, Key=stupidPath)


def _parseArguments():
  """
  Parse command-line arguments to FixStupid
  """
  import argparse
  parser = argparse.ArgumentParser(description=
    """Fix problematic analysis locations. There was a bug that briefly existed
       and predominantly affected the BMS Neuro project, causing analysis files
       to be saved in weird locations. This fixes it. If it's a "long" time
       after March 2017, feel free to remove this file from the repository""",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter)
  parser.add_argument("searchPath", help="location of project to fix",
                      type=str)
  return parser.parse_args()


if __name__ == "__main__":
  options = _parseArguments()
  awsCredentials = CredentialHelper()
  if awsCredentials.accessKey is not None:
    fixStupid(options.searchPath, '.savefast', awsCredentials=awsCredentials)
    fixStupid(options.searchPath, '.json', awsCredentials=awsCredentials)
