#!/usr/bin/python
import os
import botocore

from UsefulFunctions import dialogs
from PipelineControl.PipelineCredentialHelper import PipelineCredentialHelper as CredentialHelper

# names get converted to lower-case, so skipList will both exclude "no analysis" and "No Analysis", etc.
_skipList = ['no analysis', 'no analyze', 'no_analysis', 'no_analyze', 'noanalysis', 'noanalyze', 'notanalyze', 'donotanalyze']
_defaultPath = 'qstatebio-production-data'
_skipProjects = ['2014_', '2015_', 'Epilepsy_Project', 'GSK', 'Programs',
                 'testPipeline', 'Drug_None_FFGui', 'Electroporated_',
                  'Firefly testing', 'ICATEST', 'LabGuru',
                  'RCaMP_Testing', 'TestBlueWaveform', 'TestFiring']
_maxKeys = 100000
_maxFileSize = 36 * 1000000000  # MaxFile size is set to 36GB

def GetFileList(searchPath, fileExtensionToSearchFor,
                s3Client, skipList=_skipList, paginator=None,
                maxKeys=_maxKeys, skipProjects=_skipProjects,
                maxFileSize=_maxFileSize):
  """
  Builds a list of files with the desired file extension in the subfolders
  of baseFolder on aws
  """
  if '/' in searchPath:
    bucketName, projectFolder = searchPath.split('/', 1)
  else:
    bucketName = searchPath
    projectFolder = ''

  try:
    if paginator is None:
      paginator = _getPaginator(s3Client)

    # this process will be very slow for any project with a large number of
    # files (i.e. tiffs)
    if not projectFolder:
      for project in getProjects(bucketName, s3Client, maxKeys=maxKeys,
                                 skipProjects=skipProjects):
        for fileName in GetFileList(bucketName + '/' + project,
                                    fileExtensionToSearchFor,
                                    skipList=skipList, s3Client=s3Client,
                                    paginator=paginator, maxKeys=maxKeys):
          yield fileName
      return
  except botocore.exceptions.EndpointConnectionError:
    # if any of the above S3 calls failed to connect then we just return and let the rest of the control catch the lost connection
    yield []
    return

  # Append the S3 filepath deliminator to the project folder for the prefix to get an exact match only
  if (projectFolder.endswith('/') is False):
    projectFolder = projectFolder + '/'

  page_iterator = paginator.paginate(Bucket=bucketName,
                                     Prefix=projectFolder,
                                     MaxKeys=maxKeys)
  for page in page_iterator:
    if 'Contents' not in page:
      break
    for obj in page['Contents']:
      fileName = obj['Key']
      fileSize = obj['Size']
      baseName,ext = os.path.splitext(fileName)
      if any(s in baseName.lower() for s in skipList):
        continue
      if ext.lower() == fileExtensionToSearchFor.lower():
        if fileSize > maxFileSize:
          message = 'File Too Large: file with name: ' + fileName
          raise MemoryError(message)
          continue
        else:
          yield fileName


def _getPaginator(s3Client):
  # paginator = s3Client.get_paginator('list_objects_v2')
  paginator = s3Client.get_paginator('list_objects')
  return paginator


def getProjects(bucketName, s3Client=None, paginator=None,
                skipProjects=_skipProjects, maxKeys=_maxKeys):
  """
  get list of project directories in specified bucket
  """
  if s3Client is None:
    s3Client = CredentialHelper().getClient('s3')
  if paginator is None:
    paginator = _getPaginator(s3Client)

  page_iterator = paginator.paginate(Bucket=bucketName,
                                     Delimiter='/',
                                     MaxKeys=maxKeys)
  for page in page_iterator:
    for prefixD in page.get('CommonPrefixes'):
      prefix = prefixD['Prefix']
      if not any(prefix.startswith(skip) for skip in skipProjects):
        yield prefix


def _parseArguments():
  """
  Parse command-line arguments to client program
  """
  import argparse
  parser = argparse.ArgumentParser(description=
    """Find all files of specified type in specified location on S3""",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter)
  parser.add_argument("searchPath",
                      help="location of files to download",
                      nargs="?", default="", type=str)
  parser.add_argument("--fileType", '-ft',default=".qsm",
                      help="Extension of files to search for",
                      nargs="?", type=str)
  parser.add_argument("--outputFile", '-of', default='', nargs='?',
                      help="File to output results to", type=str)
  return parser.parse_args()


if __name__ == '__main__':
  options = _parseArguments()
  if not options.searchPath:
    options.searchPath = dialogs.uiGetString('Location of Files to find',
     'Please enter the full location to download latest set of files from',
                                             _defaultPath)

  if options.outputFile:
    with open(options.outputFile, 'w') as fOut:
      for fileName in GetFileList(options.searchPath, options.fileType):
        fOut.write('%s\n' % fileName)
  else:
    for fileName in GetFileList(options.searchPath, options.fileType):
      print(fileName)
