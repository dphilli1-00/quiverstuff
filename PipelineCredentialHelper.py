import boto3, os
import configparser #necessary for pyinstaller

"""
A class to check for and gather the locally stored credentials and hold them
all in one place for easier passing between AWS using classes/functions
"""
class PipelineCredentialHelper():
  accessKey = None
  secretAccessKey = None
  def __init__(self, region, keyPairName):
    self.region = region
    self.keyPairName = keyPairName
    self._gatherLocalCredentials()


  def FailedToFindCredentials(self):
    """
    return True if credentials are not set, False otherwise
    """
    return self.accessKey is None or not self.accessKey \
           or not self.secretAccessKey


  def getResource(self, resource, region=None):
    """
    return Resource object that provides access to requested resource
    """
    if region is None:
      region = self.region
    return boto3.resource(resource, region,
                          aws_access_key_id=self.accessKey,
                          aws_secret_access_key=self.secretAccessKey)


  def getClient(self, resource, region=None):
    """
    return Client object that provides access to requested resource
    """
    if region is None:
      region = self.region
    return boto3.client(resource, region_name=region,
                          aws_access_key_id=self.accessKey,
                          aws_secret_access_key=self.secretAccessKey)


  def _gatherLocalCredentials(self):
    """
    get credentials stored through the aws client locally and puts them in
    the accessKey and secretAccessKey properties
    returns True if credentials were found and false otherwise
    """
    awsLocalFolder = os.path.join(os.path.expanduser('~'), '.aws')
    awsCredentialFile = os.path.join(awsLocalFolder, 'credentials')
    if not os.path.isdir(awsLocalFolder) or not os.path.isfile(awsCredentialFile):
      # then we were not able to find the credentials so we do nothing
      self.accessKey = None
      self.secretAccessKey = None
    else:
      with open(awsCredentialFile) as credFile:
        for line in credFile.readlines():
          if line.startswith('aws_access_key_id'):
            parts = line.split('=')
            self.accessKey = parts[1].strip()
          elif line.startswith('aws_secret_access_key'):
            parts = line.split('=')
            self.secretAccessKey = parts[1].strip()