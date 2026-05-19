import os

"""
This is intended to be useful for creating a helper function if I decide to stick
With the user entering their credentials locally 
"""

awsFolder = os.path.join(os.path.expanduser('~'), '.aws')
awsCredentialFile = os.path.join(awsFolder, 'credentials')
KeyID = ''
secretKey = ''
if not os.path.isdir(awsFolder) or not os.path.isfile(awsCredentialFile):
  print('no local credentials saved')
else:
  with open(awsCredentialFile) as credFile:
    for line in credFile.readlines():
      if line.startswith('aws_access_key_id'):
        parts = line.split('=')
        KeyID = parts[1].strip()
      elif line.startswith('aws_secret_access_key'):
        parts = line.split('=')
        secretKey = parts[1].strip()


print('key ID: ' + KeyID + ' secret ID: ' + secretKey)