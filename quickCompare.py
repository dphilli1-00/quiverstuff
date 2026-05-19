import boto3

"""
A small function to check whether two files on s3 are the same.  Leaving the
name of the second file empty will indicate that if the first file is named
'filename.qsm' the second is named 'filename (2).qsm'.
"""


def quickCompare(bucketName, file1, file2):
  if len(file2) == 0:
    # This assumes the files are .qsm and that the renaming happened in a
    # specific way.
    file2 = file1[0:-4] + ' (2)' + file1[-4:]
  s3 = boto3.resource('s3')
  obj1 = s3.Object(bucketName, file1)
  obj2 = s3.Object(bucketName, file2)
  return obj1.e_tag == obj2.e_tag