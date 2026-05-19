import os


def FixFilePathForS3(filepart, includesFilename=False):
  """
  fixes the given filepart by removing parts that shouldn't be in an s3 name.
  These replacements are defined in partsOfS3PathToReplace
  """
  partsOfS3PathToReplace = [['.', '-'], [os.sep, '/'], [' ', '_']]# a set of pairs of parts that should be replaced in S3 names and
    # the part that should be used to replace them.  Kept here for easy addition of new parts
    # NOTE none of these should have repeated effects, that is, performing them twice should be no different than performing them once
    # an example of this would be ['.'. '..'] which would change it more over time
  for fixToMake in partsOfS3PathToReplace:
    if includesFilename and fixToMake[0] == '.':
      # dots are a special case, as we ignore the final one that appears in
      # the file's extension
      filepart = filepart.replace(fixToMake[0], fixToMake[1], filepart.count(fixToMake[0])-1)
    else:
      filepart = filepart.replace(fixToMake[0], fixToMake[1])
  return filepart