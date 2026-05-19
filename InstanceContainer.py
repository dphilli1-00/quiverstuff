import time
import botocore

# a container used to keep track of the relevant aspects of the instances
class InstanceContainer:
  def __init__(self, instance, sqs, clientUpdates, insttype=None, ramdisk=None): #, instType, ramdisk
    self.isShutdown = False
    self.toBeShutdown = False
    self.toClientMessageNumber = 0
    self.queue = None
    self.instance = instance
    self.creationTime = time.time()
    self.currentAnalysesStartTime = None
    self.CurrentJob = None
    self.ID = instance.instance_id
    self.IsReady = True
    self.clientUpdates = clientUpdates
    self.instanceType = insttype
    self.ramdiskSize = ramdisk
    self.currentTaskId = None
    try:
      self.toClientQueue = sqs.create_queue(QueueName=instance.instance_id, Attributes={ 'VisibilityTimeout': '0', 'ReceiveMessageWaitTimeSeconds': '5'})
      self.toClientQueue.purge()
      self.sendClientUpdates()
    except botocore.exceptions.EndpointConnectionError:
      self.shutdown()

  def __enter__(self):
    """allow with-as syntax"""
    return self

  def __exit__(self, *err):
    """allow with-as syntax"""
    self.shutdown()

  def __del__(self):
    self.shutdown()

  def shutdown(self):
    if not hasattr(self, 'isShutdown') or self.isShutdown:
      return
    if hasattr(self, 'instance'):# and self.toBeShutdown:
      try:
        self.instance.terminate()
      except botocore.exceptions.ClientError:
        # likely means that the instance failed and closed itself a long time ago
        pass
      except botocore.exceptions.EndpointConnectionError:
        # the internet is down, log this here, but leave it to another part of the control to actually fail out
        pass
    if hasattr(self, 'toClientQueue') and self.toClientQueue is not None:
      try:
        self.toClientQueue.delete()
      except:
        # SD-1009, SD-1239: Sometimes, queues are already deleted at this point and
        # an exception NonExistentQueue would be raised here. In some testing,
        # Felipe never observed any leftover queue that would still be alive
        # due to an exception raised here. Therefore, it seems safe to silently
        # suppress the exception here so that all other instances can be properly
        # terminated.
        #print(self.toClientQueue)
        #print('Exception caught when trying to delete sqs with instance id: %s'%(self.ID))
        pass
      self.toClientQueue = None
    self.isShutdown = True
    self.IsReady = False

  def sendMessage(self, message):
    self.toClientQueue.send_message(MessageBody="%d:%s" \
                                        % (self.toClientMessageNumber, message ))
    self.toClientMessageNumber += 1

  def sendClientUpdates(self):
    for s3FileName in self.clientUpdates:
      self.sendMessage('download:%s:~/%s' % (s3FileName,
                     s3FileName[s3FileName.rfind('/')+1:]))
      self.sendMessage('make executable:~/%s' %
                     s3FileName[s3FileName.rfind('/')+1:])
    self.sendMessage("quit:")