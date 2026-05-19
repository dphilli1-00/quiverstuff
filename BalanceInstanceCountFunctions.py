import time, math
from .InstanceContainer import InstanceContainer

# don't ask movie to analyze instance unless it will finish this many minutes
# before the hour is up
_safetyMinutes = 5
# movies analyzed in less time than this were probably an error (seconds)
_minimumTimePerMovie = 120
# rebalance the number of instances with this period (seconds)
_rebalancePeriod = 60
# maximum number of movies over which to average analysis time
_maxNumMoviesAverage = 100
# maxiumum number of instances to start each time we rebalance
_maxInstancesToCreateAtATime = 5
# maximum time to allow an instance to continue analysing a single job (seconds)
_maxAnalysisTime = 60*60*3
# shut down an instance that has run for more than this many minutes if it
# has no more jobs to do
_shutdownMinutes = 0
# AMI image
_AMI_Image_Id = 'ami-0ce16f00caa015311'
# security groups
_securityGroups = ['Q-State IP', 'default']
# home directory where instance executesanalysisArguments
_instanceHome = "/home/ubuntu/"
_instanceMount = "ramdisk/"
# script that will be executed
_execScript = "AWS_Client.py"

class BalanceInstanceCountFunctions():
  """
  This is is a class where all of the functions which are used by the OnlineAnalyser to balance the number of instances
    are stored.  Essentially this is an implementation of splitting a class across two files so that they are more
    readable and more easily edited/coordinated with one another.
    The functions available here are:
      Called from the main AnalyserModule:
        rebalance (called regularly to rebalance the number of instances for the number of jobs)
        cleanup (called regularly to clean up any old instances which are no longer needed)
        updateAverageAnalysisTime (called to update how long movies are taking to analyse on average)
      Only used locally here:
        GetInfoOnJobsOfCurrentType (returns the full list jobs of the current type and the type itself)
        _getWorkCpuSeconds (called to get the total work in seconds available from the current instances [NOTE - uses a somewhat obselete calculation])
        createNewInstances (called to try to create a requested number of instances)
        _createInstanceUserdata (called from createNewInstances to create the full user data to be run on startup)
  """

  def rebalance(self):
    """
    rebalances the queue, only does it once every 2 minutes to give new
    instances a chance to spool up
    """
    now = time.time()
    # if it's been long enough since last rebalance, do it again
    if not self.lastRebalanceTime or \
              now - self.lastRebalanceTime > _rebalancePeriod:
      self.lastRebalanceTime = now
      jobsToDo, numjobsInProgress, currentType = self.GetInfoOnJobsOfCurrentType()

      if len(self.currentInstances) == 0:
          # then we record the type of new instances that are being started
          self.currentTaskType = currentType

      if len(jobsToDo) + numjobsInProgress > 0 and currentType and not currentType == self.currentTaskType and len(self.currentInstances) > 0:
        # then we are waiting for the instances from a previous type to finish so we do nothing
        self.logger.log('waiting to start ' + currentType + ' job type until ' + self.currentTaskType + ' job type is finished')
        return

      self.logger.log('rebalancing - remaining jobs not started of current Type: %d' % len(jobsToDo))
      self.logger.log('currently ' + str(len(self.currentInstances)) + ' instances running')
      self.updateAverageAnalysisTime()

      # how much work (CPU-seconds) is left to do?
      workToAssign, workExpectedFromCurrentInstances, secUseful = self._getWorkCpuSeconds(jobsToDo)
      # calculate how much extra work is required
      extraWork = max(workToAssign - workExpectedFromCurrentInstances, 0)

      # and given how long an instance should be useful,
      # how many instances are needed
      extraInstances = int(math.ceil(extraWork / secUseful))
      extraInstances = min(extraInstances, len(jobsToDo))

      # ADAM NOTE - we limit the number of instances created at a time to prevent hundreds being created at once as days worth of imaging are queued at once
      extraInstances = min(extraInstances, _maxInstancesToCreateAtATime)

      if extraInstances > 0:
        # Check if there are enough ready jobs for the number of instances to be made
        # Done to avoid scenario with PWA jobs where the PairwiseJob is not ready to run, and yet
        #  the balancer still attempts to create additional instances which will immediately be terminated.
        readyJobs = 0
        for job in jobsToDo:
          if job.IsReady():
            readyJobs = readyJobs + 1
            if readyJobs >= extraInstances:
              break;

        # if there are mores instances requested than the number of ready jobs, only create enough instances for ready
        #  jobs
        if extraInstances > readyJobs:
          extraInstances = readyJobs

        # TODO: Due to how we check the number of 'ready' jobs, we are now only going to create extra instances for jobs
        #  that are part of the current task. This could lead to excessive instances for the current task OR
        #  will be unable to create additional instances for upcoming tasks. If we can devise a better way to avoid
        #  creating instances that will only be immediately terminated, we can avoid this potential bottleneck.
        self.createNewInstances(extraInstances, self.CurrentTasks[0].clientUpdates)

  def cleanup(self):
    """
    terminates and removes any instances which are ready and are within 5
    minutes of having existed for a round hour
    also removes any instances which have been analysing movies for more than
    the maximum amount of time
    also checks for jobs which failed and deals with any which have failed a
    maximum number of times
    (for now we only arrive here after re-balancing and re-queueing so any
    instances which are still ready can be closed)
    """
    # TODO: An additional monitoring of instance CPU usage could be a good indicator of a stalled/stalling instance
    instanceIdsToTerminate = []
    jobsToDo, numjobsInProgress, taskType = self.GetInfoOnJobsOfCurrentType()
    for instanceId, instanceContainer in self.currentInstances.items():
      if not instanceContainer.IsReady:
        if instanceContainer.isShutdown:
          # then the instance was shutdown internally likely due to a connection error so we mark it for removal
          instanceIdsToTerminate.append(instanceId)
        # then we check if it has taken greater than the maximum time
        elif time.time() - instanceContainer.currentAnalysesStartTime > _maxAnalysisTime:
          # then this has been analysing for too long so we mark it as a failed instance, and requeue the job
          # presumably this means that it has crashed
          instanceIdsToTerminate.append(instanceId)
          self.logger.error('instance with Id: ' + instanceId + ' took too long on a job, terminating it')
          self.DealWithJobFailure(instanceContainer.CurrentJob, instanceId)
        elif instanceContainer.CurrentJob.FailedToDeliverMessages >= instanceContainer.CurrentJob.numDeliverables:
          # then this was a failure to analyse
          self.logger.error('Failure to analyse on Job: %s' % instanceContainer.CurrentJob)
          self.DealWithJobFailure(instanceContainer.CurrentJob, instanceId)
          instanceContainer.IsReady = True
        else:
          # check to see if the instance is running an old obselete job
          # if (len(jobsToDo) > 0 AND jobs in jobsToDo != instance.instanceType)
          # then we also shut down the instance as there is nothing for it to run on
          jobIsActive = False
          for task in self.CurrentTasks:
            if instanceId in task.JobsInProgress:
              jobIsActive = True
              break
          if not jobIsActive:
            self.logger.error('instance with Id: ' + instanceId + ' is running an old obselete job, terminating it')
            instanceIdsToTerminate.append(instanceId)
      elif instanceContainer.IsReady and (len(jobsToDo) == 0 or taskType != self.currentTaskType)\
           or instanceContainer.toBeShutdown:
        instanceIdsToTerminate.append(instanceId)
      elif instanceContainer.IsReady and len(jobsToDo) != 0 and taskType == self.currentTaskType:
        noRemainingMatchedSize = True
        for job in jobsToDo:
          if job.instanceType is instanceContainer.instanceType and job.ramdiskSize is instanceContainer.ramdiskSize:
            noRemainingMatchedSize = False
            break
        if noRemainingMatchedSize:
          instanceIdsToTerminate.append(instanceId)

    for instanceId in instanceIdsToTerminate:
      self.logger.log(instanceId + '-being terminated')
      oldInstance = self.currentInstances.pop(instanceId)
      oldInstance.shutdown()

  def DealWithJobFailure(self, job, instanceID):
    """
    When a failure is detected the job is recorded as having failed here and
    then either re-queued or marked as a complete failure if it had too
    many failures
    """
    for task in self.CurrentTasks:
      if instanceID in task.JobsInProgress:
        # we put the job back into the queue and we move on to the next instance
        job = task.JobsInProgress.pop(instanceID)
        job.numFailures += 1
        if job.numFailures >= job.MaximumFailures:
          # then we clean up this job, record the logs to download and record the failure messages
          self.badLogs.add((job.volatileFolder, job.logFile))
          task.CleanUpFailedJob(job)
        else:
          # we requeue the job as this may have been a one off failure
          job.FailedToDeliverMessages = 0
          job.beingRun = False
          task.JobListToRun.append(job)

  def GetInfoOnJobsOfCurrentType(self):
    """
    This counts the number of un-started jobs in all tasks in the CurrentTasks
      which have the same taskType as the first Task
    Note - for now we don't count tasks after one with a different task type as
      we prioritise running the tasks in order (over running all of the same type
      at once)
    """
    if len(self.CurrentTasks) == 0:
      totalJobsToBeRun = []
      totalNumJobsInProgress = 0
      currentTaskType = None
    else:
      currentTaskType = self.CurrentTasks[0].taskType
      totalJobsToBeRun = []
      totalNumJobsInProgress  = 0
      for task in self.CurrentTasks:
        if not task.taskType == currentTaskType:
          break
        else:
          totalJobsToBeRun += task.JobListToRun
          totalNumJobsInProgress += len(task.JobsInProgress)
    return totalJobsToBeRun, totalNumJobsInProgress, currentTaskType

  def updateAverageAnalysisTime(self, instance=None):
    """
    updates the self.averageTimePerMovie value
    Instance is used to update based on a recently completed instance
    """
    timeUpdated = False
    now = time.time()
    if instance and instance.currentAnalysesStartTime is not None:
      timeTaken = (now - instance.currentAnalysesStartTime) * instance.CurrentJob.workUnits
      self.logger.log('analysis took -- ' + str(timeTaken) + ' seconds')
      if timeTaken > _minimumTimePerMovie:
        # then we didn't return early
        timeUpdated = True
        if len(self.previousAnalysisTimes) == _maxNumMoviesAverage:
          self.previousAnalysisTimes.popleft()
        self.previousAnalysisTimes.append(timeTaken)

    if self.previousAnalysisTimes:
      self.averageTimePerMovie = sum(self.previousAnalysisTimes) \
                                 / len(self.previousAnalysisTimes)
    else:
      if len(self.currentInstances) == 0:
        maxInstanceTime = 0
      else:
        timeUpdated = True
        maxInstanceTime = \
          max(now - inst.creationTime for inst in self.currentInstances.values())
      self.averageTimePerMovie = max(self.averageTimePerMovie,
                                     maxInstanceTime)

    if timeUpdated:
      self.logger.log('averageTimePerMovie updated to %g' \
                       % self.averageTimePerMovie)

  def _getWorkCpuSeconds(self, currentJobList):
    """
    Estimate work to do, work available with current instances
    """
    self.updateAverageAnalysisTime()
    now = time.time()
    # how much work (CPU-seconds) is left to do?
    #workUnits = sum(job.workUnits for job in self.JobListToRun if not job.IsDone)
    tElapsed = [now - instance.currentAnalysesStartTime \
                if instance.currentAnalysesStartTime is not None \
                else float(self.averageTimePerMovie) \
                for instance in self.currentInstances.values()]
    tRemain = [self.averageTimePerMovie - t for t in tElapsed]
    workUnits = sum(job.workUnits for job in currentJobList \
                    if not job.beingRun)
    workToAssign = workUnits * float(self.averageTimePerMovie) + sum(tRemain)
    # how much can current instances do?
    tAlive = [now - instance.creationTime \
              for instance in self.currentInstances.values()]
    secUseful = (self.targetHoursToClearQueue * 60 - _safetyMinutes) * 60.0
    tTillStop = [secUseful - t if secUseful - t > self.averageTimePerMovie \
                 else tRemain[n] for n,t in enumerate(tAlive)]
    workExpectedFromCurrentInstances = sum(tTillStop)
    return workToAssign, workExpectedFromCurrentInstances, secUseful

  def createNewInstances(self, requestedNumberOfInstances, clientUpdates):
    """
    Create requested number of instances. If that number is not available,
    create as many as possible and log problem
    """
    requestedNumberOfInstances = \
      int(min(requestedNumberOfInstances,
              self.maxNumInstances - len(self.currentInstances)))
    if requestedNumberOfInstances < 1:
      return
    # Note: In the event that multiple tasks are queued with different instance type overrides used,
    #  there could be scenarios where new instances are requested but are never created due to size
    #  differences.
    #self.logger.log('attempting to create %d new instances' % requestedNumberOfInstances) #TODO: uncomment once work calculation is fixed to address instance type used as well

    # Since multiple instance types may be required for the queued jobs,
    #  we need to create the instances one at a time.
    for i in range(requestedNumberOfInstances):
      if i > len(self.CurrentTasks[0].JobListToRun) - 1:
        break

      instType = self.CurrentTasks[0].JobListToRun[i].instanceType
      ramdiskSize = self.CurrentTasks[0].JobListToRun[i].ramdiskSize

      # create a script that will execute upon instance boot:
      userdata = self._createInstanceUserdata(clientUpdates)

#      self.logger.log('creating ' + str(requestedNumberOfInstances) + ' new instances')
      self.logger.log('creating 1 new instance of type ' + instType)
      try:
        instanceList = self.ec2Resource.create_instances(
                            ImageId=_AMI_Image_Id,
                            MinCount=1, MaxCount=1,
                            InstanceType=instType, UserData=userdata,
                            KeyName=self.credentialHelper.keyPairName,
                            SecurityGroups=_securityGroups,
                            InstanceInitiatedShutdownBehavior='terminate')

        if len(instanceList) < 1:
          # Then we weren't able to get the instances we asked for
          self.logger.log('error: got %d instances instead of %d' % ( len(instanceList), 1) )

        self.currentInstances.update(
          {instance.instance_id:InstanceContainer(instance, self.sqsResource, clientUpdates, instType, ramdiskSize) \
           for instance in instanceList} )
      except Exception as err:
        self.logger.log('error: unable to create any new instance #%d (%s)'
                         % i, err.message)

      self.logger.log('current number of instances: %d' \
                       % len(self.currentInstances))

  def _createInstanceUserdata(self, clientUpdates):
    """
    Create a script file that will execute upon instance boot
    """
    mountHome = _instanceHome + _instanceMount
    execScript = mountHome + '/' + _execScript
    moveScript = _instanceHome + '/' + _execScript
    execLog = mountHome + '/' + 'exec.log'
    updatesLog = mountHome + '/' + 'downloadUpdates.log'

    shell = '#!/bin/bash'
    finalShutdown = 'sudo shutdown -P +60'
    makemountDirectory = 'mkdir ' + mountHome
    ramdiskSize = self.CurrentTasks[0].JobListToRun[0].ramdiskSize
    self.logger.log('ramdisk size:  ' + ramdiskSize + ' MB')
    # mount ramdisk
    mount = 'mount -t tmpfs -o size=' + ramdiskSize + 'm tmpfs ' + mountHome
    move = 'cp ' + moveScript + ' ' + execScript

    # optoDB is  hosted on Amazon RDS instead a local brubeck server a config file (/var/www/html/qsmysql_config.json)
    # on a persistent EC2 instance (54.84.62.45) stores all of the database connection configurations
    adddns = '''sudo -- sh -c -e "echo '192.168.1.162\tbrubeck.qstatebio.com' >> /etc/hosts";'''
    fixCarriageReturn = "sed --in-place 's/\r//g' %s" % execScript
    scriptCommand = "%s %s %s %s %s %s" \
            % (execScript, self.queueName, self.credentialHelper.accessKey,
               self.credentialHelper.secretAccessKey, '-r', self.credentialHelper.region)
    updateCommand = scriptCommand + " &> %s" % updatesLog

    numMessages = 2 * len(clientUpdates) + 1

    scriptCommand = scriptCommand + " -m %d &> %s" % (numMessages, execLog)
    userdata = '\n'.join( [shell, makemountDirectory, mount,
                           move, adddns, fixCarriageReturn, updateCommand,
                           fixCarriageReturn, scriptCommand,
                           finalShutdown] )
    return userdata

