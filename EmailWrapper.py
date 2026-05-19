import os
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from cryptography.fernet import Fernet
from time import sleep

"""
A generalised class for emailing from the Qstate automated emailer address.
Written to be a single separate class to allow calling from Matlab or Python
"""


_userCrypt = 'gAAAAABcCoNbHlr9E45fUK8Jp7FEiPKcOK8TEApWFxf78KIXknzMto-S_NLiiDZ9D8QVeSIAeOxT19UcZl2LRCxcTrS6Fqmvy6ihOei7Vm_37ar7bh9RhtA='
_passwordCrypt = 'gAAAAABcCoPpsXKdXTbWlay38t7QyuGiFZUAM19AyRIo2Cqzw86_xUZofh2sHcZcRL6rmHz1C6S65Agojsp3oWeinb6MzLl1hg=='

_emailKeyFileParts = ['T:', 'Users', 'adam.barnett', 'EmailEncryptionKeyDONTDELETE', 'details.txt']
_maxConnectionAttempts = 5
_reattemptDelay = 2 # seconds

class EmailWrapper():

  _serverConnection = None
  Connected = False
  LatestErrorMessage = ''

  def __init__(self):
    [self._emailAddress, self._emailPassword] = self._retrieveCredentials()
    self.LatestErrorMessage = 'no Error Yet'
    self.Connected = self._testConnection()

  def _testConnection(self):
    """
    Checks that the emailer has Retrieved the credentials and connect properly
    """
    testAttempts = 0
    connected = False

    if len(self._emailAddress) == 0 or len(self._emailPassword) == 0:
      self.LatestErrorMessage = 'Could not connect to synology, please ensure that your InternalData drive letter is T:'
      return False
    # attempting to establish the connection
    while (connected is False) and (testAttempts < _maxConnectionAttempts):
      try:
        mailServer = smtplib.SMTP("smtp.office365.com", 587)
        mailServer.starttls()
        mailServer.login(self._emailAddress, self._emailPassword)
        mailServer.quit()
        connected = True
      except smtplib.SMTPAuthenticationError or smtplib.SMTPConnectError:
        self.LatestErrorMessage = 'Could not connect to the email server. Please report this to a member of the software team'
        return False
      except ConnectionResetError:
        # Typically occurs when there is an interruption in connection during the login step
        testAttempts = testAttempts + 1
        if (testAttempts >= _maxConnectionAttempts):
          self.LatestErrorMessage = 'Connection to remote host was forcibly closed; close and verify connection.\n,' \
                                      'If problem persists, contact software team.'
          return False
        else:
          sleep(_reattemptDelay)

    return True

  def EmailMessage(self, emailRecipients, subject, body):
    """
    This tries to send an email, returning true if possible and false if not
    """
    if not self.Connected:
      return False
    if len(emailRecipients) == 0:
      return False

    attempts = 0
    responseDict = dict() # sendmail response structure
    success = False
    partialSuccess = False
    recipients = list(emailRecipients)

    # build email to send (except for target addresses)
    message = MIMEMultipart()
    message['From'] = self._emailAddress
    message['Subject'] = subject
    body = body.replace(r'\n', '\n')
    message.attach(MIMEText(body))

    while (success == False) and (attempts < _maxConnectionAttempts) and (len(recipients) > 0):
      # rebuild target addresses each time to accomodate for any addresses that have already been sent
      message['To'] = ''
      message['To'] = ', '.join(recipients)

      try:
        mailServer = smtplib.SMTP('smtp.office365.com', 587)
        mailServer.starttls()
        mailServer.login(self._emailAddress, self._emailPassword)
        responseDict = mailServer.sendmail(self._emailAddress, recipients, message.as_string())
        mailServer.quit()

        # if there were any failed recipients, remove any addresses not found (i.e. successful sends) and retry
        for addr in emailRecipients:
          if (addr not in responseDict):
            recipients.remove(addr)

        if (len(responseDict) == 0):
          success = True
        else:
          attempts = attempts + 1
          if (partialSuccess is False) and (len(responseDict) < len(emailRecipients)):
            partialSuccess = True
      except smtplib.SMTPConnectError:
        # mailServer failed to initialize from SMTP constructor (due to internal connect() call)
        # return immediately as that could indicate the SMTP servers are down, our domain has changed, or some
        # fundamental setting of our connection is incorrect and needs to be fixed
        self.LatestErrorMessage = 'Connection to email failed'
        return False
      except OSError as socketError:
        attempts = attempts + 1
        if (attempts >= _maxConnectionAttempts):
          self.LatestErrorMessage = 'Connection experienced low-level socket error: ' + str(socketError.winerror) + ' ' \
                                    + str(socketError.strerror)
          return False
        else:
          sleep(_reattemptDelay);
      except ConnectionResetError:
        attempts = attempts + 1
        if (attempts >= _maxConnectionAttempts):
          self.LatestErrorMessage = 'Connection to remote host was forcibly closed during email sending'
          return False
        else:
          sleep(_reattemptDelay)
      except Exception as unrecognisedExcept:
        attempts = attempts + 1
        if (attempts >= _maxConnectionAttempts):
          self.LatestErrorMessage = 'Emailer failed with unrecognised Error: ' + str(unrecognisedExcept)
          return False
        else:
          sleep(_reattemptDelay)
    # end of WHILE loop

    # some emails were sent
    if (success is False) and (partialSuccess is True):
      success = True
    return success

  def _connectionHeartbeat(self):
    if (self._serverConnection is None):
      return

    # TODO: Investigate if we can keep smtp server open for longer
    #  or if we pass server as parameter
    ret = -1
    try:
      self._serverConnection = smtplib.SMTP('smtp.office365.com', 587)
      self._serverConnection.starttls()
      self._serverConnection.login(self._emailAddress, self._emailPassword)
      ret = self._serverConnection.noop()[0]
    except Exception as ex:
      self.LatestErrorMessage = 'Heartbeat exception = ' + str(ex)

    if (ret == 250):
      return True
    else:
      return False

  def _retrieveCredentials(self):
    """
    Grabs and decrypts the credentials and returns them
    """
    emailKeyFile = os.sep.join(_emailKeyFileParts)
    if not os.path.isfile(emailKeyFile):
      return ['', '']
    else:
      # getting credentials
      keyFile = open(emailKeyFile, 'r')
      key = keyFile.readlines()
      keyFile.close()
      decrypter = Fernet(key[0].strip())
      emailAddress = decrypter.decrypt(bytes(_userCrypt, 'utf-8'))
      emailPassword = decrypter.decrypt(bytes(_passwordCrypt, 'utf-8'))
      return [emailAddress.decode('utf-8'), emailPassword.decode('utf-8')]