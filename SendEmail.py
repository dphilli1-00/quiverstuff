import os
import time
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from cryptography.fernet import Fernet


_userCrypt = 'gAAAAABcCoNbHlr9E45fUK8Jp7FEiPKcOK8TEApWFxf78KIXknzMto-S_NLiiDZ9D8QVeSIAeOxT19UcZl2LRCxcTrS6Fqmvy6ihOei7Vm_37ar7bh9RhtA='
_passwordCrypt = 'gAAAAABcCoPpsXKdXTbWlay38t7QyuGiFZUAM19AyRIo2Cqzw86_xUZofh2sHcZcRL6rmHz1C6S65Agojsp3oWeinb6MzLl1hg=='

_emailKeyFile = r'T:\Users\adam.barnett\EmailEncryptionKeyDONTDELETE\details.txt'

def EmailMessage(emailRecipients, subject, body):
  """
  This tries to send an email, returning true if possible and false if not
  """
  [emailAddress, emailPassword] = RetrieveCredentials()
  if len(emailAddress) == 0 or len(emailPassword) == 0:
    return False
  message = MIMEMultipart()
  message['From'] = emailAddress
  message['To'] = ', '.join(emailRecipients)
  message['Subject'] = subject
  message.attach(MIMEText(body))
  try:
    mailServer = smtplib.SMTP('smtp.gmail.com', 587)
    mailServer.starttls()
    mailServer.login(emailAddress, emailPassword)
    mailServer.sendmail(emailAddress, emailRecipients, message.as_string())
    mailServer.quit()
  except smtplib.SMTPConnectError:
    return False
  except Exception as unrecognisedExcept:
    return False
  else:
    return True

def RetrieveCredentials():
  """
  Grabs and decrypts the credentials and returns them
  """
  if not os.path.isfile(_emailKeyFile):
    return ['', '']
  else:
    # getting credentials
    keyFile = open(_emailKeyFile, 'r')
    key = keyFile.readlines()
    keyFile.close()
    decrypter = Fernet(key[0].strip())
    emailAddress = decrypter.decrypt(_userCrypt)
    emailPassword = decrypter.decrypt(_passwordCrypt)
    return [emailAddress, emailPassword]