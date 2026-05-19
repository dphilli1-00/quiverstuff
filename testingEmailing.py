# import smtplib
# from email.mime.multipart import MIMEMultipart
# from email.mime.text import MIMEText
# from cryptography.fernet import Fernet
#
# userCrypt = 'gAAAAABcCoNbHlr9E45fUK8Jp7FEiPKcOK8TEApWFxf78KIXknzMto-S_NLiiDZ9D8QVeSIAeOxT19UcZl2LRCxcTrS6Fqmvy6ihOei7Vm_37ar7bh9RhtA='
# passwordCrypt = 'gAAAAABcCoPpsXKdXTbWlay38t7QyuGiFZUAM19AyRIo2Cqzw86_xUZofh2sHcZcRL6rmHz1C6S65Agojsp3oWeinb6MzLl1hg=='
#
# emailDetailsFile = r'C:\Users\adam.barnett\Documents\MATLAB\detailsDELETE.txt'# For the final version this will be moved to a central location on the synology (and re-named)
# emailFile = open(emailDetailsFile, 'r')
# details = emailFile.readlines()
# emailFile.close()
# key = Fernet(details[0].strip())
#
# emailAddress = key.decrypt(userCrypt)
# emailPassword = key.decrypt(passwordCrypt)
#
#
# recipient = 'FILLTHISINTOTEST@qstatebio.com'
# message='I\'m only bally well testing the email sending process \nain\'t I?'
#
# msg = MIMEMultipart()
# msg['From'] = emailAddress
# msg['To'] = recipient
# msg['Subject'] = "TEST --- SUCCESS"
# msg.attach(MIMEText(message))
#
# mailServer = smtplib.SMTP('smtp.gmail.com', 587)
# mailServer.starttls()
# mailServer.login(emailAddress, emailPassword)
# mailServer.sendmail(emailAddress, recipient, msg.as_string())
# mailServer.quit()