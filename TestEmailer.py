import unittest
from time import sleep
from UsefulFunctions.EmailWrapper import EmailWrapper

#TODO: Move to nose2 testing framework for consistency with Analysis repo
#   config file from analysis repo: https://github.com/q-state-biosciences/Analysis/blob/drugFingerprinting_dev/Python%20Functions/AdvAnalytics_pypack/qstate_ml/nose.cfg
#   nose2 doc: https://docs.nose2.io/en/latest/

class TestEmailer(unittest.TestCase):
    def test_emailerInitialization(self):
        self.emailer = EmailWrapper()
        self.assertTrue(self.emailer.Connected, msg='Emailer failed to connect')
        self.emailer = None
        sleep(5)

    def test_emailerNoRecipients(self):
        self.emailer = EmailWrapper()
        self.assertTrue(self.emailer.Connected, msg='Emailer failed to connect in emailerNoRecipients')

        recipients = ''
        message = ''
        subject = ''
        success = self.emailer.EmailMessage(recipients, subject, message)
        self.assertFalse(success, msg='Emailer incorrectly reported successful email')
        self.emailer = None
        sleep(5)

    def test_emailerSendEmail(self):
        self.emailer = EmailWrapper()
        self.assertTrue(self.emailer.Connected, msg='Emailer failed to connect in emailerSendEmail')

        recipients = [ 'will.amar@qstatebio.com' ]
        message = 'Unit Test Passed'
        subject = 'Emailer unit test'
        success = self.emailer.EmailMessage(recipients, subject, message)

        self.assertTrue(success, msg='Emailer failed to send email');
        self.emailer = None
        sleep(5)

#    def test_forcedSocketError(self):
#        self.emailer = EmailWrapper()
#        self.assertTrue(self.emailer.Connected, msg='Emailer failed to connct in forcedSocketError')

        # TODO: Force socket error in emailer

if __name__ == '__main__':
    unittest.main()
