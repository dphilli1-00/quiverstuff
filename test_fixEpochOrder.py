import unittest
from pathlib import Path

import pandas as pd
from qstate_ml import fixEpochOrder


class TestClassTemplate(unittest.TestCase):
    @classmethod
    def setUpClass(self):
        # Method called once before all test cases
        self.test_data_folder = Path('S:') / 'SoftwareTesting' / 'testSfts' / 'fixEpochOrder'

    # Test Cases
    def test_fenrir_protocols(self):
        """I generated a small SFT (3 movies) from each affected protocol
        that had at least 1,000 movies in OptoDB and with the most recent
        movie recorded after Jan 1, 2020. This test will just verify that
        these SFTs can all be corrected using best-case circumstances"""
        print('Test best-case Fenrir correction.\n')
        list_of_files = [
            'DFP_DFP_FENRIR_OD08_6short2long_LCR_red7.csv',
            'EIB_DFP_FENRIR_OD08_6short2long_LCR_red7.csv',
            'EIB_Fenrir_withSupplementals_EIB.csv',
            'FF6_DFP_FENRIR_OD08_6short2long_LCR_red7.csv',
            'FF6_fenrir protocol 7.5V.csv',
            'FF6_fenrir protocol 8.5V.csv',
            'FF6_fenrir protocol 9.5V.csv',
            'UBE_DFP_FENRIR_OD08_6short2long_LCR_red7.csv'
        ]
        for sft_file in list_of_files:
            print(sft_file)
            sft_path = self.test_data_folder / sft_file
            sft = pd.read_csv(sft_path)
            result = fixEpochOrder(
                itemToFix=sft.copy(),
                affectedExperimentOverride=True,
                needsFixingOverride=True,
                protocol=sft_file[4:-4] # indexing strips off project name and file extension
            )
            self._validate_fenrir(sft, result)

    def test_fenrir_no_metadata_no_overrides(self):
        print('Test Fenrir no overrides.\n')
        sft_file = 'DFP_DFP_FENRIR_OD08_6short2long_LCR_red7.csv'
        sft_path = self.test_data_folder / sft_file
        sft = pd.read_csv(sft_path)
        result = fixEpochOrder(
            itemToFix=sft.copy(),
            affectedExperimentOverride=None,
            needsFixingOverride=None,
            protocol=sft_file[4:-4] # indexing strips off project name and file extension
        )
        self._validate_fenrir(sft, result)

    def test_fenrir_fix_three_times(self):
        print('Test fenrir multiple fix call.\n')
        # Fix a table, then pass it in again to make sure it doesn't fix twice
        sft_file = 'EIB_Fenrir_withSupplementals_EIB.csv'
        # sft_file = 'DFP_DFP_FENRIR_OD08_6short2long_LCR_red7.csv'
        # sft_file = 'DFP_LOKI.csv'
        sft_path = self.test_data_folder / sft_file
        sft = pd.read_csv(sft_path)
        result = fixEpochOrder(
            itemToFix=sft.copy(),
            affectedExperimentOverride=None,
            needsFixingOverride=None,
            protocol=sft_file[4:-4] # indexing strips off project name and file extension
        )
        self._validate_fenrir(sft, result)
        # Chuck in a copy of the result and make sure it doesn't 'fix' it again
        second_result = fixEpochOrder(
            itemToFix=result.copy(),
            affectedExperimentOverride=None,
            needsFixingOverride=None,
            protocol=sft_file[4:-4] # indexing strips off project name and file extension
        )
        self._validate_fenrir(sft, second_result)
        self.assertTrue(result.equals(second_result))
        # Strip off the UserData to make this a little harder
        result.attrs = []
        third_result = fixEpochOrder(
            itemToFix=result.copy(),
            affectedExperimentOverride=None,
            needsFixingOverride=None,
            protocol=sft_file[4:-4] # indexing strips off project name and file extension
        )
        self._validate_fenrir(sft, third_result)
        self.assertTrue(result.equals(third_result))

    def test_loki(self):
        # Loki is _similar_ to Fenrir but has an extra comb, which should
        # fail with a specific error
        print('Test Loki.\n')
        sft_file = 'DFP_LOKI.csv'
        sft_path = self.test_data_folder / sft_file
        sft = pd.read_csv(sft_path)
        with self.assertRaises(RuntimeError) as cm:
            fixEpochOrder(
                itemToFix=sft,
                affectedExperimentOverride=None,
                needsFixingOverride=None,
                protocol='DFP_FENRIR_OD08_6short2long_LCR_red7' # indexing strips off project name and file extension
            )
        self.assertEqual(
            "itemToFix contains columns that shouldn't be in protocol",
            str(cm.exception)
        )

    def test_pain_protocols(self):
        """I generated a small SFT (3 movies) from each affected protocol
        that had at least 1,000 movies in OptoDB and with the most recent
        movie recorded after Jan 1, 2020. This test will just verify that
        these SFTs can all be corrected using best-case circumstances"""
        print('Test best-case Pain protocol correction.\n')
        list_of_files = [
            'FF6_Streamlinedprotocol.csv',
            'QOA_Streamlinedprotocol.csv',
            'QOA_Streamlinedprotocol_red7.csv',
            'QOA_Streamlinedprotocol_wRFPSuppl.csv',
            'QTA_Streamlinedprotocol.csv',
            'QTA_Streamlinedprotocol_wRFPSuppl.csv'
        ]
        for sft_file in list_of_files:
            print(sft_file)
            sft_path = self.test_data_folder / sft_file
            sft = pd.read_csv(sft_path)
            result = fixEpochOrder(
                itemToFix=sft.copy(),
                affectedExperimentOverride=True,
                needsFixingOverride=True,
                protocol=sft_file[4:-4] # indexing strips off project name and file extension
            )
            self._validate_pain(sft, result)

    def test_no_exp_id(self):
        print('Test correction when experimentID is missing.\n')
        sft_file = 'QOA_Streamlinedprotocol.csv'
        sft_path = self.test_data_folder / sft_file
        sft = pd.read_csv(sft_path)
        result = fixEpochOrder(
            itemToFix=sft.copy().drop(columns=['ExperimentID']),
            affectedExperimentOverride=None,
            needsFixingOverride=None,
            protocol=sft_file[4:-4] # indexing strips off project name and file extension
        )
        self._validate_pain(sft, result)

    def test_no_imaging_start(self):
        print('Test correction when ImagingStart is missing.\n')
        sft_file = 'QOA_Streamlinedprotocol.csv'
        sft_path = self.test_data_folder / sft_file
        sft = pd.read_csv(sft_path)
        result = fixEpochOrder(
            itemToFix=sft.copy().drop(columns=['ImagingStart']),
            affectedExperimentOverride=None,
            needsFixingOverride=None,
            protocol=sft_file[4:-4] # indexing strips off project name and file extension
        )
        self._validate_pain(sft, result)

    def test_no_imaging_start_or_protocol(self):
        print('Test correction when ImagingStart and protocolName are missing.\n')
        sft_file = 'QOA_Streamlinedprotocol.csv'
        sft_path = self.test_data_folder / sft_file
        sft = pd.read_csv(sft_path)
        with self.assertRaises(RuntimeError) as cm:
            fixEpochOrder(
                itemToFix=sft.copy().drop(columns=['ImagingStart']),
                affectedExperimentOverride=None,
                needsFixingOverride=None,
                protocol=None # indexing strips off project name and file extension
            )
        self.assertEqual(
            "Found columns that may allow us to correct data, but could not find protocol. Please specify with the protocol argument.",
            str(cm.exception)
        )

    def test_no_imaging_start_or_exp_ids(self):
        print('Test correction when ImagingStart and experimentID is missing.\n')
        sft_file = 'QOA_Streamlinedprotocol.csv'
        sft_path = self.test_data_folder / sft_file
        sft = pd.read_csv(sft_path)
        with self.assertRaises(NotImplementedError) as cm:
            fixEpochOrder(
                itemToFix=sft.copy().drop(columns=['ExperimentID','ImagingStart']),
                affectedExperimentOverride=None,
                needsFixingOverride=None,
                protocol=None # indexing strips off project name and file extension
            )
        self.assertEqual(
            "Unable to determine whether this is a affected experiment. Please manually confirm that it is affected, and pass affectedExperimentOverride=True if so.",
            str(cm.exception)
        )

    def test_fenrir_var_list(self):
        # test that fix can be correct with only a list passed in
        print('Test fixing lists.\n')
        list_of_files = [
            'DFP_DFP_FENRIR_OD08_6short2long_LCR_red7.csv'
        ]
        for sft_file in list_of_files:
            sft_path = self.test_data_folder / sft_file
            sft = pd.read_csv(sft_path)
            var_list = list(sft.columns.copy())
            result = fixEpochOrder(
                itemToFix=var_list,
                affectedExperimentOverride=True,
                needsFixingOverride=True,
                protocol=sft_file[4:-4] # indexing strips off project name and file extension
            )
            # If you pass a list, you can't preserve order, so the lists can't be
            # identical unless no fix was required
            self.assertFalse(var_list == result)
            # Changes appear correct for Fenrir protocol type
            var_ind = [ii for ii,d in enumerate(var_list) if d == 'SC_4_frequency'][0]
            self.assertTrue(result[var_ind] == 'SC_8_frequency')
            var_ind = [ii for ii,d in enumerate(var_list) if d == 'SC_5_numSpikes'][0]
            self.assertTrue(result[var_ind] == 'SC_4_numSpikes')
            var_ind = [ii for ii,d in enumerate(var_list) if d == 'SC_6_firstSpikeTime'][0]
            self.assertTrue(result[var_ind] == 'SC_5_firstSpikeTime')
            var_ind = [ii for ii,d in enumerate(var_list) if d == 'SC_7_lastSpikeTime'][0]
            self.assertTrue(result[var_ind] == 'SC_6_lastSpikeTime')
            var_ind = [ii for ii,d in enumerate(var_list) if d == 'SC_8_firstInstantaneousFrequency'][0]
            self.assertTrue(result[var_ind] == 'SC_9_firstInstantaneousFrequency')
            var_ind = [ii for ii,d in enumerate(var_list) if d == 'SC_9_spikeFrequencyAdaptation'][0]
            self.assertTrue(result[var_ind] == 'SC_7_spikeFrequencyAdaptation')
            # Spike shape properties are NOT changed
            var_ind = [ii for ii,d in enumerate(var_list) if d == 'SC_4_width'][0]
            self.assertTrue(result[var_ind] == 'SC_4_width')
            var_ind = [ii for ii,d in enumerate(var_list) if d == 'SC_5_ahp'][0]
            self.assertTrue(result[var_ind] == 'SC_5_ahp')
            var_ind = [ii for ii,d in enumerate(var_list) if d == 'SC_6_ahpTime'][0]
            self.assertTrue(result[var_ind] == 'SC_6_ahpTime')
            var_ind = [ii for ii,d in enumerate(var_list) if d == 'SC_7_minDeriv'][0]
            self.assertTrue(result[var_ind] == 'SC_7_minDeriv')
            var_ind = [ii for ii,d in enumerate(var_list) if d == 'SC_8_maxDeriv'][0]
            self.assertTrue(result[var_ind] == 'SC_8_maxDeriv')
            var_ind = [ii for ii,d in enumerate(var_list) if d == 'SC_9_height'][0]
            self.assertTrue(result[var_ind] == 'SC_9_height')

    def test_fenrir_var_list_preserve_order(self):
        # test that fix can be correct with only a list passed in
        print('Test preserveOrder error elicitation when passing list.\n')
        list_of_files = [
            'DFP_DFP_FENRIR_OD08_6short2long_LCR_red7.csv'
        ]
        for sft_file in list_of_files:
            sft_path = self.test_data_folder / sft_file
            sft = pd.read_csv(sft_path)
            var_list = list(sft.columns.copy())
            with self.assertRaises(TypeError) as cm:
                result = fixEpochOrder(
                    itemToFix=var_list,
                    affectedExperimentOverride=True,
                    needsFixingOverride=True,
                    preserveOrder=True,
                    protocol=sft_file[4:-4] # indexing strips off project name and file extension
                )

            self.assertEqual(
                "Order cannot be preserved for lists (else you'd just get the original list back). Set order=False to submit a list, or submit a data frame instead.",
                str(cm.exception)
            )

    def test_fenrir_var_list_no_override(self):
        # test that fix can be correct with only a list passed in
        print('Test list missing overrides exception.\n')
        list_of_files = [
            'DFP_DFP_FENRIR_OD08_6short2long_LCR_red7.csv'
        ]
        for sft_file in list_of_files:
            sft_path = self.test_data_folder / sft_file
            sft = pd.read_csv(sft_path)
            var_list = list(sft.columns.copy())
            with self.assertRaises(NotImplementedError) as cm:
                result = fixEpochOrder(
                    itemToFix=var_list,
                    affectedExperimentOverride=None,
                    needsFixingOverride=None,
                    protocol=sft_file[4:-4] # indexing strips off project name and file extension
                )

            self.assertEqual(
                "Unable to determine if this is an affected data set. Please manually confirm that it needs fixing, and pass needsFixingOverride=True if so.",
                str(cm.exception)
            )

    def test_wrong_type_item(self):
        print('Test itemToFix value error elicitation.\n')
        with self.assertRaises(TypeError) as cm:
            result = fixEpochOrder(
                itemToFix='wrong type',
                affectedExperimentOverride=False,
                needsFixingOverride=False# indexing strips off project name and file extension
            )

        self.assertEqual(
            "itemToFix must be a list of variable names or a pandas data frame.",
            str(cm.exception)
        )

    def test_misc_protocol(self):
        # this is a protocol that IS affected, but is used infrequently
        # enough that we didn't pre-program a fix for it, so we expect
        # a certain error
        print('Test rare protocol error message.\n')
        list_of_files = ['FF6_FOCUS TEST PROTOCOL 7-20.csv']
        for sft_file in list_of_files:
            print(sft_file)
            sft_path = self.test_data_folder / sft_file
            sft = pd.read_csv(sft_path)
            with self.assertRaises(ValueError) as cm:
                result = fixEpochOrder(
                    itemToFix=sft,
                    affectedExperimentOverride=True,
                    needsFixingOverride=True,
                    protocol=sft_file[4:-4] # indexing strips off project name and file extension
                )

            self.assertEqual(
                'Your protocol is listed as affected, but it was rare/old enough that we did not construct the instructions to fix the table - talk to someone in analytics so we can define a fix for this data set.',
                str(cm.exception)
            )

    def test_two_good_protocols(self):
        # These are examples of two widely used protocols which are NOT
        # affected by the epoch order bug - these SFTs should be unaffected
        print('Test good protols.\n')
        list_of_files = [
            'QCR_5 steps (extracted from 8 steps)_Rest0.5_red7_v2.csv',
            'UCB_4_steps_1_exponential_ramp_streamline_red7.csv'
        ]
        for sft_file in list_of_files:
            print(sft_file)
            sft_path = self.test_data_folder / sft_file
            sft = pd.read_csv(sft_path)
            result = fixEpochOrder(
                itemToFix=sft,
                protocol=sft_file[4:-4] # indexing strips off project name and file extension
            )
            self.assertTrue(sft.equals(result))

    def _validate_fenrir(self,original,fixed):
        # Change did something
        self.assertFalse(original.equals(fixed))
        # Changes appear correct for Fenrir protocol type
        self.assertTrue(original['SC_4_frequency'].equals(fixed['SC_8_frequency']))
        self.assertTrue(original['SC_5_numSpikes'].equals(fixed['SC_4_numSpikes']))
        self.assertTrue(original['SC_6_firstSpikeTime'].equals(fixed['SC_5_firstSpikeTime']))
        self.assertTrue(original['SC_7_lastSpikeTime'].equals(fixed['SC_6_lastSpikeTime']))
        self.assertTrue(original['SC_8_firstInstantaneousFrequency'].equals(fixed['SC_9_firstInstantaneousFrequency']))
        self.assertTrue(original['SC_9_spikeFrequencyAdaptation'].equals(fixed['SC_7_spikeFrequencyAdaptation']))
        # Spike shape properties are NOT changed
        self.assertTrue(original['SC_4_width'].equals(fixed['SC_4_width']))
        self.assertTrue(original['SC_5_ahp'].equals(fixed['SC_5_ahp']))
        self.assertTrue(original['SC_6_ahpTime'].equals(fixed['SC_6_ahpTime']))
        self.assertTrue(original['SC_7_minDeriv'].equals(fixed['SC_7_minDeriv']))
        self.assertTrue(original['SC_8_maxDeriv'].equals(fixed['SC_8_maxDeriv']))
        self.assertTrue(original['SC_9_height'].equals(fixed['SC_9_height']))

    def _validate_pain(self,original,fixed):
        self.assertFalse(original.equals(fixed))
        # Changes appear correct for Pain protocol type
        self.assertTrue(original['SC_5_frequency'].equals(fixed['SC_2_frequency']))
        self.assertTrue(original['SC_10_numSpikes'].equals(fixed['SC_3_numSpikes']))
        self.assertTrue(original['SC_2_firstSpikeTime'].equals(fixed['SC_4_firstSpikeTime']))
        self.assertTrue(original['SC_3_lastSpikeTime'].equals(fixed['SC_5_lastSpikeTime']))
        self.assertTrue(original['SC_4_firstInstantaneousFrequency'].equals(fixed['SC_6_firstInstantaneousFrequency']))
        self.assertTrue(original['SC_6_spikeFrequencyAdaptation'].equals(fixed['SC_7_spikeFrequencyAdaptation']))
        self.assertTrue(original['SC_7_frequency'].equals(fixed['SC_8_frequency']))
        self.assertTrue(original['SC_8_numSpikes'].equals(fixed['SC_9_numSpikes']))
        self.assertTrue(original['SC_9_firstSpikeTime'].equals(fixed['SC_10_firstSpikeTime']))
        self.assertTrue(original['SC_11_lastSpikeTime'].equals(fixed['SC_11_lastSpikeTime']))
        # Spike shape properties are NOT changed
        self.assertTrue(original['SC_4_width'].equals(fixed['SC_4_width']))
        self.assertTrue(original['SC_5_ahp'].equals(fixed['SC_5_ahp']))
        self.assertTrue(original['SC_6_ahpTime'].equals(fixed['SC_6_ahpTime']))
        self.assertTrue(original['SC_7_minDeriv'].equals(fixed['SC_7_minDeriv']))
        self.assertTrue(original['SC_8_maxDeriv'].equals(fixed['SC_8_maxDeriv']))
        self.assertTrue(original['SC_9_height'].equals(fixed['SC_9_height']))


if __name__ == '__main__':
    unittest.main()