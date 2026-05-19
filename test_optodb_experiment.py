import unittest
import json
from optodb_experiment import OptoDBExperiment
from qsmysql import QSMySQL
import sys
import re 

class OptoDBExperimentTestCase(unittest.TestCase):
    """Tests for `primes.py`."""

    FILE = "/home/rose/Documents/Data/2017_UCB/2017-05-23_GabrielBorja_FireflyOne/2017-05-23_12_35_37_014.json"

    @classmethod
    def setUpClass(cls):
        super(OptoDBExperimentTestCase,cls).setUpClass()
        database = "optodb"
        pat = re.compile(r'(.*/)?(.*?)(pairwise)?\.json')
        m = pat.match(cls.FILE)
        qsm = QSMySQL()
        qsm.db = database
        qsm.user = 'litminer'
        qsm.password = 'litminer'
        qsm.connect()
        cursor = qsm.cursor

        if not m:
            raise ValueError("{} doesn't look like a valid filename.")
        else:
            date_string = m.group(2)
            sql = "select experiment_id from experiment where file_name like '%{}%'".format(date_string)
            cursor.execute(sql)
            all_rows = cursor.fetchall()
            experiment_id = None
            if len(all_rows) > 1:
                raise RuntimeError("Date string {} from file {} does not uniquely identify an experiment.  Quitting.".format(date_string,cls.FILE))
            elif len(all_rows) == 1:
                experiment_id = all_rows[0][0]
            else:
                raise RuntimeError("Date string {} from file {} does not match any experiment.  Quitting.".format(date_string,cls.FILE))
        print("It is {}".format(experiment_id))
        cls.odbx = OptoDBExperiment(experiment_id,database);
        cls.odbx.connect()
        cls.input_data = cls.odbx.load_json(cls.FILE)


        cls.output_data = cls.odbx.create_json()
        # modify input data to block test failures based on some known differences

        # analysis.metadata.meanGoodEpochs is created by analysis code but not used, so I do not model it.
        try:
            del cls.input_data['analysis']['metadata']['meanGoodEpochs']
        except KeyError:
            pass

        # goodFrames can be an array of scalars in the input but is (more sensibly) an array of arrays in the output
        good_frames = cls.input_data.get('analysis',{}).get('metadata',{}).get('goodFrames',None)
        if good_frames and isinstance(good_frames,list) and not isinstance(good_frames[0],list):
            cls.input_data['analysis']['metadata']['goodFrames'] = [good_frames]
        
#        analysis.metadata.hardwareInfo.AutoFocusType is sometimes AutofocusType (inconsistent capitalization).  So,
#        standardize that.

        aft = cls.input_data.get('analysis',{}).get('metadata',{}).get('hardwareInfo',{}).get('AutofocusType',None)
        if aft:
            cls.input_data['analysis']['metadata']['hardwareInfo']['AutoFocusType'] = aft
            del cls.input_data['analysis']['metadata']['hardwareInfo']['AutofocusType']

# analysis.metadata.hardwareInfo.pixelSize is incorrect and should not be loaded
        try:
            del cls.input_data['analysis']['metadata']['hardwareInfo']['pixelSize']
        except KeyError:
            pass

# segment image can be very big, and so takes forever to compare using assertequal.  I check the supplemental images separately, and segment image should be the same as one of those.
        try: 
            del cls.input_data['analysis']['options']['segmentImage']
            del cls.output_data['analysis']['options']['segmentImage']
#            del cls.input_data['analysis']['supplementalImages']
#            del cls.output_data['analysis']['supplementalImages']
        except KeyError:
            pass

    def test_analysis_keys(self):
        print("analysis_keys")
        self.assertEqual(sorted(list(self.input_data['analysis'])),sorted(list(self.output_data['analysis'])))        

    def test_data_hash(self):
        print("data_hash")
        self.assertEqual(self.input_data['analysis']['dataHash'],self.output_data['analysis']['dataHash'])

    def test_git(self):
        print("git")
        self.assertEqual(self.input_data['analysis']['git'],self.output_data['analysis']['git'])
    
    def test_experiment_keys(self):
        self.maxDiff = None
        print("experiment_keys")
        self.assertEqual(sorted(list(self.input_data['analysis']['metadata']['experiment'])),sorted(list(self.output_data['analysis']['metadata']['experiment'])))

    def test_analysis_options(self):
        print("analysis_options")
        self.maxDiff = None
        
        self.assertEqual(self.input_data['analysis']['options'],self.output_data['analysis']['options'])
    
    def test_rand_seed(self):
        print("rand_seed")
        self.assertEqual(self.input_data['analysis']['randSeed'],self.output_data['analysis']['randSeed'])
    
    def test_metadata(self):
        print('metadata')
        self.maxDiff = None
        self.assertEqual(self.input_data['analysis']['metadata'],self.output_data['analysis']['metadata'])

    def test_supplemental_images(self):
        input_supplemental_images = self.input_data.get('analysis',{}).get('supplementalImages',{})
        output_supplemental_images = self.output_data.get('analysis',{}).get('supplementalImages',{})
        if input_supplemental_images:
            for image_title,input_image in input_supplemental_images.items():
                print("Checking supplementalImage {}".format(image_title))
                self.assertTrue(image_title in output_supplemental_images)
                output_image = output_supplemental_images[image_title]
                self.assertEqual(len(input_image),len(output_image))
                for i in range(0,len(input_image)):
                    self.assertEqual(len(input_image[i]),len(output_image[i]))
                    for j in range(0,len(input_image[i])):
                        self.assertEqual(input_image[i][j],output_image[i][j])

    def test_supplemental_traces(self):
        input_supplemental_traces = self.input_data.get('analysis',{}).get('supplementalTraces',{})
        output_supplemental_traces = self.output_data.get('analysis',{}).get('supplementalTraces',{})
        if input_supplemental_traces:
            for trace_title,input_trace in input_supplemental_traces.items():
                print("Checking supplementalTrace {}".format(trace_title))
                self.assertTrue(trace_title in output_supplemental_traces)
                output_trace = output_supplemental_traces[trace_title]
                self.assertEqual(len(input_trace),len(output_trace))
                for i in range(0,len(input_trace)):
                    self.assertEqual(len(input_trace[i]),len(output_trace[i]))
                    for j in range(0,len(input_trace[i])):
                        self.assertEqual(input_trace[i][j],output_trace[i][j])

    def test_pixel_indices(self):
        self.maxDiff = None
        source_count = len(self.input_data['analysis']['sources'])
        for source_index in range(0,source_count):
            in_source = self.input_data['analysis']['sources'][source_index]
            out_source = self.output_data['analysis']['sources'][source_index]
            self.assertEqual(in_source['PixelIdxList'],out_source['PixelIdxList'])

    def test_source(self):
        self.maxDiff = None
        source_count = len(self.input_data['analysis']['sources'])
        for source_index in range(0,source_count):
            in_source = self.input_data['analysis']['sources'][source_index]
            out_source = self.output_data['analysis']['sources'][source_index]
            for thing in ('crosstalk','git','movieSize','region','sampleRate','sampleTime','segmentMethod','selectMethod','sourceImage','properties','timeDim','userSelected','spikes','PixelIdxList'): # spikes PixelIdxList 
                self.assertEqual(in_source[thing],out_source[thing])
            for trace_type in ('rawTrace','trace'):
                in_trace = in_source[trace_type]
                out_trace = out_source[trace_type]
                for i in range(0,len(in_trace)):
                    in_val = in_trace[i][0]
                    out_val = out_trace[i][0]
                    self.assertAlmostEqual(in_val,out_val,5)

            input_pixel_weights = in_source['pixelWeights']
            output_pixel_weights = out_source['pixelWeights']
            for i in range(0,len(input_pixel_weights)):
                for j in range(0,len(input_pixel_weights[i])):
                    self.assertAlmostEqual(input_pixel_weights[i][j],output_pixel_weights[i][j],5)

if __name__ == '__main__':
    if len(sys.argv) > 1:
        OptoDBExperimentTestCase.FILE = sys.argv.pop()
    unittest.main()
