import re
import warnings
import logging
import os
import glob
import sys

internal_data = "/home/ec2-user" #"/mnt/storage/internalData"
if os.name == 'nt':
    internal_data = "T:"
elif sys.platform == 'darwin':
    internal_data = "/Volumes/Internal Data"
elif "linux" in sys.platform:
    internal_data = "/home/ec2-user" #/mnt/storage/internalData"

class SupplementalImage(object):
    def __init__(self,qsms):
        self.supplemental_image_archive_root = os.path.join(internal_data,'supplemental_image')
        self.qsms = qsms
        logging.basicConfig(level=logging.INFO,format='%(process)s    %(asctime)s    %(levelname)s    %(message)s')

    def get_supplemental_image_directory(self,experiment_id):
        try:
            experiment_id = int(experiment_id)
        except ValueError:
            logging.error("experiment_id can't be cast as int.")
            raise
        root_dir = self.supplemental_image_archive_root
        try:
            experiment_id = int(experiment_id)
        except TypeError:
            logging.warning("Can't cast experiment ID as int, returning None")
            return None
        sub = ("000000" + str(experiment_id))[-4:]
        sub = os.path.join(root_dir,sub)
        if not os.path.isdir(sub):
            os.mkdir(sub)
        return os.path.join(sub)

    def get_supplemental_images(self,experiment_id,image_title=None):
        try:
            experiment_id = int(experiment_id)
        except ValueError:
            logging.error("experiment_id can't be cast as int.")
            raise
        directory = self.get_supplemental_image_directory(experiment_id)
        supplemental_images = []
        glob_string = os.path.join(directory,str(experiment_id)) + "*"
        all_files = glob.glob(glob_string)
        p = re.compile('^(\d+)_(.+)_(\d+)_(\d+).bin$')
        for si_file in all_files:
            basename = os.path.basename(si_file)
            m = p.match(basename)
            try:
                (ex_id,file_image_title,width,height) = m.groups()
            except AttributeError:
                logging.warning("Supplemental image file {} failed to match expected pattern.  Skipping.".format(si_file))
                continue
            if image_title and (file_image_title != image_title):
                continue
            try:
                width = int(width)
                height = int(height)
            except ValueError:
                logging.warning("Couldn't cast width and/or height as integers")
                pass
            assert int(ex_id) == experiment_id,"It's troubling that the parsed experimentId {} doesn't match input {} for supplemental image file  {}".format(ex_id,experiment_id,basename)
            image = None
            with open(si_file,'rb') as f:
                image = f.read()
            image = self.qsms.get_list_from_hex(image,'f')
            image_data = {'image_title':file_image_title,
                          'height': height,
                          'width':width,
                          'image':image}
            supplemental_images.append(image_data)
        return supplemental_images

    def get_supplemental_image_deprecated(self,experiment_id,title):
        supplemental_images = self.get_supplemental_images(experiment_id)
        keepers = []
        for supplemental_image in supplemental_images:
            if supplemental_image.get('image_title',None) == title:
                keepers.append(supplemental_image)
        if len(keepers) > 1:
            return keepers
        else:
            try:
                return keepers[0]
            except IndexError:
                logging.warning("No matching images found.")
                return None

    def write_supplemental_image(self,blob=None,experiment_id=None,image_title=None,width=None,height=None):
        directory = self.get_supplemental_image_directory(experiment_id)
        if not directory:
            raise ValueError("Couldn't retrieve a supplemental image directory for experiment_id {}".format(experiment_id))
        file_name = "{}_{}_{}_{}.bin".format(experiment_id,image_title,width,height)
        with open(os.path.join(directory,file_name),'wb') as f:
            f.write(blob)
        os.chown(os.path.join(directory,file_name),1000,1000)
        return True
