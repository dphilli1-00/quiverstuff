import subprocess
from time import sleep
import logging
logging.basicConfig(level=logging.INFO,format='%(process)s %(asctime)s %(levelname)s %(message)s')
while True:
    logging.info("Checking for new protocol JSON.")
    log_file = "/compbio/logs/get_protocol_json.log"
    with open(log_file,'w') as f:
        subprocess.call(['rsync','--remove-source-files','-rlptDve',"/usr/bin/ssh -o 'StrictHostKeyChecking no' -i /home/software/qswebserver.pem",'ec2-user@54.89.73.61:/home/ec2-user/ProtocolJSON/','/mnt/storage/internalData/ProtocolJSON/'],stdout=f,stderr=f)
    logging.info("Sleeping for five minutes.")
    sleep(300)
