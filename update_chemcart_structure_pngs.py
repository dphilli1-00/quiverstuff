import os
import logging
from qsoracle import QSOracle
dest_root = "/compbio/dev/data/structures"
logging.basicConfig(level=logging.INFO,format='%(process)s    %(asctime)s    %(levelname)s    %(message)s')
# connect to db
qso = QSOracle()
qso.connect()
cursor = qso.cursor
# get all compound corp_ids
sql = "select corp_id from chemreg.chemreg_compound"
cursor.execute(sql)
all_rows = cursor.fetchall();
total = len(all_rows)
count = 0
# for each corp_id
for row in all_rows:
    count += 1
    (corp_id,) = row
    # keep structures in a subdirectory named for the 
    # last three digits of corp_id (just to have fewer files
    # per directory, since 300K files in one dir causes performance
    # problems.
    subdir = corp_id[-3:]
    subdir = os.path.join(dest_root,subdir)
    # create directory if it doesn't exist
    if not os.path.isdir(subdir):
        os.makedirs(subdir)
    # get name for png file
    pngfile = os.path.join(subdir,"{}.png".format(corp_id))
    # if I were going to write .smi and .mol files, they would be called:
    #smifile = os.path.join(subdir,"{}.smi".format(corp_id))
    #molfile = os.path.join(subdir,"{}.mol".format(corp_id))
    # does the png file exist? If so, assume it is correct and doesn't
    # need to be overwritten
    if os.path.isfile(pngfile):
        logging.info(".png file {} exists, skipping.".format(pngfile))
        continue
    else:
        logging.info("Fetching {}".format(pngfile))
    # get png and smiles
    sql = "select jc_molconvertv(compound,'smiles'),jc_molconvertb(compound,'PNG:w250') from chemreg.chemreg_compound where corp_id = '{}'".format(corp_id);
    cursor.execute(sql)
    row = cursor.fetchone()
    if (row):
        smiles = row[0]
        png = row[1]
        if smiles:
            # if smiles is truthy, structure is not empty, so write it.
            # (png will be truthy either way, or at least might be).
            with open(pngfile,"wb") as f:
                f.write(png.read())
                logging.info("Wrote {} ({} of {})".format(pngfile,count,total))
        else:
            # if a structure is empty, don't write a png file because qstruct
            # will send a "No structure available" image if there is not file, which is what you want.
            logging.info("Skipping {} (empty png) ({} of {})".format(corp_id,count,total))
    else:
        logging.info("Skipping {} (no row) ({} of {})".format(corp_id,count,total))
