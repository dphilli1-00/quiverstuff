from dbsft import dbSFT
import logging
def test(schema='optodb',instance='prod',database=None,host=None,user=None,password=None,verbose=False,output_dir='./sft_build',output_file='sft.csv'):
    dbsft = dbSFT(schema=schema,instance=instance,user=user,password=password,verbose=verbose,output_dir=output_dir,output_file=output_file,supplemental_metadata=[],add_qsp_compound_data=False,use_archived_data=False)
#    dbsft.odb.connect()
    cursor = dbsft.odb.qsm.cursor
    experiment_ids = []
    sql = "select a.experiment_id,x.project_id from experiment x join analysis a on a.experiment_id=x.experiment_id join experiment_parameter xp on a.experiment_id=xp.experiment_id join experiment_parameter_type xpt on xp.experiment_parameter_type_id=xpt.experiment_parameter_type_id where xpt.name='compoundPlateBarcode' and parameter_value like 'UCB-_______-%' and project_id=27 limit 500"
    cursor.execute(sql)
    all_rows = cursor.fetchall()
    for row in all_rows:
        (id,project_id) = row
        experiment_ids.append(id)

    dbsft.experiment_ids = experiment_ids
    dbsft.build_sft()



def _parseArguments():
  """
  Parse command-line arguments to client program
  """
  import argparse
  parser = argparse.ArgumentParser(description=
    """Load files from specified location""",
  formatter_class=argparse.ArgumentDefaultsHelpFormatter)
  parser.add_argument("--schema",default='optodb',type=str)
  parser.add_argument("--instance",default='prod',type=str)
  parser.add_argument("--output_dir",
                      help="build directory path, will be created if it doesn't exist",
                      default='./sft_build',
                      nargs="?",type=str)
  parser.add_argument("--output_file",
                      help="name of final .csv output file (in output_dir)",
                      default='sft.csv',
                      nargs="?",type=str)
  return parser.parse_args()

if __name__ == "__main__":
    options = _parseArguments()
    print("Running with options:" + str(options))
    test(schema=options.schema,instance=options.instance,output_dir=options.output_dir,output_file=options.output_file)
