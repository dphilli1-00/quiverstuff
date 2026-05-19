import dbsft


d = dbsft.dbSFT()

d.output_dir = 'D:\\tempForNate'
d.set_experiment_ids((1,2))

d.build_sft()
