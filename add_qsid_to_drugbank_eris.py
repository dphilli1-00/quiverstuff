# add_qsid_to_drugbank_eris.py
# import logging
import math
import pathlib
import sys

print(sys.executable)

import pandas as pd

databases_path = (
    pathlib.Path.home()
    / "Documents"
    / "MATLAB"
    / "Analysis"
    / "Python Functions"
    / "databases"
)
databases_path.exists()
sys.path.insert(0, str(databases_path))
from qsmysql import get_qsmysql




def add_qsids_to_drugbank():
    df = pd.read_excel("./data/Quiver_External_IDs_rev2025_03_06.xlsx")

    q = get_qsmysql(
        schema="drugbank", instance="prod", user="analysis", credentials_section="analysis"
    )

    iupharNew = 0
    chebiNew = 0
    chemblNew = 0
    chemspiderNew = 0
    pubchemNew = 0
    quiverNew = 0

    # Had one significant error and I don't want to mess up the logs or re-do all those inserts, so I'm skipping some early rows to pickup where I left off
    # for index, row in df.iterrows():
    for index, row in df.iterrows():
        if index == 0 or not (index % 100):
            print(f"{index} - {row['DrugName']}")
        dbId = row["DBid"]
        if isinstance(dbId, float):
            # print('ew what')
            continue
        else:
            eris = q.query(
                f"SELECT eri.* from drugs d JOIN external_resource_identifiers eri ON d.id = eri.record_id WHERE d.drugbank_id = '{dbId}' AND eri.record_type = 'Drug';"
            )

        # Don't need to check CAS bc we know the only mismatches were for ones missing in both

        # Don't need to check InChI because I reviewed the mismatches, and both were present in all cases, but just not identical

        # eris
        #     [('Drug', 9356, 'BindingDB', '50029668'),
        #      ('Drug', 9356, 'ChEBI', '90943'),
        #      ('Drug', 9356, 'ChEMBL', 'CHEMBL3353410'),
        #      ('Drug', 9356, 'ChemSpider', '31042598'),
        #      ('Drug', 9356, 'Drugs Product Database (DPD)', '22731'),
        #      ('Drug', 9356, 'Human Metabolome Database (HMDB)', 'HMDB0248778'),
        #      ('Drug', 9356, 'PDB', 'YY3'),
        #      ('Drug', 9356, 'PharmGKB', 'PA166131626'),
        #      ('Drug', 9356, 'PubChem Compound', '71496458'),
        #      ('Drug', 9356, 'PubChem Substance', '310265210'),
        #      ('Drug', 9356, 'RxCUI', '1721560'),
        #      ('Drug', 9356, 'Wikipedia', 'Osimertinib'),
        #      ('Drug', 9356, 'ZINC', 'ZINC000098023177')]
        if len(eris) == 0:
            # TODO: Get record ID from drugs table ("select id from drugs where drugbank_id = {dbId}")
            continue

        listOfExternalIdentifierSources = [eri[2] for eri in eris]
        listOfExternalIdentifiers = [eri[3] for eri in eris]
        record_id = eris[0][1]

        # Quiver Bioscience
        # The logic is handled a little differently here because the corporate IDs can have duplicates,
        # while all the other identifiers are unique
        quiverInDb = "Quiver" in listOfExternalIdentifierSources
        corpIdInDb = row["CorpID"] in listOfExternalIdentifiers
        quiverInLee = isinstance(row["CorpID"], str)
        if quiverInLee and not corpIdInDb:
            print(
                f"Adding {row['CorpID']} to eri table as a QuiverID attached to {row['DBid']}"
            )
            queryString = (
                f"INSERT INTO external_resource_identifiers (record_type, record_id, source, identifier) "
                f"VALUES ('Drug', {record_id}, 'Quiver', '{row['CorpID']}');"
            )
            result = q.query(queryString)
            if isinstance(result, str) and result.startswith("OPERATION ERROR"):
                print(result)
                print(queryString)
                break
            quiverNew += 1

        # ChEMBL
        chemblInDb = "ChEMBL" in listOfExternalIdentifierSources
        chemblInLee = isinstance(row["ChEMBL"], str)
        if chemblInLee and not chemblInDb:
            print(
                f"Adding {row['ChEMBL']} to eri table as a ChEMBL ID attached to {row['DBid']}"
            )
            queryString = (
                f"INSERT INTO external_resource_identifiers (record_type, record_id, source, identifier) "
                f"VALUES ('Drug', {record_id}, 'ChEMBL', '{row['ChEMBL']}');"
            )
            result = q.query(queryString)
            if isinstance(result, str) and result.startswith("OPERATION ERROR"):
                print(result)
                print(queryString)
                break
            chemblNew += 1
            # print('New ChEMBL!')

        # PubChem Compound
        pubchemInDb = "PubChem Compound" in listOfExternalIdentifierSources
        pubchemInLee = isinstance(row["Pubchem"], str)
        if pubchemInLee and not pubchemInDb:
            pubchemNew += 1
            # print('New Pubchem!')

        # ChEBI
        chebiInDb = "ChEBI" in listOfExternalIdentifierSources
        chebiInLee = isinstance(row["ChEBI"], str)
        if chebiInLee and not chebiInDb:
            chebiNew += 1
            # print('New ChEBI!')

        # IUPHAR
        # Technically IUPHAR IDs are represented twice in this table, once under
        # the ID IUPHAR, and once under "Guide to Pharmacology", but they're
        # always both present and always identical (317 rows)
        iupharInDb = "IUPHAR" in listOfExternalIdentifierSources
        # iupharInLee = isinstance(row['IUPHAR'], str)
        iupharInLee = not math.isnan(row["IUPHAR"])
        if iupharInLee and not iupharInDb:
            print(
                f"Adding {row['IUPHAR']} to eri table as a IUPHAR ID attached to {row['DBid']}"
            )
            queryString = (
                f"INSERT INTO external_resource_identifiers (record_type, record_id, source, identifier) "
                f"VALUES ('Drug', {record_id}, 'IUPHAR', '{row['IUPHAR']}');"
            )
            result = q.query(queryString)
            if isinstance(result, str) and result.startswith("OPERATION ERROR"):
                print(result)
                print(queryString)
                break
            iupharNew += 1
            # print('New IUPHAR!')

        # ChemSpider
        chempiderInDb = "ChemSpider" in listOfExternalIdentifierSources
        chempiderInLee = isinstance(row["ChemSpider"], str)
        if chempiderInLee and not chempiderInDb:
            chemspiderNew += 1
            # print('New ChemSpider!')


    print("")
    print("All Done inserting new Quiver, ChEMBL, and IUPHAR IDs")
    print("")
    print(
        f"Number of new records per-type: \n\tIUPHAR: {iupharNew}\n\tChEBI: {chebiNew}\n\tChemSpider: {chemspiderNew}\n\tPubChem Compound: {pubchemNew}\n\tChEMBL: {chemblNew}\n\tQuiver: {quiverNew}"
    )

if __name__ == "__main__":
    add_qsids_to_drugbank()