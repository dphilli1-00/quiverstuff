# import mysql.connector
from qsmysql import QSMySQL
from qsmysql import get_qsmysql
from optodb import OptoDB


def load_data():
    # odb = OptoDB()
    # odb.schema = 'optodb'
    # odb.instance = 'prod'
    # odb.connect()
    #
    # # Replace these values with your MySQL server details
    # host = odb.host
    # user = odb.user
    # password = odb.password
    # database = odb.db
    #
    # cursor = odb.dbh.cursor(buffered=False)
    #
    # Replace 'optodb.qmdb_plate_table' with the actual table name
    table_name = 'optodb.qmdb_plate_table'
    #
    # truncate_query = f"""
    #     TRUNCATE TABLE {table_name};
    # """
    # # Execute the insert statement
    # cursor.execute(truncate_query)
    #
    # # Commit the changes to the database
    # odb.dbh.commit()


    qsm = get_qsmysql(schema='optodb', instance='prod')

    truncate_query = f"""
        TRUNCATE TABLE {table_name};
    """

    qsm.query(truncate_query)


    # Build the SQL query for the insert statement
    insert_query = f"""
    INSERT INTO {table_name} (
        experiment_id,
        imaging_start,
        barcode, 
        description,
        fov_number,
        name,
        analysis_id,
        plate_id,
        -- other fields (Indexed)
        project_id,
        operator_id,
        load_datetime
    )
    SELECT 
        x.experiment_id,
        date(imaging_start),
        p.barcode, 
        w.description,
        x.fov_number,
        pr.name,
        a.analysis_id,
        x.plate_id,
        x.project_id,
        x.operator_id,
        x.load_datetime
    FROM 
        experiment x 
        JOIN well w on x.well_id = w.well_id 
        JOIN plate p on x.plate_id = p.plate_id 
        JOIN project pr on pr.project_id = x.project_id 
        LEFT JOIN analysis a on a.experiment_id = x.experiment_id 
        WHERE p.barcode is not null and p.barcode!='None' 
    AND w.description like '___';
    """

    # print(insert_query)
    #
    # # Execute the insert statement
    # cursor.execute(insert_query)
    #
    # # Commit the changes to the database
    # odb.dbh.commit()
    #
    # # Close the cursor and connection
    # cursor.close()
    # odb.dbh.close()

    qsm.query(insert_query)

if __name__ == "__main__":
    # Call the load_data function when the script is run directly
    load_data()